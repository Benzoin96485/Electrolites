"""Spin-orbital reverse sweep for the RefUDLPNO2 equations.

Reuse the actual pair, PNO and triples contractions under a local numeric
namespace. Only converged residuals are recorded, never DIIS iterations.
"""
import os
import time
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solve_sylvester

from . import reverse as ad, setup as su
from .adjoint import AdjointDLPNO, orthocanonicalize, values
from .open_orbitals import OrbitalInputs, implicit
from .open_transpose import OverlapTranspose
from .ref_uhf2 import RefUDLPNO2
from .reference_cpu import rebind


class _OpenNumpy(ad.Numpy):
    @staticmethod
    def vstack(rows):
        return ad.concatenate(rows, axis=0)

    @staticmethod
    def where(mask, x, y):
        return mask*x + (~mask)*y

    @staticmethod
    def cumsum(x, axis):
        def reverse(bar):
            return (np.flip(np.cumsum(np.flip(bar, axis), axis), axis),)
        return ad.operation(np.cumsum(ad.primal(x), axis), [x], reverse)


def _block_diag(*blocks):
    out = ad.Numpy().zeros(tuple(np.sum([x.shape for x in blocks], axis=0)))
    i = j = 0
    for block in blocks:
        n, m = block.shape
        out[i:i+n, j:j+m] = block
        i += n
        j += m
    return out


def _cholesky(a):
    l = np.linalg.cholesky(a.v)

    def reverse(bar):
        # dL = L Phi(L^-1 dA L^-T), Phi keeps half the diagonal.
        b = np.tril(l.T @ bar)
        b[np.diag_indices(len(l))] *= .5
        b = np.linalg.solve(l.T, b)
        b = np.linalg.solve(l.T, b.T)
        return ((b+b.T)*.5,)

    return ad.operation(l, [a], reverse)


def _singles(inputs, ncore):
    """Open-shell MP2 singles, invariant under occupied/virtual rotations."""
    energy = 0.
    for spin, no in enumerate(inputs.n):
        co, cv = inputs.c[:, ncore:no], inputs.c[:, no:]
        if co.shape[1] == 0 or cv.shape[1] == 0:
            continue
        f = inputs.f[spin]
        a, b, v = co.T @ f @ co, cv.T @ f @ cv, co.T @ f @ cv
        if np.min(abs(np.linalg.eigvalsh(a.v)[:, None]-np.linalg.eigvalsh(b.v))) < 1e-10:
            raise ValueError('Open-shell MP2 singles gap closes')
        # At A X - X B = V, the stationary value of
        # 2 <V,X> - <X,A X-X B> is the semicanonical singles energy.
        x = solve_sylvester(a.v, -b.v, v.v)
        if np.max(abs(a.v @ x-x @ b.v-v.v)) > 1e-9:
            raise RuntimeError('Open-shell MP2 singles equation is singular')
        energy += ((2*v-a @ x+x @ b)*x).sum()
    return energy


class OpenAdjoint(RefUDLPNO2):
    """Fixed-selection derivative of the host spin-orbital energy."""

    xp = np
    _dual = AdjointDLPNO._dual
    _dipole_energy = AdjointDLPNO._dipole_energy
    _response_replay = True

    def __init__(self, base, level, diagnostics, *, ri=None, backend='numpy'):
        # Only the input data of the reference setup survive. In particular
        # none of the converged amplitude or overlap caches are shared.
        for key in ('mf', 'mol', 'reference', 'n', 'nda', 'ncore', 'ns',
                    'so', 'so_index', 'is_somo', 'somo_idx', 'bf_atom',
                    'atom_bfs', 'atom_ribfs', 'doi_iu', 'doi_ij', 'doi_uv',
                    'dip_b', 'mkn'):
            setattr(self, key, getattr(base, key))
        self.e, self.timings = {}, {}
        self.verbose = 0
        self.stop_after = 'mp2' if level == 'mp2' else None
        self.triples = level if level in ('t0', 't1') else None
        self.opt = dict(base.opt)
        self.opt.update(E_CONVERGENCE=min(1e-11, self.opt['E_CONVERGENCE']),
                        R_CONVERGENCE=min(1e-10, self.opt['R_CONVERGENCE']),
                        MAXITER=max(150, self.opt['MAXITER']), T_CUT_ITER=0.)
        self.diagnostics = diagnostics
        self.ri = ri
        self.backend = backend
        self.sparse_pairs = ri is not None
        self.inputs = OrbitalInputs(base, diagnostics, dense_ri=ri is None)

    def setup(self):
        inputs = self.inputs
        self.e_ref = inputs.energy
        s, r = inputs.leaves['s'], inputs.leaves['r']
        co = inputs.c[:, :inputs.n[0]]
        l = inputs.lmo
        p = np.eye(len(s)) - co @ (co.T @ s)
        p = p / np.sqrt(np.diag(p.T @ s @ p))[None, :]
        fa, fb = inputs.f[0], inputs.f[1]
        fav = .5*(fa+fb)
        self.orb = SimpleNamespace(C_lmo=l, C_pao=p, S_pao=p.T @ s @ p,
                                   F_pao=p.T @ fav @ p, F_lmo=l.T @ fav @ l)
        self.Fa_lmo, self.Fb_lmo = l.T @ fa @ l, l.T @ fb @ l
        self.Fa_pao, self.Fb_pao = p.T @ fa @ p, p.T @ fb @ p
        self.Fa_lp, self.Fb_lp = l.T @ fa @ p, l.T @ fb @ p
        ls = l[:, self.nda:]
        self.Fb_ps, self.Fb_ss = p.T @ fb @ ls, ls.T @ fb @ ls
        if self.ri is not None and hasattr(self.ri.base, '_initial_pair_mask'):
            from .dipole_tail import orbital_inputs
            base = self.ri.base
            self._initial_pair_mask = base._initial_pair_mask
            orb = dict(s=s, cl=l, p=p, sp=self.orb.S_pao, fp=self.orb.F_pao,
                       fl=self.orb.F_lmo)
            dip = orbital_inputs(base, orb, r, einsum=ad.einsum, canonicalize=orthocanonicalize)
            self._distant_tail_energy = base.dipole_tail_driver.energy_ad(
                *dip, exclusions=base._dipole_tail_exclusions, tree=base._dipole_tail_tree)
        else:
            self.dip_e = self._dipole_energy(r)
        if self.ri is not None:
            self.ri.attach_ri(self)
            return
        b, self.J2c = inputs.leaves['b'], inputs.leaves['m']
        tmp = ad.einsum('mnQ,mi->Qin', b, l)
        self.qij = ad.einsum('Qin,nj->Qij', tmp, l)
        self.qia = ad.einsum('Qin,nu->Qiu', tmp, p)
        self.qab = ad.einsum('mnQ,mu,nv->Quv', b, p, p)
        self.qab *= (self.doi_uv > self.opt['T_CUT_DO_UV'])[None]

    def _dipole_correction(self, mask):
        return self.dip_e[~mask].sum()

    def _primal(self):
        # Reuse the numerical solver with detached inputs. Copy mutable
        # amplitude dictionaries so that the weak-pair graph stays intact.
        state = object.__new__(RefUDLPNO2)
        skip = {'inputs', 'diagnostics', 'ri', '_S', '_Lcache', '_mix', '_np',
                '_Z', 'cc', 'ints'}
        if hasattr(self, 'T3'):
            skip.update(('qij', 'qia', 'qab', 'J2c', 'T1', 'T2'))
        state.__dict__ = {k: values(v) for k, v in vars(self).items() if k not in skip}
        state._S, state._Lcache = {}, {}
        return state

    def _pair_root(self, state, g, *, cc):
        """Independent spin blocks with I < J and A < B.

        The weak CC doubles are projections of LMP2. They keep their own
        derivative and never enter the CC Jacobian as free coordinates.
        """
        pairs = [k for k in self.sop if k[0] < k[1] and
                 (not cc or self.strong[self._sp(k)])]
        singles, doubles = [], {}
        amplitudes, diagonal = [], []
        if cc:
            for i, (x, spin) in enumerate(self.so):
                p = self.pl.ij[x, x]
                sl = self._vslice(p, spin)
                singles.append(sl)
                amplitudes.append(state.T1[i][sl])
                diagonal.append((state._evec(p)-state._fdiag(i))[sl])
        for i, j in pairs:
            p = self._sp((i, j))
            mask = self._spin_mask(p, self.so[i][1], self.so[j][1])
            ix = doubles[i, j] = np.where(np.triu(mask, 1))
            amplitudes.append(state.T2[i, j][ix])
            e = state._evec(p)
            diagonal.append(e[ix[0]]+e[ix[1]]-state._fdiag(i)-state._fdiag(j))

        x = ad.Variable(np.concatenate(amplitudes))
        self._assign_pairs(x, singles, doubles)
        diag = np.concatenate(diagonal)
        transpose = None
        if cc:
            residual = self._cc_rows(g, singles, doubles)
            if self.backend == 'cupy':
                if os.environ.get('DLPNO_OPEN_CCSD_BATCH', '1') == '1':
                    from .open_ccsd_gpu import BatchedTranspose
                    transpose = BatchedTranspose
                else:
                    from .open_ccsd_gpu import CCSDPlan
                    plan = CCSDPlan(state, x.v, residual.v, singles, doubles)
                    transpose = lambda _: plan.build()
        else:
            residual = ad.concatenate([self._mp2_residual(*k, g)[ix]
                                       for k, ix in doubles.items()])
            transpose = self._overlap_action(state, doubles, diag, 2)
        solution = implicit('ccsd' if cc else 'lmp2', x, residual, diag,
                            self.diagnostics, transpose=transpose)
        self._assign_pairs(solution, singles, doubles)

    def _overlap_action(self, state, entries, diag, order):
        if self.backend == 'numpy' and self.ri is None:
            return None
        xp = np
        if self.backend == 'cupy':
            import cupy as xp
        plan = OverlapTranspose(state, entries, diag, order=order)
        return lambda _: plan.build(xp)

    def _assign_pairs(self, vector, singles, doubles):
        numeric = ad.Numpy(self.xp)
        off = 0
        self.T1 = []
        for i, sl in enumerate(singles):
            x = self.so[i][0]
            t = numeric.zeros(self.nv(self.pl.ij[x, x]))
            size = sl.stop-sl.start
            t[sl] = vector[off:off+size]
            self.T1.append(t)
            off += size
        for (i, j), ix in doubles.items():
            t = numeric.zeros((self.nv(self._sp((i, j))),)*2)
            size = len(ix[0])
            t[ix] = vector[off:off+size]
            self.T2[i, j] = t-t.T
            self.T2[j, i] = -self.T2[i, j]
            off += size

    def _cc_rows(self, g, singles, doubles):
        dr, self._Z = {}, {}
        for p, (i, j) in enumerate(self.pl.pairs):
            if i <= j:
                dr[p] = dr[self.pl.ji[p]] = self._dress(p)
        r1 = self._R1(dr)
        r2 = self._R2(dr, g, doubles)
        rows = [r[sl] for r, sl in zip(r1, singles)]
        rows.extend(r2[k][ix] for k, ix in doubles.items())
        return ad.concatenate(rows)

    def lmp2_iterations(self):
        state = self._primal()
        state.lmp2_iterations()
        self._pair_mp2_ints()
        g = {k: self._G(self._sp(k), *k) for k in self.sop}
        self._pair_root(state, g, cc=False)
        e = self._mp2_pair_energies(g)
        self.e_lmp2 = e.sum()
        return .5*(e+e[self.pl.ji])

    def lccsd_iterations(self):
        state = self._primal()
        initial = None
        if self.ri is not None and os.environ.get('DLPNO_OPEN_CCSD_WARM_START', '1') == '1':
            from .amplitude_initial import install_open
            initial = install_open(state, self.ri.base)
        state.lccsd_iterations()
        self.cc_integrals()
        g = {k: self._G_cc(k) for k in self.sop}
        self._pair_root(state, g, cc=True)
        if 'ccsd' in self.diagnostics:
            self.diagnostics['ccsd'].update(primal_iterations=state.ccsd_iterations,
                                            initial_guess=initial)
        e, self.de_weak = self.cc_energy(g)
        self.e_lccsd = e-self.de_weak

    def lccsd_t_iterations(self):
        keys = list(self.T3)
        if not keys:
            return 0.
        state = self._primal()
        state.lccsd_t_iterations()
        masks = {k: state.D3[k] != 1. for k in keys}

        def assign(vector):
            off = 0
            for k, mask in masks.items():
                t = ad.Numpy().zeros(mask.shape)
                size = int(mask.sum())
                t[mask] = vector[off:off+size]
                self.T3[k] = t
                off += size

        x = ad.Variable(np.concatenate([state.T3[k][m] for k, m in masks.items()]))
        assign(x)
        keyset = set(keys)
        residual = ad.concatenate([self._triples_residual(k, keyset)[m]
                                   for k, m in masks.items()])
        diag = np.concatenate([-state.D3[k][m] for k, m in masks.items()])
        transpose = self._overlap_action(state, masks, diag, 3)
        assign(implicit('triples', x, residual, diag, self.diagnostics, transpose=transpose))
        return sum((self.T3[k]*(self.W3[k]+self.V3[k])).sum()/6. for k in keys)

    def total_energy(self, singles=False):
        energy = self.kernel()
        if singles:
            energy = energy + _singles(self.inputs, self.ncore)
        return energy

    def gradient(self, energy, atoms):
        leaves = self.inputs.leaves
        start = time.perf_counter()
        if self.ri is None:
            bars = ad.gradients(energy, list(leaves.values()))
            force = 0.
        else:
            # Stop before the spin, PAO and localized-orbital response.
            # Both explicit and integral-induced coefficient sources must
            # arrive before any of these implicit equations is solved.
            boundary = [self.orb.C_lmo, self.orb.C_pao, self.inputs.c,
                        self.inputs.f, self.e_ref, leaves['s'], leaves['r']]
            blocks = self.ri.leaves
            linear = ad.Linearization([energy], boundary + list(blocks.values()))
            gradients = linear([np.ones_like(energy.v)], release_graph=True)
            seeds = gradients[:len(boundary)]
            self._tick('correlation_reverse', start)
            coefficients, local = self.ri.pullback(
                dict(zip(blocks, gradients[len(boundary):])), coefficients_only=True)
            seeds[0] += coefficients['lmo']
            seeds[1] += coefficients['pao']
            force = local[atoms]
            del gradients, linear, coefficients
            self.ri.clear_cache()
            start_orb = time.perf_counter()
            bars = ad.Linearization(boundary, list(leaves.values()))(seeds)
            self._tick('orbital_reverse', start_orb)
        start = self._tick('reverse', start)
        result = self.inputs.contract(dict(zip(leaves, bars)), atoms) + force
        self._tick('nuclear_contraction', start)
        return result


# Keep the production NumPy, SciPy and PySCF modules untouched.
_numeric = _OpenNumpy()
_numeric.linalg.cholesky = _cholesky
_setup = SimpleNamespace(**vars(su))
_setup.orthocanonicalize = orthocanonicalize
_linalg = SimpleNamespace(solve=ad.solve, solve_triangular=ad.solve,
                          block_diag=_block_diag)
_namespace = dict(np=_numeric, lib=SimpleNamespace(einsum=ad.einsum),
                  scipy=SimpleNamespace(linalg=_linalg), su=_setup)
for _name in (
        '_sc_pair', 'sc_mp2_pair_energies', '_pair_spaces', 'S', '_dense',
        '_evec', '_halfL', '_half', '_B_ov', '_B_vv', '_B_oo', '_f_ov',
        'lmp2_pnos', '_mp2_pair_energies', 'recompute_pnos',
        '_somo_singles_spaces', 'cc_integrals', '_dress', 'cc_energy',
        '_Fp_oo', '_R2', '_ring_np', '_ring_Z', '_ring_X', '_R1',
        '_pair_density_pno', 'tno_transform', '_w_ordered', '_wv',
        'lccsd_t0', '_triples_residual'):
    setattr(OpenAdjoint, _name, rebind(getattr(RefUDLPNO2, _name), **_namespace))
