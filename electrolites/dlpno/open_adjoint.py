"""Spin-orbital reverse sweep for the RefUDLPNO2 equations.

Reuse the actual pair, PNO and triples contractions under a local numeric
namespace. Only converged residuals are recorded, never DIIS iterations.
"""
from contextlib import nullcontext
import os
import time
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solve_sylvester, solve_triangular

from . import reverse as ad, setup as su
from .adjoint import AdjointDLPNO, orthocanonicalize, orthonormalize, values
from .fock_frame import (frame, natural_spectrum, off_diagonal, prefix_space, quotient, retained_space,
                         tied_triplets, triples_bar)
from .open_orbitals import OrbitalInputs, implicit
from .open_overlap import mp2_row, spin_overlap, triples_residual
from .open_source_window import source_window
from .open_transpose import OverlapTranspose
from .ref_uhf import _prefix_space, _retained_space
from .ref_uhf2 import RefUDLPNO2, _ring_singles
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
        b = solve_triangular(l, b, lower=True, trans='T')
        b = solve_triangular(l, b.T, lower=True, trans='T')
        return ((b+b.T)*.5,)

    return ad.operation(l, [a], reverse)


def _half_solve(l, rhs, *, lower):
    """Half-fit against an existing Cholesky factor, including its response."""
    factor, x = ad.primal(l), ad.primal(rhs)
    value = solve_triangular(factor, x, lower=lower)

    def reverse(bar, needed=(True, True)):
        y = solve_triangular(factor, bar, lower=lower, trans='T')
        # The solve is the restriction of the dense solve to a Cholesky
        # factor. Its pullback projects onto the lower triangle in _cholesky.
        return (-y @ value.T if needed[0] else None, y if needed[1] else None)

    return ad.operation(value, (l, rhs), reverse, reverse)


def _singles(inputs, ncore):
    """Open-shell MP2 singles, invariant under occupied/virtual rotations."""
    # The standalone singles field can itself be the objective. Keep
    # the zero scalar differentiable if neither spin admits a transition.
    energy = ad.Variable(np.asarray(0.), tracked=False)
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


def _frame(f):
    """Orbital energies with the full Fock matrix attached, and a fixed frame."""
    fock, u = frame(f)
    energies = ad.diag(fock)
    energies.fock = fock
    return energies, u


def _orthocanonicalize(s, f, cut):
    x = orthonormalize(s, cut)
    eps, u = _frame(x.T @ f @ x)
    return x @ u, eps


class OpenAdjoint(RefUDLPNO2):
    """Fixed-selection derivative of the host spin-orbital energy."""

    xp = np
    _dual = AdjointDLPNO._dual
    _dipole_energy = AdjointDLPNO._dipole_energy
    _response_replay = True
    _fixed_frame = False

    def __init__(self, base, level, diagnostics, *, ri=None, backend='numpy'):
        self.fragment_plan = getattr(base, 'fragment_plan', None)
        if self.fragment_plan is not None:
            from .fragment_response import validate_open_level
            validate_open_level(level, mp2=getattr(base, 'stop_after', None) == 'mp2',
                                triples=base.triples, plan=self.fragment_plan, fixed=self._fixed_frame)
            self.level = level
            self._base = base
            self.numeric = ad.Numpy()
        # Rebuild the differentiable orbital and integral state. A local
        # replay can test a transported numerical root of the parent.
        for key in ('mf', 'mol', 'reference', 'n', 'nda', 'ncore', 'ns',
                    'so', 'so_index', 'is_somo', 'is_core', 'somo_idx', 'bf_atom',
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
        self._parent_scale = getattr(base, 'tno_scale', None)
        self.ri = ri
        self._fitted = None
        self._source_window = source_window(diagnostics, backend) if ri is not None else None
        self.backend = backend
        self.sparse_pairs = ri is not None
        self.somo_hops = getattr(base, 'somo_hops', None)
        self.coupled_singles = getattr(base, 'coupled_singles', False)
        self.singles_floor = getattr(base, 'singles_floor', 0.)
        self._group_spin_blocks = self.sparse_pairs and os.environ.get('DLPNO_OPEN_GROUP_SPIN', '1') == '1'
        self._compact_overlap = self.sparse_pairs and os.environ.get('DLPNO_OPEN_OVERLAP', '1') == '1'
        self._share_overlap = (self._compact_overlap and
                               os.environ.get('DLPNO_OPEN_OVERLAP_GROUPS', '0') == '1')
        self._spin_ri = (self.sparse_pairs and
                         os.environ.get('DLPNO_OPEN_SPIN_RI_PULLBACK', '0') == '1')
        self._block_sources = (self._compact_overlap and self._group_spin_blocks
                               and os.environ.get('DLPNO_OPEN_CCSD_SOURCES', '1') == '1'
                               and os.environ.get('DLPNO_OPEN_CCSD_GROUPS', '1') == '1'
                               and os.environ.get('DLPNO_OPEN_CCSD_BLOCKS', '1') == '1')
        self.inputs = OrbitalInputs(base, diagnostics, dense_ri=ri is None,
                                    fixed_frame=self._fixed_frame)

    def kernel(self):
        if self.fragment_plan is None:
            return super().kernel()
        from .fragment_response import replay
        return replay(self, open_shell=True)

    def setup(self):
        inputs = self.inputs
        self.e_ref = inputs.energy
        s, r = inputs.leaves['s'], inputs.leaves['r']
        co = inputs.c[:, :inputs.n[0]]
        l = inputs.lmo
        p = np.eye(len(s)) - co @ (co.T @ s)
        p = su.normalize_paos(p, s)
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
            from .dipole_tail import orbital_inputs, weighted_inputs
            base = self.ri.base
            self._initial_pair_mask = base._initial_pair_mask
            orb = dict(s=s, cl=l, p=p, sp=self.orb.S_pao, fp=self.orb.F_pao,
                       fl=self.orb.F_lmo)
            dip = orbital_inputs(base, orb, r, einsum=ad.einsum, canonicalize=orthocanonicalize)
            dip = weighted_inputs(*dip, self._orbital_weights())
            self._distant_tail_energy = base.dipole_tail_driver.energy_ad(
                *dip, exclusions=base._dipole_tail_exclusions, tree=base._dipole_tail_tree)
        else:
            self.dip_e = self._dipole_energy(r)*self._distant_weights()
        if self.ri is not None:
            self.ri.attach_ri(self)
            if os.environ.get('DLPNO_OPEN_FUSED_RI', '1') == '1':
                from .open_ri import OpenRISelection
                for name in ('qia', 'qij', 'qab'):
                    setattr(self, name, OpenRISelection(self.ri, name, window=self._source_window))
            return
        b, self.J2c = inputs.leaves['b'], inputs.leaves['m']
        tmp = ad.einsum('mnQ,mi->Qin', b, l)
        # Beta virtuals include SOMOs, so even standalone MP2 needs Qij.
        # Only CC needs Qab and its PAO-pair DOI screen.
        self.qij = ad.einsum('Qin,nj->Qij', tmp, l)
        self.qia = ad.einsum('Qin,nu->Qiu', tmp, p)
        if self.stop_after != 'mp2':
            self.qab = ad.einsum('mnQ,mu,nv->Quv', b, p, p)
            self.qab *= (self.doi_uv > self.opt['T_CUT_DO_UV'])[None]

    @staticmethod
    def _canonical(f):
        return _frame(f)

    @staticmethod
    def _divide(k, shift, el, er):
        return quotient(k, shift, el.fock, er.fock)

    def _semicanonical_t3(self, t, w, d):
        """w/d, where d holds the orbital energies only."""
        value = ad.primal(w)/ad.primal(d)

        def reverse(bar):
            z = bar/ad.primal(d)
            return z, -z*value, off_diagonal(triples_bar(z, value))

        return ad.operation(value, [w, d, self._virtual_fock(self.tp[t])], reverse)

    def _virtual_fock(self, p):
        return _block_diag(self.ea[p].fock, self.eb[p].fock)

    def _mp2_residual(self, i, j, g):
        r = super()._mp2_residual(i, j, g)
        p = self._sp((i, j))
        f, t = self._virtual_fock(p), ad.primal(self.T2[i, j])
        # Add the off-diagonal response. The energies hold the diagonal.
        mask = self._spin_mask(p, self.so[i][1], self.so[j][1])

        def reverse(bar):
            z = bar*mask
            return (off_diagonal(z @ t.T + z.T @ t),)

        return r+ad.operation(np.zeros(t.shape), [f], reverse)

    def _primal(self):
        # Reuse the numerical solver with detached inputs. Copy mutable
        # amplitude dictionaries so that the weak-pair graph stays intact.
        state = object.__new__(RefUDLPNO2)
        skip = {'_base', 'inputs', 'diagnostics', 'ri', '_S', '_Lcache', '_mix', '_np', '_source_window',
                '_Z', 'cc', 'ints', '_cc_source_check'}
        state.__dict__ = {k: values(v) for k, v in vars(self).items() if k not in skip}
        state._S, state._Lcache = {}, {}
        return state

    def S(self, p, q):
        if not self._compact_overlap:
            return self._reference_overlap(p, q)
        # _store_spaces installs the very same coefficients for ij and ji.
        # TNO spaces follow the pair list and have no reversed alias.
        n = len(self.pl)
        if p < n:
            p = min(p, self.pl.ji[p])
        if q < n:
            q = min(q, self.pl.ji[q])
        key = (p, q)
        if key not in self._S:
            # Only PAO metrics constructed here, P.T @ S_AO @ P, have
            # the symmetric tangent needed for sharing both directions.
            other = self._S.get((q, p)) if self._share_overlap else None
            self._S[key] = spin_overlap(self, p, q) if other is None else other.T
        return self._S[key]

    def _triples_state(self):
        """Borrow immutable numerical blocks and replace only T3 dictionary entries.

        The local overlap plan and sequential solver need no CC, RI or PNO
        copies. The host tape continues to own all differentiable values.
        """
        state = object.__new__(RefUDLPNO2)
        for name in ('opt', 'verbose', 'so', 'pl', 'dom_so', 'trip', 'sot',
                     '_sot_trip', 'tp', 'pao', 'somo_idx', 'somo_domains'):
            setattr(state, name, getattr(self, name))
        state._S = {}
        state.orb = SimpleNamespace(S_pao=ad.primal(self.orb.S_pao))
        state.Fa_lmo, state.Fb_lmo = ad.primal(self.Fa_lmo), ad.primal(self.Fb_lmo)
        state.Xa = {q: ad.primal(self.Xa[q]) for q in self.tp}
        state.Xb = {q: ad.primal(self.Xb[q]) for q in self.tp}
        for name in ('T3', 'D3', 'W3', 'V3'):
            setattr(state, name, {k: ad.primal(v) for k, v in getattr(self, name).items()})
        return state

    def _pair_root(self, state, g, *, cc, check=None):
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
            if self.backend == 'cupy':
                if os.environ.get('DLPNO_OPEN_CCSD_BATCH', '1') == '1':
                    from .open_ccsd_gpu import BatchedTranspose, ShardedTranspose, ccsd_devices
                    devices = ccsd_devices()
                    if devices:
                        from .open_ccsd_batch import partition_rows
                        self._cc_owners, owners = partition_rows(self, singles, doubles, len(devices))
                        transpose = lambda linear: ShardedTranspose(linear, devices, owners)
                    else:
                        transpose = BatchedTranspose
                elif os.environ.get('DLPNO_OPEN_CCSD_DEVICES'):
                    raise ValueError('DLPNO_OPEN_CCSD_DEVICES requires the batched CCSD transpose')
            try:
                residual = self._cc_rows(g, singles, doubles, check=check)
            finally:
                vars(self).pop('_cc_owners', None)
            if check is not None:
                # A small energy difference alone says little about the
                # residual. Require the tightened full-block RMS test too.
                parent = self.ri.base.e
                e = float(ad.primal(self.cc_energy(g, return_pairs=True)[0]))
                check.update(energy_error=e-(parent['lccsd']+parent['weak']),
                             residual_max=float(np.max(abs(residual.v), initial=0.)))
                if not (check['rms'] < self.opt['R_CONVERGENCE']
                        and abs(check['energy_error']) < self.opt['E_CONVERGENCE']
                        and check['residual_max'] <= 1e-8):
                    return False
            if self.backend == 'cupy' and transpose is None:
                from .open_ccsd_gpu import CCSDPlan
                plan = CCSDPlan(state, x.v, residual.v, singles, doubles)
                transpose = lambda _: plan.build()
        else:
            if self.sparse_pairs and os.environ.get('DLPNO_OPEN_FUSE_MP2', '1') == '1':
                residual = ad.concatenate([mp2_row(self, k, ix, g[k]) for k, ix in doubles.items()])
            else:
                residual = ad.concatenate([self._mp2_residual(*k, g)[ix]
                                           for k, ix in doubles.items()])
            plan, xp = self._overlap_plan(state, doubles, diag, 2)
            transpose = None if plan is None else lambda _: plan.build(xp)
        precondition = None
        if cc and self.coupled_singles:
            from .open_singles import singles_transpose
            precondition = singles_transpose(self, singles)
        check_source = None
        # A selected fragment term can be independent of CCSD (e.g.
        # dipole). Use the ordinary host verification inside implicit()
        # for such calls, including those that invoke a CCSD transpose.
        if (cc and x.size and self.ri is not None and
                getattr(self, '_fragment_objective', None) is None and
                getattr(self, '_triple_objective', None) is None and
                os.environ.get('DLPNO_OPEN_CCSD_SOURCE_CHECK', '0') == '1'):
            from .open_orbitals import CCSDSourceCheck
            check_source = self._cc_source_check = CCSDSourceCheck(x)
        solution = implicit('ccsd' if cc else 'lmp2', x, residual, diag,
                            self.diagnostics, transpose=transpose, precondition=precondition,
                            source_check=check_source)
        self._assign_pairs(solution, singles, doubles)
        return True

    def _overlap_plan(self, state, entries, diag, order):
        if self.backend == 'numpy' and self.ri is None:
            return None, np
        xp = np
        if self.backend == 'cupy':
            import cupy as xp
            if order == 3 and self.ri is not None:
                from .open_triples_parallel import SpinTriples, triples_devices
                devices = triples_devices()
                if devices and diag.size:
                    return SpinTriples(state, entries, diag, devices), xp
        return OverlapTranspose(state, entries, diag, order=order), xp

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

    def _cc_rows(self, g, singles, doubles, *, check=None):
        from .open_ccsd_blocks import strong_dress, weak_dress
        dr, self._Z = {}, {}
        grouped = (hasattr(self, '_cc_sources')
                   and os.environ.get('DLPNO_OPEN_CCSD_GROUPS', '1') == '1')
        compact = (self._block_sources and grouped
                   and os.environ.get('DLPNO_OPEN_WEAK_DRESS', '1') == '1')
        rectangular = (self._block_sources and grouped
                       and os.environ.get('DLPNO_OPEN_STRONG_DRESS', '1') == '1')
        for p, (i, j) in enumerate(self.pl.pairs):
            if i <= j:
                if compact and i != j and not self.strong[p]:
                    dr[p] = dr[self.pl.ji[p]] = weak_dress(self, p)
                elif rectangular:
                    dr[p] = dr[self.pl.ji[p]] = strong_dress(self, p)
                else:
                    dr[p] = dr[self.pl.ji[p]] = self._dress(p)
        if grouped:
            fuse = os.environ.get('DLPNO_OPEN_FUSE_GROUPS', '1') == '1'
            if self._block_sources:
                from .open_ccsd_blocks import BlockResidual
                fused_vjp = os.environ.get('DLPNO_OPEN_CCSD_FUSED_VJP', '0') == '1'
                fuse_ring = os.environ.get('DLPNO_OPEN_CCSD_FUSED_RING', '0') == '1'
                self._cc_groups = BlockResidual(self, fuse=fuse, fused_vjp=fused_vjp,
                                                fuse_ring=fuse_ring)
            else:
                from .open_ccsd_groups import OccupiedGroups
                self._cc_groups = OccupiedGroups(self, fuse=fuse)
        try:
            r1 = self._R1(dr)
            r2 = self._R2(dr, g, doubles)
        finally:
            self._cc_groups = None
        if check is not None:
            from .ref_rhf import _rms
            check['rms'] = float(np.max([_rms(ad.primal(r)) for r in (*r1, *r2.values())]))
        rows = [r[sl] for r, sl in zip(r1, singles)]
        rows.extend(r2[k][ix] for k, ix in doubles.items())
        return ad.concatenate(rows)

    def _G(self, p, I, J, Bov=None, pos=None):
        if Bov is None:
            Bov, pos = self.ints[p]['Bov'], self.ints[p]['pos']
        if not self._spin_ri or not isinstance(Bov, ad.Variable):
            return super()._G(p, I, J, Bov, pos)
        from .open_projection import antisymmetric_ov
        return antisymmetric_ov(Bov, pos[I], pos[J])

    def lmp2_iterations(self):
        state = self._primal()
        state.lmp2_iterations()
        self._pair_mp2_ints()
        g = {k: self._G(self._sp(k), *k) for k in self.sop}
        self._pair_root(state, g, cc=False)
        e = self._mp2_pair_energies(g)
        self.e_lmp2 = e.sum()
        return .5*(e+e[self.pl.ji])

    def _B_oo(self, p, occ):
        if self._fitted is not None and len(occ):
            return self._fitted.oo(self, p, occ)
        return self._reference_oo(p, occ)

    def _B_ov(self, p, occ, q):
        if self._fitted is not None and len(occ):
            return self._fitted.ov(self, p, occ, q)
        return self._reference_ov(p, occ, q)

    def _B_vv(self, p, q, r):
        if self._fitted is not None:
            return self._fitted.vv(self, p, q, r)
        return self._reference_vv(p, q, r)

    def _cc_matrices(self, p, occ, oo, ov, vv):
        if self._block_sources:
            from .open_ccsd_blocks import pair_matrices
            return pair_matrices(self, p, occ, oo, ov, vv)
        return self._reference_matrices(p, occ, oo, ov, vv)

    def _f_ov(self, p, occ):
        if self._block_sources and len(occ):
            from .open_ccsd_blocks import virtual_fock
            return virtual_fock(self, p, occ)
        return self._reference_fov(p, occ)

    def _Kx(self, k, l):
        if hasattr(self, '_cc_sources'):
            return self.cc[self._sp((k, l))]['exchange'][k, l]
        return super()._Kx(k, l)

    def _Gkl(self, k, l):
        if hasattr(self, '_cc_sources'):
            return self._cc_sources[k, l]
        return super()._Gkl(k, l)

    def lccsd_iterations(self):
        state = self._primal()
        initial = None
        if self.ri is not None and os.environ.get('DLPNO_OPEN_CCSD_WARM_START', '1') == '1':
            from .amplitude_initial import install_open
            polar = os.environ.get('DLPNO_OPEN_CCSD_POLAR', '1') == '1'
            initial = install_open(state, self.ri.base, polar=polar, refine_guess=(
                os.environ.get('DLPNO_OPEN_CCSD_REFINE_GUESS', '1') == '1'))
        if self._group_spin_blocks and os.environ.get('DLPNO_OPEN_FITTED', '1') == '1':
            from .open_fitted import FittedBlocks
            cache = int(os.environ.get('DLPNO_OPEN_FITTED_CACHE_MIB', '512'))
            self._fitted = FittedBlocks(
                self.diagnostics, limit=cache << 20, backend=self.backend,
                reuse_spatial=os.environ.get('DLPNO_OPEN_COMPACT_RING', '1') == '1')
        self.cc_integrals()
        if (self.ri is not None and self._group_spin_blocks
                and os.environ.get('DLPNO_OPEN_CCSD_SOURCES', '1') == '1'):
            from .open_ccsd_sources import prepare
            external = self._block_sources and os.environ.get('DLPNO_OPEN_CCSD_EXTERNAL', '1') == '1'
            g = self._cc_sources = prepare(self, external=external)
        else:
            g = {k: self._G_cc(k) for k in self.sop}
        if self._fitted is not None:
            self._fitted.reuse_spatial = False
        check = None
        reused = False
        if (initial and initial['singles'] == len(self.so) and not initial['fallback']
                and initial['doubles'] == sum(i < j and self.strong[self._sp((i, j))]
                                               for i, j in self.sop)
                and os.environ.get('DLPNO_OPEN_CCSD_SHARE', '1') == '1'
                and (self.backend != 'cupy' or os.environ.get('DLPNO_OPEN_CCSD_BATCH', '1') == '1')):
            # The legacy device plan needs the numerical solver's caches.
            state.T1 = state._gradient_ccsd_initial_t1
            check = {}
            reused = self._pair_root(state, g, cc=True, check=check)
        prepared = None
        if not reused:
            # Only strong coordinates were overwritten by the check.
            # The weak MP2 paths and undressed integral caches remain valid.
            if (hasattr(self, '_cc_sources') and self._block_sources
                    and os.environ.get('DLPNO_OPEN_PRIMAL_BLOCKS', '1') == '1'
                    and os.environ.get('DLPNO_OPEN_REUSE_CCSD_SOURCES', '1') == '1'
                    and (self.backend != 'cupy' or os.environ.get('DLPNO_OPEN_CCSD_BATCH', '1') == '1')):
                from .open_ccsd_sources import refinement_inputs
                prepared = refinement_inputs(self, g)
            state.lccsd_iterations(prepared=prepared)
            self._pair_root(state, g, cc=True)
        if 'ccsd' in self.diagnostics:
            self.diagnostics['ccsd'].update(primal_iterations=0 if reused else state.ccsd_iterations,
                                            reused_root=reused, reused_sources=prepared is not None,
                                            root_check=check,
                                            initial_guess=initial)
        e, self.de_weak, pair_energies = self.cc_energy(g, return_pairs=True)
        self.e_lccsd = e-self.de_weak
        return pair_energies

    def triples_sparsity(self, prescreen):
        if prescreen:
            self._triples_batch = (self.ri is not None and self._group_spin_blocks
                                   and os.environ.get('DLPNO_OPEN_TRIPLES_SOURCES', '1') == '1')
            self._tno_density = {}
            self._share_tno = (self._triples_batch
                               and os.environ.get('DLPNO_OPEN_SHARE_TNO', '1') == '1')
            self._tno_bases, self._tno_spectra = {}, {}
            self._tno_hits = 0
        self._prescreen = prescreen
        self._reuse_tno_sources = self._triples_batch and not prescreen and self.triples in ('t', 't1')
        return super().triples_sparsity(prescreen)

    def sort_triplets(self, e_total):
        """Keep the classification of the parent for triplets with equal energies.

        Roundoff orders the equivalent triplets of a symmetric molecule. They
        can lie on both sides of the limit of the strong triplets.
        """
        super().sort_triplets(e_total)
        scale = self._parent_scale
        # A tie can exchange labels, but cannot change their counts.
        # Let _check_selection report a genuine change of classification.
        if tied_triplets(scale, self.tno_scale, self.e_ijk):
            self.tno_scale = np.array(scale)

    def _tno_basis(self, paos):
        if not self._share_tno:
            return self._reference_tno_basis(paos)
        key = self.opt['S_CUT'], tuple(paos)
        if key not in self._tno_bases:
            self._tno_bases[key] = self._reference_tno_basis(paos)
        return self._tno_bases[key]

    def _tno_spectrum(self, i, j, k, paos):
        # The final two passes use the same CC root and pair spaces. Only
        # the cut changes. Prescreen domains can differ and are short-lived.
        if not self._share_tno or not self._reuse_tno_sources:
            return self._reference_tno_spectrum(i, j, k, paos)
        key = i, j, k, self.opt['S_CUT'], tuple(paos)
        if key not in self._tno_spectra:
            self._tno_spectra[key] = self._reference_tno_spectrum(i, j, k, paos)
        else:
            self._tno_hits += 1
        return self._tno_spectra[key]

    def _pair_density_pno(self, p):
        # CC pair spaces and amplitudes are fixed across all TNO passes.
        if not self._triples_batch:
            return self._reference_density(p)
        if p not in self._tno_density:
            self._tno_density[p] = self._reference_density(p)
        return self._tno_density[p]

    def lccsd_t0(self, save=False):
        if self._triples_batch:
            from .open_triples_sources import triples_sources
            return triples_sources(self, save)
        return self._reference_t0(save)

    def lccsd_t_iterations(self):
        keys = list(self.T3)
        if not keys:
            return 0.
        state = self._triples_state()
        masks = {k: state.D3[k] != 1. for k in keys}
        diag = np.concatenate([-state.D3[k][m] for k, m in masks.items()])
        plan, xp = self._overlap_plan(state, masks, diag, 3)
        transpose = None if plan is None else lambda _: plan.build(xp)
        root = forward = None
        if plan is not None and os.environ.get('DLPNO_OPEN_TRIPLES_BATCH', '1') == '1':
            root, forward = plan.solve_triples(state, masks, xp)
            forward['fallback'] = root is None
        if root is None:
            state.lccsd_t_iterations()
            root = np.concatenate([state.T3[k][m] for k, m in masks.items()])

        def assign(vector):
            off = 0
            for k, mask in masks.items():
                t = ad.Numpy().zeros(mask.shape)
                size = int(mask.sum())
                t[mask] = vector[off:off+size]
                self.T3[k] = t
                off += size

        x = ad.Variable(root)
        assign(x)
        if self.ri is not None and os.environ.get('DLPNO_OPEN_TRIPLES_LINKS', '1') == '1':
            residual = triples_residual(self, state, masks,
                                        spin_plan=plan if hasattr(plan, 'source_bars') else None)
        else:
            residual = ad.concatenate([self._triples_residual(k, masks)[m]
                                       for k, m in masks.items()])
        residual = self._triples_fock(x, residual, masks)
        assign(implicit('triples', x, residual, diag, self.diagnostics, transpose=transpose))
        if forward is not None and 'triples' in self.diagnostics:
            self.diagnostics['triples']['forward'] = forward
        if self.fragment_plan is not None:
            # First sum the spin contractions in each spatial triplet.
            # The fragment keys and scaled T0 subtraction use spatial indices.
            by_triplet = [0.] * len(self.trip)
            for k in keys:
                by_triplet[self._sot_trip[k]] += (self.T3[k]*(self.W3[k]+self.V3[k])).sum()/6.
            self.e_ijk = self.numeric.array(by_triplet)
            return self.e_ijk.sum()
        return sum((self.T3[k]*(self.W3[k]+self.V3[k])).sum()/6. for k in keys)

    def _triples_fock(self, x, residual, masks):
        """Attach the off-diagonal response of f T3 to the triples residual."""
        triplets = sorted({self._sot_trip[k] for k in masks})
        focks = [self._virtual_fock(self.tp[t]) for t in triplets]

        def reverse(seed, needed):
            bars = [seed]+[None]*len(focks)
            if not any(needed[1:]):
                return bars
            total, start = {}, 0
            for key, mask in masks.items():
                end = start+np.count_nonzero(mask)
                z, t3 = np.zeros(mask.shape), np.zeros(mask.shape)
                z[mask], t3[mask] = seed[start:end], x.v[start:end]
                t = self._sot_trip[key]
                total[t] = total.get(t, 0.)+triples_bar(z, t3)
                start = end
            return bars[:1]+[off_diagonal(total[t]) for t in triplets]

        return ad.operation(residual.v, [residual, *focks],
                            lambda seed: reverse(seed, [True]*(1+len(focks))), reverse)

    def total_energy(self, singles=False):
        energy = self.kernel()
        self._fitted = None
        if self.triples and self._group_spin_blocks:
            self.diagnostics['triplet_ri'] = dict(builds=self.triplet_ri_builds, hits=self.triplet_ri_hits)
            if self._triples_batch:
                self.diagnostics['triples_sources'].update(
                    pair_densities=len(self._tno_density),
                    unique_tno_bases=len(self._tno_bases), reused_spectra=self._tno_hits,
                    shared_t0=self._shared_t0)
                self._tno_density.clear()
                self._tno_bases.clear()
                self._tno_spectra.clear()
        if singles:
            self.e['singles'] = _singles(self.inputs, self.ncore)
            energy = energy + self.e['singles']
        return energy

    def _reverse_correlation(self, energy, boundary, blocks):
        """Derivatives at the orbital boundary and at the listed RI blocks."""
        check = getattr(self, '_cc_source_check', None)
        inputs = boundary + list(blocks.values())
        if check is not None:
            inputs.append(check.x)
        linear = ad.Linearization([energy], inputs)
        self.diagnostics['correlation_graph'] = dict(linear.statistics)
        with self._source_window or nullcontext() as window:
            if check is None:
                gradients = linear([np.ones_like(energy.v)], release_graph=True, source_window=window)
            else:
                gradients = check.sweep(linear, np.ones_like(energy.v), window)
        if window is not None:
            self.diagnostics['correlation_graph']['source_window'] = dict(window.stats)
        return gradients[:len(boundary)], dict(zip(blocks, gradients[len(boundary):]))

    def density(self, energy, *, relaxed, reference=True):
        """Alpha/beta AO density, the derivative of the energy with respect to
        a spin-dependent one-electron field.

        The field enters through the Fock matrices only. Without ``relaxed``
        the sweep stops at the reference and localized orbitals. Otherwise the
        frozen-core, localization, QRO and SCF conditions respond as well.
        Correlation-only sources omit the explicit determinant density.
        """
        if self.fragment_plan is not None and not relaxed:
            raise NotImplementedError('Fragment densities require the relaxed response')
        inputs = self.inputs
        boundary = [inputs.f]
        if relaxed:
            boundary += [self.e_ref, inputs.c, self.orb.C_lmo, self.orb.C_pao]
        if self.ri is None:
            seeds = ad.gradients(energy, boundary)
        else:
            seeds, blocks = self._reverse_correlation(energy, boundary,
                                                      self.ri.leaves if relaxed else {})
        if relaxed:
            if self.ri is not None:
                coefficients, _ = self.ri.pullback(blocks, coefficients_only=True, nuclear=False)
                seeds[3] += coefficients['lmo']
                seeds[4] += coefficients['pao']
                self.ri.clear_cache()
            fields = [inputs.leaves[k] for k in ('f', 'uf') if k in inputs.leaves]
            bar = sum(ad.Linearization(boundary, fields)(seeds))
        else:
            bar = seeds[0]
        result = (bar+bar.transpose(0, 2, 1))*.5
        return inputs.det_dm + result if reference else result

    def gradient(self, energy, atoms, *, reference=True):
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
            seeds, blocks = self._reverse_correlation(energy, boundary, self.ri.leaves)
            self._tick('correlation_reverse', start)
            coefficients, local = self.ri.pullback(blocks, coefficients_only=True)
            seeds[0] += coefficients['lmo']
            seeds[1] += coefficients['pao']
            force = local[atoms]
            del blocks, coefficients
            self.ri.clear_cache()
            start_orb = time.perf_counter()
            bars = ad.Linearization(boundary, list(leaves.values()))(seeds)
            self._tick('orbital_reverse', start_orb)
        start = self._tick('reverse', start)
        result = self.inputs.contract(dict(zip(leaves, bars)), atoms, reference=reference) + force
        self._tick('nuclear_contraction', start)
        return result


# Keep the production NumPy, SciPy and PySCF modules untouched.
_numeric = _OpenNumpy()
_numeric.linalg.cholesky = _cholesky
_setup = SimpleNamespace(**vars(su))
_setup.orthocanonicalize = _orthocanonicalize
_linalg = SimpleNamespace(solve=ad.solve, solve_triangular=_half_solve,
                          block_diag=_block_diag)
_namespace = dict(np=_numeric, lib=SimpleNamespace(einsum=ad.einsum),
                  scipy=SimpleNamespace(linalg=_linalg), su=_setup,
                  _natural_spectrum=natural_spectrum, _retained_space=retained_space,
                  _prefix_space=prefix_space,
                  _ring_singles=rebind(_ring_singles, np=_numeric))
for _name in (
        '_sc_pair', 'sc_mp2_pair_energies', '_pair_spaces', '_dense',
        '_evec', '_halfL', '_half',
        'lmp2_pnos', '_mp2_pair_energies', 'recompute_pnos',
        '_somo_singles_spaces', 'cc_integrals', '_dress', 'cc_energy',
        '_Fp_oo', '_R2', '_ring_np', '_ring_Z', '_ring_X', '_R1',
        'tno_transform', '_w_ordered', '_wv',
        '_triples_residual'):
    setattr(OpenAdjoint, _name, rebind(getattr(RefUDLPNO2, _name), **_namespace))
OpenAdjoint._reference_t0 = rebind(RefUDLPNO2.lccsd_t0, **_namespace)
OpenAdjoint._reference_tno_basis = rebind(RefUDLPNO2._tno_basis, **_namespace)
OpenAdjoint._reference_tno_spectrum = rebind(RefUDLPNO2._tno_spectrum, **_namespace)
OpenAdjoint._reference_overlap = rebind(RefUDLPNO2.S, **_namespace)
OpenAdjoint._reference_oo = rebind(RefUDLPNO2._B_oo, **_namespace)
OpenAdjoint._reference_ov = rebind(RefUDLPNO2._B_ov, **_namespace)
OpenAdjoint._reference_vv = rebind(RefUDLPNO2._B_vv, **_namespace)
OpenAdjoint._reference_fov = rebind(RefUDLPNO2._f_ov, **_namespace)
OpenAdjoint._reference_matrices = rebind(RefUDLPNO2._cc_matrices, **_namespace)
OpenAdjoint._reference_density = rebind(RefUDLPNO2._pair_density_pno, **_namespace)


class FixedPNOAdjoint(OpenAdjoint):
    """Hold the PNO eigenvectors of both generations fixed for a property.

    The eigensolver already returns untracked primal vectors. Use the
    reference prefix and selection routines to omit their rotations in
    both the truncated energy correction and the retained CC orbitals.
    The full Fock response in each fixed space remains active.
    """

    _fixed_frame = True
    _sc_pair = rebind(OpenAdjoint._sc_pair, _prefix_space=_prefix_space)
    recompute_pnos = rebind(OpenAdjoint.recompute_pnos, _prefix_space=_prefix_space)
    _somo_singles_spaces = rebind(OpenAdjoint._somo_singles_spaces, _retained_space=_retained_space)

    def density(self, energy, *, relaxed=False):
        if relaxed:
            raise ValueError('A fixed-frame replay only gives an unrelaxed density')
        return super().density(energy, relaxed=False)

    def gradient(self, energy, atoms):
        raise ValueError('Nuclear gradients require an orbital response')
