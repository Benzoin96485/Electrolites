"""Closed-shell DLPNO-CCSD(T) on the host: the reference implementation.

A direct transcription of Psi4 1.11's ``dlpno`` module (Jiang et al., JCP
161, 082502 (2024): T1-dressed DLPNO-CCSD, semicanonical (T0) and iterative
(T)) into NumPy, pair by pair and triplet by triplet.  It is slow and meant
to be: it is the oracle the batched GPU implementation (``rhf.py``) is
tested against term by term, and the thing that is checked against Psi4.

Differences from Psi4, none of which change a converged energy by more than
the thresholds themselves:

* the three-index integrals are exact (no coefficient screening or refit of
  the LMO coefficients, T_CUT_CLMO / T_CUT_CPAO);
* the DOI grid is PySCF's Treutler grid with the same 25 x 50 points per
  atom, unpruned (Psi4 prunes with its "robust" scheme);
* the LMOs come from PySCF's Boys localiser started from the canonical
  orbitals, as Psi4's;
* DIIS always admits the new residual to avoid repeating an extrapolation.
"""
import time

import numpy as np
from electrolites.dlpno.overlap_plan import subset_positions
import scipy.linalg

from pyscf import lib, df
from pyscf.lib import logger

from electrolites.dlpno import setup as su
from electrolites.dlpno.fragments import level_options, make_plan



def _phase_log(key, dt):
    """one line per phase: wall time and the device memory in use / pooled."""
    try:
        import cupy as cp
        free, tot = cp.cuda.runtime.memGetInfo()
        pool = cp.get_default_memory_pool()
        mem = f' dev used {(tot - free) / 1e9:.1f} GB (pool {pool.used_bytes() / 1e9:.1f} / {pool.total_bytes() / 1e9:.1f} GB)'
    except Exception:
        mem = ''
    print(f'[phase] {key:16s} {dt:9.2f} s{mem}', flush=True)
    import os
    if os.environ.get('DLPNO_STOP_AFTER') == key:      # profiling aid
        raise SystemExit(0)

def _diis_evict(norms2):
    """Discard the largest error unless that repeats the last extrapolation.

    If the incoming error is the largest, evict the oldest entry. Keeping
    only a permanent set of low errors can trap the iteration even when
    its underlying fixed point is attractive.
    """
    worst = int(np.argmax(norms2))
    return 0 if worst == len(norms2) - 1 else worst


class DIIS:
    def __init__(self, nvec=6):
        self.nvec = nvec
        self.x, self.e = [], []

    def update(self, x, e):
        self.x.append(x.copy())
        self.e.append(e.copy())
        if len(self.x) > self.nvec:
            k = _diis_evict([np.dot(v, v) for v in self.e])
            del self.x[k], self.e[k]
        n = len(self.x)
        if n < 2:
            return x
        B = -np.ones((n + 1, n + 1))
        B[n, n] = 0
        for a in range(n):
            for b in range(a + 1):
                B[a, b] = B[b, a] = np.dot(self.e[a], self.e[b])
        rhs = np.zeros(n + 1)
        rhs[n] = -1
        try:
            c = np.linalg.solve(B, rhs)[:n]
        except np.linalg.LinAlgError:
            return x
        return sum(ci * xi for ci, xi in zip(c, self.x))


def _rms(a):
    return np.sqrt(np.mean(a * a)) if a.size else 0.


def _sym_inv_sqrt_solver(A):
    """X -> A^{-1/2} X, with A^{1/2} built as Psi4's ``power(0.5, 1e-14)``."""
    e, U = np.linalg.eigh(A)
    keep = e > 1e-14 * e.max()
    ah = (U[:, keep] * np.sqrt(e[keep])) @ U[:, keep].T
    lu = scipy.linalg.lu_factor(ah)
    return lambda X: scipy.linalg.lu_solve(lu, X.reshape(len(A), -1)).reshape(X.shape)


def _permute(X, a1, a2, a3):
    """Psi4 ``triples_permuter``: X (n,n,n) in i<=j<=k order, returned in the
    order of (a1, a2, a3)."""
    if a1 <= a2 <= a3:
        return X
    if a1 <= a3 <= a2:
        return X.transpose(0, 2, 1)
    if a2 <= a1 <= a3:
        return X.transpose(1, 0, 2)
    if a2 <= a3 <= a1:
        return X.transpose(2, 0, 1)
    if a3 <= a1 <= a2:
        return X.transpose(1, 2, 0)
    return X.transpose(2, 1, 0)


# The adjoint replaces these two and _pair_fock. Orbital energies alone do not
# carry the response of the Fock matrix between degenerate orbitals.
def _fock(e):
    return np.diag(e)


def _quotient(k, shift, e):
    return k / (shift - e[:, None] - e[None, :])


def _natural_spectrum(density, linalg):
    w, u = linalg.eigh(density)
    return w[::-1], u[:, ::-1]


def _retained_space(density, occupations, vectors, n):
    """The adjoint differentiates only rotations across this cut."""
    return vectors[:, :n]


class RefDLPNO:
    """Closed-shell DLPNO-CCSD(T) reference.

    triples: None, 't0' (semicanonical) or 't' / 't1' (iterative)."""

    pair_domains = None
    cc_spaces = None
    cc_singles_scale = None

    def __init__(self, mf, pno='normal', triples='t0', auxbasis=None,
                 frozen_core=True, localizer='boys', c_lmo=None, verbose=None,
                 fragments=None, pair_levels=None, no_triples_fragments=None,
                 *, mp2_convention='default', cc_convention='default', cc_singles_scale=None, **opts):
        self.mf = mf
        self.mol = mf.mol
        if cc_convention == 'nev_doublet':
            raise ValueError('nev_doublet requires an open-shell doublet')
        self.opt = level_options(pno, opts, mp2_convention, cc_convention)
        if cc_singles_scale is not None:
            from numbers import Real
            if cc_convention != 'gross_unordered':
                raise ValueError("cc_singles_scale requires cc_convention='gross_unordered'")
            if (isinstance(cc_singles_scale, bool) or not isinstance(cc_singles_scale, Real)
                    or not np.isfinite(cc_singles_scale) or cc_singles_scale < 0.):
                raise ValueError('cc_singles_scale must be finite and nonnegative')
            self.cc_singles_scale = float(cc_singles_scale)
        self.fragment_plan = make_plan(self.mol.natm, self.opt, opts, fragments,
                                       pair_levels, no_triples_fragments,
                                       mp2_convention=mp2_convention, cc_convention=cc_convention)
        self.triples = None if triples is None else triples.lower()
        self.auxbasis = auxbasis
        self.frozen_core = frozen_core
        self.localizer = localizer
        self.c_lmo = c_lmo
        self.verbose = self.mol.verbose if verbose is None else verbose
        self.timings = {}
        self.e = {}

    # ------------------------------------------------------------------
    def _tick(self, key, t0):
        self.timings[key] = self.timings.get(key, 0.) + time.perf_counter() - t0
        try:
            from electrolites.dlpno.devmem import trim_host
            trim_host()                    # phase temporaries back to the OS
        except ImportError:
            pass
        if getattr(self, 'verbose', 0) >= 2:
            _phase_log(key, self.timings[key])
        return time.perf_counter()

    def log(self, *args):
        if self.verbose >= 4:
            print(*args, flush=True)

    def nuc_grad_method(self, method='direct', **kwargs):
        if self.cc_singles_scale is not None:
            raise NotImplementedError('Independent singles PNOs require an energy calculation')
        if getattr(self, 'fragment_plan', None) is not None:
            from .fragment_response import restricted_level
            kwargs['level'] = restricted_level(kwargs.get('level', 'auto'),
                                               mp2=getattr(self, 'stop_after', None) == 'mp2',
                                               triples=self.triples, plan=self.fragment_plan)
        if method == 'adjoint':
            from .local import LocalGradients
            return LocalGradients(self, **kwargs)
        if method != 'direct':
            raise ValueError("method must be 'direct' or 'adjoint'")
        from .gradient import Gradients
        return Gradients(self, **kwargs)

    Gradients = nuc_grad_method

    # ------------------------------------------------------------------
    def setup(self):
        t = time.perf_counter()
        mf, mol, opt = self.mf, self.mol, self.opt
        S = su.asnumpy(mf.get_ovlp())
        dm = mf.make_rdm1()
        F = su.asnumpy(mf.get_fock(dm=dm))
        C = su.asnumpy(mf.mo_coeff)
        occ = su.asnumpy(mf.mo_occ)
        nocc = int(np.count_nonzero(occ > 0))
        nfc = su.count_frozen_core(mol)
        ncore = nfc if self.frozen_core else 0
        self.ncore_scale = 0 if self.frozen_core else nfc
        self.orb = orb = su.Orbitals(mol, S, F, C, nocc, ncore, self.localizer,
                                     c_lmo=self.c_lmo, mf=mf,
                                     conv_tol=opt['LOCAL_CONVERGENCE'])
        self.n = orb.naocc
        auxbasis = self.auxbasis
        if auxbasis is None:
            auxbasis = df.make_auxbasis(mol, mp2fit=True)
        self.auxmol = auxmol = df.addons.make_auxmol(mol, auxbasis)
        (self.bf_atom, self.ribf_atom, self.atom_bfs,
         self.atom_ribfs) = su.basis_maps(mol, auxmol)
        t = self._tick('orbitals', t)

        self.doi_ij, self.doi_iu, self.doi_uv = su.compute_doi(
            mol, orb.C_lmo, orb.C_pao, opt['DOI_GRID'])
        t = self._tick('doi', t)
        self.dip_e, self.dip_b = su.dipole_pair_energies(
            orb, self.doi_iu, opt['T_CUT_DO_PRE'], opt['S_CUT'],
            self.bf_atom, self.atom_bfs)
        t = self._tick('dipole', t)

        self.J2c = auxmol.intor('int2c2e')
        int3c = df.incore.aux_e2(mol, auxmol, 'int3c2e')
        L, P = orb.C_lmo, orb.C_pao
        tmp = lib.einsum('mnQ,mi->Qin', int3c, L)
        self.qij = lib.einsum('Qin,nj->Qij', tmp, L)
        self.qia = lib.einsum('Qin,nu->Qiu', tmp, P)
        qab = lib.einsum('mnQ,mu,nv->Quv', int3c, P, P)
        self.qab = qab * (self.doi_uv > opt['T_CUT_DO_UV'])[None]
        del int3c, tmp
        self.mkn = su.mulliken_atom_pops(mol, S, L)
        if self.fragment_plan is not None:
            self.fragment_plan.bind(self)
        t = self._tick('df_ints', t)

    def domains(self, t_cut_mkn, t_cut_do):
        return su.Domains(self.mkn, self.doi_iu, t_cut_mkn, t_cut_do,
                          self.bf_atom, self.atom_bfs, self.atom_ribfs)

    def set_pairs(self, mask, dom):
        self.pl = pl = su.PairList(self.n, mask, sparse=getattr(self, 'sparse_pairs', False))
        self.dom = dom
        self.pao = [su.union(dom.lmo_paos[i], dom.lmo_paos[j]) for (i, j) in pl.pairs]
        self.ribfs = [su.union(dom.lmo_ribfs[i], dom.lmo_ribfs[j]) for (i, j) in pl.pairs]
        self.lmos = [pl.lmos(p) for p in range(len(pl))]
        self.lmo_pos = []
        for p in range(len(pl)):
            self.lmo_pos.append({int(i): k for k, i in enumerate(self.lmos[p])})
        self._S = {}

    # ------------------------------------------------------------------
    # pair energies, PNOs, LMP2
    # ------------------------------------------------------------------
    def _K_pao(self, p):
        i, j = self.pl.pairs[p]
        aux, paos = self.ribfs[p], self.pao[p]
        iqa = self.qia[np.ix_(aux, [i], paos)][:, 0]
        jqa = self.qia[np.ix_(aux, [j], paos)][:, 0]
        A = self.J2c[np.ix_(aux, aux)]
        iqa = scipy.linalg.solve(A, iqa, assume_a='sym')
        K = iqa.T @ jqa
        orb = self.orb
        X, e = su.orthocanonicalize(orb.S_pao[np.ix_(paos, paos)],
                                    orb.F_pao[np.ix_(paos, paos)], self.opt['S_CUT'])
        K = X.T @ K @ X
        f = orb.F_lmo
        T = _quotient(K, f[i, i] + f[j, j], e)
        return X, e, K, T

    def _pair_fock(self, p):
        return np.diag(self.e_pno[p])

    def sc_mp2_pair_energies(self):
        pl = self.pl
        e_ij = np.zeros(len(pl))
        for p, (i, j) in enumerate(pl.pairs):
            if i > j:
                continue
            e_ij[p] = self._sc_mp2_pair_energy(p)
            e_ij[pl.ji[p]] = e_ij[p]
        return e_ij

    def _sc_mp2_pair_energy(self, p):
        X, e, K, T = self._K_pao(p)
        return np.sum(K * (2 * T - T.T))

    def lmp2_pnos(self):
        """Refined prescreening: PNOs for the LMP2 (Psi4
        ``compute_pair_energies<false>``)."""
        opt, pl, orb = self.opt, self.pl, self.orb
        npair = len(pl)
        self.X = [None] * npair
        self.e_pno = [None] * npair
        self.K = [None] * npair
        self.T = [None] * npair
        self.de_pno = np.zeros(npair)
        for p, (i, j) in enumerate(pl.pairs):
            if i > j:
                continue
            X, e, K, T, correction = self._lmp2_pno_pair(p)
            self.de_pno[p] = correction
            self._store_pair(p, X, e, K, T)
        self.de_pno_total = self.de_pno.sum()

    def sc_pnos(self):
        """Build CC PNOs directly from semicanonical amplitudes on the host."""
        self.lmp2_pnos()
        pair = np.array([np.sum(k * (2*t-t.T)) for k, t in zip(self.K, self.T)])
        self.e_lmp2 = pair.sum()
        self.de_weak = 0.
        return pair + self.de_pno

    def _lmp2_pno_pair(self, p):
        """Pure semicanonical MP2-to-PNO transformation for one pair."""
        plan = getattr(self, 'fragment_plan', None)
        opt = self.opt if plan is None else plan.pair_options[p]
        mp2 = opt['LMP2_MODE'] != 'semicanonical'
        if plan is None:
            suffix = '_MP2' if mp2 else ''
            cut, trace, energy = (opt[k + suffix] for k in ('T_CUT_PNO', 'T_CUT_TRACE', 'T_CUT_ENERGY'))
        else:
            cut, trace, energy = plan.pno_cuts(p, mp2)
        i, j = self.pl.pairs[p]
        X, e, K, T = self._K_pao(p)
        Tt = 2 * T - T.T
        e_ij = np.sum(K * Tt)
        D = Tt @ T.T + Tt.T @ T
        if i == j:
            D *= .5
        occ, U = _natural_spectrum(D, np.linalg)
        scale = 1.
        if i == j:
            scale *= opt['T_CUT_PNO_DIAG_SCALE']
        if i < self.ncore_scale or j < self.ncore_scale:
            scale *= opt['T_CUT_PNO_CORE_SCALE']
        occ_total = occ.sum()
        Kn = U.T @ K @ U
        Ttn = U.T @ Tt @ U
        e_pno = occ_pno = 0.
        a_curr = []
        nfin = 0
        for a in range(len(occ)):
            if (abs(occ[a]) >= scale * cut
                    or occ_pno < trace * occ_total
                    or abs(e_pno) < energy * abs(e_ij)
                    or a < opt['MIN_PNOS']):
                a_curr.append(a)
                # The iterative MP2 completeness test lags by one PNO.
                selected = a_curr[:-1] if mp2 else a_curr
                ix = np.ix_(selected, selected)
                e_pno = np.sum(Kn[ix] * Ttn[ix])
                occ_pno += occ[a]
                nfin += 1
        nfin = max(1, nfin)
        U = _retained_space(D, occ, U, nfin)
        V, ep = su.canonicalize(U, _fock(e))
        U = U @ V
        Kp = U.T @ K @ U
        Tp = U.T @ T @ U
        correction = e_ij - np.sum(Kp * (2 * Tp - Tp.T))
        return X @ U, ep, Kp, Tp, correction

    def _store_pair(self, p, X, e, K, T):
        q = self.pl.ji[p]
        self.X[p] = X
        self.e_pno[p] = e
        self.K[p] = K
        self.T[p] = T
        if q != p:
            self.X[q] = X
            self.e_pno[q] = e
            self.K[q] = K.T
            self.T[q] = T.T
            self.de_pno[q] = self.de_pno[p]

    def S(self, p, q):
        """PNO overlap S(a_p, a_q)."""
        key = (p, q)
        s = self._S.get(key)
        if s is None:
            s = self.X[p].T @ self.orb.S_pao[np.ix_(self.pao[p], self.pao[q])] @ self.X[q]
            self._S[key] = s
        return s

    def lmp2_iterations(self):
        opt, pl = self.opt, self.pl
        active = getattr(self, 'lmp2_mask', None)
        f = self.orb.F_lmo
        npair = len(pl)
        ec, rc = 0.01 * opt['E_CONVERGENCE'], 0.01 * opt['R_CONVERGENCE']
        diis = DIIS(opt['DIIS_MAX_VECS'])
        e_prev = 0.
        for it in range(1, opt['MAXITER'] + 1):
            R = [None] * npair
            rms = np.zeros(npair)
            for p, (i, j) in enumerate(pl.pairs):
                if i > j:
                    continue
                e = self.e_pno[p]
                r = self.K[p] + (e[:, None] + e[None, :] - f[i, i] - f[j, j]) * self.T[p]
                for k in np.union1d(pl.neighbors(i), pl.neighbors(j)):
                    kj, ik = pl.ij[k, j], pl.ij[i, k]
                    if (kj >= 0 and i != k and abs(f[i, k]) > opt['F_CUT']
                            and (active is None or active[p] == active[kj])):
                        s = self.S(p, kj)
                        r -= f[i, k] * (s @ self.T[kj] @ s.T)
                    if (ik >= 0 and j != k and abs(f[k, j]) > opt['F_CUT']
                            and (active is None or active[p] == active[ik])):
                        s = self.S(p, ik)
                        r -= f[k, j] * (s @ self.T[ik] @ s.T)
                R[p] = r
                rms[p] = _rms(r)
                if i < j:
                    R[pl.ji[p]] = r.T
                    rms[pl.ji[p]] = rms[p]
            for p, (i, j) in enumerate(pl.pairs):
                e = self.e_pno[p]
                self.T[p] = self.T[p] - R[p] / (e[:, None] + e[None, :] - f[i, i] - f[j, j])
            flat = diis.update(np.concatenate([t.ravel() for t in self.T]),
                               np.concatenate([r.ravel() for r in R]))
            self._unflat(flat, self.T)
            e_ij = np.array([np.sum(self.K[p] * (2 * self.T[p] - self.T[p].T))
                             for p in range(npair)])
            e_cur = e_ij.sum()
            self.log(f'  LMP2 iter {it:3d} {e_cur:.12f} {e_cur - e_prev:.3e} {rms.max():.3e}')
            if abs(e_cur - e_prev) < ec and rms.max() < rc:
                break
            e_prev = e_cur
        else:
            raise RuntimeError('LMP2 did not converge')
        self.e_lmp2 = e_cur
        return e_ij

    @staticmethod
    def _unflat(flat, mats):
        off = 0
        for k, m in enumerate(mats):
            mats[k] = flat[off:off + m.size].reshape(m.shape)
            off += m.size

    def recompute_pnos(self):
        opt, pl = self.opt, self.pl
        plan = getattr(self, 'fragment_plan', None)
        for p, (i, j) in enumerate(pl.pairs):
            if i > j:
                continue
            if plan is not None:
                opt = plan.pair_options[p]
                cut, trace, energy = plan.pno_cuts(p, mp2=False)
            else:
                cut, trace, energy = opt['T_CUT_PNO'], opt['T_CUT_TRACE'], opt['T_CUT_ENERGY']
            T = self.T[p]
            K = self.K[p]
            Tt = 2 * T - T.T
            Finit = self._pair_fock(p)
            D = Tt @ T.T + Tt.T @ T
            if i == j:
                D *= .5
            occ, U = _natural_spectrum(D, np.linalg)
            scale = 1.
            if i == j:
                scale *= opt['T_CUT_PNO_DIAG_SCALE']
            if i < self.ncore_scale or j < self.ncore_scale:
                scale *= opt['T_CUT_PNO_CORE_SCALE']
            occ_total = occ.sum()
            e_tot = np.sum(K * Tt)
            Kn = U.T @ K @ U
            Ttn = U.T @ Tt @ U
            e_pno = occ_pno = 0.
            a_curr = []
            nfin = 0
            for a in range(len(occ)):
                if (abs(occ[a]) >= scale * cut
                        or occ_pno < trace * occ_total
                        or abs(e_pno) < energy * abs(e_tot)
                        or a < opt['MIN_PNOS']):
                    a_curr.append(a)
                    e_pno = np.sum(Kn[np.ix_(a_curr, a_curr)] * Ttn[np.ix_(a_curr, a_curr)])
                    occ_pno += occ[a]
                    nfin += 1
            nfin = max(1, nfin)
            U = _retained_space(D, occ, U, nfin)
            V, ep = su.canonicalize(U, Finit)
            U = U @ V
            Kp = U.T @ K @ U
            Tp = U.T @ T @ U
            self.de_pno[p] += e_tot - np.sum(Kp * (2 * Tp - Tp.T))
            dpn = self.de_pno[p]
            self._store_pair(p, self.X[p] @ U, ep, Kp, Tp)
            self.de_pno[pl.ji[p]] = dpn
        self._S = {}
        self.de_pno_total = self.de_pno.sum()
        self.de_weak = sum(np.sum(self.K[p] * (2 * self.T[p] - self.T[p].T))
                           for p in range(len(pl)) if not self.strong[p])

    # ------------------------------------------------------------------
    # CCSD integrals
    # ------------------------------------------------------------------
    def pno_integrals(self):
        pl, orb = self.pl, self.orb
        npair = len(pl)
        self.K_mibj = [None] * npair
        self.J_ijmb = [None] * npair
        self.K_ivvv = [None] * npair
        self.L_iajb = [None] * npair
        self.J_ikac = [None] * npair
        self.K_iakc = [None] * npair
        self.iQk = [None] * npair
        self.iQa = [None] * npair
        self.Qma = [None] * npair
        self.Qab = [None] * npair
        for p, (i, j) in enumerate(pl.pairs):
            if i > j:
                continue
            for (name, index), value in self._pno_pair_integrals(p).items():
                getattr(self, name)[index] = value

    def _pno_pair_integrals(self, p):
        """One pair's integral outputs, without mutating the driver."""
        pl, orb = self.pl, self.orb
        i, j = pl.pairs[p]
        outputs = {}
        q = pl.ji[p]
        aux, paos, lm, X = self.ribfs[p], self.pao[p], self.lmos[p], self.X[p]
        na, nl, nv = len(aux), len(lm), X.shape[1]
        q_pair = self.qij[aux, i, j]
        q_io = self.qij[np.ix_(aux, [i], lm)][:, 0]
        q_jo = self.qij[np.ix_(aux, [j], lm)][:, 0]
        q_iv = self.qia[np.ix_(aux, [i], paos)][:, 0] @ X
        q_jv = self.qia[np.ix_(aux, [j], paos)][:, 0] @ X
        q_ov = self.qia[np.ix_(aux, lm, paos)] @ X
        q_vv = lib.einsum('ua,Quv,vb->Qab', X, self.qab[np.ix_(aux, paos, paos)], X)
        A = self.J2c[np.ix_(aux, aux)]
        cho = scipy.linalg.cho_factor(A)
        q_io_c = scipy.linalg.cho_solve(cho, q_io)
        q_jo_c = scipy.linalg.cho_solve(cho, q_jo)
        q_iv_c = scipy.linalg.cho_solve(cho, q_iv)
        q_jv_c = scipy.linalg.cho_solve(cho, q_jv)
        ih = _sym_inv_sqrt_solver(A)
        q_pair, q_io, q_jo, q_iv, q_jv, q_ov, q_vv = map(
            ih, (q_pair, q_io, q_jo, q_iv, q_jv, q_ov, q_vv))
        if self.strong[p]:
            ext = su.union(paos, *[self.dom.lmo_paos[k] for k in lm])
            q_vvp = lib.einsum('ua,Quv->Qav', X, self.qab[np.ix_(aux, paos, ext)])
            Kio = (q_io_c.T @ q_vvp.reshape(na, -1)).reshape(nl, nv, len(ext))
            Kjo = (q_jo_c.T @ q_vvp.reshape(na, -1)).reshape(nl, nv, len(ext))
            q_ovx = self.qia[np.ix_(aux, lm, ext)]
            Koviv = (q_ovx.reshape(na, -1).T @ q_iv_c).reshape(nl, len(ext), nv)
            Kovjv = (q_ovx.reshape(na, -1).T @ q_jv_c).reshape(nl, len(ext), nv)
            Jp, Kp, Jq, Kq = [], [], [], []
            for kk, k in enumerate(lm):
                kj, ik = pl.ij[k, j], pl.ij[i, k]
                pos_kj = subset_positions(ext, self.pao[kj])
                pos_ik = subset_positions(ext, self.pao[ik])
                Jp.append(Kio[kk][:, pos_kj] @ self.X[kj])
                Kp.append((self.X[kj].T @ Koviv[kk][pos_kj]).T)
                Jq.append(Kjo[kk][:, pos_ik] @ self.X[ik])
                Kq.append((self.X[ik].T @ Kovjv[kk][pos_ik]).T)
            outputs['J_ikac', p], outputs['K_iakc', p] = Jp, Kp
            if q != p:
                outputs['J_ikac', q], outputs['K_iakc', q] = Jq, Kq
        outputs['K_mibj', p] = q_io.T @ q_jv
        outputs['J_ijmb', p] = q_pair @ q_ov.reshape(na, -1)
        outputs['J_ijmb', p] = outputs['J_ijmb', p].reshape(nl, nv)
        outputs['K_ivvv', p] = q_iv.T @ q_vv.reshape(na, -1)
        if q != p:
            outputs['K_mibj', q] = q_jo.T @ q_iv
            outputs['J_ijmb', q] = outputs['J_ijmb', p]
            outputs['K_ivvv', q] = q_jv.T @ q_vv.reshape(na, -1)
        if self.strong[p]:
            outputs['iQk', p], outputs['iQa', p] = q_io, q_iv
            outputs['Qma', p], outputs['Qab', p] = q_ov, q_vv
            if q != p:
                outputs['iQk', q], outputs['iQa', q] = q_jo, q_jv
                outputs['Qma', q], outputs['Qab', q] = q_ov, q_vv
        K = self.K[p]
        outputs['L_iajb', p] = 2 * K - K.T
        if q != p:
            outputs['L_iajb', q] = outputs['L_iajb', p].T
        return outputs

    # ------------------------------------------------------------------
    # LCCSD
    # ------------------------------------------------------------------
    def _T_n(self):
        pl = self.pl
        self.T_n = []
        for p in range(len(pl)):
            lm = self.lmos[p]
            tn = np.zeros((len(lm), self.X[p].shape[1]))
            for nn, n in enumerate(lm):
                tn[nn] = self.S(p, pl.ij[n, n]) @ self.T1[n]
            self.T_n.append(tn)

    def _t1_ints(self):
        pl = self.pl
        self.iQk_t1 = [None] * len(pl)
        self.iQa_t1 = [None] * len(pl)
        for p, (i, j) in enumerate(pl.pairs):
            if not self.strong[p]:
                continue
            ii = self.lmo_pos[p][i]
            Qma, Qab, Tn = self.Qma[p], self.Qab[p], self.T_n[p]
            qk = self.iQk[p] + lib.einsum('qka,a->qk', Qma, Tn[ii])
            qa = self.iQa[p] - qk @ Tn + lib.einsum('qab,b->qa', Qab, Tn[ii])
            self.iQk_t1[p], self.iQa_t1[p] = qk, qa

    def _t1_fock(self):
        pl, n = self.pl, self.n
        npair = len(pl)
        Fij_bar = self.orb.F_lmo.copy()
        Fkc_bar = [None] * npair
        Fab_bar = [None] * npair
        Fai_bar = [None] * n
        for p, (i, j) in enumerate(pl.pairs):
            q = pl.ji[p]
            Tn = self.T_n[p]
            if self.pair_domains is None or self.pair_domains.edges[p]:
                Fij_bar[i, j] += 2 * np.sum(Tn * self.J_ijmb[p]) - np.sum(Tn * self.K_mibj[q])
            if i > j or not self.strong[p]:
                continue
            Qma, Qab = self.Qma[p], self.Qab[p]
            g = lib.einsum('qme,me->q', Qma, Tn)
            fkc = 2 * lib.einsum('q,qkc->kc', g, Qma)
            fkc -= lib.einsum('qke,me,qmc->kc', Qma, Tn, Qma)
            fab = np.diag(self.e_pno[p]) + 2 * lib.einsum('q,qab->ab', g, Qab)
            fab -= lib.einsum('qae,me,qmb->ab', Qab, Tn, Qma)
            Fkc_bar[p], Fab_bar[p] = fkc, fab
            if i == j:
                Qia, Qik = self.iQa[p], self.iQk[p]
                if self.pair_domains is None:
                    lam = lib.einsum('qae,me->qam', Qab, Tn)
                    Fai_bar[i] = 2 * g @ Qia - lib.einsum('qam,qm->a', lam, Qik)
                else:
                    # Project each singles vector through the retained ik
                    # PNOs on both sides of the direct Coulomb interaction.
                    Fai_bar[i] = np.zeros_like(self.T1[i])
                    for k in self.lmos[p]:
                        ik = pl.ij[i, k]
                        if self.pair_domains.edges[ik]:
                            tk = self.S(ik, pl.ij[k, k]) @ self.T1[k]
                            Fai_bar[i] += 2 * (self.S(p, ik) @ (self.K[ik] @ tk))
        self.Fkj = Fij_bar.copy()
        self.Fkc = [None] * npair
        self.Fab = [None] * npair
        self.Fai = [None] * n
        for p, (i, j) in enumerate(pl.pairs):
            jj = pl.ij[j, j]
            self.Fkj[i, j] += Fkc_bar[jj][self.lmo_pos[jj][i]] @ self.T1[j]
            fkc = np.zeros(self.X[p].shape[1])
            for k in self.lmos[p]:
                ik, kk = pl.ij[i, k], pl.ij[k, k]
                tk = self.S(ik, kk) @ self.T1[k]
                fkc += self.S(p, ik) @ (self.L_iajb[ik] @ tk)
            self.Fkc[p] = fkc
            if not self.strong[p] or i > j:
                continue
            Tn = self.T_n[p]
            self.Fab[p] = Fab_bar[p] - Tn.T @ Fkc_bar[p]
            if i == j:
                fai = Fai_bar[i] + Fab_bar[p] @ self.T1[i] - Tn.T @ (Fkc_bar[p] @ self.T1[i])
                lm = self.lmos[p]
                fai -= Tn.T @ Fij_bar[lm, i]
                self.Fai[i] = fai

    def _beta(self):
        pl = self.pl
        beta = [None] * len(pl)
        for p, (i, j) in enumerate(pl.pairs):
            if not self.strong[p]:
                continue
            b = self.iQk_t1[p].T @ self.iQk_t1[pl.ji[p]]
            b += lib.einsum('qkc,cd,qld->kl', self.Qma[p], self.T[p], self.Qma[p])
            beta[p] = b
        return beta

    def _gamma(self):
        pl = self.pl
        out = [None] * len(pl)
        for p, (k, i) in enumerate(pl.pairs):
            ii = pl.ij[i, i]
            nv = self.X[p].shape[1]
            g = -self.T_n[p].T @ self.J_ijmb[p]
            Ti = self.S(p, ii) @ self.T1[i]
            g += (Ti @ self.K_ivvv[p]).reshape(nv, nv)
            for l in self.lmos[p]:
                kl, ll, li = pl.ij[k, l], pl.ij[l, l], pl.ij[l, i]
                Tl = self.S(p, ll) @ self.T1[l]
                Tikl = self.S(kl, ii) @ self.T1[i]
                Kkl = self.S(p, kl) @ (self.K[kl].T @ Tikl)
                g -= np.outer(Tl, Kkl)
                tmp = self.T[li] @ self.S(li, kl) @ self.K[kl]
                g -= .5 * (self.S(p, li) @ tmp @ self.S(kl, p))
            out[p] = g
        return out

    def _delta(self):
        pl = self.pl
        out = [None] * len(pl)
        for p, (i, k) in enumerate(pl.pairs):
            ii, q = pl.ij[i, i], pl.ji[p]
            nv = self.X[p].shape[1]
            M = 2 * self.K_mibj[p] - self.J_ijmb[p]
            d = -self.T_n[p].T @ M
            Ti = self.S(p, ii) @ self.T1[i]
            Kq = self.K_ivvv[q]
            d += (2 * (Kq.reshape(nv * nv, nv) @ Ti).reshape(nv, nv)).T
            d -= (Ti @ Kq).reshape(nv, nv)
            for l in self.lmos[p]:
                ll, lk, il = pl.ij[l, l], pl.ij[l, k], pl.ij[i, l]
                Tl = self.S(p, ll) @ self.T1[l]
                Tilk = self.S(lk, ii) @ self.T1[i]
                Llk = Tilk @ self.L_iajb[lk] @ self.S(lk, p)
                d -= np.outer(Tl, Llk)
                Til = 2 * self.T[il] - self.T[il].T
                tmp = Til @ self.S(il, lk) @ self.L_iajb[lk]
                d += .5 * (self.S(p, il) @ tmp @ self.S(lk, p))
            out[p] = d
        return out

    def _Fkj_dd(self):
        pl = self.pl
        F = self.Fkj.copy()
        for p, (i, j) in enumerate(pl.pairs):
            for l in self.lmos[p]:
                li, lj = pl.ij[l, i], pl.ij[l, j]
                if li < 0 or lj < 0:
                    continue
                U = self.S(li, lj) @ (2 * self.T[lj] - self.T[lj].T) @ self.S(lj, li)
                F[i, j] += np.sum(self.K[li] * U)
        return F

    def _R1(self):
        pl, n = self.pl, self.n
        R1 = [self.Fai[i].copy() for i in range(n)]
        for p, (i, k) in enumerate(pl.pairs):
            q = pl.ji[p]
            ii = pl.ij[i, i]
            nv = self.X[p].shape[1]
            Tt_ki = 2 * self.T[q] - self.T[q].T
            Kk = self.K_ivvv[q].reshape(nv * nv, nv)
            R1[i] += self.S(q, ii).T @ (Kk.T @ Tt_ki.ravel())
            for l in self.lmos[p]:
                kl, ll = pl.ij[k, l], pl.ij[l, l]
                Tl = self.S(ii, ll) @ self.T1[l]
                U = self.S(kl, q) @ Tt_ki @ self.S(q, kl)
                R1[i] -= Tl * np.sum(U * self.K[kl])
            Tt_ik = 2 * self.T[p] - self.T[p].T
            R1[i] += self.S(p, ii).T @ (Tt_ik @ self.Fkc[q])
        for p, (k, l) in enumerate(pl.pairs):
            Kkilc = self.K_mibj[p] + self.T_n[p] @ self.K[p]
            Tt = 2 * self.T[p] - self.T[p].T
            B = Kkilc @ Tt.T
            for ii_, i in enumerate(self.lmos[p]):
                R1[i] -= B[ii_] @ self.S(p, pl.ij[i, i])
        return R1

    def _R2(self):
        pl = self.pl
        npair = len(pl)
        beta = self._beta()
        gamma = self._gamma()
        delta = self._delta()
        Fdd = self._Fkj_dd()
        R = [np.zeros_like(t) for t in self.T]
        Rn = [np.zeros_like(t) for t in self.T]
        for p, (i, j) in enumerate(pl.pairs):
            if not self.strong[p]:
                continue
            q = pl.ji[p]
            tot, nonsymmetric = self._R2_pair(p, beta, gamma, delta, Fdd)
            if i <= j:
                R[p] += tot
                if i != j:
                    R[q] += tot.T
            Rn[p] += nonsymmetric
        for p in range(npair):
            if self.strong[p]:
                R[p] += Rn[p] + Rn[pl.ji[p]].T
            else:
                R[p] = np.zeros_like(self.T[p])
        return R

    def _R2_pair(self, p, beta, gamma, delta, Fdd):
        """Pure pair contribution, shared by the primal and local replay."""
        pl = self.pl
        i, j = pl.pairs[p]
        q, lm = pl.ji[p], self.lmos[p]
        tot = np.zeros_like(self.T[p])
        if i <= j:
            Kij = self.iQa_t1[p].T @ self.iQa_t1[q]
            Qab_t1 = self.Qab[p] - lib.einsum('ka,qkb->qab', self.T_n[p], self.Qma[p])
            A = lib.einsum('qac,cd,qbd->ab', Qab_t1, self.T[p], Qab_t1)
            B = np.zeros_like(A)
            Fbc = self.Fab[p].copy()
            for kk, k in enumerate(lm):
                for ll, l in enumerate(lm):
                    kl = pl.ij[k, l]
                    if kl < 0:
                        continue
                    s = self.S(kl, p)
                    B += beta[p][kk, ll] * (s.T @ self.T[kl] @ s)
                    Ttkl = 2 * self.T[kl] - self.T[kl].T
                    Fbc -= s.T @ (Ttkl @ self.K[kl].T) @ s
            E = self.T[p] @ Fbc.T + Fbc @ self.T[p]
            tot = Kij + A + B + E
        C = np.zeros_like(self.T[p])
        D = np.zeros_like(self.T[p])
        # Checkpoint and multi-GPU views of ordinary CCSD pairs omit the
        # optional HFLD projection, whose default lives on RefDLPNO.
        domains = getattr(self, 'pair_domains', None)
        for kk, k in enumerate(lm):
            ki, kj, ik, jk = pl.ij[k, i], pl.ij[k, j], pl.ij[i, k], pl.ij[j, k]
            if domains is not None and not (domains.edges[ik] and domains.edges[kj]):
                continue
            gt = self.J_ikac[p][kk] + self.S(p, ki) @ gamma[ki] @ self.S(ki, kj)
            C -= gt @ self.T[kj].T @ self.S(kj, p)
            dt = 2 * self.K_iakc[p][kk] - self.J_ikac[p][kk]
            dt = dt + self.S(p, ik) @ delta[ik] @ self.S(ik, jk)
            Ttjk = 2 * self.T[jk] - self.T[jk].T
            D += dt @ Ttjk.T @ self.S(jk, p)
        nonsymmetric = .5 * C + C.T + .5 * D
        G = np.zeros_like(self.T[p])
        for k in pl.neighbors(i):
            ik = pl.ij[i, k]
            G -= Fdd[k, j] * (self.S(p, ik) @ self.T[ik] @ self.S(ik, p))
        return tot, nonsymmetric + G

    def lccsd_iterations(self):
        opt, pl, n = self.opt, self.pl, self.n
        active = getattr(self, 'doubles_mask', None)
        f = self.orb.F_lmo
        plan = getattr(self, 'fragment_plan', None)
        if plan is not None:
            pair_energies = np.empty(len(pl))
        self.T1 = [np.zeros(self.X[pl.ij[i, i]].shape[1]) for i in range(n)]
        diis = DIIS(opt['DIIS_MAX_VECS'])
        e_prev = 0.
        for it in range(1, opt['MAXITER'] + 1):
            self._T_n()
            self._t1_ints()
            self._t1_fock()
            R1 = self._R1()
            R2 = self._R2()
            if self.cc_spaces is not None:
                self.cc_spaces.project(R1, R2)
            if active is not None:
                for p in np.flatnonzero(~active):
                    R2[p].fill(0.)
            r1 = max(_rms(r) for r in R1)
            r2 = max(_rms(r) for r in R2)
            for i in range(n):
                ii = pl.ij[i, i]
                self.T1[i] = self.T1[i] - R1[i] / (self.e_pno[ii] - f[i, i])
            for p, (i, j) in enumerate(pl.pairs):
                e = self.e_pno[p]
                self.T[p] = self.T[p] - R2[p] / (e[:, None] + e[None, :] - f[i, i] - f[j, j])
            if self.cc_spaces is not None:
                self.cc_spaces.project(self.T1, self.T)
            flat = diis.update(
                np.concatenate([t.ravel() for t in self.T1 + self.T]),
                np.concatenate([r.ravel() for r in R1 + R2]))
            mats = self.T1 + self.T
            self._unflat(flat, mats)
            self.T1, self.T = mats[:n], mats[n:]
            e_cur = e_weak = 0.
            for p, (i, j) in enumerate(pl.pairs):
                if active is not None and not active[p]:
                    pair_energies[p] = 0.
                    continue
                if self.pair_domains is not None and not self.strong[p]:
                    pair_energies[p] = self.pair_domains.weak[p]
                    e_cur += pair_energies[p]
                    e_weak += pair_energies[p]
                    continue
                ti = self.S(p, pl.ij[i, i]) @ self.T1[i]
                tj = self.S(p, pl.ij[j, j]) @ self.T1[j]
                eij = np.sum((self.T[p] + np.outer(ti, tj)) * self.L_iajb[p])
                e_cur += eij
                if plan is not None:
                    pair_energies[p] = eij
                if not self.strong[p]:
                    e_weak += eij
            self.log(f'  LCCSD iter {it:3d} {e_cur:.12f} {e_cur - e_prev:.3e} {r1:.3e} {r2:.3e}')
            if abs(e_cur - e_prev) < opt['E_CONVERGENCE'] and max(r1, r2) < opt['R_CONVERGENCE']:
                break
            e_prev = e_cur
        else:
            raise RuntimeError('LCCSD did not converge')
        self.e_lccsd = e_cur - e_weak
        self.de_weak = e_weak
        if plan is not None:
            plan.record_cc(self, pair_energies)

    # ------------------------------------------------------------------
    # (T)
    # ------------------------------------------------------------------
    def triples_sparsity(self, prescreen):
        opt, pl, n = self.opt, self.pl, self.n
        # Only the screened correction depends on the preliminary energies.
        # Keep their individual graph edges until this filter has run.
        self._split_screen = prescreen and getattr(self, '_split_t0_sources', False)
        su.select_triplets(self, prescreen)
        self.trip_idx = {}
        for t, (i, j, k) in enumerate(self.trip):
            for perm in ((i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)):
                self.trip_idx[perm] = t
        mkn = opt['T_CUT_MKN_TRIPLES_PRE'] if prescreen else opt['T_CUT_MKN_TRIPLES']
        do = opt['T_CUT_DO_TRIPLES_PRE'] if prescreen else opt['T_CUT_DO_TRIPLES']
        dom = self.domains(mkn, do)
        self.t_ribfs = [su.union(dom.lmo_ribfs[i], dom.lmo_ribfs[j], dom.lmo_ribfs[k])
                        for (i, j, k) in self.trip]
        self.t_paos = [su.union(dom.lmo_paos[i], dom.lmo_paos[j], dom.lmo_paos[k])
                       for (i, j, k) in self.trip]
        self.t_lmos = [np.intersect1d(pl.lmos(pl.ij[i, j]), pl.neighbors(k), assume_unique=True)
                       for (i, j, k) in self.trip]
        self.tno_scale = np.ones(len(self.trip))

    def tno_transform(self, t_cut):
        self.X_tno, self.e_tno = [], []
        for t in range(len(self.trip)):
            X, e = self._tno_triplet(t, t_cut)
            self.X_tno.append(X)
            self.e_tno.append(e)

    def _tno_triplet(self, t, t_cut):
        """One TNO subspace, without changing the screening-stage state."""
        opt, pl, orb = self.opt, self.pl, self.orb
        i, j, k = self.trip[t]
        paos = self.t_paos[t]
        Xp, ep = su.orthocanonicalize(orb.S_pao[np.ix_(paos, paos)],
                                      orb.F_pao[np.ix_(paos, paos)], opt['S_CUT'])
        D = 0.
        for a, b in ((i, j), (j, k), (i, k)):
            p = pl.ij[a, b]
            T = self.T[p]
            Tt = 2 * T - T.T
            Dp = Tt @ T.T + Tt.T @ T
            if a == b:
                Dp *= .5
            s = self.X[p].T @ orb.S_pao[np.ix_(self.pao[p], paos)] @ Xp
            D = D + s.T @ Dp @ s
        D /= 3.
        occ, U = _natural_spectrum(D, np.linalg)
        nfin = sum(1 for a in range(len(occ))
                   if abs(occ[a]) >= self.tno_scale[t] * t_cut or a < opt['MIN_TNOS'])
        nfin = max(1, nfin)
        U = _retained_space(D, occ, U, nfin)
        V, e = su.canonicalize(U, _fock(ep))
        return Xp @ U @ V, e

    def _S_tp(self, t, p):
        """S(a_triplet, a_pair)."""
        return self.X_tno[t].T @ self.orb.S_pao[np.ix_(self.t_paos[t], self.pao[p])] @ self.X[p]

    def _triplet_t0(self, t):
        """One triplet, with no mutation of the energy or amplitude state."""
        pl = self.pl
        i, j, k = self.trip[t]
        aux, paos, lm, X = self.t_ribfs[t], self.t_paos[t], self.t_lmos[t], self.X_tno[t]
        nv = X.shape[1]
        qo = {a: self.qij[np.ix_(aux, [a], lm)][:, 0] for a in (i, j, k)}
        qv = {a: self.qia[np.ix_(aux, [a], paos)][:, 0] @ X for a in (i, j, k)}
        q_vv = lib.einsum('ua,Quv,vb->Qab', X, self.qab[np.ix_(aux, paos, paos)], X)
        A = self.J2c[np.ix_(aux, aux)]
        cho = scipy.linalg.cho_factor(A)
        qvc = {a: scipy.linalg.cho_solve(cho, qv[a]) for a in qv}
        ih = _sym_inv_sqrt_solver(A)
        qv = {a: ih(v) for a, v in qv.items()}
        qo = {a: ih(v) for a, v in qo.items()}
        na = len(aux)
        Kvvv = {a: (qvc[a].T @ q_vv.reshape(na, -1)).reshape(nv, nv, nv) for a in qv}
        Kov = {(a, b): qo[a].T @ qv[b] for a in qv for b in qv}
        perms = [(i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)]
        Wp = []
        for (I, J, K) in perms:
            kj = pl.ij[K, J]
            s = self._S_tp(t, kj)
            Tkj = s @ self.T[kj] @ s.T
            w = lib.einsum('abd,cd->abc', Kvvv[I], Tkj)
            Kl = Kov[(J, K)]
            for ll, l in enumerate(lm):
                il = pl.ij[I, l]
                s = self._S_tp(t, il)
                Til = s @ self.T[il] @ s.T
                w -= Til[:, :, None] * Kl[ll][None, None, :]
            Wp.append(w)
        W = (Wp[0] + Wp[1].transpose(0, 2, 1) + Wp[2].transpose(1, 0, 2)
             + Wp[3].transpose(2, 0, 1) + Wp[4].transpose(1, 2, 0)
             + Wp[5].transpose(2, 1, 0))
        Ti = self._S_tp(t, pl.ij[i, i]) @ self.T1[i]
        Tj = self._S_tp(t, pl.ij[j, j]) @ self.T1[j]
        Tk = self._S_tp(t, pl.ij[k, k]) @ self.T1[k]
        Kjk = qv[j].T @ qv[k]
        Kik = qv[i].T @ qv[k]
        Kij = qv[i].T @ qv[j]
        V = (W + Ti[:, None, None] * Kjk[None] + Tj[None, :, None] * Kik[:, None, :]
             + Tk[None, None, :] * Kij[:, :, None])
        T3 = self._semicanonical_t3(t, W)
        eijk = self._e_ijk(i, j, k, V, T3)
        return eijk, W, V, T3

    def _semicanonical_t3(self, t, W):
        i, j, k = self.trip[t]
        f, e = self.orb.F_lmo, self.e_tno[t]
        Dn = e[:, None, None] + e[None, :, None] + e[None, None, :] - f[i, i] - f[j, j] - f[k, k]
        return -W / Dn

    def lccsd_t0(self, save=False):
        E, energies = 0., []
        if save:
            self.W3, self.V3, self.T3 = [], [], []
        for t in range(len(self.trip)):
            eijk, W, V, T3 = self._triplet_t0(t)
            energies.append(eijk)
            E += eijk
            if save:
                self.W3.append(W)
                self.V3.append(V)
                self.T3.append(T3)
        self.e_ijk = energies if getattr(self, '_split_screen', False) else np.array(energies)
        return E

    @staticmethod
    def _e_ijk(i, j, k, V, T3):
        pref = 1.
        if i == j == k:
            pref /= 6.
        elif i == j or j == k or i == k:
            pref /= 2.
        e = 8 * np.sum(V * T3)
        e -= 4 * np.sum(_permute(V, k, j, i) * T3)
        e -= 4 * np.sum(_permute(V, i, k, j) * T3)
        e -= 4 * np.sum(_permute(V, j, i, k) * T3)
        e += 2 * np.sum(_permute(V, j, k, i) * T3)
        e += 2 * np.sum(_permute(V, k, i, j) * T3)
        return pref * e

    def sort_triplets(self, e_total):
        opt = self.opt
        order = np.argsort(-np.abs(self.e_ijk), kind='stable')
        self.tno_scale = np.full(len(self.trip), opt['T_CUT_TNO_WEAK_SCALE'])
        self.strong_trip = np.zeros(len(self.trip), bool)
        e = 0.
        for t in order:
            self.strong_trip[t] = True
            self.tno_scale[t] = opt['T_CUT_TNO_STRONG_SCALE']
            e += self.e_ijk[t]
            if e / e_total > 0.9:
                break

    def _matmul_3d(self, A, S):
        return lib.einsum('aA,bB,cC,ABC->abc', S, S, S, A)

    def _triples_couplings(self):
        """Sparse substitutions of one occupied index, in legacy sum order."""
        cached = getattr(self, '_triplet_connections', None)
        if cached is not None and cached[0] is self.trip:
            return cached[1]
        partners = {}
        for a, b, c in self.trip_idx:
            partners.setdefault((a, b), set()).add(c)
        connections = []
        for i, j, k in self.trip:
            rows = []
            for slot, (a, b, old) in enumerate(((i, j, k), (i, k, j), (j, k, i))):
                for occ in partners.get((a, b), ()):
                    if occ == old:
                        continue
                    key = ((i, j, occ), (i, occ, k), (occ, j, k))[slot]
                    rows.append((occ, slot, key, self.trip_idx[key], old))
            rows.sort(key=lambda item: item[:2])
            connections.append([(key, u, occ, old) for occ, _, key, u, old in rows])
        self._triplet_connections = self.trip, connections
        return connections

    def _triplet_residual(self, t, connections):
        """One coupled triples residual, with no amplitude mutation."""
        i, j, k = self.trip[t]
        f, orb, e = self.orb.F_lmo, self.orb, self.e_tno[t]
        den = (e[:, None, None]+e[None, :, None]+e[None, None, :]
               -f[i, i]-f[j, j]-f[k, k])
        r = self.W3[t]+self.T3[t]*den
        for key, u, occ, old in connections:
            fl = f[occ, old]
            if abs(fl) < self.opt['F_CUT_T']:
                continue
            s = (self.X_tno[t].T@orb.S_pao[np.ix_(self.t_paos[t], self.t_paos[u])]
                 @self.X_tno[u])
            r -= fl*self._matmul_3d(_permute(self.T3[u], *key), s)
        return r

    def lccsd_t_iterations(self):
        opt, f = self.opt, self.orb.F_lmo
        ntrip = len(self.trip)
        if getattr(self, 'fragment_plan', None) is not None:
            self._fragment_t_frozen = False
        if ntrip == 0:
            return 0.
        e_old = np.zeros(ntrip)
        e_prev = 0.
        connections = self._triples_couplings()
        for it in range(1, opt['MAXITER'] + 1):
            rms = np.zeros(ntrip)
            for t, (i, j, k) in enumerate(self.trip):
                if abs(self.e_ijk[t] - e_old[t]) < abs(e_old[t] * opt['T_CUT_ITER']):
                    if getattr(self, 'fragment_plan', None) is not None:
                        self._fragment_t_frozen = True
                    continue
                e = self.e_tno[t]
                Dn = (e[:, None, None] + e[None, :, None] + e[None, None, :]
                      - f[i, i] - f[j, j] - f[k, k])
                R = self._triplet_residual(t, connections[t])
                self.T3[t] = self.T3[t] - R / Dn
                rms[t] = _rms(R)
            e_old = self.e_ijk.copy()
            E = 0.
            for t, (i, j, k) in enumerate(self.trip):
                self.e_ijk[t] = self._e_ijk(i, j, k, self.V3[t], self.T3[t])
                E += self.e_ijk[t]
            self.log(f'  LCCSD(T) iter {it:3d} {E:.12f} {E - e_prev:.3e} {rms.max():.3e}')
            if rms.max() < opt['R_CONVERGENCE'] and abs(E - e_prev) < opt['E_CONVERGENCE']:
                break
            e_prev = E
        else:
            raise RuntimeError('(T) iterations did not converge')
        return E

    # ------------------------------------------------------------------
    def kernel(self):
        opt = self.opt
        plan = getattr(self, 'fragment_plan', None)
        if plan is not None:
            self.e = {}
            self.cc_spaces = None
            plan.check_method(self, open_shell=False)
        self.setup()
        t = _screen_pairs(self, plan)
        semi = opt['LMP2_MODE'] == 'semicanonical'
        if plan is not None and not len(self.pl):
            # A closed-shell MP2 selection can exclude every pair.
            self.de_pno = e_ij = np.zeros(0)
            self.e_lmp2 = self.de_pno_total = 0.
        elif semi:
            # ORCA: no LMP2 iterations; the CC PNOs come straight from the
            # semicanonical amplitudes, pairs classified by those energies
            e_ij = self.sc_pnos()
        else:
            self.lmp2_pnos()
            e_ij = self.lmp2_iterations()
        pl = self.pl
        if plan is not None:
            plan.classify(self, e_ij)
        else:
            self.strong = np.array([abs(e_ij[p]) >= opt['T_CUT_PAIRS'] or i == j
                                    for p, (i, j) in enumerate(pl.pairs)])
        self.e['lmp2'] = (self.e_lmp2 + self.de_lmp2_eliminated + self.de_dipole
                          + self.de_pno_total)
        if self.verbose >= 2:
            print(f'[lmp2] E = {self.e["lmp2"]:.10f} (iterative {self.e_lmp2:.10f}, eliminated pairs '
                  f'{self.de_lmp2_eliminated:.10f}, dipole {self.de_dipole:.10f}, PNO {self.de_pno_total:.10f})', flush=True)
        t = self._tick('lmp2', t)
        if getattr(self, 'stop_after', None) == 'mp2' or (plan is not None and plan.weak_only):
            # Standalone MP2 or HFLD without strong inter-subsystem pairs.
            self.e.update(corr=self.e['lmp2'], lmp2_iter=self.e_lmp2,
                          sc_lmp2=self.de_lmp2_eliminated,
                          dipole=self.de_dipole, pno_trunc=self.de_pno_total)
            self.e['tot'] = self.mf.e_tot + self.e['lmp2']
            return self.e['tot']
        if not semi:
            if plan is not None and plan.subsystem is None:
                # The second cutoff overwrites the first set of PNOs.
                # Keep their dimensions for the response branch check.
                plan.mp2_ranks = tuple(x.shape[1] for x in self.X)
            self.recompute_pnos()
        if plan is not None and plan.subsystem is not None:
            plan.project_cc(self)
        if self.cc_singles_scale is not None:
            from .cc_spaces import build
            self.cc_spaces = build(self)
        self.pno_integrals()
        if self.pair_domains is not None:
            self.pair_domains.screen_integrals(self)
        t = self._tick('pno_ints', t)
        import os
        ck = os.environ.get('DLPNO_CKPT_PNO')
        if ck:
            # state after the PNO integrals (restart of the CC: resume_cc)
            from electrolites.dlpno import checkpoint
            checkpoint.save(self, ck)
            self.log(f'  checkpoint written to {ck}')
            t = self._tick('checkpoint', t)
        return self._after_pno_ints(t)

    def resume_cc(self):
        """continue a run restored from a checkpoint written after the PNO
        integrals (``checkpoint.load``)."""
        return self._after_pno_ints(time.perf_counter())

    def _after_pno_ints(self, t):
        self.lccsd_iterations()
        t = self._tick('lccsd', t)
        e_corr = (self.e_lccsd + self.de_weak + self.de_lmp2_eliminated
                  + self.de_dipole + self.de_pno_total)
        self.e.update(ccsd=e_corr, lccsd=self.e_lccsd, weak=self.de_weak,
                      sc_lmp2=self.de_lmp2_eliminated, dipole=self.de_dipole,
                      pno_trunc=self.de_pno_total)
        if self.triples:
            e_corr += _run_triples(self, t)
        self.e['corr'] = e_corr
        self.e['tot'] = self.mf.e_tot + e_corr
        return self.e['tot']


def _run_triples(self, t):
    """Shared spatial-triplet accounting for the RHF and ROHF/QRO drivers."""
    opt = self.opt
    plan = getattr(self, 'fragment_plan', None)
    high_spin = hasattr(self, 'e_ref')
    capture = plan is not None and plan.subsystem is None and plan.cc_convention != 'nev_doublet'

    def record_ranks(key):
        # GPU chunks release their TNO bases immediately in both T0
        # passes. Preserve only their ranks, indexed by the spatial list.
        ranks = vars(self).pop('_fragment_tno_ranks', None)
        if ranks is None and high_spin:
            ranks = np.array([(self.nva(q), self.nvb(q)) for q in self.tp],
                             dtype=np.int32).reshape(-1, 2)
        elif ranks is None:
            ranks = np.array([x.shape[1] for x in self.X_tno], dtype=np.int32)
        plan.tno_ranks[key] = ranks

    self.triples_sparsity(True)
    self.tno_transform(opt['T_CUT_TNO_PRE'])
    self.log(f'  (T0) prescreening over {len(self.trip)} triplets')
    self.lccsd_t0()
    if capture:
        plan.screen_triplets = tuple(self.trip)
        plan.tno_ranks = {}
        record_ranks('screen')
    t = self._tick('t0_prescreen', t)
    if plan is not None:
        dropped = np.flatnonzero(np.abs(self.e_ijk) < opt['T_CUT_TRIPLES_WEAK'])
        plan.record_triples('t_screened', (self.trip[t] for t in dropped),
                            self.e_ijk[dropped])
    self.triples_sparsity(False)
    self.log(f'  (T0) over {len(self.trip)} triplets')
    self.tno_transform(opt['T_CUT_TNO'])
    # The open-shell adjoint can reuse T0 when both possible TNO
    # classifications retain exactly the same space as this pass.
    shared = self.triples in ('t', 't1') and getattr(self, '_same_tno_ranks', False)
    self._shared_t0 = shared
    e_t0 = self.lccsd_t0(save=True) if shared else self.lccsd_t0()
    if capture:
        record_ranks('fine')
    if plan is not None:
        plan.record_triples('t0_kept', self.trip, self.e_ijk)
    e_t = e_t0 + self.de_t_screened
    self.e.update(t0=e_t, t_screened=self.de_t_screened)
    if self.triples in ('t', 't1'):
        self.sort_triplets(e_t0)
        if shared:
            e_t0_crude = e_t0
        else:
            self.tno_transform(opt['T_CUT_TNO'])
            e_t0_crude = self.lccsd_t0(save=True)
        if capture:
            record_ranks('iteration')
        if plan is not None:
            crude = self.e_ijk.copy()
        e_titer = self.lccsd_t_iterations()
        if plan is not None:
            plan.record_triples('iterative_correction', self.trip, self.e_ijk - crude)
        e_t += e_titer - e_t0_crude
        self.e.update(t0_crude=e_t0_crude, t_iter=e_titer)
    self.e['t'] = e_t
    self._tick('triples', t)
    return e_t


def _screen_pairs(self, plan):
    """Build the refined pair list and retain both prescreening corrections."""
    opt = self.opt
    if plan is not None:
        self.de_dipole = float(plan.pair_terms['dipole'].sum())
        t = time.perf_counter()
        keep = plan.prescreen(self)
        t = self._tick('crude_prescreen', t)
        plan.set_pairs(self, keep, crude=False)
    else:
        n = self.n
        mask = (self._initial_pair_mask if hasattr(self, '_initial_pair_mask') else
                ((self.doi_ij > opt['T_CUT_DO_IJ']) | (np.abs(self.dip_b) > opt['T_CUT_PRE'])
                 | np.eye(n, dtype=bool)))
        # dip_e[i, j] is the complete energy of the unordered pair, so sum i < j.
        # Keep both the local and dense dipole corrections on the response graph.
        dipole = (self._distant_tail_energy if hasattr(self, '_distant_tail_energy')
                  else self.dip_e[np.triu(~mask, 1)].sum())
        self.de_dipole = dipole if getattr(self, '_response_replay', False) else float(dipole)
        t = time.perf_counter()
        # crude prescreening
        self.set_pairs(mask, self.domains(opt['T_CUT_MKN_PRE'], opt['T_CUT_DO'] * 2))
        e_crude = self.sc_mp2_pair_energies()
        keep = su.empty_mask_like(mask)
        self.de_lmp2_eliminated = 0.
        for p, (i, j) in enumerate(self.pl.pairs):
            if abs(e_crude[p]) >= opt['T_CUT_PAIRS_MP2'] or i == j:
                keep[i, j] = True
            else:
                self.de_lmp2_eliminated += e_crude[p]
        t = self._tick('crude_prescreen', t)
        # refined prescreening
        self.set_pairs(keep, self.domains(opt['T_CUT_MKN'], opt['T_CUT_DO']))
    return t
