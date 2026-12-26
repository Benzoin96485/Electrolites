"""DLPNO-MP2-F12 and DLPNO-CCSD(T)-F12 energies for RHF (roadmap F02).

    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    from electrolites.dlpno_f12 import DLPNOF12
    cc = DLPNO_CCSD_T(mf, pno='tight', auxbasis='cc-pvtz-ri')
    cc.kernel()
    f12 = DLPNOF12(cc, cabs='cc-pvdz-f12-optri', gamma=.9).run()
    f12.e_dlpno, f12.e_f12, f12.e_cabs, f12.e_t, f12.e_tot

The first argument is a finished DLPNO-MP2 or DLPNO-CCSD(T) calculation.  Its
localized orbitals, pairs, domains, PNOs and amplitudes are used.  The F12
terms of each pair are evaluated in the pair's own occupied orbitals, PNOs and
CABS (Pavosevic et al., JCP 144, 144109 (2016) and 146, 174108 (2017)).
MP2 amplitudes are relaxed with the geminals; CCSD amplitudes are not.  The
closed-form integrals and the canonical limits are those of ``mp2_f12`` and
``ccsd_f12``.  See docs/M5_DLPNO_F12.md.
"""
import numpy as np

from pyscf import df, lib

from electrolites import _f12
from electrolites._population import array_module, host
from electrolites.mp2_f12 import F12Space, MP2F12, _one_electron_b, cabs_singles

F12_PAIR_SCALE = 30.        # F12 pairs: DOI(i,j) > 30 T_CUT_DO_IJ
DOMAIN_SCALE = .1           # occupied and CABS domains: DOI > T_CUT_DO / 10


class _PairSpace:
    """Matrices over the orbitals [occupied | PNO | CABS] of one pair.  They
    have the layout of ``F12Space``, whose methods are reused."""
    nspin = 1
    project, coupling, outside = F12Space.project, F12Space.coupling, F12Space.outside

    def __init__(self, xp, u, nocc, npno, fock, k):
        self.xp, self.nocc, self.nobs = xp, [nocc], nocc + npno
        self.fock, self.k = [u.T @ fock @ u], [u.T @ k @ u]
        self.h = [self.fock[0] + self.k[0]]


def _solver(dlpno):
    """The RHF solver of a finished DLPNO calculation."""
    s = getattr(dlpno, 'solver', dlpno)
    if s is None or not getattr(s, 'e', None):
        raise ValueError('run the DLPNO calculation first')
    if hasattr(s, 'e_ref') or not hasattr(s, 'orb') or not hasattr(s.orb, 'C_lmo'):
        raise NotImplementedError('DLPNO-F12 needs a closed-shell DLPNO calculation')
    if getattr(s, 'fragment_plan', None) is not None:
        raise NotImplementedError('DLPNO-F12 with fragment rules')
    if getattr(s, 'pair_domains', None) is not None or getattr(s, 'sparse_pairs', False):
        raise NotImplementedError("DLPNO-F12 needs integral_backend='dense'")
    return s


class DLPNOF12(MP2F12):
    """F12 correction of a finished closed-shell DLPNO-MP2 or -CCSD(T).

    dlpno       ``DLPNO_MP2``, ``DLPNO_CCSD_T`` or their solver after kernel.
                Its fitting basis is used for the F12 kernels as well
    cabs        CABS basis, see ``MP2F12``
    approximation   'D' (default) or 'C' for the intermediate B
    scale_triples   multiply (T) by E(CCSD-F12)/E(CCSD)
    max_memory  size in MB of the blocks of three-index integrals

    After ``kernel``: ``e_dlpno`` (MP2 or CCSD correlation energy), ``e_f12``,
    ``e_cabs``, ``e_t``, ``e_corr`` = e_dlpno + e_f12 + e_t and ``e_tot``.
    ``pairs`` lists the terms of each F12 pair i <= j, already multiplied by 2
    for i < j."""

    def __init__(self, dlpno, cabs, gamma=1., geminal=None, approximation='D',
                 scale_triples=False, decontract=True, cabs_tol=1e-8, max_memory=4000):
        self._dlpno = s = _solver(dlpno)
        super().__init__(s.mf, cabs, s.auxmol, gamma=gamma, geminal=geminal,
                         approximation=approximation, fit='operator', decontract=decontract,
                         cabs_tol=cabs_tol)
        self.coupled_cluster = 'lccsd' in s.e
        if not self.coupled_cluster and s.opt['LMP2_MODE'] == 'semicanonical':
            raise NotImplementedError('DLPNO-MP2-F12 needs iterated MP2 amplitudes')
        self.scale_triples, self.max_memory = scale_triples, max_memory
        self.e_dlpno = s.e['ccsd' if self.coupled_cluster else 'lmp2']
        self.e_t_unscaled = s.e.get('t', 0.)

    @property
    def triples_scale(self):
        """E(CCSD-F12)/E(CCSD), without the CABS singles."""
        return (self.e_dlpno + self.e_f12) / self.e_dlpno

    @property
    def e_t(self):
        return self.e_t_unscaled * (self.triples_scale if self.scale_triples else 1.)

    @property
    def e_corr(self):
        return self.e_dlpno + self.e_f12 + self.e_t

    # ------------------------------------------------------------------
    def build(self):
        """Global orbitals, Fock matrices and three-index integrals."""
        s, orb, mf = self._dlpno, self._dlpno.orb, self._scf
        canonical, energy, nocc = self._reference(fitted=True)
        if len(canonical) != 1:
            raise NotImplementedError('DLPNO-F12 needs an RHF reference')
        canonical, energy, nocc, nc = canonical[0], energy[0], nocc[0], orb.ncore
        c = np.hstack((canonical[:, :nc], orb.C_lmo, canonical[:, nocc:]))
        with_df = getattr(mf, 'with_df', None)
        fock = _f12.ri_fock
        if with_df is not None:
            aux = getattr(with_df, 'auxmol', None)
            if aux is None:
                aux = df.make_auxmol(self.mol, with_df.auxbasis)

            def fock(rimol, dms):
                return _f12.ri_fock_df(rimol, dms, aux, self.max_memory)
        xp = self.xp = array_module(getattr(getattr(s, 'dfi', s), 'J2c'))
        sp = self.space = F12Space(self.mol, [c], [nocc], nc, self.cabs, self.auxbasis,
                                   self.geminal, self.decontract, self.cabs_tol, 'operator',
                                   xp, self.max_memory, fock)
        u = c.T @ orb.S @ canonical
        self.fock_error = float(abs(sp.fock[0][:sp.nobs, :sp.nobs] - u * energy @ u.T).max())
        if self.fock_error > 1e-5:
            raise ValueError('the DLPNO orbitals do not belong to the Fock matrix of the F12 part '
                             f'(error {self.fock_error:.1e}); tighten the SCF')
        self._f, self._k = xp.asarray(sp.fock[0]), xp.asarray(sp.k[0])
        self._three_index()
        self._domains()
        return self

    def _three_index(self):
        """b[op][x, X, P] = (P x|O|X) over the active LMOs x, and the
        densities (x y|O|X) of the closed-form terms."""
        sp, s = self.space, self._dlpno
        nc, no = sp.ncore, sp.nocc[0]
        act = slice(nc, no)
        c = sp.coeff[0]
        # F over the active occupied orbitals: |iF> = sum_k F_ki |k>
        fact = sp.fock[0][act, act]
        # f^2 (h1 + h2 - F1 - F2) of B and X, with h = F + K
        dressed = sp.h[0][:, act].copy()
        dressed[act] -= fact
        self._b, self._dens = {}, {}
        for op in ('g', 'f', 'gf', 'tau', 'f2'):
            v = sp._integrals(op)
            u = c if v.shape[1] == len(c) else c[:v.shape[1], :sp.nobs]
            b = np.einsum('kmx,mp->xkp', v, u, optimize=True)
            del sp._ao[op], v
            if op in ('gf', 'tau'):
                self._dens[op] = b[:, :, act].transpose(0, 2, 1)
            elif op == 'f2':
                self._dens['f2'] = b[:, :, act].transpose(0, 2, 1)
                self._dens['f2h'] = np.einsum('xkp,py->xyk', b, dressed, optimize=True)
            if op in ('g', 'f') or (op == 'gf' and self.coupled_cluster):
                self._b[op] = b
        self._b['fF'] = np.einsum('xy,xkp->ykp', fact, self._b['f'], optimize=True)
        if self.coupled_cluster:
            # singles-transformed orbitals |i^t> = sum_a t_i^a |a_ii>
            pl = s.pl
            ct = np.zeros((self.mol.nao, s.n))
            for i in range(s.n):
                p = pl.ij[i, i]
                ct[:, i] = s.orb.C_pao[:, s.pao[p]] @ (host(s.X[p]) @ host(s.T1[i]))
            v = _f12.kernel_3c(sp.rimol, self.mol.nbas, sp.aux, 'g', None, ct, self.mol.nbas,
                               self.max_memory)
            self._b['gt'] = np.einsum('kmx,mp->xkp', v, c[:self.mol.nao, :sp.nobs], optimize=True)
            t = c[:self.mol.nao, :sp.nobs].T @ s.orb.S @ ct
            self._dens['gft'] = np.einsum('xkp,py->yxk', self._b['gf'], t, optimize=True)

    def _domains(self):
        """Occupied, fitting and CABS domains of the F12 pairs."""
        sp, s, opt = self.space, self._dlpno, self._dlpno.opt
        doi = s.doi_ij > opt['T_CUT_DO_IJ'] * F12_PAIR_SCALE
        keep = s.strong if self.coupled_cluster else np.ones(len(s.pl), dtype=bool)
        self.f12_pairs = [p for p, (i, j) in enumerate(s.pl.pairs)
                          if i <= j and keep[p] and (doi[i, j] or i == j)]
        cut = opt['T_CUT_DO'] * DOMAIN_SCALE
        self._occ_domain = s.doi_ij > cut
        np.fill_diagonal(self._occ_domain, True)
        # atoms whose PAOs overlap with the orbital
        self._cabs_atoms = [np.unique(s.bf_atom[np.flatnonzero(s.doi_iu[i] > cut)])
                            for i in range(s.n)]
        atom = np.empty(sp.rimol.nao, dtype=int)
        for ib, (p0, p1) in enumerate(zip(sp.rimol.ao_loc[:-1], sp.rimol.ao_loc[1:])):
            atom[p0:p1] = sp.rimol.bas_atom(ib) % self.mol.natm
        self._ri_atom = atom
        self._ri_in_mo = sp.coeff[0].T @ sp.rimol.intor_symmetric('int1e_ovlp')
        self._inverse = {}

    def _pair_orbitals(self, p):
        """(U, nocc, npno): coefficients of the pair's orbitals over the global
        RI orbitals.  The CABS of the pair is orthogonal to all occupied
        orbitals and to its PNOs, so it contains the discarded virtuals."""
        sp, s, xp = self.space, self._dlpno, self.xp
        i, j = s.pl.pairs[p]
        nc, no, n, nri = sp.ncore, sp.nocc[0], sp.nobs, sp.coeff[0].shape[1]
        occ = np.r_[:nc, nc + np.flatnonzero(self._occ_domain[i] | self._occ_domain[j])]
        pno = xp.zeros((nri - no, s.X[p].shape[1]))
        pno[:n - no] = xp.asarray(sp.coeff[0][:self.mol.nao, no:n].T
                                  @ (s.orb.S @ (s.orb.C_pao[:, s.pao[p]] @ host(s.X[p]))))
        atoms = np.union1d(self._cabs_atoms[i], self._cabs_atoms[j])
        if len(atoms) == self.mol.natm:
            v = xp.eye(nri - no)
        else:
            v = xp.asarray(self._ri_in_mo[no:, np.isin(self._ri_atom, atoms)])
            w, u = xp.linalg.eigh(v.T @ v)
            v = v @ (u[:, w > self.cabs_tol] / xp.sqrt(w[w > self.cabs_tol]))
        for _ in range(2):          # orthogonal to the PNOs to machine precision
            v = v - pno @ (pno.T @ v)
            w, u = xp.linalg.eigh(v.T @ v)
            v = v @ (u[:, w > self.cabs_tol] / xp.sqrt(w[w > self.cabs_tol]))
        u = xp.zeros((nri, len(occ) + pno.shape[1] + v.shape[1]))
        u[occ, np.arange(len(occ))] = 1
        u[no:, len(occ):len(occ) + pno.shape[1]] = pno
        u[no:, len(occ) + pno.shape[1]:] = v
        return u, len(occ), pno.shape[1]

    def _metric(self, op, aux):
        """Inverse of a kernel's metric in a fitting domain."""
        key = op, aux.tobytes()
        if key not in self._inverse:
            if len(self._inverse) > 100:
                self._inverse.clear()
            m = self.space.fitting.metric[op][np.ix_(aux, aux)]
            self._inverse[key] = _f12.metric_inverse(self.xp.asarray(m), self.xp)
        return self._inverse[key]

    # ------------------------------------------------------------------
    def _closed(self, op, i, j, aux):
        """<ij|O|ij> and <ij|O|ji>."""
        xp, inv = self.xp, self._metric(op, aux)
        r = {(x, y): xp.asarray(self._dens[op][x, y][aux]) for x, y in ((i, i), (i, j), (j, j))}
        if op != 'f2':
            return float(r[i, i] @ inv @ r[j, j]), float(r[i, j] @ inv @ r[i, j])
        h = {(x, y): xp.asarray(self._dens['f2h'][x, y][aux]) for x in {i, j} for y in {i, j}}
        d = h[i, i] @ inv @ r[j, j] + r[i, i] @ inv @ h[j, j]
        # <ij|O(h1 + h2)|ji> = (i hj|O|j i) + (i j|O|j hi)
        return float(d), float((h[i, j] + h[j, i]) @ inv @ r[i, j])

    def _pair_terms(self, p):
        """Amplitude-free energy of a pair, its coupling C_ab and the pair
        function needed by coupled cluster."""
        s, xp = self._dlpno, self.xp
        i, j = s.pl.pairs[p]
        aux = np.sort(np.asarray(s.ribfs[p]))
        u, no, npno = self._pair_orbitals(p)
        sp = _PairSpace(xp, u, no, npno, self._f, self._k)

        def three(name, x):
            return xp.asarray(self._b[name][x][aux]) @ u

        bi, bj = three('g', i), three('g', j)
        g = bi.T @ self._metric('g', aux) @ bj
        fi, fj, fit = three('f', i), three('f', j), self._metric('f', aux)
        f = fi.T @ fit @ fj
        ff = three('fF', i).T @ fit @ fj + fi.T @ fit @ three('fF', j)
        closed = {op: self._closed(op, i, j, aux) for op in ('gf', 'tau', 'f2')}
        out = dict(pair=(i, j), v=0., b=0.)
        for sign, c, weight in ((1, .5, 1), (-1, .25, 3)):
            if sign == -1 and i == j:
                continue
            norm = .5 if i == j else np.sqrt(.5)
            cl = {op: (d + sign * e) * (.5 if i == j else 1) for op, (d, e) in closed.items()}
            w, wf = (c * norm * (t + sign * t.T) for t in (f, ff))
            out['v'] += 2 * weight * (c * cl['gf'] - sp.outside(norm * (g + sign * g.T), w))
            # B - X F, with X in the projector of this pair only
            out['b'] += weight * (c * c * (cl['tau'] + cl['f2']) + sp.outside(w, wf)
                                  + 2 * _one_electron_b(sp, w, 0, 0, self.approximation))
        w = .375 * f + .125 * f.T
        return out, sp.coupling(w), (w[:no + npno, :no + npno], u[:, :no + npno], no, aux)

    def _singles(self, p, w, u, aux):
        """2 <t1 (ij)|1/r12 Q|w> in the standard approximation, for one
        ordered pair."""
        xp, (i, j) = self.xp, self._dlpno.pl.pairs[p]
        n = self.space.nobs
        inv, d = self._metric('gf', aux), self._dens
        tii, tij = xp.asarray(d['gft'][i, i][aux]), xp.asarray(d['gft'][i, j][aux])
        tjj, tji = xp.asarray(d['gft'][j, j][aux]), xp.asarray(d['gft'][j, i][aux])
        ii, ij, jj = (xp.asarray(d['gf'][x, y][aux]) for x, y in ((i, i), (i, j), (j, j)))
        direct = float(tii @ inv @ jj + ii @ inv @ tjj)
        exchange = float((tij + tji) @ inv @ ij)

        def three(name, x):
            return xp.asarray(self._b[name][x][aux][:, :n]) @ u[:n]

        inv = self._metric('g', aux)
        g = (three('gt', i).T @ inv @ three('g', j) + three('g', i).T @ inv @ three('gt', j))
        return 2 * (.625 * direct - .125 * exchange - float(((2 * g - g.T) * w).sum()))

    def _doubles_closed(self, p, tt, u, no, aux):
        """2 <T2 (ij)|f12/r12|w> with the contravariant amplitudes tt."""
        xp, (i, j), n = self.xp, self._dlpno.pl.pairs[p], self.space.nobs
        bi, bj = (xp.asarray(self._b['gf'][x][aux]) @ u[:n, no:] for x in (i, j))
        v = bi.T @ self._metric('gf', aux) @ bj
        return 2 * float((tt * (.375 * v + .125 * v.T)).sum())

    def _doubles_ladder(self, work):
        """-2 sum <ab|rs> w_rs tt_ab of the pairs in work, with one pass over
        the integrals (X|a r)."""
        xp, sp = self.xp, self.space
        n, no = sp.nobs, sp.nocc[0]
        c = xp.asarray(sp.coeff[0][:self.mol.nao, :n])
        blocks = [xp.zeros((len(aux), u.shape[1] - m, u.shape[1])) for _, _, _, u, m, aux in work]
        loc = sp.aux.ao_loc
        size = max(int(np.diff(loc).max()), int(self.max_memory * 1e6 / 16 / self.mol.nao**2))
        for k0, k1 in _f12._batches(loc, size):
            v = df.incore.aux_e2(self.mol, sp.aux, 'int3c2e', aosym='s1',
                                 shls_slice=(0, self.mol.nbas, 0, self.mol.nbas, k0, k1))
            v = xp.asarray(v).transpose(2, 0, 1)
            v = xp.matmul(c[:, no:].T, xp.matmul(v, c))         # [X, a, r]
            for b, (_, _, _, u, m, aux) in zip(blocks, work):
                a0, a1 = np.searchsorted(aux, (loc[k0], loc[k1]))
                if a1 > a0:
                    x = v[xp.asarray(aux[a0:a1] - loc[k0])]
                    b[a0:a1] = xp.matmul(u[no:n, m:].T, xp.matmul(x, u[:n]))
        for b, (pair, tt, w, u, m, aux) in zip(blocks, work):
            fit = (self._metric('g', aux) @ b.reshape(len(b), -1)).reshape(b.shape)
            left = xp.tensordot(tt, b, axes=(0, 1)).transpose(1, 0, 2)          # [X, b, r]
            pair['doubles'] -= 2 * float((left * xp.matmul(fit, w.T)).sum())

    def _finish_ladder(self, work, force=False):
        size = sum(len(w[5]) * w[3].shape[1] * (w[3].shape[1] - w[4]) * 8e-6 for w in work)
        if work and (force or size > self.max_memory):
            self._doubles_ladder(work)
            for w in work:
                factor = 1 if w[0]['pair'][0] == w[0]['pair'][1] else 2
                w[0]['doubles'] *= factor
            work.clear()

    # ------------------------------------------------------------------
    def kernel(self):
        self.build()
        s = self._dlpno
        self.pairs, coupling, work = [], {}, []
        for p in self.f12_pairs:
            i, j = s.pl.pairs[p]
            pair, cab, (w, u, no, aux) = self._pair_terms(p)
            self.pairs.append(pair)
            if not self.coupled_cluster:
                coupling[p] = host(cab)
                continue
            t = self.xp.asarray(s.T[p])
            tt = 2 * t - t.T
            factor = 1 if i == j else 2
            pair['coupling'] = 2 * factor * float((tt * cab).sum())
            pair['singles'] = factor * self._singles(p, w, u, aux)
            pair['doubles'] = self._doubles_closed(p, tt, u, no, aux)
            work.append((pair, tt, w, u, no, aux))
            self._finish_ladder(work)
        self._finish_ladder(work, force=True)
        self.e_f12 = sum(sum(v for k, v in pair.items() if k != 'pair') for pair in self.pairs)
        self.e_coupling = (sum(pair['coupling'] for pair in self.pairs) if self.coupled_cluster
                           else self._relaxed(coupling))
        if not self.coupled_cluster:
            self.e_f12 += self.e_coupling
        self.e_cabs = cabs_singles(self.space, self.approximation)
        self._b = self._dens = self._inverse = None
        lib.logger.note(self, 'E(DLPNO-%s) = %.12f  F12/%s correction = %.12f  '
                        'CABS singles = %.12f', 'CCSD' if self.coupled_cluster else 'MP2',
                        self.e_dlpno, self.approximation, self.e_f12, self.e_cabs)
        return self.e_corr

    def _relaxed(self, coupling):
        """Change of the LMP2 energy when C_ab is added to the integrals of
        the amplitude equations.  The solver's state is restored."""
        s = self._dlpno
        state = s.K, s.T, s.e_lmp2
        try:
            s.K, s.T = list(s.K), list(s.T)
            for p, c in coupling.items():
                s.K[p] = host(s.K[p]) + c
                s.K[s.pl.ji[p]] = s.K[p].T
            s.lmp2_iterations()
            return float(s.e_lmp2 - state[2])
        finally:
            s.K, s.T, s.e_lmp2 = state
