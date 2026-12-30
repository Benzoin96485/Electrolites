"""Noniterative CCSD(2)F12 energies on converged molecular RHF-CCSD or UHF-CCSD.

See docs/M5_CCSD_F12.md and docs/M5_UCCSD_F12.md for equations, integral approximations and controls.
"""
from itertools import islice

import numpy as np
from pyscf import df, lib, scf
from pyscf.cc import ccsd, uccsd

from electrolites import _f12
from electrolites._population import array_module, host
from electrolites.mp2_f12 import (
    F12Space, MP2F12, _frozen_count, _one_electron_b, cabs_singles,
)


def _reference_cc(mycc, unrestricted):
    """GPU4PySCF CCSD holds a CPU SCF copy. DFCCSD also keeps the original."""
    if unrestricted:
        if not isinstance(mycc, uccsd.UCCSD) or getattr(mycc, 'cc2', False):
            raise NotImplementedError('UCCSD-F12 needs a UHF CCSD object')
        mf = getattr(mycc, '_gscf', None) or mycc._scf
        if not mf.istype('UHF') or mf.istype('KohnShamDFT') or mf.istype('ROHF'):
            raise NotImplementedError('UCCSD-F12 needs a UHF reference')
        return mf
    gpu = any(c.__module__ == 'gpu4pyscf.cc.ccsd_incore' and c.__name__ == 'CCSD'
              for c in type(mycc).__mro__)
    if not (gpu or isinstance(mycc, ccsd.CCSD)) or getattr(mycc, 'cc2', False):
        raise NotImplementedError('CCSD-F12 needs an RHF CCSD object')
    mf = getattr(mycc, '_gscf', None)
    if mf is None:
        mf = mycc._scf.to_gpu() if gpu else mycc._scf
    if (not mf.istype('RHF') or mf.istype('ROHF') or mf.istype('KohnShamDFT')
            or mf.mol.spin or getattr(mf.mo_coeff, 'ndim', 2) != 2):
        raise NotImplementedError('CCSD-F12 needs a closed-shell RHF reference')
    return mf


class CCSDF12(MP2F12):
    """Fixed-amplitude CCSD(2)F12 with approximation C or D.

    Pass a converged RHF CCSD or DF-CCSD solver. The frozen core is inherited.
    CABS, auxiliary basis, geminal, decontraction and CABS threshold are as for
    MP2F12, with each kernel fitted in its own metric. For the Coulomb ladder
    contracted with T1 and T2, 'exact' uses four-center integrals and 'df'
    uses auxbasis. None follows the CC solver. The standard approximation omits
    the occupied-CABS projector in these two terms, restored by cabs_ladder.
    max_memory in MB sets block sizes, not total memory.

    kernel() returns e_corr = e_ccsd + e_f12. Calling ccsd_t() afterwards
    includes the solver's conventional unscaled (T) in e_corr. The total
    e_tot also includes the reference HF energy and the CABS singles.
    """

    _unrestricted = False

    def __init__(self, mycc, cabs, auxbasis, gamma=1., geminal=None, approximation='C',
                 ladder=None, cabs_ladder=False, decontract=True, cabs_tol=1e-8,
                 max_memory=2000):
        mf = _reference_cc(mycc, self._unrestricted)
        if ladder not in (None, 'exact', 'df'):
            raise ValueError("ladder must be 'exact' or 'df'")
        if not 0 < cabs_tol < 1e-2:
            raise ValueError('cabs_tol must be between zero and 1e-2')
        if not np.isfinite(max_memory) or max_memory <= 0:
            raise ValueError('max_memory must be positive and finite')
        super().__init__(mf, cabs, auxbasis, frozen=mycc.frozen, gamma=gamma, geminal=geminal,
                         approximation=approximation, fit='operator', decontract=decontract,
                         cabs_tol=cabs_tol)
        self._cc = mycc
        fitted = getattr(mycc, 'with_df', None) is not None or hasattr(mycc, 'auxmol')
        self.ladder = ladder or ('df' if fitted else 'exact')
        self.cabs_ladder, self.max_memory = cabs_ladder, max_memory
        self.e_ccsd, self.e_t = None, 0.

    @property
    def e_corr(self):
        return self.e_ccsd + self.e_f12 + self.e_t

    def ccsd_t(self):
        """Include unscaled conventional (T) once. A new kernel resets this."""
        if self.e_cabs is None:
            raise ValueError('run CCSD-F12 first')
        if not self._cc.converged or self.e_ccsd != float(self._cc.e_corr):
            raise ValueError('CCSD reference changed, rerun CCSD-F12')
        if not callable(getattr(self._cc, 'ccsd_t', None)):
            raise NotImplementedError('this CCSD solver has no (T) implementation')
        self.e_t = float(self._cc.ccsd_t())
        return self.e_t

    def build(self):
        cc, mf = self._cc, self._scf
        if not cc.converged or cc.t1 is None or cc.t2 is None:
            raise ValueError('converge the CCSD first')
        coeff, self.mo_energy, nocc = self._reference(fitted=True)
        nc = _frozen_count(cc.frozen, nocc)
        if nc != _frozen_count(self.frozen, nocc):
            raise ValueError('frozen core must match the CCSD solver')
        ns, n = len(nocc), coeff[0].shape[1]
        if ns != (2 if self._unrestricted else 1) or nc > min(nocc):
            raise ValueError('frozen core and spin occupations are inconsistent')
        occ = host(mf.mo_occ).reshape(ns, -1)
        occupied = 1 if self._unrestricted else 2
        c = host(cc.mo_coeff)
        if (not np.array_equal(host(cc.mo_occ), host(mf.mo_occ))
                or any(not np.all(row[:o] == occupied) for row, o in zip(occ, nocc))
                or c.shape != host(mf.mo_coeff).shape
                or not np.allclose(c.reshape(ns, self.mol.nao, n), coeff, rtol=0., atol=1e-10)):
            raise ValueError('the CCSD orbitals differ from the canonical HF orbitals')
        self._t1 = cc.t1 if self._unrestricted else (cc.t1,)
        self._t2 = cc.t2 if self._unrestricted else (cc.t2,)
        shapes = [(o - nc, n - o) for o in nocc]
        self._spins = [(s, t) for s in range(ns) for t in range(s, ns)]
        doubles = [(nocc[s] - nc, nocc[t] - nc, n - nocc[s], n - nocc[t])
                   for s, t in self._spins]
        if len(self._t1) != ns or len(self._t2) != len(doubles):
            raise ValueError('wrong number of CCSD amplitude blocks')
        for t, shape in zip((*self._t1, *self._t2), shapes + doubles):
            if t.shape != shape or t.dtype.kind != 'f' or not array_module(t).isfinite(t).all():
                raise ValueError('expected real finite CCSD amplitudes in active MO order')
        fock = _f12.ri_fock
        with_df = getattr(mf, 'with_df', None)
        if with_df is not None:
            aux = getattr(with_df, 'auxmol', None)
            if aux is None:
                aux = df.make_auxmol(self.mol, with_df.auxbasis)

            def fock(rimol, dms):
                return _f12.ri_fock_df(rimol, dms, aux, self.max_memory)

        self.space = sp = F12Space(
            self.mol, coeff, nocc, nc, self.cabs, self.auxbasis, self.geminal,
            self.decontract, self.cabs_tol, 'operator', array_module(mf.mo_coeff[0]),
            self.max_memory, fock)
        self.fock_error = max(float(abs(f[:n, :n] - np.diag(e)).max())
                              for f, e in zip(sp.fock, self.mo_energy))
        if self.fock_error > 1e-5:
            raise ValueError('orbitals are not canonical for the reference Fock matrix '
                             f'(error {self.fock_error:.1e}), tighten the SCF')
        return self

    def _amplitudes(self, s, t, i, j):
        """A[p,q] = (T1 + T2)|ij>, separate T1 and T2 before spin adaptation."""
        sp = self.space
        o1, o2 = sp.nocc[s], sp.nocc[t]
        a = sp.xp.zeros((2, sp.nobs, sp.nobs))
        a[0, sp.act[s][i], o2:] = sp.xp.asarray(self._t1[t][j])
        a[0, o1:, sp.act[t][j]] = sp.xp.asarray(self._t1[s][i])
        # UCCSD stores antisymmetric aa and bb blocks. Their virtual
        # permutations are both included in the subsequent projection.
        a[1, o1:, o2:] = sp.xp.asarray(self._t2[s+t][i, j])
        if self._unrestricted and s == t:
            a[1] *= .5
        return a

    def _exact_ladder(self, s, t, keys):
        """K[r,s] = sum_pq (rp|sq) A[p,q], one block of nonsymmetric DMs."""
        sp, nao = self.space, self.mol.nao
        mol = sp.rimol if self.cabs_ladder else self.mol
        # The enlarged CABS basis can contain high angular momenta. Use
        # host four-center exchange for this optional diagnostic.
        xp = np if self.cabs_ladder else sp.xp
        c, d = (xp.asarray(sp.coeff[u][:nao, :sp.nobs]) for u in (s, t))
        dms = xp.zeros((2 * len(keys), mol.nao, mol.nao))
        for idx, (i, j) in enumerate(keys):
            a = self._amplitudes(s, t, i, j)
            if xp is np:
                a = host(a)
            dms[2*idx:2*idx+2, :nao, :nao] = c @ a @ d.T
        if xp is np:
            vk = scf.hf.get_jk(mol, dms, hermi=0, with_j=False)[1]
        else:
            from gpu4pyscf.scf import jk
            vk = jk.get_jk(mol, dms, hermi=0, with_j=False)[1]
        if self.cabs_ladder:
            c, d = sp.coeff[s], sp.coeff[t]
        return sp.xp.asarray(c.T @ vk @ d).reshape(len(keys), 2, c.shape[1], c.shape[1])

    def _df_ladder(self, s, t, a):
        """K via (pr|X) and the Coulomb metric, without four-index storage."""
        g = self.space.ladder_factors(s, self.cabs_ladder)[0]
        h = self.space.ladder_factors(t, self.cabs_ladder)[1]
        n, _, nr = g.shape
        return g.reshape(-1, nr).T @ (a @ h.reshape(n, -1)).reshape(2, -1, nr)

    def _spin_pairs(self, closed, s, t):
        sp = self.space
        na, nb = len(sp.act[s]), len(sp.act[t])
        if s == t:
            diagonal = 0 if self._unrestricted else 1
            keys = ((i, j) for i in range(na) for j in range(i + diagonal))
        else:
            keys = ((i, j) for i in range(na) for j in range(nb))
        nao = sp.rimol.nao if self.cabs_ladder else self.mol.nao
        # Two amplitudes per pair and space for four matrices per amplitude.
        size = max(1, int(min(na * nb, self.max_memory * 1e6 / (64 * nao**2))))
        while block := list(islice(keys, size)):
            exact = self._exact_ladder(s, t, block) if self.ladder == 'exact' else None
            for index, (i, j) in enumerate(block):
                a = self._amplitudes(s, t, i, j)
                k = exact[index] if exact is not None else self._df_ladder(s, t, a)
                x, y = sp.start[s] + i, sp.start[t] + j
                gf = sp.pair('gf', x, y, s, t)
                if s != t:
                    # Both orders are represented in the SAME alpha-beta
                    # product basis, with its original occupied projector.
                    gf = .375 * gf + .125 * sp.pair('gf', y, x, s, t)
                self._current = a, k, gf
                if s == t:
                    self._same(closed, s, i, j)
                else:
                    self._opposite(closed, i, j)
            self._current = None
            del exact, k

    def sum_pairs(self):
        closed = self._closed()
        self.pairs = []
        for s, t in self._spins:
            self._spin_pairs(closed, s, t)

        def total(key):
            return sum(p['weight'] * p[key] for p in self.pairs)

        self.e_2v, self.e_b, self.e_xf = 2 * total('v'), total('b'), total('xf')
        self.e_singles, self.e_doubles = total('singles'), total('doubles')
        self.e_coupling, self.e_f12 = total('coupling'), total('f12')

    def _pair(self, label, weight, g, w, v, x, b, s1, s2, i, j):
        """Kumar et al. (15)-(21) for one normalized spatial or spin pair."""
        sp = self.space
        n, o1, o2 = sp.nobs, sp.nocc[s1], sp.nocc[s2]
        v = float(v) - sp.outside(g, w, s1, s2)
        x = float(x) - sp.outside(w, w, s1, s2)
        one = _one_electron_b(sp, w, s1, s2, self.approximation)
        b = float(b) + one + (one if s1 == s2 else _one_electron_b(
            sp, w.T, s2, s1, self.approximation))
        e1 = self.mo_energy[s1][sp.act[s1][i]]
        e2 = self.mo_energy[s2][sp.act[s2][j]]
        xf = float(e1 + e2) * x
        a, k, gf = self._current
        if s1 == s2:
            sign, cusp = (1, .5) if label[0] == 'singlet' else (-1, .25)
            norm = .5 if i == j else np.sqrt(.5)
            a = norm * (a + sign * a.swapaxes(-1, -2))
            k = norm * (k + sign * k.swapaxes(-1, -2))
            gf = cusp * norm * (gf + sign * gf.T)
        terms = []
        for amp, ladder in zip(a, k):
            removed = (sp.outside(ladder, w, s1, s2) if self.cabs_ladder
                       else float((ladder * w[:n, :n]).sum()))
            terms.append(2 * (float((amp * gf).sum()) - removed))
        coupling = 2 * float((sp.coupling(w, s1, s2) * a[1, o1:, o2:]).sum())
        self.pairs.append(dict(pair=label, weight=weight, v=v, x=x, b=b, xf=xf,
                               singles=terms[0], doubles=terms[1], ladder=sum(terms),
                               coupling=coupling, f12=2*v + b - xf + sum(terms) + coupling))

    def kernel(self):
        self.e_t, self.e_cabs = 0., None
        self.build()
        self.e_ccsd = float(self._cc.e_corr)
        self.sum_pairs()
        self.e_cabs = cabs_singles(self.space, self.approximation)
        lib.logger.note(self, 'CCSD correlation = %.12f  F12/%s correction = %.12f  '
                        'CABS singles = %.12f', self.e_ccsd, self.approximation,
                        self.e_f12, self.e_cabs)
        return self.e_corr


class UCCSDF12(CCSDF12):
    """Canonical UHF version of CCSD(2)F12 on a converged UCCSD solver.

    Uses Zhang and Valeev's spin-dependent projector and linear CC
    amplitude terms. There is no MP2-like relaxation contribution.
    For the observed ORCA difference see docs/M5_UCCSD_F12.md.
    """

    _unrestricted = True
