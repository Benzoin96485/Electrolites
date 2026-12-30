"""Noniterative CCSD(2)F12 energies on converged molecular RHF-CCSD.

See docs/M5_CCSD_F12.md for equations, integral approximations and controls.
"""
from itertools import islice

import numpy as np
from pyscf import df, lib, scf
from pyscf.cc import ccsd

from electrolites import _f12
from electrolites._population import array_module, host
from electrolites.mp2_f12 import (
    F12Space, MP2F12, _frozen_count, _one_electron_b, cabs_singles,
)


def _reference_cc(mycc):
    """GPU4PySCF CCSD holds a CPU SCF copy. DFCCSD also keeps the original."""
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

    def __init__(self, mycc, cabs, auxbasis, gamma=1., geminal=None, approximation='C',
                 ladder=None, cabs_ladder=False, decontract=True, cabs_tol=1e-8,
                 max_memory=2000):
        mf = _reference_cc(mycc)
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
        no, n = nocc[0], coeff[0].shape[1]
        if (not np.array_equal(host(cc.mo_occ), host(mf.mo_occ))
                or not np.all(host(mf.mo_occ)[:no] == 2)
                or cc.mo_coeff.shape != mf.mo_coeff.shape
                or not np.allclose(host(cc.mo_coeff), coeff[0], rtol=0., atol=1e-10)):
            raise ValueError('the CCSD orbitals differ from the canonical RHF orbitals')
        na, nv = no - nc, n - no
        for t, shape in ((cc.t1, (na, nv)), (cc.t2, (na, na, nv, nv))):
            if t.shape != shape or t.dtype.kind != 'f' or not array_module(t).isfinite(t).all():
                raise ValueError('expected real finite RHF CCSD amplitudes in active MO order')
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
            self.decontract, self.cabs_tol, 'operator', array_module(mf.mo_coeff),
            self.max_memory, fock)
        self.fock_error = float(abs(sp.fock[0][:n, :n] - np.diag(self.mo_energy[0])).max())
        if self.fock_error > 1e-5:
            raise ValueError('orbitals are not canonical for the reference Fock matrix '
                             f'(error {self.fock_error:.1e}), tighten the SCF')
        return self

    def _amplitudes(self, i, j):
        """A[p,q] = (T1 + T2)|ij>, separate T1 and T2 before spin adaptation."""
        sp, cc = self.space, self._cc
        no = sp.nocc[0]
        a = sp.xp.zeros((2, sp.nobs, sp.nobs))
        a[0, sp.act[0][i], no:] = sp.xp.asarray(cc.t1[j])
        a[0, no:, sp.act[0][j]] = sp.xp.asarray(cc.t1[i])
        a[1, no:, no:] = sp.xp.asarray(cc.t2[i, j])
        return a

    def _exact_ladder(self, keys):
        """K[r,s] = sum_pq (rp|sq) A[p,q], one block of nonsymmetric DMs."""
        sp, nao = self.space, self.mol.nao
        mol = sp.rimol if self.cabs_ladder else self.mol
        # The enlarged CABS basis can contain high angular momenta. Use
        # host four-center exchange for this optional diagnostic.
        xp = np if self.cabs_ladder else sp.xp
        c = xp.asarray(sp.coeff[0][:nao, :sp.nobs])
        dms = xp.zeros((2 * len(keys), mol.nao, mol.nao))
        for idx, (i, j) in enumerate(keys):
            a = self._amplitudes(i, j)
            if xp is np:
                a = host(a)
            dms[2*idx:2*idx+2, :nao, :nao] = c @ a @ c.T
        if xp is np:
            vk = scf.hf.get_jk(mol, dms, hermi=0, with_j=False)[1]
        else:
            from gpu4pyscf.scf import jk
            vk = jk.get_jk(mol, dms, hermi=0, with_j=False)[1]
        if self.cabs_ladder:
            c = sp.coeff[0]
        return sp.xp.asarray(c.T @ vk @ c).reshape(len(keys), 2, c.shape[1], c.shape[1])

    def _df_ladder(self, a):
        """K via (pr|X) and the Coulomb metric, without four-index storage."""
        g, h = self.space.ladder_factors(0, self.cabs_ladder)
        n, _, nr = g.shape
        return g.reshape(-1, nr).T @ (a @ h.reshape(n, -1)).reshape(2, -1, nr)

    def sum_pairs(self):
        sp, closed = self.space, self._closed()
        na = len(sp.act[0])
        keys = ((i, j) for i in range(na) for j in range(i + 1))
        nao = sp.rimol.nao if self.cabs_ladder else self.mol.nao
        # Two amplitudes per pair and space for four matrices per amplitude.
        size = max(1, int(min(na * (na + 1) // 2, self.max_memory * 1e6 / (64 * nao**2))))
        self.pairs = []
        while block := list(islice(keys, size)):
            exact = self._exact_ladder(block) if self.ladder == 'exact' else None
            for index, (i, j) in enumerate(block):
                a = self._amplitudes(i, j)
                k = exact[index] if exact is not None else self._df_ladder(a)
                self._current = a, k, sp.pair('gf', i, j)
                self._same(closed, 0, i, j)
            self._current = None
            del exact, k

        def total(key):
            return sum(p['weight'] * p[key] for p in self.pairs)

        self.e_2v, self.e_b, self.e_xf = 2 * total('v'), total('b'), total('xf')
        self.e_singles, self.e_doubles = total('singles'), total('doubles')
        self.e_coupling, self.e_f12 = total('coupling'), total('f12')

    def _pair(self, label, weight, g, w, v, x, b, s1, s2, i, j):
        """Kumar et al. (15)-(21) for one normalized RHF spin-adapted pair."""
        sp = self.space
        n, no = sp.nobs, sp.nocc[0]
        v = float(v) - sp.outside(g, w)
        x = float(x) - sp.outside(w, w)
        b = float(b) + 2 * _one_electron_b(sp, w, 0, 0, self.approximation)
        e = self.mo_energy[0]
        xf = float(e[sp.act[0][i]] + e[sp.act[0][j]]) * x
        a, k, gf = self._current
        sign, cusp = (1, .5) if label[0] == 'singlet' else (-1, .25)
        norm = .5 if i == j else np.sqrt(.5)
        a = norm * (a + sign * a.swapaxes(-1, -2))
        k = norm * (k + sign * k.swapaxes(-1, -2))
        gf = cusp * norm * (gf + sign * gf.T)
        terms = []
        for amp, ladder in zip(a, k):
            removed = (sp.outside(ladder, w) if self.cabs_ladder
                       else float((ladder * w[:n, :n]).sum()))
            terms.append(2 * (float((amp * gf).sum()) - removed))
        coupling = 2 * float((sp.coupling(w) * a[1, no:, no:]).sum())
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
