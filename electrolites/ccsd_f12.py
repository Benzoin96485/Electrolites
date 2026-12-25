"""CCSD(2)_F12 and CCSD(T)-F12 energies with fixed amplitudes (roadmap D06).

    from pyscf import cc, gto, scf
    from electrolites.ccsd_f12 import CCSDF12
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mycc = cc.CCSD(mf, frozen=1).run()
    f12 = CCSDF12(mycc, cabs='cc-pvdz-f12-optri', auxbasis='cc-pvtz-ri', gamma=.9).run()
    f12.ccsd_t()
    f12.e_ccsd, f12.e_f12, f12.e_cabs, f12.e_t, f12.e_tot

The geminals are treated by second-order perturbation theory on top of a
converged CCSD, so the CCSD equations and (T) are those of the solver that is
passed in.  The spaces and the intermediates V, X, B and C are those of
``mp2_f12``.  This is the method behind the F12 coupled cluster keywords of
ORCA.  See docs/M5_CCSD_F12.md.
"""
import numpy as np

from pyscf import lib, scf
from pyscf.cc import ccsd, gccsd, qcisd

from electrolites._population import host
from electrolites.mp2_f12 import MP2F12, cabs_singles


def _on_gpu(mycc):
    return any(k.__module__.startswith('gpu4pyscf') for k in type(mycc).__mro__)


def _device_reference(mycc):
    """The mean field of a CCSD object, on the GPU if the solver is there."""
    mf = getattr(mycc, '_gscf', None)
    if mf is None:
        mf = mycc._scf
        if _on_gpu(mycc):
            mf = mf.to_gpu()
    return mf


def _fitted(mycc):
    return getattr(mycc, 'with_df', None) is not None or hasattr(mycc, 'auxmol')


class CCSDF12(MP2F12):
    """CCSD(2)_F12 on a converged closed-shell or UHF-based CCSD.

    mycc        PySCF, GPU4PySCF or Electrolites CCSD with exact or fitted
                integrals.  Its frozen core and mean field are used
    ladder      'exact' (four-center) or 'df' for the integrals (ra|sb)
                contracted with the CCSD amplitudes.  None follows the solver
    cabs_ladder keep the CABS products in that term (False is the standard
                approximation, used by ORCA)
    relaxation  add the second-order change of the doubles by the geminals.
                With first-order doubles and no singles the sum of all terms
                without V_ab is then the MP2-F12 energy
    fit         'operator' fits each kernel in its own metric.  'robust' (the
                default of ``MP2F12``) is not size consistent: its error for
                two fragments decays only with their inverse distance

    The other arguments are those of ``MP2F12``.  After ``kernel``:
    ``e_ccsd``, ``e_f12``, ``e_cabs``, ``e_corr`` = e_ccsd + e_f12 + e_t and
    ``e_tot``.  ``ccsd_t`` adds (T), multiplied by E(CCSD-F12)/E(CCSD) if
    ``scale_triples`` is set.  Each entry of ``pairs`` has the terms v, x, b,
    ladder, coupling and relaxation."""

    def __init__(self, mycc, cabs, auxbasis, gamma=1., ladder=None, cabs_ladder=False,
                 relaxation=False, scale_triples=False, fit='operator', **kwargs):
        if (not (isinstance(mycc, ccsd.CCSDBase) or _on_gpu(mycc))
                or isinstance(mycc, (qcisd.QCISD, gccsd.GCCSD)) or getattr(mycc, 'cc2', False)):
            raise NotImplementedError('CCSD-F12 needs an RHF- or UHF-based CCSD object')
        if ladder not in (None, 'exact', 'df'):
            raise ValueError("ladder must be 'exact' or 'df'")
        if 'frozen' in kwargs:
            raise ValueError('the frozen core is taken from the CCSD object')
        super().__init__(_device_reference(mycc), cabs, auxbasis, frozen=mycc.frozen,
                         gamma=gamma, fit=fit, **kwargs)
        self._cc = mycc
        self.ladder = ladder or ('df' if _fitted(mycc) else 'exact')
        self.cabs_ladder, self.relaxation = cabs_ladder, relaxation
        self.scale_triples = scale_triples
        self.e_ccsd, self.e_t_unscaled = None, None

    @property
    def triples_scale(self):
        """E(CCSD-F12)/E(CCSD), without the CABS singles."""
        return (self.e_ccsd + self.e_f12) / self.e_ccsd

    @property
    def e_t(self):
        if self.e_t_unscaled is None:
            return 0.
        return self.e_t_unscaled * (self.triples_scale if self.scale_triples else 1.)

    @property
    def e_corr(self):
        return self.e_ccsd + self.e_f12 + self.e_t

    def ccsd_t(self):
        """(T) energy of the CCSD solver, scaled if requested."""
        self.e_t_unscaled = float(self._cc.ccsd_t())
        return self.e_t

    def _amplitudes(self):
        """Host singles per spin and doubles per spin pair."""
        cc, nspin = self._cc, self.space.nspin
        if cc.t1 is None or not cc.converged:
            raise ValueError('converge the CCSD first')
        c = np.reshape(host(cc.mo_coeff), (nspin, self.mol.nao, -1))
        ref = np.reshape(host(self._scf.mo_coeff), c.shape)
        if abs(c - ref).max() > 1e-10:
            raise ValueError('the CCSD orbitals differ from those of its mean field')
        if nspin == 1:
            return [cc.t1] * 2, {(0, 0): cc.t2}
        return list(cc.t1), dict(zip(((0, 0), (0, 1), (1, 1)), cc.t2))

    def _pair_amplitude(self, s1, s2, i, j):
        """A[p,q] over the orbital basis: |A> = (T1 + T2)|ij>, before the
        (anti)symmetrization of singlet, triplet and same-spin pairs."""
        sp, xp = self.space, self.space.xp
        o1, o2 = sp.nocc[s1], sp.nocc[s2]
        a = xp.zeros((sp.nobs, sp.nobs))
        a[o1:, o2:] = xp.asarray(self._t2[s1, s2][i, j])
        if sp.nspin == 2 and s1 == s2:
            a[o1:, o2:] *= .5
        a[sp.act[s1][i], o2:] += xp.asarray(self._t1[s2][j])
        a[o1:, sp.act[s2][j]] += xp.asarray(self._t1[s1][i])
        return a

    def _exact_ladder(self):
        """K[r,s] = sum_pq (r p|s q) A[p,q] of all pairs with four-center
        integrals."""
        sp, mol = self.space, self.space.rimol if self.cabs_ladder else self.mol
        nao, n = self.mol.nao, sp.nobs
        keys = [(s1, s2, i, j) for s1 in range(sp.nspin) for s2 in range(s1, sp.nspin)
                for i in range(len(sp.act[s1]))
                for j in range(i + 1 if s1 == s2 else len(sp.act[s2]))]
        dms = np.zeros((len(keys), mol.nao, mol.nao))
        for dm, (s1, s2, i, j) in zip(dms, keys):
            a = host(self._pair_amplitude(s1, s2, i, j))
            dm[:nao, :nao] = sp.coeff[s1][:nao, :n] @ a @ sp.coeff[s2][:nao, :n].T
        if sp.xp is np or self.cabs_ladder:
            vk = scf.hf.get_jk(mol, dms, hermi=0, with_j=False)[1]
        else:
            from gpu4pyscf.scf import jk
            vk = host(jk.get_jk(mol, sp.xp.asarray(dms), hermi=0, with_j=False)[1])
        c = sp.coeff if self.cabs_ladder else [x[:nao, :n] for x in sp.coeff]
        return {k: sp.xp.asarray(c[k[0]].T @ v @ c[k[1]]) for k, v in zip(keys, vk)}

    def _ladder(self, s1, s2, i, j, a):
        """K[r,s] of one pair over the orbital basis or, with cabs_ladder,
        the RI orbitals."""
        key = s1, s2, i, j
        if key in self._k:
            return self._k[key]
        sp = self.space
        g1 = sp.ladder_factors(s1, self.cabs_ladder)[0]
        g2 = sp.ladder_factors(s2, self.cabs_ladder)[1]
        nr = g1.shape[2]
        k = g1.reshape(-1, nr).T @ (a @ g2.reshape(len(a), -1)).reshape(-1, nr)
        self._k = {key: k}      # the triplet pair follows the singlet pair
        return k

    def kernel(self):
        self.build()
        self._t1, self._t2 = self._amplitudes()
        self._k = self._exact_ladder() if self.ladder == 'exact' else {}
        self.e_ccsd = float(self._cc.e_corr)
        self.sum_pairs()
        self._k = {}
        self.e_cabs = cabs_singles(self.space, self.approximation)
        lib.logger.note(self, 'E(CCSD) = %.12f  F12/%s correction = %.12f  '
                        'CABS singles = %.12f', self.e_ccsd, self.approximation,
                        self.e_f12, self.e_cabs)
        return self.e_corr

    def _pair(self, label, weight, g, w, v, x, b, s1, s2, i, j):
        """Replace the MP1 doubles of an MP2-F12 pair by the CCSD amplitudes."""
        super()._pair(label, weight, g, w, v, x, b, s1, s2, i, j)
        sp, pair = self.space, self.pairs[-1]
        n, o1, o2 = sp.nobs, sp.nocc[s1], sp.nocc[s2]
        p, q = sp.start[s1] + i, sp.start[s2] + j
        a = self._pair_amplitude(s1, s2, i, j)
        k = self._ladder(s1, s2, i, j, a)
        gf = sp.pair('gf', p, q, s1, s2)
        if label[0] == 'opposite':
            gf = .375 * gf + .125 * sp.pair('gf', q, p, s1, s2)
        else:
            sign, c = (1, .5) if label[0] == 'singlet' else (-1, .25)
            norm = .5 if i == j else np.sqrt(.5)
            a, k = norm * (a + sign * a.T), norm * (k + sign * k.T)
            gf = c * norm * (gf + sign * gf.T)
        outside = (sp.outside(k, w, s1, s2) if self.cabs_ladder
                   else float((k * w[:n, :n]).sum()))
        pair['ladder'] = 2 * (float((a * gf).sum()) - outside)
        pair['coupling'] = pair['relaxation'] = 0.
        if self.use_coupling:
            e1, e2 = self.mo_energy[s1], self.mo_energy[s2]
            gap = sp.xp.asarray(e1[o1:, None] + e2[o2:]) - (
                e1[sp.act[s1][i]] + e2[sp.act[s2][j]])
            cab = sp.coupling(w, s1, s2)
            pair['coupling'] = 2 * float((cab * a[o1:, o2:]).sum())
            pair['relaxation'] = -float((cab**2 / gap).sum())
        eij = self.mo_energy[s1][sp.act[s1][i]] + self.mo_energy[s2][sp.act[s2][j]]
        pair['f12'] = (2 * pair['v'] + pair['b'] - float(eij) * pair['x'] + pair['ladder']
                       + pair['coupling'] + (pair['relaxation'] if self.relaxation else 0.))
