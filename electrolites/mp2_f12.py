"""RI-MP2-F12 with fixed amplitudes for RHF and UHF references (roadmap D06).

    from pyscf import gto, scf
    from electrolites.mp2_f12 import MP2F12
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    pt = MP2F12(mf, cabs='cc-pvdz-f12-optri', auxbasis='cc-pvtz-ri',
                frozen=1, gamma=.9).run()
    pt.e_corr, pt.e_f12, pt.e_cabs, pt.e_tot

The first-order pair functions are the usual doubles plus Q f(r12) with the
singlet and triplet cusp amplitudes 1/2 and 1/4.  Intermediate B uses
approximation C or D.  The doubles are relaxed in the presence of the
geminals.  The integrals, the CABS and the pair quantities needed by coupled
cluster are in ``F12Space``.  See docs/M5_MP2_F12.md.
"""
import numpy as np

from pyscf import gto, lib

from electrolites import _f12
from electrolites._population import array_module, host


def _frozen_count(frozen, nocc):
    if frozen is None:
        return 0
    if isinstance(frozen, (bool, np.bool_)) or not isinstance(frozen, (int, np.integer)):
        raise ValueError('frozen must be the number of the lowest occupied orbitals')
    if not 0 <= frozen < max(nocc):
        raise ValueError('frozen must leave active occupied orbitals')
    return int(frozen)


class F12Space:
    """Orbitals, Fock matrices and fitted integrals of an F12 calculation.

    For each spin s the RI orbitals are ordered [occupied | virtual | CABS].
    ``fock[s]`` and ``k[s]`` are over the RI orbitals, ``h[s]`` = F + K.
    The columns ``x`` of the integrals are the active occupied orbitals, for
    UHF alpha then beta.  ``factor(op, s)`` returns the fitting factors
    (C, M) as [x, X, P] with P in the RI orbitals of spin s, so that
    (P x|O|Q y) = sum_X C[x,X,P] M[y,X,Q] + M[x,X,P] C[y,X,Q]."""

    def __init__(self, mol, mo_coeff, nocc, ncore, cabs, auxbasis, geminal,
                 decontract=True, cabs_tol=1e-8, fit='robust', xp=np, max_memory=2000,
                 ri_fock=_f12.ri_fock):
        self.mol, self.xp, self.nocc, self.ncore = mol, xp, nocc, ncore
        self.geminal = geminal
        self.nspin, self.nobs = len(mo_coeff), mo_coeff[0].shape[1]
        rimol = self.rimol = _f12.ri_mol(mol, cabs, decontract)
        s = rimol.intor_symmetric('int1e_ovlp')
        self.cabs = _f12.cabs_orbitals(s, mo_coeff[0], cabs_tol)
        nao = mol.nao
        self.coeff = []
        for c in mo_coeff:
            full = np.zeros((rimol.nao, self.nobs))
            full[:nao] = c
            self.coeff.append(np.hstack((full, self.cabs)))
        occ = [c[:, :n] for c, n in zip(mo_coeff, nocc)]
        dms = np.array([c @ c.T for c in occ] * (2 if self.nspin == 1 else 1))
        hj, vk = ri_fock(rimol, dms)
        self.h = [c.T @ hj @ c for c in self.coeff]
        self.k = [c.T @ k @ c for c, k in zip(self.coeff, vk)]
        self.fock = [h - k for h, k in zip(self.h, self.k)]
        # active occupied orbitals of both spins, and F + K acting on them
        self.act = [np.arange(ncore, n) for n in nocc]
        self.start = np.append(0, np.cumsum([len(a) for a in self.act]))
        self.cocc = np.hstack([c[:, a] for c, a in zip(mo_coeff, self.act)])
        self._hocc = xp.asarray(np.hstack([
            self.coeff[0].T @ hj @ c[:, a] for c, a in zip(self.coeff, self.act)]))
        self.aux = auxbasis if isinstance(auxbasis, gto.MoleBase) else gto.M(
            atom=mol._atom, unit='Bohr', basis=auxbasis, charge=mol.charge,
            spin=mol.spin, cart=mol.cart, verbose=0)
        self.fitting = _f12.Fit(self.aux, geminal, fit)
        self.max_memory = max_memory
        self._ao, self._factor, self._ladder = {}, {}, {}

    @property
    def ncabs(self):
        return self.cabs.shape[1]

    def _integrals(self, op):
        """(X|O|mu x) as [X, mu, x]; mu in the orbital basis for f/r and
        |grad f|^2 and in the RI basis for the others."""
        if op not in self._ao:
            nbas = self.mol.nbas if op in ('gf', 'tau') else self.rimol.nbas
            self._ao[op] = _f12.kernel_3c(
                self.rimol, self.mol.nbas, self.aux, op, self.geminal, self.cocc, nbas,
                self.max_memory)
        return self._ao[op]

    def factor(self, op, s=0):
        """(C, M) over the RI (g, f, f2) or orbital (gf, tau) functions."""
        if (op, s) not in self._factor:
            v = self._integrals(op)
            coulomb = self._integrals('g')
            fits = self.fitting.factors(op, coulomb[:, :v.shape[1]], v)
            for t, c in enumerate(self.coeff):
                b = c if v.shape[1] == len(c) else c[:v.shape[1], :self.nobs]
                self._factor[op, t] = [
                    self.xp.asarray(np.einsum('kmx,mp->xkp', f, b, optimize=True)) for f in fits]
            if op != 'g':
                del self._ao[op]
        return self._factor[op, s]

    def pair(self, op, x, y, s1=0, s2=0, rows=slice(None), cols=slice(None)):
        """<P Q|O|x y> with P, Q in the RI orbitals of spins s1 and s2."""
        (c1, m1), (c2, m2) = self.factor(op, s1), self.factor(op, s2)
        return (c1[x][:, rows].T @ m2[y][:, cols] + m1[x][:, rows].T @ c2[y][:, cols])

    def occupied(self, op, dressed=False):
        """D[x,y] = <xy|O|xy> and E[x,y] = <xy|O|yx> over active occupied
        orbitals.  With dressed the operator is O (h1 + h2), h = F + K."""
        xp = self.xp
        c, m = self.factor(op)
        n = c.shape[2]
        occ = xp.asarray(self.coeff[0][:self.mol.nao, :self.nobs].T
                         @ self.mol.intor_symmetric('int1e_ovlp') @ self.cocc)
        cd, md = (xp.einsum('ykp,px->xyk', t[:, :, :self.nobs], occ) for t in (c, m))
        if not dressed:
            c1, m1 = cd, md
        else:
            # [x, y]: density of x with h y
            c1, m1 = (xp.einsum('xkp,py->xyk', t, self._hocc[:n]) for t in (c, m))
        d = xp.einsum('xxk,yyk->xy', c1, md) + xp.einsum('xxk,yyk->xy', m1, cd)
        e = xp.einsum('xyk,yxk->xy', c1, md) + xp.einsum('xyk,yxk->xy', m1, cd)
        return (d + d.T, e + e.T) if dressed else (d, e)

    def project(self, w, s1=0, s2=0):
        """Strong orthogonality projector: remove both electrons in the
        orbital basis and (occupied, CABS) products."""
        q = w.copy()
        n = self.nobs
        q[:n, :n] = 0
        q[:self.nocc[s1], n:] = 0
        q[n:, :self.nocc[s2]] = 0
        return q

    def coupling(self, w, s1=0, s2=0):
        """C_ab = <ab|(F1 + F2) Q|w> with w[P,Q] the unprojected geminal."""
        n = self.nobs
        v1, v2 = slice(self.nocc[s1], n), slice(self.nocc[s2], n)
        f1, f2 = self.xp.asarray(self.fock[s1]), self.xp.asarray(self.fock[s2])
        return f1[v1, n:] @ w[n:, v2] + w[v1, n:] @ f2[n:, v2]

    def outside(self, g, w, s1=0, s2=0):
        """<g|1 - Q|w>, from the products that the projector removes."""
        n, o1, o2 = self.nobs, self.nocc[s1], self.nocc[s2]
        return float((g[:n, :n] * w[:n, :n]).sum() + (g[:o1, n:] * w[:o1, n:]).sum()
                     + (g[n:, :o2] * w[n:, :o2]).sum())

    def ladder_factors(self, s, cabs):
        """(p r|X) and its Coulomb-metric fit as [p, X, r]: p over the orbital
        basis, r over the RI orbitals (cabs) or the orbital basis."""
        for full in {cabs, True}:
            if (s, full) in self._ladder:
                n = None if cabs else self.nobs
                return [b[:, :, :n] for b in self._ladder[s, full]]
        nbas, nao = self.rimol.nbas if cabs else self.mol.nbas, self.mol.nao
        c = self.coeff[s] if cabs else self.coeff[s][:nao, :self.nobs]
        b = _f12.kernel_3c(self.rimol, self.mol.nbas, self.aux, 'g', None,
                           self.coeff[s][:nao, :self.nobs], nbas, self.max_memory)
        self._ladder[s, cabs] = [
            self.xp.asarray(np.einsum('kmp,mr->pkr', v, c, optimize=True), order='C')
            for v in (b, self.fitting.solve('g', b))]
        return self._ladder[s, cabs]

    def v_matrix(self, x, y, amplitudes, s1=0, s2=0):
        """V_pq = <pq|1/r12 Q f|w> over the orbital basis, with
        |w> = amplitudes[0] |xy> + amplitudes[1] |yx>.  MP2-F12 needs its
        occupied elements only.  CC-F12 needs all."""
        xp, n, o1, o2 = self.xp, self.nobs, self.nocc[s1], self.nocc[s2]
        w = (amplitudes[0] * self.pair('f', x, y, s1, s2)
             + amplitudes[1] * self.pair('f', y, x, s1, s2))
        obs = slice(0, n)
        v = (amplitudes[0] * self.pair('gf', x, y, s1, s2, obs, obs)
             + amplitudes[1] * self.pair('gf', y, x, s1, s2, obs, obs))
        g1, g2 = self.ladder_factors(s1, True)[0], self.ladder_factors(s2, True)[1]
        for r, t in ((obs, obs), (slice(0, o1), slice(n, None)), (slice(n, None), slice(0, o2))):
            v -= xp.einsum('pkt,qkt->pq', xp.einsum('pkr,rt->pkt', g1[:, :, r], w[r, t]),
                           g2[:, :, t])
        return v


def _one_electron_b(space, w, s1, s2, approximation):
    """RI part of <w|Q F1 Q|w> beyond the closed-form terms, electron 1."""
    xp = space.xp
    f, k = xp.asarray(space.fock[s1]), xp.asarray(space.k[s1])
    n, o1, o2 = space.nobs, space.nocc[s1], space.nocc[s2]
    if approximation == 'C':
        q = space.project(w, s1, s2)
        return float(-(w * ((k + f) @ w)).sum() + (q * (f @ q)).sum())
    # D: no exchange matrix over CABS and no occupied-virtual/CABS Fock blocks
    h = xp.asarray(space.h[s1])
    p, a, c = slice(0, n), slice(o2, n), slice(n, None)
    kpp, wm, wa = k[p, p], w[:, :o2], w[:, a]
    e = -(w[p] * (kpp @ w[p])).sum()
    e -= (wm * (h @ wm)).sum() - (wm[p] * (kpp @ wm[p])).sum()
    e -= (wa[p] * (f[p, p] @ wa[p])).sum() + 2 * (wa[p] * (f[p, c] @ wa[c])).sum()
    e -= (w[:o1, c] * (f[:o1, :o1] @ w[:o1, c])).sum()
    return float(e)


def cabs_singles(space, approximation='C'):
    """Second-order energy of singles into virtual and CABS orbitals, with
    the Fock matrix of that space treated exactly.  Approximation D omits
    exchange in the CABS/CABS block."""
    e = 0.
    for s in range(space.nspin):
        o = space.nocc[s]
        f = space.fock[s].copy()
        if approximation == 'D':
            f[space.nobs:, space.nobs:] += space.k[s][space.nobs:, space.nobs:]
        w, u = np.linalg.eigh(f[o:, o:])
        eo, uo = np.linalg.eigh(f[:o, :o])
        d = w - eo[:, None]
        if d.size and d.min() < 1e-6:
            raise ValueError('no gap between the occupied and the virtual/CABS orbitals')
        e -= float(((uo.T @ f[:o, o:] @ u)**2 / d).sum())
    return e * (2 if space.nspin == 1 else 1)


class MP2F12(lib.StreamObject):
    """MP2-F12 on a converged RHF or UHF with four-center integrals.

    cabs        CABS basis (name, dict or None for the decontracted orbital
                basis alone)
    auxbasis    Coulomb fitting basis, also used for the F12 kernels
    frozen      number of the lowest occupied orbitals of each spin left out
    gamma       exponent of the Slater-type geminal in 1/bohr
    geminal     (exponents, coefficients) instead of the six-Gaussian fit
    approximation   'C' or 'D' for the intermediate B
    fit         'robust' or 'operator', see ``_f12.Fit``
    coupling    keep the geminal-doubles coupling C_ab (False assumes EBC)
    decontract  add the primitives of the orbital basis to the CABS

    After ``kernel``: ``e_mp2`` (RI-MP2), ``e_f12`` (its F12 correction),
    ``e_cabs`` (singles correction of the SCF energy), ``e_corr`` =
    e_mp2 + e_f12, ``e_tot`` = E(SCF) + e_corr + e_cabs.  ``pairs`` lists the
    contributions of each spin-adapted (RHF) or spin (UHF) pair."""

    def __init__(self, mf, cabs, auxbasis, frozen=None, gamma=1., geminal=None,
                 approximation='C', fit='robust', coupling=True, decontract=True,
                 cabs_tol=1e-8):
        self._scf, self.mol = mf, mf.mol
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.cabs, self.auxbasis, self.frozen = cabs, auxbasis, frozen
        self.gamma, self.approximation, self.fit = gamma, approximation, fit
        self.geminal = _f12.stg6(gamma) if geminal is None else tuple(
            np.asarray(x, dtype=float) for x in geminal)
        a, d = self.geminal
        if a.ndim != 1 or a.shape != d.shape or not len(a) or not (
                np.isfinite(a).all() and np.isfinite(d).all() and (a > 0).all()):
            raise ValueError('geminal needs matching positive exponents and coefficients')
        if approximation not in ('C', 'D'):
            raise ValueError("approximation must be 'C' or 'D'")
        self.use_coupling, self.decontract, self.cabs_tol = coupling, decontract, cabs_tol
        self.space = self.pairs = None
        self.e_mp2 = self.e_f12 = self.e_cabs = None

    @property
    def e_corr(self):
        return self.e_mp2 + self.e_f12

    @property
    def e_tot(self):
        return self._scf.e_tot + self.e_corr + self.e_cabs

    def _reference(self, fitted=False):
        """Orbitals, energies and occupations.  fitted admits a density-fitted
        SCF, which needs the matching ``ri_fock_df``."""
        mf, mol = self._scf, self.mol
        if (mf.istype('KohnShamDFT') or mf.istype('ROHF') or mf.istype('GHF')
                or not (mf.istype('RHF') or mf.istype('UHF')) or hasattr(mol, 'lattice_vectors')):
            raise NotImplementedError('MP2-F12 needs a molecular RHF or UHF reference')
        if getattr(mf, 'with_solvent', None):
            raise NotImplementedError('MP2-F12 needs an SCF in vacuum')
        if getattr(mf, 'with_df', None) is not None and not fitted:
            raise NotImplementedError('MP2-F12 needs an SCF with four-center integrals')
        if mol.has_ecp():
            raise NotImplementedError('MP2-F12 with effective core potentials')
        if getattr(mf, 'with_x2c', None):
            raise NotImplementedError('MP2-F12 with a relativistic Hamiltonian')
        if not mf.converged:
            raise ValueError('converge the SCF first')
        c, e, occ = host(mf.mo_coeff), host(mf.mo_energy), host(mf.mo_occ)
        if np.iscomplexobj(c):
            raise NotImplementedError('MP2-F12 needs real orbitals')
        if c.ndim == 2:
            c, e, occ = c[None], e[None], occ[None] / 2
        if not np.isin(occ, (0, 1)).all():
            raise ValueError('MP2-F12 needs integer occupations')
        order = [np.argsort(-o, kind='stable') for o in occ]
        nocc = [int(o.sum()) for o in occ]
        return ([x[:, i] for x, i in zip(c, order)], [x[i] for x, i in zip(e, order)], nocc)

    def build(self):
        """Form the spaces, Fock matrices and fitting metrics."""
        c, self.mo_energy, nocc = self._reference()
        xp = array_module(self._scf.mo_coeff)
        self.space = sp = F12Space(
            self.mol, c, nocc, _frozen_count(self.frozen, nocc), self.cabs, self.auxbasis,
            self.geminal, self.decontract, self.cabs_tol, self.fit, xp)
        n = sp.nobs
        self.fock_error = max(
            float(abs(f[:n, :n] - np.diag(e)).max()) for f, e in zip(sp.fock, self.mo_energy))
        if self.fock_error > 1e-5:
            raise ValueError('orbitals are not canonical for the exact Fock matrix '
                             f'(error {self.fock_error:.1e}); tighten the SCF')
        return self

    def _closed(self):
        """<xy|O|xy> and <xy|O|yx> for the closed-form kernels."""
        sp = self.space
        return {k: [host(t) for t in sp.occupied(*a)] for k, a in {
            'v': ('gf',), 'x': ('f2',), 't': ('tau',), 'h': ('f2', True)}.items()}

    def kernel(self):
        self.build()
        self.sum_pairs()
        self.e_cabs = cabs_singles(self.space, self.approximation)
        lib.logger.note(self, 'E(MP2) = %.12f  F12/%s correction = %.12f  '
                        'CABS singles = %.12f', self.e_mp2, self.approximation,
                        self.e_f12, self.e_cabs)
        return self.e_corr

    def sum_pairs(self):
        """Evaluate all pair functions and their weighted energies."""
        sp = self.space
        closed = self._closed()
        self.pairs = []
        for s in range(sp.nspin):
            for i in range(len(sp.act[s])):
                for j in range(i + 1):
                    self._same(closed, s, i, j)
        if sp.nspin == 2:
            for i in range(len(sp.act[0])):
                for j in range(len(sp.act[1])):
                    self._opposite(closed, i, j)
        self.e_mp2 = sum(p['weight'] * p['mp2'] for p in self.pairs)
        self.e_f12 = sum(p['weight'] * p['f12'] for p in self.pairs)

    def _same(self, closed, s, i, j):
        """Singlet and triplet pairs (RHF) or one same-spin pair (UHF)."""
        sp = self.space
        x, y = sp.start[s] + i, sp.start[s] + j
        g, f = self._matrices(x, y, s, s)
        for sign, c, weight in ((1, .5, 1), (-1, .25, 3)):
            if (sign == 1 and sp.nspin == 2) or (sign == -1 and i == j):
                continue
            norm = .5 if i == j else np.sqrt(.5)
            closed_part = {k: (d[x, y] + sign * e[x, y]) * (.5 if i == j else 1)
                           for k, (d, e) in closed.items()}
            self._pair(('singlet' if sign == 1 else 'triplet', s, i, j),
                       weight if sp.nspin == 1 else 1,
                       norm * (g + sign * g.T), c * norm * (f + sign * f.T),
                       c * closed_part['v'], c * c * closed_part['x'],
                       c * c * (closed_part['t'] + closed_part['h']), s, s, i, j)

    def _opposite(self, closed, i, j):
        """Alpha-beta pair of a UHF reference: 3/8 |ij> + 1/8 |ji>."""
        sp = self.space
        x, y = sp.start[0] + i, sp.start[1] + j
        g, f = self._matrices(x, y, 0, 1)
        w = .375 * f + .125 * sp.pair('f', y, x, 0, 1)
        v = {k: .375 * d[x, y] + .125 * e[x, y] for k, (d, e) in closed.items()}
        q = {k: (.375**2 + .125**2) * d[x, y] + 2 * .375 * .125 * e[x, y]
             for k, (d, e) in closed.items()}
        self._pair(('opposite', 0, i, j), 1, g, w, v['v'], q['x'], q['t'] + q['h'], 0, 1, i, j)

    def _matrices(self, x, y, s1, s2):
        return self.space.pair('g', x, y, s1, s2), self.space.pair('f', x, y, s1, s2)

    def _pair(self, label, weight, g, w, v, x, b, s1, s2, i, j):
        """Energy of a normalized pair with RI matrices g (1/r) and w (geminal
        times amplitude).  v, x and b hold the closed-form parts."""
        sp, xp = self.space, self.space.xp
        n, o1, o2 = sp.nobs, sp.nocc[s1], sp.nocc[s2]
        v = float(v) - sp.outside(g, w, s1, s2)
        x = float(x) - sp.outside(w, w, s1, s2)
        one = _one_electron_b(sp, w, s1, s2, self.approximation)
        b = float(b) + one + (one if s1 == s2 else _one_electron_b(
            sp, w.T, s2, s1, self.approximation))
        e1, e2 = self.mo_energy[s1], self.mo_energy[s2]
        eij = e1[sp.act[s1][i]] + e2[sp.act[s2][j]]
        gap = xp.asarray(e1[o1:, None] + e2[o2:] - eij)
        if gap.size and float(gap.min()) < 1e-6:
            raise ValueError('nonpositive MP2 denominator')
        gab = g[o1:n, o2:n]
        mp2 = -float((gab**2 / gap).sum())
        cc = 0.
        if self.use_coupling:
            c = sp.coupling(w, s1, s2)
            cc = -float(((2 * gab + c) * c / gap).sum())
        self.pairs.append(dict(
            pair=label, weight=weight, mp2=mp2, v=v, x=x, b=b, coupling=cc,
            f12=2 * v + b - float(eij) * x + cc))
