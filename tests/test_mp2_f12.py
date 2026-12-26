"""RI-MP2-F12: kernels, spaces, intermediates and energies (roadmap D06)."""
import json
import pathlib

import numpy as np
import pytest
import scipy.linalg
from pyscf import gto, mp, scf

from electrolites import _f12
from electrolites.mp2_f12 import F12Space, MP2F12, _one_electron_b, cabs_singles

DATA = pathlib.Path(__file__).parents[1] / 'benchmarks/data/mp2_f12_orca7.json'
WATER = 'O 0 0 .1; H 0 .76 -.48; H .05 -.75 -.47'
HE_OBS = {'He': [[0, [38.4, .024], [5.77, .155], [1.24, .47]], [0, [.298, 1.]], [1, [1.275, 1.]]]}
HE_CABS = {'He': [[0, [12., 1.]], [0, [.6, 1.]], [1, [4., 1.]], [1, [.4, 1.]], [2, [1.2, 1.]]]}
NE_CABS = {'Ne': [[0, [60., 1.]], [1, [3.5, 1.]], [2, [2.8, 1.]], [3, [2.4, 1.]]]}


def even(element, exponents, lmax):
    return {element: [[ang, [a, 1.]] for ang in range(lmax + 1) for a in exponents]}


class Atom:
    """Unfitted <P Q|O|x y> for an atom from one-dimensional moments.

    Primitive integrals factorize over x, y and z for a Gaussian kernel.
    The kernel exp(-a r^2)/r is a polynomial quadrature over such kernels."""

    def __init__(self, space):
        rimol, self.space = space.rimol, space
        self.nobs_ao = space.mol.nao
        cart = rimol.copy()
        cart.cart = True
        prim, power, coef = [], [], []
        for ib in range(rimol.nbas):
            ang = rimol.bas_angular(ib)
            fac = {0: .282094791773878143, 1: .488602511902919921}.get(ang, 1.)
            comp = [(i, j, ang - i - j)
                    for i in range(ang, -1, -1) for j in range(ang - i, -1, -1)]
            for column in rimol._libcint_ctr_coeff(ib).T:
                for c in comp:
                    prim.append(rimol.bas_exp(ib))
                    power.append(c)
                    coef.append(column * fac)
        t = rimol.cart2sph_coeff()
        self.flat = [np.concatenate(x) for x in (prim, coef)]
        owner = np.repeat(np.arange(len(prim)), [len(x) for x in prim])
        self.power = np.array(power)[owner]
        self.to_mo = []
        rows = t[owner] * self.flat[1][:, None]
        self.ri = [rows @ c for c in space.coeff]
        n = int(np.searchsorted(owner, cart.ao_loc[space.mol.nbas]))
        self.occ = rows[:n, :self.nobs_ao] @ space.cocc
        self.nprim_occ = n

    def _pairs(self, left):
        """Primitive pair exponents, powers and coefficients [pair, P, x]."""
        z, n = self.flat[0], self.nprim_occ
        p = (z[:, None] + z[:n]).ravel()
        m = (self.power[:, None] + self.power[:n]).reshape(-1, 3)
        c = np.einsum('ap,bx->abpx', left, self.occ).reshape(len(p), -1)
        # merge equal (exponent, powers)
        key, inv = np.unique(np.column_stack((np.round(p, 10), m)), axis=0, return_inverse=True)
        out = np.zeros((len(key), c.shape[1]))
        np.add.at(out, inv.ravel(), c)
        return key[:, 0], key[:, 1:].astype(int), out

    @staticmethod
    def _moments(p, q, w, nmax):
        det = p * q + w * (p + q)
        sxx, syy, sxy = (q + w) / det / 2, (p + w) / det / 2, w / det / 2
        e = np.zeros((nmax + 1, nmax + 1) + det.shape)
        for i in range(nmax + 1):
            for j in range(nmax + 1):
                if i == j == 0:
                    e[0, 0] = np.pi / np.sqrt(det)
                elif (i + j) % 2 == 0:
                    if i > 1:
                        e[i, j] += (i - 1) * sxx * e[i - 2, j]
                    if i and j:
                        e[i, j] += j * sxy * e[i - 1, j - 1]
                    if i == 0:
                        e[i, j] = (j - 1) * syy * e[i, j - 2]
        return e

    def integral(self, op, s1=0, s2=0, closed=False):
        """<P Q|O|x y> as [P, x, Q, y]; closed restricts P, Q to occupied."""
        sp = self.space
        left = [np.hstack([self.ri[t][:, a] for t, a in enumerate(sp.act)])] * 2 if closed else [
            self.ri[s1], self.ri[s2]]
        p, m, c1 = self._pairs(left[0])
        q, n, c2 = self._pairs(left[1])
        a, d = sp.geminal
        if op in ('f2', 'tau'):
            aa = (a[:, None] + a).ravel()
            dd = np.outer(d, d) * (4 * np.outer(a, a) if op == 'tau' else 1.)
            terms = [(w, 1., x) for w, x in zip(aa, dd.ravel())]
        elif op == 'f':
            terms = [(w, 1., x) for w, x in zip(a, d)]
        else:
            t, wt = np.polynomial.legendre.leggauss(24)
            rho = p[:, None] * q / (p[:, None] + q)
            terms = [(w + (rho + w) * u**2 / (1 - u**2),
                      np.sqrt((rho + w) / (1 - u**2)**3) * v / np.sqrt(np.pi), x)
                     for w, x in zip(a, d) for u, v in zip(t, wt)]
        i, j = np.arange(len(p))[:, None], np.arange(len(q))
        val = 0.
        top = max(m.max(), n.max()) + 2 * (op == 'tau')
        for w, jac, x in terms:
            e = self._moments(p[:, None], q, w, top)
            one = [e[m[:, k, None], n[:, k], i, j] for k in range(3)]
            r = one[0] * one[1] * one[2]
            if op == 'tau':
                r = 0.
                for k in range(3):
                    mk, nk = m[:, k, None], n[:, k]
                    sq = (e[mk + 2, nk, i, j] + e[mk, nk + 2, i, j] - 2 * e[mk + 1, nk + 1, i, j])
                    r = r + sq * one[(k + 1) % 3] * one[(k + 2) % 3]
            val = val + x * jac * r
        nx = self.occ.shape[1]
        return (c1.T @ val @ c2).reshape(len(left[0][0]), nx, len(left[1][0]), nx)


def reference_rhf(pt):
    """Spin-summed V, X, B and coupling energy from the term-by-term
    expressions of approximation C, unfitted integrals and no pair loop."""
    sp = pt.space
    at = Atom(sp)
    n, no = sp.nobs, sp.nocc[0]
    f = at.integral('f').transpose(0, 2, 1, 3)
    gf, f2, tau = (at.integral(k, closed=True).transpose(0, 2, 1, 3) for k in ('gf', 'f2', 'tau'))
    occ_full = at.integral('f2').transpose(0, 2, 1, 3)[:, sp.act[0]]
    nri = sp.rimol.nao
    pad = np.zeros((nri, sp.cocc.shape[1]))
    pad[:sp.mol.nao] = sp.cocc
    eri = sp.rimol.intor('int2e', aosym='s1').reshape((nri,) * 4)
    c = sp.coeff[0]
    g = np.einsum('mnrs,mp,nx,rq,sy->pqxy', eri, c, pad, c, pad, optimize=True)
    fk, k = sp.fock[0], sp.k[0]
    a, o, x = slice(no, n), slice(0, no), slice(n, None)

    def dot(u, v):
        return np.einsum('pqkl,pqmn->klmn', u, v, optimize=True)

    def sym(t):
        return t + t.transpose(1, 0, 3, 2)

    vv = gf - dot(g[:n, :n], f[:n, :n]) - sym(dot(g[o, x], f[o, x]))
    xx = f2 - dot(f[:n, :n], f[:n, :n]) - sym(dot(f[o, x], f[o, x]))
    h = sp.h[0][:, sp.act[0]]
    d = np.einsum('pmkl,pn->kmnl', occ_full, h, optimize=True)
    b = sym(np.einsum('kmnl->nmkl', d)) + tau
    b = .5 * (b + b.transpose(2, 3, 0, 1))
    half = -dot(f, np.einsum('pr,rqkl->pqkl', k, f, optimize=True))
    half -= dot(f[:, o], np.einsum('pr,rqkl->pqkl', fk, f[:, o], optimize=True))
    half += dot(f[o, x], np.einsum('pr,rqkl->pqkl', fk[o, o], f[o, x], optimize=True))
    half -= dot(f[:n, a], np.einsum('pr,rqkl->pqkl', fk[:n, :n], f[:n, a], optimize=True))
    t = dot(f[o, x], np.einsum('pr,rqkl->pqkl', fk[o], f[:, x], optimize=True))
    t += dot(f[x, a], np.einsum('pr,rqkl->pqkl', fk[x, :n], f[:n, a], optimize=True))
    b += sym(half - t - t.transpose(2, 3, 0, 1))
    cc = np.einsum('ac,cbkl->abkl', fk[a, x], f[x, a], optimize=True)
    cc = cc + np.einsum('bc,ackl->abkl', fk[a, x], f[a, x], optimize=True)
    # energy of the fixed amplitudes T = 3/8 + 1/8 P with 2 O - O'
    e = pt.mo_energy[0]
    ea = e[sp.act[0]]

    def tk(w):
        return .375 * w + .125 * w.transpose(0, 1, 3, 2)

    def bar(w):
        return 2 * w - w.transpose(1, 0, 2, 3)

    def full(w):
        return np.einsum('ijij->ij', bar(tk(tk(w).transpose(2, 3, 0, 1)).transpose(2, 3, 0, 1)))

    ev = 2 * np.einsum('ijij', bar(tk(vv)))
    ex, eb = full(xx), full(b).sum()
    gap = e[no:, None, None, None] + e[no:, None, None] - ea[:, None] - ea
    gab, tc = g[a, a], tk(cc)
    ec = -np.einsum('abij,abij->', bar((2 * gab + tc) / gap), tc)
    return dict(v=ev / 2, b=eb, x=ex.sum(), coupling=ec,
                f12=ev + eb - ((ea[:, None] + ea) * ex).sum() + ec,
                mp2=-np.einsum('abij,abij->', bar(gab / gap), gab))


def total(pt, key):
    return sum(p['weight'] * p[key] for p in pt.pairs)


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)


def small(mf, **kw):
    kw = dict(dict(cabs='6-31g**', auxbasis='cc-pvdz-ri', frozen=1), **kw)
    return MP2F12(mf, **kw).run()


def test_kernels_against_range_separation():
    """exp(-w^2 r^2) = sqrt(pi)/2 d/dw erf(w r)/r and its derivatives."""
    mol = gto.M(atom='O 0 0 0; H 0 .7 .5', basis='6-31g*', spin=1, verbose=0)
    aux = gto.M(atom='O 0 0 0; H 0 .7 .5', basis='cc-pvdz-ri', spin=1, verbose=0)
    one, eye = np.ones(1), np.eye(mol.nao)
    stencil = [(n * s, s * c) for n, c in ((1, 4 / 5), (2, -1 / 5), (3, 4 / 105), (4, -1 / 280))
               for s in (1, -1)]

    def erf(w):
        with aux.with_range_coulomb(w):
            pmol = gto.conc_mol(mol, aux)
            pmol.omega = w
            n = mol.nbas
            return (pmol.intor('int3c2e', shls_slice=(0, n, 0, n, n, pmol.nbas)).transpose(2, 0, 1),
                    aux.intor('int2c2e'))

    def gauss(a):
        g = np.array([a]), one
        return _f12.kernel_3c(mol, mol.nbas, aux, 'f', g, eye), _f12.kernel_2c(aux, 'f', g)

    h, w = 1e-2, 1.3
    for k, value in enumerate(gauss(w * w)):
        ref = sum(c * erf(w + n * h)[k] for n, c in stencil) / h * np.sqrt(np.pi) / 2
        assert abs(value - ref).max() < 1e-10
    geminal = np.array([.5, 2.]), np.array([.7, -.4])
    a, d = geminal
    f2 = tau = 0
    for i in range(2):
        for j in range(2):
            s = a[i] + a[j]
            f2 = f2 + d[i] * d[j] * gauss(s)[0]
            slope = sum(c * gauss(s + n * 1e-3)[0] for n, c in stencil) / 1e-3
            tau = tau - 4 * a[i] * a[j] * d[i] * d[j] * slope
    assert abs(_f12.kernel_3c(mol, mol.nbas, aux, 'f2', geminal, eye) - f2).max() < 1e-12
    assert abs(_f12.kernel_3c(mol, mol.nbas, aux, 'tau', geminal, eye) - tau).max() < 1e-9
    # f/r becomes the Coulomb operator for a flat Gaussian
    flat = np.array([1e-12]), one
    assert abs(_f12.kernel_3c(mol, mol.nbas, aux, 'gf', flat, eye)
               - _f12.kernel_3c(mol, mol.nbas, aux, 'g', flat, eye)).max() < 1e-9
    # two-center integrals are three-center integrals with a unit function
    for op in ('f', 'f2', 'gf', 'tau'):
        m2 = _f12.kernel_2c(aux, op, geminal)
        unit = gto.fakemol_for_charges(np.zeros((1, 3)), 1.)
        unit._env[unit._bas[0, [gto.PTR_EXP, gto.PTR_COEFF]]] = 0, np.sqrt(4 * np.pi)
        pmol = gto.conc_mol(unit, aux)
        m3 = _f12.kernel_3c(pmol, 1, aux, op, geminal, np.ones((1, 1)))[:, 1:, 0]
        assert abs(m2 - m3).max() < 1e-10 * abs(m2).max()


def test_geminal_fits():
    r = np.linspace(0, 8, 60)
    for gamma in (.9, 1., 1.1, 1.4):
        a, d = _f12.stg6(gamma)
        f = np.exp(-r[:, None]**2 * a) @ d
        assert abs(f + np.exp(-gamma * r) / gamma).max() < .025 / gamma
    a, d = _f12.slater_quadrature(1., .35, 1e-8)
    assert abs(np.exp(-r[:, None]**2 * a) @ d + np.exp(-r)).max() < 1e-6
    # the tabulated parameters solve the documented least-squares problem
    a, d = _f12._refit(1.1, *_f12.stg6(1.))
    assert abs(a / _f12.stg6(1.1)[0] - 1).max() < 1e-3
    assert abs(d / _f12.stg6(1.1)[1] - 1).max() < 1e-4
    # exp(-r), Table III of doi:10.1063/1.1999632, given with four digits
    a, d = _f12._refit(1., *_f12.stg6(.9))
    assert np.allclose(a, [.2209, 1.004, 3.622, 12.16, 45.87, 254.4], rtol=1.5e-3, atol=0)
    assert np.allclose(-d, [.3144, .3037, .1681, .09811, .06024, .03726], rtol=5e-4, atol=0)


def test_cabs_without_gesdd(water, monkeypatch):
    """The other SVD driver takes over when divide and conquer fails."""
    ri = _f12.ri_mol(water.mol, {'H': [[0, [.9, 1.]]]}, False)
    s = ri.intor_symmetric('int1e_ovlp')
    ref, svd = _f12.cabs_orbitals(s, water.mo_coeff), scipy.linalg.svd

    def fail(a, lapack_driver='gesdd', **kwargs):
        if lapack_driver == 'gesdd':
            raise np.linalg.LinAlgError
        return svd(a, lapack_driver=lapack_driver, **kwargs)

    monkeypatch.setattr(scipy.linalg, 'svd', fail)
    cabs = _f12.cabs_orbitals(s, water.mo_coeff)
    assert abs(cabs @ cabs.T - ref @ ref.T).max() < 1e-10


def test_cabs_space(water):
    pt = small(water).space
    s = pt.rimol.intor_symmetric('int1e_ovlp')
    c = pt.coeff[0]
    assert abs(c.T @ s @ c - np.eye(c.shape[1])).max() < 1e-10
    # duplicated functions change nothing
    ri = _f12.ri_mol(water.mol, {'O': [[1, [.9, 1.]]] * 2, 'H': [[0, [.9, 1.]]]}, False)
    cabs = _f12.cabs_orbitals(ri.intor_symmetric('int1e_ovlp'), water.mo_coeff)
    assert cabs.shape == (13 + 8, 5)
    with pytest.raises(ValueError, match='span'):
        _f12.cabs_orbitals(ri.intor_symmetric('int1e_ovlp'), water.mo_coeff, tol=9e-3)
    # RI Fock matrix is the Fock matrix of the enlarged basis
    n = water.mol.nao
    assert abs(pt.fock[0][:n, :n] - np.diag(water.mo_energy)).max() < 1e-7


@pytest.mark.parametrize('element,obs,cabs,lmax,frozen,tol', [
    ('He', HE_OBS, HE_CABS, 2, None, 1e-8), ('Ne', '6-31g', NE_CABS, 4, 1, 3e-8)])
def test_unfitted_intermediates(element, obs, cabs, lmax, frozen, tol):
    mol = gto.M(atom=element, basis=obs, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    z = .15 * 1.7**np.arange(16) if element == 'He' else .12 * 1.5**np.arange(27)
    pt = MP2F12(mf, cabs, even(element, z, lmax), frozen=frozen).run()
    ref = reference_rhf(pt)
    for key, value in ref.items():
        assert abs(total(pt, key) - value) < tol, key
    assert abs(pt.e_f12 - ref['f12']) < tol


def test_v_matrix(water):
    pt = small(water)
    sp = pt.space
    v = sp.v_matrix(1, 0, (.375, .125))
    assert v.shape == (13, 13)
    pairs = {p['pair']: p for p in pt.pairs}
    i, j = 2, 1         # full orbital indices of active orbitals 1 and 0
    singlet, triplet = (v[i, j] + v[j, i]), (v[i, j] - v[j, i])
    assert singlet == pytest.approx(pairs['singlet', 0, 1, 0]['v'], abs=1e-10)
    assert triplet == pytest.approx(pairs['triplet', 0, 1, 0]['v'], abs=1e-10)


def test_approximation_c_from_the_projector(water):
    """The RI part of B from the full projector and term by term."""
    pt = small(water)
    sp = pt.space
    w = sp.pair('f', 2, 0)
    n, o = sp.nobs, sp.nocc[0]
    f, k = sp.fock[0], sp.k[0]
    a, x = slice(o, n), slice(n, None)
    ref = -np.einsum('pq,pr,rq', w, k, w)
    ref -= np.einsum('pm,pr,rm', w[:, :o], f, w[:, :o])
    ref -= np.einsum('pa,pr,ra', w[:n, a], f[:n, :n], w[:n, a])
    ref -= 2 * np.einsum('pa,pc,ca', w[:n, a], f[:n, x], w[x, a])
    ref += np.einsum('mc,mn,nc', w[:o, x], f[:o, :o], w[:o, x])
    ref -= 2 * np.einsum('mc,mp,pc', w[:o, x], f[:o], w[:, x])
    assert _one_electron_b(sp, w, 0, 0, 'C') == pytest.approx(ref, abs=1e-12)
    # D: drop CABS exchange and occupied-virtual/CABS Fock elements
    sp.k[0] = np.pad(k[:n, :n], (0, len(k) - n))
    sp.fock[0] = sp.h[0] - sp.k[0]
    sp.fock[0][:n, n:], sp.fock[0][n:, :n] = f[:n, n:], f[n:, :n]
    d = -np.einsum('pq,pr,rq', w, sp.k[0], w)
    d -= np.einsum('pm,pr,rm', w[:, :o], sp.h[0] - sp.k[0], w[:, :o])
    d -= np.einsum('pa,pr,ra', w[:n, a], f[:n, :n], w[:n, a])
    d -= 2 * np.einsum('pa,pc,ca', w[:n, a], f[:n, x], w[x, a])
    d -= np.einsum('mc,mn,nc', w[:o, x], f[:o, :o], w[:o, x])
    assert _one_electron_b(sp, w, 0, 0, 'D') == pytest.approx(d, abs=1e-12)


@pytest.mark.parametrize('approximation', ['C', 'D'])
def test_uhf_equals_rhf(water, approximation):
    a = small(water, approximation=approximation)
    b = small(scf.addons.convert_to_uhf(water), approximation=approximation)
    for key in ('e_mp2', 'e_f12', 'e_cabs', 'e_tot'):
        assert getattr(b, key) == pytest.approx(getattr(a, key), abs=1e-10)
    # exact exchange of the spins
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='6-31g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
    e = small(mf, approximation=approximation).e_corr
    flip = scf.UHF(gto.M(atom=mol.atom, basis='6-31g', spin=-1, verbose=0))
    flip.mo_coeff, flip.mo_energy, flip.mo_occ = mf.mo_coeff[::-1], mf.mo_energy[::-1], mf.mo_occ[::-1]
    flip.converged, flip.e_tot = True, mf.e_tot
    assert small(flip, approximation=approximation).e_corr == pytest.approx(e, abs=1e-10)


@pytest.mark.parametrize('spin', [0, 2])
def test_occupied_rotation(water, spin):
    """With fixed amplitudes the pair sums of V, X, B and C^2 are traces."""
    if spin:
        mol = gto.M(atom='O 0 0 0; O 0 0 1.2', basis='6-31g', spin=2, verbose=0)
        mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
    else:
        mf = water
    pt = small(mf, frozen=None)
    ref = {k: total(pt, k) for k in 'vxb'}
    sp = pt.space
    rng = np.random.default_rng(3)
    c = [x.copy() for x in np.reshape(mf.mo_coeff, (-1,) + mf.mo_coeff.shape[-2:])]
    for x, n in zip(c, sp.nocc):
        x[:, :n] = x[:, :n] @ np.linalg.qr(rng.normal(size=(n, n)))[0]
    pt.space = F12Space(mf.mol, c, sp.nocc, 0, pt.cabs, pt.auxbasis, pt.geminal)
    old = [p['v'] for p in pt.pairs]
    pt.sum_pairs()
    assert max(abs(p['v'] - v) for p, v in zip(pt.pairs, old)) > 1e-3
    for k in 'vxb':
        assert total(pt, k) == pytest.approx(ref[k], abs=1e-9)


def test_limits_without_geminal(water):
    """No geminal gives RI-MP2 exactly.  A short geminal approaches it."""
    ref = mp.MP2(water, frozen=1).density_fit(auxbasis='cc-pvdz-ri').run().e_corr
    off = small(water, geminal=([1.], [0.]))
    assert off.e_f12 == 0
    assert off.e_corr == pytest.approx(ref, abs=1e-9)
    # f = -exp(-gamma r)/gamma, scaled exactly
    a, d = _f12.stg6(1.)
    e = [small(water, geminal=(a * g * g, d / g)).e_f12 for g in (10., 20., 40.)]
    assert e[0] < e[1] < e[2] < 0
    assert abs(e[2]) < 2e-4
    # a constant is removed by the projector: only the fitting error is left
    flat = small(water, geminal=([1e-9], [1.]))
    assert abs(flat.e_f12) < 1e-5


def test_coupling_and_relaxation(water):
    """The relaxed doubles minimize the Hylleraas functional."""
    on, off = small(water), small(water, coupling=False)
    assert off.e_mp2 == pytest.approx(on.e_mp2, abs=1e-12)
    assert on.e_f12 - off.e_f12 == pytest.approx(total(on, 'coupling'), abs=1e-12)
    sp = on.space
    w = sp.pair('f', 1, 0)
    n, o = sp.nobs, sp.nocc[0]
    q = sp.project(w)
    f = sp.fock[0]
    assert np.allclose(sp.coupling(w), (f @ q + q @ f)[o:n, o:n], atol=1e-12)


def test_cabs_singles(water):
    pt = small(water, cabs='cc-pvtz', auxbasis='cc-pvdz-ri')
    f, o = pt.space.fock[0], pt.space.nocc[0]
    # amplitude equations t F_vv - F_oo t = -F_ov without diagonalization
    t = scipy.linalg.solve_sylvester(-f[:o, :o], f[o:, o:], -f[:o, o:])
    assert pt.e_cabs == pytest.approx(2 * (t * f[:o, o:]).sum(), abs=1e-10)
    assert pt.e_cabs == pytest.approx(cabs_singles(pt.space), abs=1e-14)
    # compare with the SCF energy of the basis that spans the same space
    big = scf.RHF(gto.M(atom=WATER, basis=['unc-6-31g', 'cc-pvtz'], verbose=0))
    big.run(conv_tol=1e-10)
    gain = big.e_tot - water.e_tot
    assert gain < 0 and abs(pt.e_cabs / gain - 1) < .2


@pytest.mark.parametrize('name', ['he', 'ne', 'h2o', 'nh2'])
def test_orca(name):
    data = json.loads(DATA.read_text())
    case = data['cases'][name]
    mol = gto.M(atom=case['atom'], spin=case['spin'], basis=data['basis']['D'], verbose=0)
    mf = (scf.UHF if mol.spin else scf.RHF)(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
    cabs = data['he_cabs']['D'] if name == 'he' else 'cc-pvdz-f12-optri'
    for method, approximation in (('ri', 'C'), ('rid', 'D')):
        pt = MP2F12(mf, cabs, 'cc-pvtz-ri', frozen=case['frozen'], gamma=.9, fit='operator',
                    approximation=approximation).run()
        ref = case['energies']['D'][method]
        assert np.allclose([mf.e_tot, pt.e_mp2, pt.e_f12, pt.e_cabs], ref, rtol=0, atol=1e-8)


def test_input_errors(water):
    ok = dict(cabs='6-31g**', auxbasis='cc-pvdz-ri')
    for bad in (dict(approximation='A'), dict(gamma=-1.), dict(geminal=([1.], [1., 2.]))):
        with pytest.raises(ValueError):
            MP2F12(water, **ok, **bad)
    for bad in (dict(frozen=5), dict(frozen=[0]), dict(fit='plain'), dict(cabs_tol=0),
                dict(cabs=None, decontract=False)):
        with pytest.raises(ValueError):
            MP2F12(water, **dict(ok, **bad)).run()
    mol = water.mol
    for mf in (scf.ROHF(mol), mol.RKS(), scf.RHF(mol).density_fit(), scf.RHF(mol).x2c()):
        with pytest.raises(NotImplementedError):
            MP2F12(mf, **ok).run()
    with pytest.raises(ValueError, match='converge'):
        MP2F12(scf.RHF(mol), **ok).run()
    loose = scf.RHF(mol).run(conv_tol=1e-2, conv_tol_grad=1e-1)
    with pytest.raises(ValueError, match='canonical'):
        MP2F12(loose, **ok).run()


@pytest.mark.parametrize('approximation', ['C', 'D'])
def test_gpu_contractions(water, approximation):
    cupy = pytest.importorskip('cupy')
    try:
        cupy.zeros(1)
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    pytest.importorskip('gpu4pyscf')
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='6-31g', spin=1, verbose=0)
    for mf in (water, scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)):
        a = small(mf, approximation=approximation)
        b = small(mf.to_gpu(), approximation=approximation)
        assert isinstance(b.space.factor('f')[0], cupy.ndarray)
        for key in ('e_mp2', 'e_f12', 'e_cabs'):
            assert getattr(b, key) == pytest.approx(getattr(a, key), abs=1e-11)
