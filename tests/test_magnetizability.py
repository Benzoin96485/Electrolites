"""Magnetizability, spin-rotation and rotational g tensors against finite magnetic fields.

The references are complex SCF calculations in a finite field with their own
integrals and their own XC matrix: either London s functions on several
centers, or an s, p, d basis on one center in a common gauge.
"""
import json

import numpy as np
import pytest
from pyscf import dft, gto, lib, scf
from pyscf.data import nist
from pyscf.dft import numint
from scipy.linalg import eigh
from scipy.special import erf

from benchmarks import magnetizability as orca
from electrolites import magnetizability as mag

CASES = json.loads(orca.DATA.read_text())['cases']
H4 = 'H 0 0 0; H .1 0 .8; H 1.3 .4 .2; H .9 1.2 .7'
H3 = 'H 0 0 0; H .1 0 .9; H 1.3 .4 .2'


def _run(mol, xc=None, grid=(25, 50)):
    if xc is None:
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    else:
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
        mf.grids.atom_grid = grid
        mf.grids.prune = None
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-8, max_cycle=100)
    assert mf.converged
    return mf


def _boys(z):
    """F0 for complex argument."""
    small = abs(z) < 1e-3
    x = np.where(small, 1., z)
    r = np.sqrt(x)
    return np.where(small, 1-z/3+z**2/10-z**3/42+z**4/216, .5*np.sqrt(np.pi)/r*erf(r))


def _london(mol, field, omega=0., surface=None):
    """Closed-form integrals over s functions times exp(-i (B x R).r/2)."""
    centers, exps, coef = [], [], []
    for b in range(mol.nbas):
        assert mol.bas_angular(b) == 0
        e = mol.bas_exp(b)
        for c in mol._libcint_ctr_coeff(b).T:
            row = np.zeros(sum(mol.bas_nprim(k)*mol.bas_nctr(k) for k in range(mol.nbas)))
            n = len(exps)
            exps += list(e)
            centers += [mol.bas_coord(b)]*len(e)
            # libcint's s functions carry sqrt(1/(4 pi))
            row[n:n+len(e)] = c/np.sqrt(4*np.pi)
            coef.append(row)
    c = np.array(coef).T
    x, a = np.array(centers), np.array(exps)
    k = .5*np.cross(field, x)
    p = a[:, None]+a
    kap = k[:, None]-k
    mean = (a[:, None, None]*x[:, None]+a[None, :, None]*x)/p[..., None]
    pre = np.exp(-a[:, None]*a/p*((x[:, None]-x)**2).sum(-1)
                 + 1j*(kap*mean).sum(-1)-(kap**2).sum(-1)/(4*p))
    mean = mean+.5j*kap/p[..., None]
    s = pre*(np.pi/p)**1.5
    d = mean-x
    r2 = 1.5/p+(d**2).sum(-1)
    along = .5*(field@field)/p+(d@field)**2
    t = s*(3*a-2*a**2*r2+.125*((field@field)*r2-along))
    v = 0
    for z, r in zip(mol.atom_charges(), mol.atom_coords()):
        v = v-z*2*np.pi/p*pre*_boys(p*((mean-r)**2).sum(-1))
    q = p[:, :, None, None]+p
    red = p[:, :, None, None]*p/q
    scale = 1.
    if omega:
        scale = np.sqrt(omega**2/(omega**2+red))
    dist = ((mean[:, :, None, None]-mean)**2).sum(-1)
    g = 2*np.pi**2.5/(p[:, :, None, None]*p*np.sqrt(q))*pre[:, :, None, None]*pre
    g = g*scale*_boys(red*scale**2*dist)
    s, h = (c.T @ m @ c for m in (s, t+v))
    g = np.einsum('ijkl,ia,jb,kc,ld->abcd', g, c, c, c, c, optimize=True)
    if surface is not None:
        # Integrate the complex Gaussians against erf(xi*r)/r, or 1/r,
        # directly. Neither libcint nor the SCF's real potential is used.
        points, xi = surface
        dist = ((mean[None]-points[:, None, None, :])**2).sum(-1)
        factor = 1. if xi is None else 1./np.sqrt(1.+p/xi[:, None, None]**2)
        v = -2*np.pi/p*pre*factor*_boys(p*factor**2*dist)
        return s, h, g, c.T @ v @ c
    return s, h, g


def _values(mol, r, field, giao):
    ao = numint.eval_ao(mol, r, deriv=1).astype(complex)
    if giao:
        k = .5*np.cross(field, mag._centers(mol))
        phase = np.exp(-1j*r @ k.T)
        ao[1:] -= 1j*k.T[:, None]*ao[0]
        ao = ao*phase
    return ao


class Field:
    """Complex SCF in a magnetic field with the physical current functional tau - j^2/(2 rho)."""

    def __init__(self, mf, field, giao):
        mol, self.mf = mf.mol, mf
        field = np.asarray(field, float)
        self.xc = getattr(mf, 'xc', 'hf')
        self.kind = numint.NumInt()._xc_type(self.xc)
        w, al, hyb = numint.NumInt().rsh_and_hybrid_coeff(self.xc, spin=mol.spin)
        self.origin = np.zeros(3) if giao else mag._centers(mol)[0]
        self.solvent = getattr(mf, 'with_solvent', None)
        if self.solvent is not None:
            assert giao
            surface = self.solvent.surface
            xyz = surface['grid_coords']
            xi = None if hasattr(self.solvent, '_check_point') else surface['charge_exp']
            r = np.linalg.norm(xyz[:, None]-mol.atom_coords(), axis=-1)
            self.vn = ((1. if xi is None else erf(xi[:, None]*r))/r) @ mol.atom_charges()
            # Use the same cavity operator, recomputing the reaction field
            # from the complex density at *every* magnetic SCF iteration.
            data = self.solvent._intermediates
            self.solvent_kernel = np.linalg.solve(data['K'], data['R'])
        if giao:
            if self.solvent is None:
                self.s, self.h, self.g = _london(mol, field)
            else:
                self.s, self.h, self.g, self.ve = _london(mol, field, surface=(xyz, xi))
            self.gk = hyb*self.g
            if w:
                self.gk = self.gk+(al-hyb)*_london(mol, field, w)[2]
        else:
            with mol.with_common_orig(self.origin):
                self.h = (scf.hf.get_hcore(mol)
                          - .5j*np.einsum('x,xij->ij', field, mol.intor('int1e_cg_irxp', 3)))
                rr = mol.intor('int1e_rr', 9).reshape(3, 3, mol.nao, mol.nao)
            self.h = self.h+.125*(field @ field*np.einsum('xxij->ij', rr)
                                  - np.einsum('x,y,xyij->ij', field, field, rr))
            self.s, self.g = mol.intor('int1e_ovlp'), mol.intor('int2e')
            self.gk = hyb*self.g
            if w:
                with mol.with_range_coulomb(w):
                    self.gk = self.gk+(al-hyb)*mol.intor('int2e')
        self.field = field
        if self.kind != 'HF':
            self.ao = _values(mol, mf.grids.coords, field, giao)
            self.w = mf.grids.weights
        dm = mf.make_rdm1()
        self.nocc = mol.nelec
        self.kernel(np.array([dm/2, dm/2] if dm.ndim == 2 else dm).astype(complex))

    def density(self, ao, d):
        """rho, grad(rho), tau and the canonical current."""
        x = np.einsum('xpi,ij->xpj', ao, d)
        rho = np.einsum('pj,pj->p', x[0], ao[0].conj()).real
        z = np.einsum('xpj,pj->xp', x[1:], ao[0].conj())
        tau = .5*np.einsum('xpj,xpj->p', x[1:], ao[1:].conj()).real
        return rho, 2*z.real, tau, z.imag

    def fxc(self, dm):
        parts = [self.density(self.ao, d) for d in dm]
        rho = np.array([np.vstack((n[None], g, (t-.5*(j**2).sum(0)/np.maximum(n, 1e-20))[None]))
                        for n, g, t, j in parts])
        nvar = dict(LDA=1, GGA=4, MGGA=5)[self.kind]
        e, v = numint.NumInt().eval_xc_eff(self.xc, rho[:, :nvar] if nvar > 1 else rho[:, 0],
                                           deriv=1, xctype=self.kind, spin=1)[:2]
        energy = (e*rho[:, 0].sum(0)) @ self.w
        out = []
        ao = self.ao
        for (n, g, t, j), u in zip(parts, v.reshape(2, nvar, -1)*self.w):
            left = .5*u[0, :, None]*ao[0]
            if nvar > 1:
                left = left+np.einsum('xp,xpi->pi', u[1:4], ao[1:])
            if nvar == 5:
                good = n > 1e-11
                y = np.where(good, u[4]/np.maximum(n, 1e-20), 0)
                left = left+.25*(y*(j**2).sum(0)/np.maximum(n, 1e-20))[:, None]*ao[0]
            f = left.conj().T @ ao[0]
            if nvar == 5:
                # -j.dj/rho with j = Im(phi* grad phi)
                f = f+.5j*np.einsum('pi,xp,xpj->ij', ao[0].conj(), y*j, ao[1:], optimize=True)
                f = f+.25*np.einsum('xpi,p,xpj->ij', ao[1:].conj(), u[4], ao[1:], optimize=True)
            out.append(f+f.conj().T)
        return energy, np.array(out)

    def kernel(self, dm):
        diis = lib.diis.DIIS()
        diis.space = 10
        ev, x = np.linalg.eigh(self.s)
        x = x/np.sqrt(ev)
        for _ in range(150):
            j = np.einsum('ijkl,lk->ij', self.g, dm.sum(0))
            k = np.einsum('ijkl,sjk->sil', self.gk, dm)
            f = self.h+j-k
            e = np.einsum('sij,sji->', self.h+.5*j-.5*k, dm)
            if self.solvent is not None:
                v = self.vn+np.einsum('pij,ji->p', self.ve, dm.sum(axis=0)).real
                self.q = self.solvent_kernel @ v
                f += np.einsum('p,pij->ij', self.q, self.ve)
                e += .5*v @ self.q
            if self.kind != 'HF':
                exc, v = self.fxc(dm)
                e, f = e+exc, f+v
            err = np.array([x.conj().T @ (a @ d @ self.s-self.s @ d @ a) @ x
                            for a, d in zip(f, dm)])
            self.e, self.dm = e.real, dm
            if abs(err).max() < 1e-9:
                return
            f = diis.update(f, xerr=err)
            c = [eigh(a, self.s)[1][:, :n] for a, n in zip(f, self.nocc)]
            dm = np.array([a @ a.conj().T for a in c])
        raise AssertionError('complex SCF did not converge')

    def moment(self, i, giao, physical=False):
        """Integral of r x j / r^3 about nucleus i, with j in the gauge of that nucleus."""
        mf = self.mf
        grid = dft.gen_grid.Grids(mf.mol)
        grid.atom_grid, grid.prune = (75, 302), None
        grid.build()
        r = grid.coords
        rho, _, _, j = self.density(_values(mf.mol, r, self.field, giao), self.dm.sum(0))
        x = mf.mol.atom_coord(i)
        offset = r if physical else x[None]
        j = j+.5*rho*np.cross(self.field, offset-self.origin).T
        r = r-x
        return (grid.weights/np.linalg.norm(r, axis=1)**3) @ np.cross(r, j.T)


def _curvature(mf, giao, n, steps=(.01, .005)):
    e0 = Field(mf, np.zeros(3), giao).e
    assert abs(e0-mf.e_tot+mf.energy_nuc()) < 2e-8
    a, b = (2*(Field(mf, h*n, giao).e-e0)/h**2 for h in steps)
    return a, (4*b-a)/3


N = np.array([.48, -.6, .64])


@pytest.mark.parametrize('xc, spin', [
    ('tpssh', 0), ('camb3lyp', 0), (None, 1), ('lda,vwn', 1), ('tpss', 1)])
def test_london_finite_field(xc, spin):
    mol = gto.M(atom=H3 if spin else H4, basis='6-31g', spin=spin, verbose=0)
    mf = _run(mol, xc)
    r = mag.magnetizability(mf)
    coarse, fine = _curvature(mf, True, N)
    # The grid is the same on both sides, so a coarse one is sufficient.
    assert abs(N @ r['total'] @ N+coarse) < 5e-3
    assert abs(N @ r['total'] @ N+fine) < 3e-6
    assert abs(r['response']).max() > .05


@pytest.mark.parametrize('xc, spin, point, surface', [
    (None, 0, False, 'ISWIG'), (None, 1, True, 'ISWIG'),
    ('tpss', 1, False, 'SWIG'), ('camb3lyp', 0, True, 'ISWIG')])
def test_pcm_finite_field(xc, spin, point, surface):
    from electrolites import td_point_potential

    mol = gto.M(atom=H3 if spin else H4, basis='6-31g', spin=spin, verbose=0)
    base = _run(mol, xc)
    kw = dict(eps=12., lebedev_order=9, surface_discretization_method=surface)
    if point:
        mf = td_point_potential.attach(base, **kw)
    else:
        mf = base.PCM()
        mf.with_solvent.set(**kw)
    mf.run(base.make_rdm1(), conv_tol=1e-13, conv_tol_grad=1e-8, max_cycle=150)
    assert mf.converged
    q = mf.with_solvent._intermediates['q_sym'].copy()
    m = mag.magnetizability(mf)
    np.testing.assert_array_equal(mf.with_solvent._intermediates['q_sym'], q)
    zero = Field(mf, np.zeros(3), True)
    np.testing.assert_allclose(zero.q, q, atol=1.e-8, rtol=0.)
    plus, minus = [Field(mf, h*N, True) for h in (.01, -.01)]
    np.testing.assert_allclose(plus.q, minus.q, atol=1.e-10, rtol=0.)
    assert np.max(abs(plus.q-zero.q)) > 1.e-10
    coarse, fine = _curvature(mf, True, N)
    error = abs(N @ m['total'] @ N+fine)
    assert error < 3.e-6
    assert error < abs(N @ m['total'] @ N+coarse)
    # Keeping just the PCM orbitals without the potential derivatives fails.
    bare = mag.magnetizability(mf.undo_solvent())
    assert abs(N @ bare['total'] @ N+fine) > 1.e-5



@pytest.mark.parametrize('point, spin, xc', [
    (False, 0, None), (True, 1, None), (False, 1, 'tpss'), (True, 0, 'camb3lyp')])
def test_pcm_shielding_by_physical_current(point, spin, xc):
    """At each field solve for all charges, then integrate the total current."""
    from electrolites import nmr, td_point_potential

    mol = gto.M(atom=H3 if spin else H4, basis='6-31g', spin=spin, verbose=0)
    base = _run(mol, xc)
    kw = dict(eps=35., lebedev_order=9)
    if point:
        mf = td_point_potential.attach(base, **kw)
    else:
        mf = base.PCM()
        mf.with_solvent.set(**kw)
    mf.run(base.make_rdm1(), conv_tol=1.e-13, conv_tol_grad=1.e-8)
    assert mf.converged
    h = .002
    ref = []
    for b in np.eye(3):
        f = Field(mf, h*b, True)
        ref.append(f.moment(0, True, physical=True)*nmr.PPM/h)
    tensor = nmr.shielding(mf, atoms=[0])['total'][0]
    np.testing.assert_allclose(tensor, ref, atol=2.e-3, rtol=0.)
    assert abs(tensor-tensor.T).max() > .01


def _one_center(spin=0):
    """Low-symmetry H3O+ (or its cation radical) with all functions on oxygen."""
    mol = gto.M(atom='O .2 -.1 .3; H .7 .5 .4; H -.5 .3 .9; H .1 -1.1 .6', basis='6-31g*',
                charge=1+spin, spin=spin, verbose=0)
    mol._bas = mol._bas[mol._bas[:, 0] == 0]
    return mol


@pytest.mark.parametrize('xc, spin', [('pbe0', 0), ('tpss', 0), ('wb97x', 0), ('m06l', 1)])
def test_one_center_finite_field(xc, spin):
    """p and d functions: London orbitals on one center equal a common gauge there."""
    mf = _run(_one_center(spin), xc)
    r = mag.magnetizability(mf)
    _, fine = _curvature(mf, False, N)
    assert abs(N @ r['total'] @ N+fine) < 3e-6
    assert N @ r['response'] @ N > .02


@pytest.mark.parametrize('case, xc', [('one', 'tpss'), ('london', 'pbe0')])
def test_spin_rotation_index_order(case, xc):
    """The induced current in a finite field gives (moment, field), then field -> -2 omega."""
    giao = case == 'london'
    mol = gto.M(atom=H4, basis='6-31g', verbose=0) if giao else _one_center()
    mf = _run(mol, xc)
    mass = np.arange(2., 2+mol.natm)
    r = mag.spin_rotation(mf, mass=mass, g_factors={0: 1.3, 1: -.4})
    inverse = mag._inertia(mol, mass)[2]
    h = .004
    t = np.zeros((2, 3, 3))
    for b in range(3):
        f = Field(mf, h*np.eye(3)[b], giao)
        # time reversal: the current is odd in the field
        t[:, :, b] = [f.moment(i, giao)/h for i in (0, 1)]
    g = np.array([1.3, -.4])/(2*mag.PROTON_MASS)*nist.ALPHA**2*mag.AU2KHZ
    ref = np.array([-2*x*(m @ inverse) for x, m in zip(g, t)])
    swapped = np.array([-2*x*(m.T @ inverse) for x, m in zip(g, t)])
    assert abs(r['electronic'][:2]-ref).max() < 2e-4*abs(ref).max()
    assert abs(ref-swapped).max() > .02*abs(ref).max()


HOOH = 'O 0 0 -.725; O 0 0 .725; H .96 0 -.9; H -.33 .9 .9'


def test_origin_and_rotation():
    """Totals follow a rigid motion of the molecule. HF exchange exercises both 2e terms."""
    mol = gto.M(atom=HOOH, basis='6-31g', verbose=0)
    a = _run(mol)
    c, s = np.cos(.7), np.sin(.7)
    u = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ [[1, 0, 0], [0, .6, -.8], [0, .8, .6]]
    moved = mol.set_geom_(mol.atom_coords() @ u.T+[1.4, -2.3, .8], unit='Bohr', inplace=False)
    b = _run(moved)
    x, y = mag.magnetizability(a), mag.magnetizability(b)
    for k in ('total', 'diamagnetic', 'paramagnetic'):
        np.testing.assert_allclose(y[k], u @ x[k] @ u.T, atol=2e-7)
    # the default origin is the center of mass. Another one changes only the partition
    z = mag.magnetizability(a, origin=[0, 0, 5.])
    np.testing.assert_allclose(z['total'], x['total'], atol=1e-9)
    assert abs(z['diamagnetic']-x['diamagnetic']).max() > 10
    p, q = mag.spin_rotation(a), mag.spin_rotation(b)
    for k in ('total', 'shielding'):
        np.testing.assert_allclose(q[k], u @ p[k] @ u.T, atol=2e-5)
    np.testing.assert_allclose(q['rotational_constants'], p['rotational_constants'], rtol=1e-9)
    p, q = mag.rotational_g(a), mag.rotational_g(b)
    np.testing.assert_allclose(q['total'], u @ p['total'] @ u.T, atol=1e-6)
    np.testing.assert_allclose(p['magnetizability'], x['total'], atol=1e-9)


def test_linear_molecule():
    """Axial fields induce no paramagnetic current. The other values are near experiment.

    Molecular beam values for HF: 307.65 and -71.10 kHz, g = 0.7417.
    """
    mol = gto.M(atom='F 0 0 0; H 0 0 .9169', basis='aug-cc-pvdz', verbose=0)
    mf = _run(mol)
    m, s, g = mag.magnetizability(mf), mag.spin_rotation(mf), mag.rotational_g(mf)
    assert abs(m['paramagnetic'][2]).max() < 1e-9
    assert m['paramagnetic'][0, 0] > 0
    assert abs(s['total'][:, 2]).max() < 1e-9 and np.isinf(s['rotational_constants'][0])
    np.testing.assert_allclose(s['total'][:, 0, 0], [307.65, -71.10], rtol=.12)
    np.testing.assert_allclose(g['total'][0, 0], .7417, rtol=.06)
    assert s['isotopes'] == [19, 1]
    # B0 of HF is 616 GHz, and Be in this geometry is 628 GHz
    np.testing.assert_allclose(s['rotational_constants'][1:], 628e3, rtol=2e-3)


def test_atom():
    """A spherical atom has only the Langevin term and no rotation."""
    mf = _run(gto.M(atom='Ne .3 .1 -.4', basis='6-31g', verbose=0))
    m = mag.magnetizability(mf)
    np.testing.assert_allclose(m['total'], m['diamagnetic'], atol=1e-9)
    with pytest.raises(ValueError, match='atom'):
        mag.rotational_g(mf)


@pytest.mark.parametrize('name', ['h2o2_hf', 'ho2_pbe0'])
def test_orca(name):
    row = CASES[name]
    mf = orca.driver(row)
    if hasattr(mf, 'xc'):
        mf.grids.level = 3
    r = orca.compare(row, mf.run(conv_tol=1e-12, conv_tol_grad=1e-7))
    assert r['magnetizability'] < (2e-6 if name == 'h2o2_hf' else 1e-4)
    if name == 'h2o2_hf':
        assert r['shielding'] < 3e-3 and r['nuclear'] < 1e-3
        assert r['electronic_isotropic'] < 2e-3
        # ORCA contracts the other index of the shielding
        assert r['electronic_swapped'] < 2e-3 < 1 < r['electronic']


def test_rejects():
    mol = gto.M(atom='H 0 0 0; F 0 0 .9', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    with pytest.raises(ValueError, match='converge'):
        mag.magnetizability(mf)
    mf.run()
    for kw in (dict(mass=[1.]), dict(mass=[-1., 2.]), dict(atoms=[2]), dict(g_factors={'O': 1.})):
        with pytest.raises(ValueError):
            mag.spin_rotation(mf, **kw)
    with pytest.raises(ValueError, match='origin'):
        mag.magnetizability(mf, origin=[0, 0])
    for bad in (scf.RHF(mol).density_fit(), dft.RKS(mol, xc='wb97x-v'),
                scf.RHF(mol).x2c()):
        bad.max_cycle = 1
        bad.kernel()
        bad.converged = True
        with pytest.raises(NotImplementedError):
            mag.magnetizability(bad)
    ecp = scf.RHF(gto.M(atom='I 0 0 0; H 0 0 1.6', basis='lanl2dz', ecp='lanl2dz', verbose=0))
    ecp.converged = True
    with pytest.raises(NotImplementedError):
        mag.magnetizability(ecp)
