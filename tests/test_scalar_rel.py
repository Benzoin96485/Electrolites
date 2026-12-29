"""DKH2, ZORA and sfX2C1e core Hamiltonians, finite nuclei and picture change against
exact Dirac energies, PySCF, finite differences and ORCA 7."""
import json

import numpy as np
import pytest
import scipy.linalg
from pyscf import dft, gto, lib, scf
from pyscf.scf.atom_ks import AtomSphericAverageRKS
from pyscf.x2c.sfx2c1e import SpinFreeX2CHelper

from benchmarks import dkh_zora, zora_model
from electrolites import _zora_density
from electrolites.scalar_rel import (ScalarHelper, _Transformer, _model_potential, _smeared,
                                     contact_density, scalar_relativistic)

C = lib.param.LIGHT_SPEED
GAUSS = gto.mole.dyall_nuc_mod


def ion(z, nucmod=None):
    shells = [[0, (.02 * z**2 * 2.**k, 1.)] for k in range(23)]
    return gto.M(atom=[[z, (0, 0, 0)]], basis=shells, charge=z - 1, spin=1, verbose=0,
                 nucmod=nucmod or {})


def ground(mol, method, **kwargs):
    h = ScalarHelper(mol, method, **kwargs).get_hcore()
    return scipy.linalg.eigh(h, mol.intor('int1e_ovlp'), eigvals_only=True)[0]


def dirac(z):
    return C**2 * (np.sqrt(1 - (z / C)**2) - 1)


def hcl(z=2.4, nucmod=None, rotate=None):
    xyz = np.array([[0, 0, 0], [0, .3, z]])
    if rotate is not None:
        xyz = xyz @ rotate.T + [.3, -.2, .5]
    basis = {'Cl': gto.uncontract(gto.load('3-21g', 'Cl')), 'H': '3-21g'}
    return gto.M(atom=list(zip(('Cl', 'H'), xyz)), unit='Bohr', basis=basis, verbose=0,
                 nucmod=nucmod or {})


def solve(mol, method, mf=scf.RHF, external=None, tol=(1e-13, 1e-8), **kwargs):
    mf = scalar_relativistic(mf(mol), method, **kwargs)
    mf.with_x2c.external = external
    mf.conv_tol, mf.conv_tol_grad = tol
    mf.kernel()
    assert mf.converged
    return mf


def test_hydrogen_like_dirac():
    # s states have no spin-orbit coupling: spin-free and full Dirac energies agree
    error = {}
    for z in (10, 20, 40):
        mol = ion(z)
        tol = 1e-6 * (z / 10)**4
        assert abs(ground(mol, 'x2c') - dirac(z)) < tol
        ref = SpinFreeX2CHelper(mol).get_hcore()
        assert abs(scipy.linalg.eigh(ref, mol.intor('int1e_ovlp'), eigvals_only=True)[0]
                   - ground(mol, 'x2c')) < 1e-7
        error[z] = ground(mol, 'dkh2') - ground(mol, 'x2c')
        assert abs(error[z]) < .05 * abs(ground(mol, 'dkh1') - dirac(z))
        # ZORA energies of an ion follow from the Dirac ones exactly
        exact = 2 * C**2 * dirac(z) / (2 * C**2 + dirac(z))
        zora = ground(mol, 'zora', potential='nuclear', grid=(500, 50))
        assert abs(zora - exact) < 1.5 * tol
    # the leading DKH2 error is of third order in V: about Z^6 / c^4
    slope = np.log2([error[20] / error[10], error[40] / error[20]])
    assert (abs(slope - 6) < .5).all()


def test_nonrelativistic_limit():
    mol = ion(20)
    e = ground(mol, 'nr')
    shift = {m: [ground(mol, m, light_speed=C * f) - e for f in (16, 32)]
             for m in ('dkh1', 'dkh2', 'x2c')}
    for a, b in shift.values():
        assert abs(a / b - 4) < .1
    np.testing.assert_allclose(shift['dkh2'], shift['x2c'], rtol=1e-4)
    assert abs(shift['x2c'][1] + 20**4 / 8 / (32 * C)**2) < 1e-5


def test_full_metric_keeps_nonrelativistic_terms():
    # A complete, nearly dependent set of primitives. In the c -> infinity
    # limit H, the field derivative and the nuclear derivative have known
    # values even when the kinetic and potential matrices do not commute.
    rng = np.random.default_rng(55)

    def rotation():
        return np.linalg.qr(rng.normal(size=(7, 7)))[0]

    lmat = rotation() @ np.diag([3e-5, .003, .1, .3, .7, 1., 1.]) @ rotation()

    def symmetric(vals):
        u = rotation() @ lmat
        return u.T @ np.diag(vals) @ u

    s = lmat.T @ lmat
    t = symmetric([7., 8., 1., 4., 5., 3., 2.])
    v, w, ds, dt, dv, dw = (symmetric(a) for a in rng.normal(size=(6, 7)))
    tr = _Transformer(np, 'dkh2', 1.e11, s, t, v, w)
    assert tr.full
    np.testing.assert_allclose(tr.binv @ tr.b, np.eye(7), atol=2.e-11, rtol=0)
    np.testing.assert_allclose(tr.h0, t+v, atol=2.e-14, rtol=0)
    np.testing.assert_allclose(tr.deriv(dv[None], dw[None])[0], dv, atol=2.e-14, rtol=0)
    dh = tr.deriv(dv[None], dw[None], ds[None], dt[None])
    np.testing.assert_allclose(dh[0], dt+dv, atol=2.e-14, rtol=0)


@pytest.mark.parametrize('method', ['dkh1', 'dkh2', 'x2c'])
def test_reduced_metric_still_projects_the_bare_operator(method):
    s = np.diag([1.2, 1.e-12, 1.8])
    t = np.diag([2., 4., 3.])
    v = np.array([[-1., .1, -.2], [.1, -3., .5], [-.2, .5, -.4]])
    w = t @ v @ t
    keep = np.eye(3)[:, [0, 2]]
    large = _Transformer(np, method, C, s, t, v, w)
    small = _Transformer(np, method, C, *(keep.T @ m @ keep for m in (s, t, v, w)))
    assert not large.full and small.full
    np.testing.assert_allclose(large.h0, keep @ small.h0 @ keep.T, atol=2.e-11, rtol=0)
    dv, dw = np.stack((w, t)), np.stack((t, v))
    op = small.deriv(keep.T @ dv @ keep, keep.T @ dw @ keep)
    np.testing.assert_allclose(large.deriv(dv, dw), keep @ op @ keep.T, atol=2.e-11, rtol=0)
    with pytest.raises(ValueError, match='independent'):
        large.deriv(dv, dw, dv, dw)


def test_x2c_and_finite_nucleus_match_pyscf():
    for nucmod in (None, GAUSS):
        mol = hcl(nucmod=nucmod)
        assert abs(ScalarHelper(mol, 'x2c').get_hcore()
                   - SpinFreeX2CHelper(mol).get_hcore()).max() < 1e-8
        assert abs(ScalarHelper(mol, 'nr').get_hcore()
                   - scf.hf.get_hcore(mol)).max() < 1e-10
    # a shrinking nucleus approaches the point nucleus from above
    shift = [ground(ion(40, lambda z, prop, s=s: GAUSS(z) * s), 'dkh2')
             - ground(ion(40), 'dkh2') for s in (1, 16, 256)]
    assert shift[0] > 4 * shift[1] > 16 * shift[2] > 0


def test_zora_potential_and_grid():
    mol = hcl(nucmod=GAUSS)
    grids = dft.gen_grid.Grids(mol)
    grids.atom_grid, grids.prune = (200, 434), None
    grids.build()
    ao = mol.eval_gto('GTOval', grids.coords)
    v = _model_potential(mol, grids.coords, range(2), 'sap')
    basis = {a: np.asarray(gto.load('sapgrasplarge', a)[0][1:], float) for a in ('Cl', 'H')}
    ref = mol.intor('int1e_nuc') + scf.hf.make_sap(mol, basis)
    assert abs(ao.T @ (ao * (v * grids.weights)[:, None]) - ref).max() < 1e-5
    for potential in ('sap', 'model'):
        h = [ScalarHelper(mol, 'zora', potential, grid=g).get_hcore()
             for g in ((300, 302), (400, 434))]
        assert abs(h[0] - h[1]).max() < 1e-7
    with pytest.raises(ValueError, match='does not integrate'):
        ScalarHelper(mol, 'zora', grid=(20, 50)).get_hcore()


def test_zora_model_density():
    """The stored fits, the radial atom against PySCF, and the neutral far field."""
    for z in (1, 17, 47):
        atom = _zora_density.RadialAtom(z).run()
        a, q, error = _zora_density.fit(atom)
        stored = _zora_density.table()[z]
        np.testing.assert_allclose(a, stored[0])
        np.testing.assert_allclose(q, stored[1], atol=1e-6)
        assert error < 1e-6 and abs(q.sum() - z) < 1e-8 and a.min() == .1
        # the fit and the density itself give the same potential
        r = atom.r[(atom.r > 1e-4) & (atom.r < 8)]
        ref = np.interp(r, atom.r, atom.coulomb)
        assert abs(_smeared(r, q, a, False) - ref).max() < 2e-4 * ref.max()
    assert sorted(_zora_density.table()) == list(range(1, 104))
    # nonrelativistic limit against PySCF: open p shell, GGA, fractional occupations
    atom = _zora_density.RadialAtom(17, light_speed=1e7, ratio=2.2, smallest=.04)
    shells = [[k, [.04 * 2.2**i, 1.]] for k, s in enumerate(atom.shells) for i in range(len(s[1]))]
    ref = AtomSphericAverageRKS(gto.M(atom='Cl', basis=shells, spin=1, verbose=0), xc='b88,p86')
    ref.grids.atom_grid, ref.conv_tol = (300, 50), 1e-10
    assert abs(atom.run().energy - ref.kernel()) < 2e-6
    mol = gto.M(atom='Cl 0 0 0; H 0 0 2.4', unit='B', basis='sto-3g', verbose=0)
    v = _model_potential(mol, np.array([[0, 0, 40.], [0, 9., 2.]]), range(2), 'model')
    assert abs(v[0]) < 1e-9 and 0 > v[1] > -.05


def test_zora_model_potential():
    """Self-consistent ZORA atoms within 1 mEh, as in the article, and size consistency."""
    class Fixed(_zora_density.RadialAtom):
        def screening(self, rho, coulomb):
            a, q = _zora_density.table()[self.z]
            density = (q * (a / np.pi)**1.5) @ np.exp(-a[:, None] * self.r**2)
            return super().screening(density.clip(0), _smeared(self.r, q, a, False))
    for z in (18, 36, 79):
        assert abs(Fixed(z).run().energy - _zora_density.RadialAtom(z).run().energy) < 1e-3
    atoms = [solve(gto.M(atom=[['Ne', (0, 0, k * 60.)] for k in range(n)], unit='B',
                         basis='3-21g', verbose=0), 'zora', potential=p).e_tot
             for p in ('model', 'nuclear') for n in (1, 2)]
    assert abs(atoms[1] - 2 * atoms[0]) < 1e-8 < 1e-5 < abs(atoms[3] - 2 * atoms[2])


@pytest.mark.parametrize('method,one_centre', [('dkh2', False), ('x2c', False),
                                               ('dkh2', True), ('x2c', True)])
def test_properties_are_energy_derivatives(method, one_centre):
    mol = hcl(nucmod=GAUSS)
    kw = dict(one_centre=one_centre)
    mf = solve(mol, method, **kw)
    r, prp = (m[2] for m in mf.with_x2c.dipole_operator())
    nuc = mol.atom_charges() @ mol.atom_coords()[:, 2]
    dip = mf.dip_moment(unit='au', verbose=0)[2] - nuc
    efg = mf.with_x2c.field_gradient(mf.make_rdm1(), [0])[0]
    v, w = (m[8] for m in mf.with_x2c.field_gradient_operator(0))
    for a, b, ref, steps in ((r, prp, -dip, (2e-3, 1e-3)), (v, w, efg[2, 2], (2e-6, 1e-6))):
        for x in steps:
            e = [solve(mol, method, external=(s * x * a, s * x * b), **kw).e_tot
                 for s in (1, -1, 2, -2)]
            fd = (8 * (e[0] - e[1]) - e[2] + e[3]) / (12 * x)
            assert abs(fd - ref) < 1e-6 * max(abs(ref), 1)
    # contact density: dE/d<r^2> = 2 pi Z rho / 3 of the chlorine nucleus
    rho = contact_density(mf, [0])[0]
    for x in (4e-2, 2e-2):
        e, r2 = [], []
        for s in (1, -1):
            zeta = GAUSS(17) * (1 + s * x)
            r2.append(1.5 / zeta)
            e.append(solve(hcl(nucmod={'Cl': lambda z, prop, zeta=zeta: zeta, 'H': GAUSS}),
                           method, **kw).e_tot)
        ref = (e[0] - e[1]) / (r2[0] - r2[1]) / (2 * np.pi * 17 / 3)
        assert abs(rho / ref - 1) < 2 * x**2


def test_picture_change_size():
    mf = solve(hcl(), 'dkh2')
    bare = contact_density(mf, [0], picture_change=False)[0]
    x2c = solve(hcl(), 'x2c')
    assert bare / contact_density(mf, [0])[0] > 1.02
    np.testing.assert_allclose(contact_density(mf, [0]), contact_density(x2c, [0]), rtol=5e-3)
    np.testing.assert_allclose(mf.dip_moment(verbose=0), x2c.dip_moment(verbose=0), atol=1e-4)


@pytest.mark.parametrize('method,nucmod,kwargs', [
    ('nr', GAUSS, {}), ('dkh2', None, {}), ('dkh2', GAUSS, {}), ('x2c', GAUSS, {}),
    ('dkh2', None, dict(one_centre=True)), ('zora', None, dict(one_centre=True)),
    ('zora', GAUSS, dict(grid=(150, 194))), ('zora', None, dict(potential='sap', grid=(150, 194)))])
def test_gradient(method, nucmod, kwargs):
    g = solve(hcl(nucmod=nucmod), method, **kwargs).Gradients().kernel()
    assert abs(g.sum(0)).max() < 1e-9
    for x in (1e-2, 5e-3):
        e = [solve(hcl(2.4 + s * x, nucmod), method, **kwargs).e_tot for s in (1, -1, 2, -2)]
        assert abs((8 * (e[0] - e[1]) - e[2] + e[3]) / (12 * x) - g[1, 2]) < 1e-7


def test_gradient_matches_pyscf_x2c():
    ref = scf.RHF(hcl()).x2c()
    ref.conv_tol, ref.conv_tol_grad = 1e-13, 1e-8
    ref.kernel()
    g = solve(hcl(), 'x2c').Gradients().kernel()
    assert abs(g - ref.Gradients().kernel()).max() < 1e-7


def test_one_centre():
    atom = gto.M(atom='Ar', basis='6-31g', verbose=0)
    for method in ('dkh2', 'x2c', 'zora'):
        h = [ScalarHelper(atom, method, one_centre=o).get_hcore() for o in (0, 1)]
        assert abs(h[0] - h[1]).max() < 1e-8
    q = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    q *= np.sign(np.linalg.det(q))
    for method in ('dkh2', 'zora'):
        e = [solve(hcl(rotate=r), method, one_centre=True).e_tot for r in (None, q)]
        assert abs(e[0] - e[1]) < 2e-8
        assert 1e-8 < abs(e[0] - solve(hcl(), method).e_tot) < 5e-3


def test_mean_fields():
    mol = gto.M(atom='S 0 0 0; H 0 0 1.35', basis='6-31g', spin=1, verbose=0)
    uhf, ghf = (solve(mol, 'dkh2', mf=k).e_tot for k in (scf.UHF, scf.GHF))
    assert abs(uhf - ghf) < 1e-8 and solve(mol, 'dkh2', mf=scf.ROHF).e_tot > uhf
    ks = scalar_relativistic(dft.UKS(mol, xc='pbe0'), 'zora')
    ks.kernel()
    assert ks.converged and 'ScalarRel' in type(ks).__name__
    df = solve(mol, 'dkh2', mf=lambda m: scf.UHF(m).density_fit())
    assert abs(df.e_tot - uhf) < 1e-3
    assert abs(df.undo_x2c().get_hcore() - scf.hf.get_hcore(mol)).max() < 1e-10


def test_rejected_input():
    mol = gto.M(atom='Ne', basis='6-31g', verbose=0)
    mf = scf.RHF(mol)
    for kw, text in ((dict(method='dkh3'), 'method must'), (dict(potential='sap'), 'ZORA only'),
                     (dict(method='zora', potential='xalpha'), 'must be')):
        with pytest.raises(ValueError, match=text):
            scalar_relativistic(mf, **kw)
    with pytest.raises(ValueError, match='already has'):
        scalar_relativistic(mf.x2c())
    with pytest.raises(ValueError, match='already has'):
        scalar_relativistic(mf).x2c()
    ecp = gto.M(atom='Kr', basis='lanl2dz', ecp='lanl2dz', verbose=0)
    with pytest.raises(ValueError, match='all electrons'):
        scalar_relativistic(scf.RHF(ecp))
    with pytest.raises(NotImplementedError):
        scalar_relativistic(mf).Hessian()
    zora = scalar_relativistic(mf, 'zora').run()
    with pytest.raises(NotImplementedError, match='picture-change'):
        contact_density(zora)


def test_orca():
    ref = json.loads(dkh_zora.DATA.read_text())['results']['hbr_con']['dkh2']
    ours = dkh_zora.values(dkh_zora.solve('hbr_con', 'dkh2'))
    for key, tol in (('energy', 1e-8), ('dipole', 2e-6), ('efg', 5e-5), ('rho', 1e-3)):
        assert abs(ours[key] - ref[key]) < tol


def test_orca_zora_model():
    """ORCA has its own densities: close in the Coulomb part, other exchange potential."""
    ref = json.loads(zora_model.DATA.read_text())['results']

    def energy(xc, relativistic=True):
        with zora_model.model(xc, relativistic):
            return zora_model.run(scf.RHF(zora_model.molecule('Ar')), potential='model').e_tot
    assert abs(energy(None) - ref['Coulomb rhoDKH']['Ar']['energy']) < 4e-5
    assert abs(energy(None, False) - ref['Coulomb rhoHF']['Ar']['energy']) < 1e-4
    difference = energy('lda,vwn') - ref['rhoDKH']['Ar']['energy']
    assert .02 < difference < .03
    assert abs(energy(f'{zora_model.X_ORCA}*lda,vwn') - ref['rhoDKH']['Ar']['energy']) < 4e-5


def test_gpu():
    cp = pytest.importorskip('cupy')
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    from gpu4pyscf import dft as gdft
    from gpu4pyscf import scf as gscf
    from electrolites import efg_hfc
    for nucmod in (None, GAUSS):
        mol = hcl(nucmod=nucmod)
        for method, kw in (('nr', {}), ('dkh2', {}), ('x2c', {}), ('zora', dict(one_centre=True)),
                           ('zora', dict(grid=(150, 194)))):
            cpu, gpu = (solve(mol, method, mf=k, **kw) for k in (scf.RHF, gscf.RHF))
            assert abs(cpu.e_tot - gpu.e_tot) < 1e-8
            assert abs(cpu.Gradients().kernel() - gpu.Gradients().kernel()).max() < 1e-6
            if method != 'zora':
                assert abs(cpu.dip_moment(verbose=0) - gpu.dip_moment(verbose=0)).max() < 1e-6
                np.testing.assert_allclose(contact_density(gpu), contact_density(cpu), rtol=1e-8)
                np.testing.assert_allclose(efg_hfc.efg(gpu)[0]['V'], efg_hfc.efg(cpu)[0]['V'],
                                           atol=1e-5)
    mol = gto.M(atom='S 0 0 0; H 0 0 1.35', basis='6-31g', spin=1, verbose=0)
    for cpu, gpu in ((scf.UHF, gscf.UHF), (scf.ROHF, gscf.ROHF), (scf.GHF, gscf.GHF),
                     (lambda m: dft.UKS(m, xc='pbe0'), lambda m: gdft.UKS(m, xc='pbe0'))):
        a, b = (solve(mol, 'dkh2', mf=k, tol=(1e-11, 1e-6)) for k in (cpu, gpu))
        assert abs(a.e_tot - b.e_tot) < 1e-7
    assert abs(b.to_cpu().get_hcore() - a.get_hcore()).max() < 1e-9
    assert abs(cp.asnumpy(a.to_gpu().get_hcore()) - a.get_hcore()).max() < 1e-9
    import electrolites.fixes  # noqa: F401
    with pytest.raises(NotImplementedError, match='finite nuclei'):
        gscf.RHF(hcl(nucmod=GAUSS)).x2c().get_hcore()
