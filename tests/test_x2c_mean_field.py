"""Independent no-pair, spin and field tests for molecular X2C mean fields."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, lib

from benchmarks import x2c_coulomb as ref
from benchmarks import x2c_gradient as grad
from benchmarks import x2c_mean_field as bench
from electrolites import x2c_coulomb as fixed, x2c_mean_field as mm


@pytest.mark.parametrize('finite', [False, True])
def test_independent_generalized_rkb(finite):
    row = bench.dense_probe(ref.cluster(finite))
    assert row['energy_error'] < 1.e-11
    assert row['eps_error'] < 5.e-8 and row['density_error'] < 5.e-8
    assert max(row['j'], row['k']) < 1.e-12
    assert row['electric_error'] < 2.e-8 and row['spin_error'] < 2.e-8
    assert row['gap'] > 280.
    assert 2.e-6 < row['delta'] < 4.e-6


@pytest.mark.parametrize('symbol,q,spin', [('He', 0, 0), ('Li', 0, 1), ('Be', 0, 0),
                                            ('Na', 9, 0), ('Xe', 52, 0)])
def test_spinor_cross_check(symbol, q, spin):
    report = bench.atom(symbol, q, spin, finite=(q != 0))
    assert report['error'] < 1.e-9
    assert report['projection'] < 1.e-8


@pytest.mark.parametrize('label', ['cluster', 'lih', 'water'])
def test_all_projected_matrices(label):
    m = grad.system(label)
    x = mm.solve(m, conv_tol_grad=1.e-9)
    s = m.intor('int1e_ovlp')
    t = m.intor('int1e_kin')
    n = m.nao
    assert x.backend == 'cpu' and x.workspace_mb > 0.
    assert x.rkb_density.shape == (2, 2*n, 2*n)
    assert x.density.shape == (2, n, n)
    assert x.e_tot == pytest.approx(x.e_nuclear + x.e_one + x.e_two, abs=1.e-12)
    assert np.all(x.mo_energy[:, 0] > -lib.param.LIGHT_SPEED**2)
    assert np.all(x.negative_energy[:, -1] < -lib.param.LIGHT_SPEED**2)
    transform = np.concatenate((x.large, x.small), axis=1)
    for k, u in enumerate(transform):
        assert_allclose(x.large[k].T @ s @ x.large[k] + x.small[k].T @ (2*t) @ x.small[k],
                        s, atol=1.e-10, rtol=0.)
        assert_allclose(u @ x.density[k] @ u.T, x.rkb_density[k], atol=2.e-10, rtol=0.)
        assert_allclose(x.mo_coeff[k].T @ s @ x.mo_coeff[k], np.eye(n), atol=2.e-10, rtol=0.)
        assert_allclose(x.fock[k] @ x.mo_coeff[k], s @ x.mo_coeff[k]*x.mo_energy[k],
                        atol=1.e-8, rtol=1.e-10)
        assert_allclose(np.trace(x.density[k] @ s), m.nelec[k], atol=2.e-11, rtol=0.)
        assert_allclose(x.density[k], (x.mo_coeff[k]*x.mo_occ[k]) @ x.mo_coeff[k].T,
                        atol=1.e-7, rtol=1.e-8)
    assert_allclose(np.sum(x.hcore*x.density), x.e_one, atol=1.e-9, rtol=0.)
    assert_allclose(.5*np.sum((x.fock-x.hcore)*x.density), x.e_two, atol=1.e-9, rtol=0.)
    # UHF has two distinct molecular projections. RHF has a common one.
    assert bool(np.max(abs(x.small[0]-x.small[1])) > 1.e-10) == bool(m.spin)


@pytest.mark.parametrize('label,field', [('cluster', True), ('lih', False), ('water', True)])
def test_stationary_gradient(label, field):
    report = bench.check(label, field=field, directional=True)
    assert report['error'] < 4.e-8
    assert report['force'] < 1.e-10 and report['torque'] < 5.e-8


def test_hydrogen_and_scalar_fixed_projection():
    mol = gto.M(atom='H -.1 .4 .3; ghost-H .2 .5 1.', basis='6-31g', spin=1, verbose=0)
    a = mm.solve(mol, light_speed=15., conv_tol_grad=1.e-10)
    b = fixed.solve(mol, uncontract=False, light_speed=15., conv_tol_grad=1.e-10)
    assert abs(a.e_two) < 1.e-13
    assert_allclose(a.e_tot, b.e_tot, atol=2.e-12, rtol=0.)
    assert_allclose(a.gradient(), b.gradient(), atol=3.e-10, rtol=0.)
    assert_allclose(a.dipole(), b.dipole().total, atol=2.e-10, rtol=0.)
    assert_allclose(a.hfc()[0]['A'], b.hfc()[0]['A'], atol=1.e-6, rtol=0.)
    assert_allclose(a.efg()[0]['rho0'], b.efg()[0]['rho0'], atol=1.e-9, rtol=0.)
    assert_allclose(a.gradient(components=True).interaction, 0., atol=1.e-12)


def test_field_origin_change_and_rotation():
    m = ref.cluster()
    q = np.linalg.qr(np.random.default_rng(39).normal(size=(3, 3)))[0]
    r = m.set_geom_(m.atom_coords() @ q, unit='Bohr', inplace=False)
    f = ref.DIRECTION*.01
    kw = dict(light_speed=12., conv_tol=1.e-13, conv_tol_grad=2.e-10)
    x = mm.solve(m, field=f, origin=ref.ORIGIN, **kw)
    y = mm.solve(r, field=f @ q, origin=ref.ORIGIN @ q, **kw)
    assert_allclose(y.dipole(), x.dipole() @ q, atol=2.e-8, rtol=0.)
    assert_allclose(y.gradient([2, 0]), x.gradient()[[2, 0]] @ q, atol=2.e-8, rtol=0.)
    for prop, key in (('efg', 'V'), ('hfc', 'A')):
        a = getattr(x, prop)([0])[0][key]
        b = getattr(y, prop)([0])[0][key]
        assert_allclose(b, q.T @ a @ q, atol=2.e-7, rtol=1.e-8)
    z = mm.solve(m, field=f, dm0=x.density, **kw)
    assert_allclose(z.e_tot-x.e_tot, -m.charge*(ref.ORIGIN @ f), atol=2.e-11, rtol=0.)
    assert_allclose(z.dipole(), x.dipole()+m.charge*ref.ORIGIN, atol=5.e-9, rtol=0.)


def test_finite_contact():
    mol = ref.cluster()
    r2 = .01875
    mol.set_nuc_mod(0, 1.5/r2)
    opts = dict(light_speed=12., conv_tol=1.e-13, conv_tol_grad=1.e-9)
    x = mm.solve(mol, **opts)

    def energy(delta):
        m = mol.copy()
        m.set_nuc_mod(0, 1.5/(r2+delta))
        return mm.solve(m, dm0=x.density, **opts).e_tot

    def slope(t):
        return (energy(t)-energy(-t))/(2.*t)
    fd = (4*slope(.0001)-slope(.0002))/(2*np.pi*mol.atom_charge(0))
    assert_allclose(fd, x.efg([0])[0]['rho0'], atol=1.e-8, rtol=0.)


def test_guards_and_spin_channels():
    m = ref.cluster()
    for k in (dict(max_cycle=False), dict(conv_tol=np.nan), dict(unrestricted=False),
              dict(conv_tol_grad=-1.), dict(dm0=np.eye(m.nao))):
        with pytest.raises(ValueError):
            mm.solve(m, **k)
    with pytest.raises(MemoryError):
        mm.solve(m, max_memory=.001)
    with pytest.raises(RuntimeError, match='converge'):
        mm.solve(m, max_cycle=1)
    with m.with_range_coulomb(.2), pytest.raises(NotImplementedError):
        mm.solve(m)
    with pytest.raises(ValueError, match='spectra'):
        mm.solve(m, light_speed=.2)
    x = mm.solve(grad.system('lih'))
    y = mm.solve(x.mol, unrestricted=True, dm0=x.density)
    assert_allclose(x.e_tot, y.e_tot, atol=1.e-10, rtol=0.)
    with pytest.raises(ValueError, match='positive'):
        x.hfc()
    with pytest.raises(ValueError, match='indices'):
        x.gradient([1, 1])
    x.mol.charge = 1
    with pytest.raises(ValueError, match='rebuild'):
        x.dipole()


def test_measured_oh_degenerate_subspace():
    row = bench.oh_rotation()
    xyz = grad.system('oh').atom_coords()
    axis = xyz[1]-xyz[0]
    rot = np.array(row['rotation'])
    assert_allclose(rot @ axis, axis, atol=2.e-14)
    assert_allclose(np.linalg.det(rot), 1., atol=2.e-14)
    assert row['energy'] < 1.e-9
    assert row['raw'] > 3. and row['field'] < 2.e-7
    assert abs(row['angle_deg']-117.25412) < 1.e-5
    assert max(row['principal_error'], row['rotated']) < 5.e-10
    refined = bench.oh_rotation(refined=True)
    assert refined['raw'] > 3. and refined['field'] < 2.e-9
    assert max(refined['principal_error'], refined['rotated']) < 2.e-12


def test_wide_kinetic_spectrum():
    # Low eigenvalues of the kinetic matrix can be uncertain in
    # relative terms even with a well-conditioned AO overlap.
    exponents = (2.e6, 2.e4, 514., 23., 2., .36, .05)
    m = gto.M(atom='H 0 0 0; H .16 -.82 .22', verbose=0,
              basis=[[0, [a, 1.]] for a in exponents])
    helper, field, origin = fixed._helper(m, False, None, False, np.zeros(3), np.zeros(3))
    system = mm._System(helper, field, origin, 100.)
    n = m.nao
    t = m.intor_symmetric('int1e_kin')
    a, b = system.ao[:n, :n], system.ao[n:, n:]
    assert_allclose(b.T @ (2*t) @ b, np.eye(n), atol=2.e-13, rtol=0.)
    assert_allclose(system.h[:n, n:]/system.c, a.T @ (2*t) @ b, atol=2.e-12)
    assert_allclose(system.h[n:, n:], b.T @ m.intor_symmetric('int1e_pnucp') @ b
                    - 2.*system.c**2*np.eye(n), atol=1.e-9, rtol=0.)
