"""Moving spinor probes, density transport and quadrupole invariants."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, lib

from benchmarks import spinor_efg as bench
from benchmarks.spinor_hessian import molecule
from electrolites import efg_hfc, spinor_efg, x2c_spinor as sp
from electrolites.spinor_efg import _scalar_derivatives


@pytest.fixture(scope='module')
def water():
    return sp.solve(molecule('water'), light_speed=12., conv_tol_grad=1.e-11)


@pytest.mark.parametrize('label', ['water', 'H2+', 'cart', 'LiH', 'HeH'])
def test_displacements(label):
    r = bench.check(label, probe=label != 'cart')
    assert max(r['V'], r['V_el'], r['rho0'], r.get('eta', 0.), r['C_Q_MHz']) < 2.e-8
    assert max(r.get('probe', 0.), r.get('spinor_density', 0.)) < 2.e-8
    assert max(r['projection'], r['translation'], r['residual']) < 1.e-10


def test_probe_translation_and_trace(water):
    q = {0: .014, 'H': .011}
    val = water.efg([2, 0], quad_moments=q)
    rows = water.efg_grad([2, 0], quad_moments=q)
    assert [r['atom'] for r in rows] == [2, 0]
    for a, b in zip(val, rows, strict=True):
        assert a['Q'] == b['Q'] == (.014 if a['atom'] == 0 else .011)
        for k in ('V', 'V_el', 'V_nuc', 'rho0', 'principal', 'C_Q_MHz'):
            assert_allclose(a[k], b[k], rtol=0., atol=1.e-11)
        dm = b['dM_basis']+b['dM_probe']+b['dM_orbital']
        trace = np.trace(dm, axis1=-2, axis2=-1)
        assert_allclose(b['dV_el'], -dm+np.eye(3)*trace[..., None, None]/3, atol=2.e-12)
        assert_allclose(-trace/(4*np.pi), b['drho0'], atol=2.e-12)
        assert_allclose(b['dV'], b['dV_el']+b['dV_nuc'], atol=1.e-13)
        assert_allclose(np.trace(b['dV'], axis1=-2, axis2=-1), 0., atol=2.e-12)
        assert_allclose(b['dV'], b['dV'].swapaxes(-1, -2), atol=1.e-13)
        assert_allclose(b['dM_basis'].sum(0), -b['dM_probe'].sum(0), atol=2.e-12)
        assert_allclose(b['dC_Q_MHz'], b['dVzz']*b['Q']*efg_hfc.AU_BARN_TO_MHZ)
        assert b['backend'] == 'cpu'


def test_rigid_rotation(water):
    q = np.array([[0., .4, -.7], [-.4, 0., .2], [.7, -.2, 0.]])
    r = water.efg_grad(directions=water.mol.atom_coords()@q)
    for a in r:
        assert_allclose(a['dV'][0], a['V']@q-q@a['V'], atol=4.e-10)
        assert_allclose(a['drho0'], 0., atol=3.e-11)
        assert_allclose(a['dprincipal'], 0., atol=4.e-10)


def test_directional_response(water):
    a, b = np.random.default_rng(42).normal(size=(2, 3, 3))
    v = np.array([a, .001*b, 8*a, a+b, np.zeros_like(a)])
    cart = water.nuclear_response()
    proj = water.nuclear_response(directions=v)
    assert cart.directions is None
    assert_allclose(proj.directions, v)
    for k in ['rkb_density', 'weighted_density', 'fock', 'metric', 'explicit_fock', 'dipole']:
        assert_allclose(getattr(proj, k), np.einsum('nac,ac...->n...', v, getattr(cart, k)),
                        rtol=1.e-10, atol=8.e-10)
    assert_allclose(water.efg_grad([0], directions=np.zeros_like(a))[0]['dV'], 0., atol=1.e-15)


def test_gaussian_probe_and_ambient_charge():
    m = gto.M(atom='Li .05 .01 0; H .4 -.3 1.55', basis='sto-3g',
              nucmod={'Li': lambda *args: 2.}, verbose=0)
    s = sp.solve(m, light_speed=18., conv_tol_grad=1.e-11)
    v = np.array([[.17, -.4, .5], [0., .6, -.3]])
    with m.with_rinv_zeta(1.7):
        d = s.efg_grad(directions=v)
        assert m._env[gto.PTR_RINV_ZETA] == 1.7
    native = s.efg_grad(directions=v)
    for i in (0, 1):
        assert_allclose(d[i]['dV'], native[i]['dV'], atol=1.e-11, rtol=0.)
        assert_allclose(d[i]['drho0'], native[i]['drho0'], atol=1.e-11, rtol=0.)
        v0, rho = bench._independent(s, i)
        assert_allclose(v0, d[i]['V_el'], atol=2.e-9)
        assert_allclose(rho, d[i]['rho0'], atol=2.e-9)

    def value(h):
        n = m.set_geom_(m.atom_coords()+h*v, unit='Bohr', inplace=False)
        return bench._independent(sp.solve(n, light_speed=18., conv_tol_grad=1.e-11), 0)

    dv, drho = bench._diff(value, .001)
    assert_allclose(d[0]['dV_el'][0], dv, atol=1.e-8)
    assert_allclose(d[0]['drho0'][0], drho, atol=1.e-8)


def test_zero_and_axial():
    r, = sp.solve(molecule('H')).efg_grad()
    assert r['dprincipal'] is None and r['dVzz'] is None and r['deta'] is None
    assert_allclose(r['dV'], 0., atol=2.e-11)
    r = sp.solve(molecule('HeH')).efg_grad()[1]
    assert r['dVzz'] is not None and r['dC_Q_MHz'] is not None
    assert r['dprincipal'] is None and r['deta'] is None


def test_mossbauer_at_crossing():
    m = gto.M(atom='Fe', spin=4, basis='sto-3g', verbose=0)
    v = np.diag([-1., 0., 1.])
    dv = np.diag([-.1, -.26, .36])

    def obs(t):
        return efg_hfc._efg_records(m, [0], [-v-t*dv], None, lib.logger.new_logger(m))[0]

    r = _scalar_derivatives(obs(0.), dv[None])
    assert r['dVzz'] is r['dmossbauer_e2qQ_MHz'] is None
    h = 1.e-5
    expected = (obs(h)['mossbauer_dEQ_mm_s']-obs(-h)['mossbauer_dEQ_mm_s'])/(2*h)
    assert_allclose(r['dmossbauer_dEQ_mm_s'], expected, atol=1.e-9)


def test_input_guard(water):
    for op in (spinor_efg.kernel, spinor_efg.gradients):
        with pytest.raises(TypeError):
            op(object())
        for probe in ([False], ['O'], [-1], [3]):
            with pytest.raises(ValueError):
                op(water, probe)
        assert op(water, []) == []
    for x in (np.eye(2), np.zeros((0, 3, 3)), np.eye(3)*1j, np.full((3, 3), np.nan)):
        with pytest.raises(ValueError, match='directions'):
            water.efg_grad(directions=x)
    with pytest.raises(ValueError, match='directions'):
        water.nuclear_response([0], directions=np.eye(3))
    with pytest.raises(MemoryError):
        water.efg_grad(max_memory=.01)
    with pytest.raises(MemoryError):
        water.nuclear_response(directions=np.zeros((8000, 3, 3)), max_memory=8.)
