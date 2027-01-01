"""Raw Dirac current, projected commutator and regular response."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks import spinor_velocity as bench, spinor_velocity_orca as nr
from benchmarks.spinor_hessian import molecule
from electrolites import spinor_velocity as sv, x2c_spinor as sp


@pytest.fixture(scope='module')
def water():
    return sp.solve(molecule('water'), light_speed=12., field=(.003, -.002, .001),
                    qfield=(0., .001, 0., 0., -.002, 0.), conv_tol_grad=1.e-11)


@pytest.fixture(scope='module')
def hydrogen():
    return sp.solve(bench.molecule('H'), light_speed=12., conv_tol_grad=1.e-11)


@pytest.mark.parametrize('label', ['water', 'LiH', 'HeH', 'H'])
@pytest.mark.parametrize('negative', [True, False])
def test_explicit_rpa(label, negative):
    row = bench.check(label, negative=negative)
    for k in ('current', 'joint', 'density', 'identity', 'cross', 'reverse'):
        assert row[k] < 1.e-9
    if label == 'H':
        for k in ('single', 'modified', 'mixed'):
            assert row[k] < 1.e-11
        if not negative:
            assert row['bare_projector'] > 1.e-5


@pytest.mark.parametrize('negative', [True, False])
@pytest.mark.parametrize('current', ['dirac', 'commutator'])
def test_limits_and_mixed_order(water, negative, current):
    opt = dict(negative=negative, current=current)
    y = water.velocity([0., 1.e-13, .04, -.04], **opt)
    assert y.rkb_density is None
    assert y.velocity.shape == (4, 3, 3)
    assert_allclose(y.velocity_static, y.velocity[0], atol=1.e-12)
    assert_allclose(y.modified_velocity[1], y.modified_velocity[0], atol=2.e-11)
    assert_allclose(y.length_velocity[1], y.length_velocity[0], atol=2.e-11)
    assert_allclose(y.velocity_slope, 0., atol=1.e-12)
    assert_allclose(y.mixed_static, 0., atol=1.e-12)
    assert_allclose(y.modified_velocity[2], y.modified_velocity[3].conj(), atol=1.e-12)
    assert_allclose(y.velocity_length, y.length_velocity.swapaxes(-2, -1), atol=1.e-11)
    assert_allclose(y.isotropic, np.trace(y.modified_velocity, axis1=-2, axis2=-1)/3)
    if current == 'commutator':
        for v in (y.length_velocity, y.modified_velocity, y.velocity_length):
            assert_allclose(v, y.dipole_dipole, atol=1.e-12, rtol=1.e-12)
    else:
        assert y.static_min_abs_eigenvalue > 0.
        assert np.max(abs(y.modified_velocity-y.dipole_dipole)) > 1.e-3
    for z in (.06, .12j, .04+.02j):
        u = water.velocity(z.real, damping=z.imag, density=True, **opt)
        v = water.velocity(z.real, damping=z.imag, origin=(.2, -1., .6), **opt)
        for k in ('velocity', 'dipole_current', 'modified_velocity', 'length_velocity'):
            assert_allclose(getattr(u, k), getattr(v, k), atol=1.e-11)
        assert_allclose((u.velocity-u.velocity_static)/z**2, u.modified_velocity, atol=1.e-9)
        assert_allclose(u.dipole_current/(1j*z), u.length_velocity, atol=1.e-10)
        assert_allclose(u.dipole_dipole, water.response(z.real, damping=z.imag,
                                                        negative=negative).alpha, atol=1.e-11)


@pytest.mark.parametrize('negative', [True, False])
def test_kramers(hydrogen, negative):
    z = .13+.007j
    other = sp.solve(hydrogen.mol, dm0=sp.time_reversal(hydrogen.density),
                     light_speed=12., conv_tol_grad=1.e-11)
    a, b = (s.velocity(z.real, damping=z.imag, negative=negative) for s in (hydrogen, other))
    assert np.max(abs(a.velocity_slope)) > 1.e-4
    assert_allclose(a.velocity_slope, -a.velocity_slope.T, atol=1.e-14)
    assert_allclose(a.velocity_slope, -b.velocity_slope, atol=1.e-11)
    assert_allclose(a.velocity, b.velocity.T, atol=1.e-11)
    assert_allclose(a.length_velocity, b.velocity_length.T, atol=1.e-11)
    assert_allclose(a.dipole_current, -b.current_dipole.T, atol=1.e-11)
    assert_allclose(a.velocity, a.velocity_static+1j*z*a.velocity_slope+
                    z*z*a.modified_velocity, atol=1.e-11)
    raw = hydrogen.velocity(z.real, damping=z.imag, negative=negative, regularize=False)
    assert_allclose(raw.velocity, a.velocity, atol=1.e-12)
    assert raw.velocity_static is raw.modified_velocity is raw.velocity_slope is None
    with pytest.raises(ValueError, match='regularize'):
        _ = raw.isotropic
    small = hydrogen.velocity(1.e-13, negative=negative)
    exact = bench.single(hydrogen, 0., negative)
    assert_allclose(small.modified_velocity, exact[1], atol=1.e-11)


@pytest.mark.parametrize('negative', [True, False])
def test_fixed_axis(negative):
    data = bench.locked(negative=negative)
    for k in ('axis', 'raw', 'density', 'length', 'mixed', 'comm', 'regular'):
        assert data[k] < 1.e-8


def test_static_dirac_sum():
    rows = list(nr.compare('water-sto-3g'))
    full, frozen = rows[-2:]
    assert full['negative'] and not frozen['negative']
    assert 3.415 < full['shift'] < 3.416
    for row in (full, frozen):
        assert max(row['spatial'].values()) < 5.e-8
        assert max(row['orca'].values()) < 5.e-8
    assert_allclose(np.subtract(frozen['static'], full['static']), full['shift'], atol=2.e-8)


def test_no_complement():
    m = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
    a = sp.solve(m).velocity([0., .2], density=True, negative=False)
    assert a.dimension == 0
    for x in (a.rkb_density, a.velocity, a.modified_velocity, a.dipole_dipole):
        assert_allclose(x, 0.)


def test_guards(water):
    for key in ('density', 'negative', 'fixed_axis', 'regularize'):
        with pytest.raises(TypeError):
            water.velocity(**{key: 1})
    with pytest.raises(TypeError):
        sv.kernel(None)
    with pytest.raises(ValueError, match='current'):
        water.velocity(current='canonical')
    for fn in (water.velocity, water.multipole, water.response):
        with pytest.raises(ValueError, match='spin axis'):
            fn(fixed_axis=True)
    with pytest.raises(MemoryError, match='response'):
        water.velocity(np.zeros(5000), density=True, max_memory=5.)


def test_locked_generator_and_current_dark_space():
    from electrolites import spinor_response as sr
    rhs = np.array([[1., 2.], [3., 1.], [1., 0.], [0., -5.]])
    c = np.eye(4)[:, :2]
    h = np.diag([0., 0., .5, .5])
    with pytest.raises(ArithmeticError, match='pole'):
        sr._solve(h, 0., rhs)
    x, err, nullity = sr._solve(h, 0., rhs, c)
    assert err < 1.e-12 and nullity == 0
    assert_allclose(c.T@x, 0., atol=1.e-14)
    assert_allclose(x[2:], 2.*rhs[2:])
    t = sv._generator(rhs, c)
    assert_allclose(c.T@t, 0., atol=1.e-14)
    assert_allclose(sv._j(t)[2:], rhs[2:])
    with pytest.raises(ArithmeticError, match='singular constrained'):
        sv._generator(rhs, np.eye(4)[:, ::2])
