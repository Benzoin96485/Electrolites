"""Complex RKB Raman densities, moving planes and the Kramers connection."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import simpson

from benchmarks import spinor_spatial_raman as bench
from benchmarks.spinor_hessian import molecule
from electrolites import spinor_spatial_raman as spatial
from electrolites import x2c_spinor as sp


@pytest.fixture(scope='module')
def ref():
    return sp.solve(molecule('HeH'), **bench.options(12., False))


@pytest.fixture(scope='module')
def optical(ref):
    return spatial.density(ref, frequency=.06, damping=.005)


@pytest.mark.parametrize('label,frequency,damping,speed', [
    ('water', 0., 0., 12.), ('HeH', -.06, .005, 12.), ('cart', .06, .005, 12.),
    ('water', .06, .005, None), ('cart', 0., .05, 12.), ('LiH', .06, .005, 12.)])
def test_displaced_tdhf(label, frequency, damping, speed):
    r = bench.check(label, frequency=frequency, damping=damping, speed=speed)
    assert max(r[k] for k in ('defect', 'trace', 'idempotency', 'lagrangian')) < 1.e-9
    assert r['matrix'] < 1.e-7
    assert max(r[k] for k in ('polar', 'projected', 'large', 'density')) < 1.e-7
    assert max(r[k] for k in ('small', 'population')) < 1.e-9


@pytest.mark.parametrize('frequency,damping', [(0., 0.), (.06, .005), (-.06, 0.)])
def test_transported_doublet(frequency, damping):
    r = bench.check('H2+', frequency=frequency, damping=damping)
    assert r['nullity'] == 2
    assert max(r[k] for k in ('spectrum', 'alpha', 'matrix', 'polar', 'projected',
                              'large', 'small', 'density', 'population')) < 1.e-8


@pytest.mark.parametrize('frequency,damping', [(0., 0.), (.06, .005)])
def test_physical_doublet(frequency, damping):
    r = bench.check('H2+', frequency=frequency, damping=damping, speed=None, step=.0052)
    assert r['nullity'] == 2
    assert max(r[k] for k in ('spectrum', 'alpha', 'matrix', 'polar')) < 1.e-7
    assert max(r[k] for k in ('large', 'small', 'density', 'population')) < 1.e-8


@pytest.mark.parametrize('label,frequency,damping,order', [
    ('H2+', 0., 0., 20), ('water', .06, .005, 24)])
def test_direct_spherical_amplitudes(label, frequency, damping, order):
    r = bench.check(label, frequency=frequency, damping=damping, quadrature=order)
    assert r['plane_large'] < 2.e-9
    assert r['plane_small'] < 2.e-11


def test_closure_in_laboratory_frame(ref, optical):
    a = optical
    assert a.frequency == .06+.005j
    assert a.derivative.shape[:2] == (6, 3)
    expected = ref.raman(.06, damping=.005, translation=False).polarizability
    assert_allclose(a.alpha_derivative, expected.reshape(6, 3, 3), atol=2.e-11, rtol=0.)
    assert_allclose(a.rkb_density, ref.response(.06, damping=.005, density=True).rkb_density,
                    atol=1.e-12, rtol=0.)
    z = np.linspace(-18., 18., 1201)
    p = a.project(z, block_size=137)
    assert p.total.reference.charge.shape == (3, len(z))
    assert p.total.derivative.charge.shape == (6, 3, len(z))
    assert np.max(abs(p.total.derivative.charge.imag)) > 1.e-5
    assert np.max(abs(p.small.derivative.electrons)) > 1.e-6
    for key in ('charge', 'density', 'electrons', 'first_moment'):
        assert_allclose(getattr(p.total.derivative, key), getattr(p.small.derivative, key)
                        +getattr(p.large.derivative, key), atol=2.e-13, rtol=0.)
    assert_allclose(p.total.derivative.electrons, 0., atol=1.e-12)
    assert_allclose(simpson(p.total.derivative.charge, x=z), p.alpha_derivative, atol=2.e-11)
    assert_allclose(p.alpha_derivative, a.alpha_derivative[:, 2], atol=1.e-12)
    assert_allclose(p.defect, 0., atol=1.e-12)


def test_complex_projection_and_moving_normal(ref, optical):
    opts = dict(bond=(0, 1), fractional=True)
    z, e = bench.CUTS, bench.LIGHT
    all_fields = optical.project(z, **opts)
    p = optical.project(z, polarization=e, **opts)
    assert_allclose(p.total.derivative.charge,
                    np.einsum('k,ikz->iz', e, all_fields.total.derivative.charge), atol=1.e-13)
    assert_allclose(p.total.reference.charge, e @ all_fields.total.reference.charge, atol=1.e-13)
    assert_allclose(p.alpha_derivative, all_fields.alpha_derivative @ e, atol=2.e-12)
    assert_allclose(p.defect, 0., atol=2.e-12)
    fixed = p.total.reference.axis @ optical.alpha_derivative @ e
    assert_allclose(p.alpha_derivative-fixed, p.total.axis_derivative @ optical.alpha @ e,
                    atol=2.e-12, rtol=0.)
    opposite = spatial.kernel(ref, z, frequency=-.06, damping=.005, polarization=e.conj(), **opts)
    assert_allclose(opposite.total.derivative.charge, p.total.derivative.charge.conj(), atol=1.e-12)
    assert_allclose(opposite.alpha_derivative, p.alpha_derivative.conj(), atol=1.e-12)


def test_repeated_zero_and_translation(ref, optical):
    v = bench._direction(ref.mol)
    stack = np.stack([v, 0.*v, -3.*v, np.ones_like(v)])
    x = spatial.density(ref, stack, frequency=.06, damping=.005)
    assert_allclose(x.derivative, np.einsum('ab,bkij->akij', stack.reshape(4, -1),
                                            optical.derivative), atol=1.e-11)
    p = x.project(bench.CUTS, bond=(0, 1), fractional=True)
    assert_allclose(p.total.derivative.charge[[1, 3]], 0., atol=1.e-11)
    assert_allclose(p.total.derivative.density[2], -3*p.total.derivative.density[0], atol=1.e-11)
    lab = x.project(bench.CUTS)
    assert_allclose(lab.total.derivative.charge[3], -lab.total.reference.density, atol=1.e-11)
    zero = spatial.kernel(ref, bench.CUTS, 0.*v)
    assert_allclose(zero.total.derivative.charge, 0., atol=1.e-15)


def test_frame_and_origin_independence(optical):
    # A co-translated observation point only changes the projected
    # first moment by the induced electron count, which is zero.
    n = np.array([-.7, .08, .5])
    dn = np.tile([.31, .2, -.11], (6, 1))
    p = optical.project(bench.CUTS, axis=n, axis_derivative=dn, origin=[.31, .06, -.77],
                        origin_derivative=dn)
    q = optical.project(bench.CUTS, axis=n, axis_derivative=dn)
    assert np.linalg.norm(p.total.axis_derivative @ optical.alpha) > .1
    assert_allclose(p.alpha_derivative, q.alpha_derivative, atol=1.e-12)
    assert_allclose(p.defect, 0., atol=1.e-12)
    assert np.max(abs(p.total.derivative.charge-q.total.derivative.charge)) > 1.e-3


def test_static_doublet_multiple_directions():
    state = sp.solve(molecule('H2+'), **bench.options(12., False))
    v = bench._direction(state.mol)
    directions = np.stack([v, v[::-1], v-v[::-1], v*0.])
    response = spatial.density(state, directions)
    assert response.nullity == 2
    for row, direction in zip(response.derivative[:2], directions[:2], strict=True):
        one = spatial.density(state, direction)
        assert_allclose(row, one.derivative[0], atol=3.e-11, rtol=0.)
    x, y, delta, zero = response.derivative
    assert_allclose(x-y, delta, atol=1.e-12)
    assert_allclose(zero, 0., atol=1.e-15)


def test_validation(ref, optical):
    with pytest.raises(TypeError, match='spinor'):
        spatial.density(ref.mol)
    for key, value in [('frequency', [1.]), ('damping', -1.), ('directions', np.eye(3)),
                       ('directions', np.ones((2, 3))*1.j)]:
        with pytest.raises(ValueError):
            spatial.density(ref, **{key: value})
    with pytest.raises(MemoryError):
        spatial.density(ref, max_memory=1.e-5)
    for e in ([0, 0, 0], [1., np.inf, 2.], [1., 1.], 'xyz'):
        with pytest.raises(ValueError, match='polarization'):
            optical.project([0.], polarization=e)
    with pytest.raises(ValueError, match='bond'):
        optical.project([0.], fractional=True)
    with pytest.raises(ValueError, match='frame'):
        optical.project([0.], bond=(0, 1), axis=[0., 1., 0.])
