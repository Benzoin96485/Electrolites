"""Analytic RKB charge, non-Hermitian response and independent spinor amplitudes."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import simpson

from benchmarks import spinor_displacement as bench
from benchmarks.spinor_hessian import molecule
from electrolites import spinor_displacement as sd
from electrolites import x2c_spinor as sp


@pytest.fixture(scope='module')
def ref():
    return sp.solve(molecule('HeH'), light_speed=12., origin=bench.ORIGIN, conv_tol_grad=1.e-11)


@pytest.mark.parametrize('label', bench.LABELS)
def test_static_field(label):
    v = bench.fields(label)
    assert max(v[k] for k in ('count', 'alpha', 'dipole', 'neutral')) < 2.e-11
    assert v['small'] > .001
    for part in ('large', 'small', 'total'):
        for quantity in ('charge', 'density'):
            assert v[part+'_'+quantity] < 1.e-7


@pytest.mark.parametrize('label', ['HeH', 'LiH', 'water', 'H2+'])
def test_spherical_spinors(label):
    r = bench.planes(label, 22)
    assert max(r[k] for k in ('large', 'small', 'total', 'moments')) < 2.e-9
    assert r['imaginary'] > 1.e-7


@pytest.mark.parametrize('label', ['HeH', 'water'])
def test_physical_speed(label):
    r = bench.dhf(label, 18)
    assert max(abs(r[k]) for k in ('energy', 'plane', 'large', 'small')) < 1.e-7
    assert r['population'] > 1.e-6


def test_large_small_and_electron_dipole(ref):
    z = np.linspace(-18., 18., 1801)
    p = sd.project(ref, z, axis=bench.AXIS)
    assert np.isrealobj(p.total.charge)
    for k in ('charge', 'density', 'electrons', 'first_moment'):
        assert_allclose(getattr(p.total, k), getattr(p.large, k)+getattr(p.small, k),
                        rtol=0., atol=1.e-12)
    for c in (p.large, p.small, p.total):
        assert_allclose(c.origin, bench.ORIGIN)
        assert_allclose(c.charge[[0, -1]], [0., c.electrons], atol=2.e-13, rtol=0.)
        assert_allclose(simpson(c.density, x=z), c.electrons, atol=1.e-12, rtol=0.)
        assert_allclose(simpson(c.density*z, x=z), c.first_moment, atol=1.e-12, rtol=0.)


@pytest.mark.parametrize('negative', [False, True])
def test_frequency_and_frame(ref, negative):
    z = np.linspace(-18., 18., 1001)
    options = dict(frequency=[.077, -.077], damping=.005, negative=negative)
    r = sd.kernel(ref, z, axis=2*bench.AXIS, **options)
    p = r.induced.total
    assert p.charge.shape == (2, 3, len(z))
    assert_allclose(p.charge[1], p.charge[0].conj(), atol=1.e-12, rtol=0.)
    assert_allclose(simpson(p.charge, x=z), r.alpha, atol=1.e-11, rtol=0.)
    assert_allclose(r.defect, 0., atol=1.e-11)
    shift = np.array([.32, -.71, .25])
    t = sd.kernel(ref, -z+bench.AXIS@shift, axis=-bench.AXIS, origin=bench.ORIGIN+shift, **options)
    assert_allclose(t.induced.total.charge, -p.charge, atol=1.e-11)
    assert_allclose(t.induced.total.density, p.density, atol=1.e-11)
    assert_allclose(t.alpha, -r.alpha, atol=1.e-11)


def test_nonhermitian_and_spin_order(ref):
    x = ref.rkb_density
    z = [-.1, .9]
    n = len(x)//2
    cross = np.zeros_like(x)
    cross[:n, n:] = 1.j
    cross[n:, :n] = 2.
    a = sd.project(ref, z, rkb_density=np.stack([x, 1j*x, cross])[None])
    p = sd.project(ref, z)
    for part in ('large', 'small', 'total'):
        q = getattr(p, part).charge
        assert_allclose(getattr(a, part).charge[0], [q, 1j*q, 0.*q], atol=1.e-12)
    # No time reversal assumption for an arbitrary nonsymmetric matrix.
    rng = np.random.default_rng(73)
    d = rng.normal(size=x.shape)+1j*rng.normal(size=x.shape)
    b = sd.project(ref, z, rkb_density=np.stack([d, d.conj().T]), block_size=7)
    assert_allclose(b.total.density[1], b.total.density[0].conj(), atol=1.e-12)
    assert_allclose(b.total.charge[1], b.total.charge[0].conj(), atol=1.e-12)


def test_invalid(ref):
    for d in (np.eye(3), np.empty(0), np.full_like(ref.rkb_density, np.nan)):
        with pytest.raises(ValueError, match='RKB'):
            sd.project(ref, [0.], rkb_density=d)
    with pytest.raises(TypeError, match='spinor'):
        sd.project(ref.mol, [0.])
    with pytest.raises(ValueError, match='axis'):
        sd.project(ref, [0.], axis=[0., 0., 0.])
    with pytest.raises(ValueError, match='distances'):
        sd.project(ref, [np.nan])


def test_real_transition_with_complex_small_part(ref):
    from scipy.linalg import block_diag

    m = ref.mol
    random = np.random.default_rng(17)
    d = random.normal(size=ref.rkb_density.shape)
    z = np.array([.17, .54])
    u = np.vstack(m.sph2spinor_coeff())
    w = block_diag(u, u)
    large, small = bench.integrate(m, (w.conj().T @ d @ w)[None], z, bench.AXIS,
                                   bench.ORIGIN, 26)
    observed = sd.project(ref, z, axis=bench.AXIS, rkb_density=d)
    assert np.max(abs(small.imag)) > 1.e-5
    assert_allclose(observed.large.density, large[0], atol=1.e-10, rtol=0.)
    assert_allclose(observed.small.density, small[0], atol=1.e-10, rtol=0.)
