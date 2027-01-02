"""Incident polarization co-motion in MP2 and four-component Raman profiles."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_spatial_raman import _stationary
from benchmarks.spinor_hessian import _diff, molecule
from electrolites import mp2_density_motion as md
from electrolites import mp2_spatial_raman as mp2
from electrolites import spinor_spatial_raman as spinor
from electrolites import x2c_spinor

CUTS = np.array([-.2, .3, .5, .75, 1.1])
LIGHT = np.array([.15+.1j, -.3j, .11-.27j])
KEYS = ('charge', 'density', 'electrons', 'first_moment')


def test_rigid_motion():
    m = molecule('water')
    w = np.array([.3, -.5, .1])
    rotation = np.cross(w, m.atom_coords())
    t = np.tile([.2, .3, -.1], (m.natm, 1))
    v = [t, rotation]
    plane = dict(bond=(0, 1), fractional=True)
    p = mp2.kernel(_stationary(m), CUTS, v, order=2, **plane)
    state = x2c_spinor.solve(m, light_speed=12., conv_tol_grad=1.e-11)
    s = spinor.kernel(state, CUTS, v, frequency=.06, damping=.005, **plane)
    for line in (p.first, p.second, s.total, s.large, s.small):
        follow = line.polarize()
        rotate = line.polarize(LIGHT, derivative=[np.zeros(3), np.cross(w, LIGHT)])
        fixed = line.polarize(LIGHT)
        assert np.linalg.norm(fixed.derivative.charge[1]) > 1.e-9
        for k in KEYS:
            assert_allclose(getattr(follow.derivative, k), 0., atol=1.e-9)
            assert_allclose(getattr(rotate.derivative, k), 0., atol=1.e-9)
        assert_allclose(rotate.dipole, 0., atol=1.e-9)
        assert_allclose(rotate.distance_derivative, line.distance_derivative)
        assert_allclose(fixed.derivative.charge[0], 0., atol=1.e-10)


def test_moving_bond_finite_difference():
    m = molecule('water')
    xyz = m.atom_coords()
    v = np.random.default_rng(9).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    kw = dict(frozen=1, order=2)
    r = mp2.kernel(_stationary(m), CUTS, v, bond=(0, 1), fractional=True, **kw)
    de = np.array([-.21j, .05, .4+.18j])

    def displaced(t):
        p = xyz+t*v
        new = m.set_geom_(p, unit='Bohr', inplace=False)
        axis = p[1]-p[0]
        length = np.linalg.norm(axis)
        raw = md.electric(_stationary(new), CUTS*length, axis=axis, origin=p[0], **kw)
        out = []
        for e in (axis/length, LIGHT+t*de):
            for rank, part in enumerate((raw.first, raw.second), 1):
                for k in KEYS:
                    value = getattr(part, k)
                    for _ in range(rank):
                        value = np.tensordot(e, value, axes=1)
                    out.append(value)
        return tuple(out)

    check = iter(_diff(displaced, .001))
    for args in ({}, dict(polarization=LIGHT, derivative=de)):
        for line in (r.first, r.second):
            sample = line.polarize(**args)
            for k in KEYS:
                assert_allclose(getattr(sample.derivative, k)[0], next(check), atol=2.e-8, rtol=0.)
            assert_allclose(sample.dipole, -sample.derivative.first_moment)
            with pytest.raises(ValueError, match='uncontracted'):
                sample.polarize()


def test_fixed_projection_and_validation():
    m = molecule('HeH')
    v = m.atom_coords()
    s = x2c_spinor.solve(m, light_speed=12., conv_tol_grad=1.e-11)
    r = spinor.density(s, v, frequency=.06, damping=.005)
    plane = dict(bond=(0, 1), fractional=True)
    full = r.project(CUTS, **plane)
    explicit = r.project(CUTS, polarization=LIGHT, **plane)
    for k in ('total', 'large', 'small'):
        fixed = getattr(full, k).polarize(LIGHT)
        directed = getattr(explicit, k)
        for field in ('reference', 'derivative'):
            for key in KEYS:
                assert_allclose(getattr(getattr(fixed, field), key),
                                getattr(getattr(directed, field), key), atol=2.e-12, rtol=0.)
    n = full.total.reference.axis
    dn = full.total.axis_derivative
    aligned = full.total.polarize()
    # Differentiating n.T @ alpha @ n rotates both the detector and the source.
    expected = n @ r.alpha_derivative @ n + dn @ r.alpha @ n + dn @ r.alpha.T @ n
    assert_allclose(aligned.dipole, expected, atol=2.e-11, rtol=0.)
    assert_allclose(aligned.derivative.charge,
                    full.large.polarize().derivative.charge+full.small.polarize().derivative.charge,
                    atol=2.e-12, rtol=0.)
    f = full.total.polarize
    for e in (np.zeros(3), [0., 1.], [1., np.nan, 1.], 'abc'):
        with pytest.raises(ValueError, match='polarization'):
            f(e)
    for de in ([0., 1.], np.ones((2, 3)), [0., 1., np.inf], 'abc'):
        with pytest.raises(ValueError, match='derivative'):
            f(LIGHT, derivative=de)
    with pytest.raises(ValueError, match='requires'):
        f(derivative=LIGHT)
