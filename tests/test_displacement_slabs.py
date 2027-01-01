"""Finite electronic moments, moving cuts and complex regional interference."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_spatial_raman import _stationary
from benchmarks.spinor_hessian import _diff, molecule
from electrolites import displacement_motion as motion
from electrolites import eda_displacement as cd
from electrolites import mp2_spatial_raman as mp2
from electrolites import spinor_spatial_raman as spinor
from electrolites import x2c_spinor

Z = np.array([-2., -1.3, -.5, .1, .65, .9, 1.8])
V = np.array([.24, -.1, .17, .06, -.23, .11, .4])
E = np.array([.2+.4j, -.1j, .31])


def _cubic(ndim):
    rng = np.random.default_rng(512)
    shape = (4,)+(3,)*ndim
    a, b = (rng.normal(size=shape)+1j*rng.normal(size=shape) for _ in range(2))

    def power(c, z, k):
        return c[k, ..., None]*z**k

    def sample(t):
        z = Z+t*V
        c = a+t*b
        q = sum(power(c, z, k) for k in range(4))
        rho = sum(k*c[k, ..., None]*z**(k-1) for k in range(1, 4))
        # Antiderivative of -z*rho, independent of the sampled Q values.
        moment = -sum(k/(k+1)*power(c, z, k)*z for k in range(1, 4))
        return q, rho, moment

    p, d = sample(0.), _diff(sample, .002)

    def profile(q, rho, moment):
        return cd.Profile(Z, np.array([0., 0., 1.]), np.zeros(3), q, rho,
                          q[..., -1]-q[..., 0], moment[..., 0]-moment[..., -1])

    line = motion.Motion(profile(*p), profile(*(x[None] for x in d)), np.zeros((1, 2, 3)),
                         np.zeros((1, 3)), np.zeros((1, 3)), V[None])
    return line, p[2], d[2]


@pytest.mark.parametrize('rank', [0, 1, 2])
def test_cubic_motion_and_grouping(rank):
    line, a, b = _cubic(rank)
    for cuts, idx in [(None, np.arange(len(Z))), ([1, 4], [0, 1, 4, 6]), ([], [0, 6])]:
        p = line.slabs(cuts)
        assert_allclose(p.boundaries, Z[idx])
        assert_allclose(p.boundary_derivative, V[None, idx])
        assert_allclose(p.reference, np.diff(a[..., idx]), atol=5.e-13, rtol=0.)
        assert_allclose(p.amplitude[0], np.diff(b[..., idx]), atol=2.e-10, rtol=0.)
        assert_allclose(p.defect, 0., atol=3.e-10)
        assert_allclose(p.population.sum(-1), line.reference.electrons)
        assert_allclose(p.population_derivative.sum(-1), line.derivative.electrons)
        assert_allclose(p.shares.sum(axis=-1), p.strength, rtol=1.e-13, atol=1.e-12)
    p = line.slabs([1, 4])
    direct = np.abs(p.amplitude)**2
    terms = p.interference(0, 1)+p.interference(0, 2)+p.interference(1, 2)
    assert_allclose(direct.sum(-1)+terms, p.strength, atol=2.e-12, rtol=1.e-13)
    assert_allclose(p.interference(2, 1), p.interference(1, 2))


def test_cancellation_and_origin_shift():
    line, *_ = _cubic(0)
    p = line.slabs([3])
    q = replace(p, amplitude=np.array([[1.+3.j, -1.-3.j]]))
    assert_allclose(q.strength, 0.)
    assert_allclose(q.interference(0, 1), -20.)
    assert_allclose(q.shares, 0.)
    # Changing the reference origin by s subtracts s from every plane
    # coordinate. The moment changes by +s times the regional population.
    s = .73
    shifted = replace(line, reference=replace(line.reference, distances=Z-s)).slabs([3])
    assert_allclose(shifted.reference, p.reference+s*p.population, atol=1.e-12)
    assert_allclose(shifted.amplitude, p.amplitude+s*p.population_derivative, atol=1.e-12)


def test_raman_profiles():
    m = molecule('HeH')
    v = np.random.default_rng(7).normal(size=(2, m.natm, 3))
    z = np.linspace(-10., 11., 1051)
    kw = dict(bond=(0, 1), fractional=True)
    r = mp2.kernel(_stationary(m), z, v, order=2, **kw)
    state = x2c_spinor.solve(m, light_speed=12., conv_tol_grad=1.e-11)
    opt = spinor.kernel(state, z, v, frequency=.06, damping=.005, **kw)
    for line in (r.first, r.second, opt.total, opt.large, opt.small):
        cuts = [500, 525, 550]
        a = line.slabs(cuts)
        f = line.polarize(E).slabs(cuts)
        assert_allclose(a.total, line.dipole, atol=2.e-8, rtol=0.)
        assert_allclose(f.total, line.polarize(E).dipole, atol=2.e-8, rtol=0.)
        zeta = a.amplitude
        for _ in range(zeta.ndim-2):
            zeta = np.tensordot(zeta, E, axes=([1], [0]))
        assert_allclose(f.amplitude, zeta, atol=2.e-12, rtol=0.)
        assert_allclose(f.defect+f.total, line.polarize(E).dipole, atol=1.e-14)
    assert_allclose(opt.total.slabs().amplitude,
                    opt.large.slabs().amplitude+opt.small.slabs().amplitude, atol=2.e-12)


def test_validation():
    line, *_ = _cubic(1)
    for c in ([1, 1], [2, 1], [-1], [0], [len(Z)-1], [2.5], [True], [[1]], 1):
        with pytest.raises(ValueError, match='cuts'):
            line.slabs(c)
    for z in (Z[::-1], Z[:1], np.zeros_like(Z), Z*np.nan):
        with pytest.raises(ValueError, match='distances'):
            replace(line, reference=replace(line.reference, distances=z)).slabs()
    p = line.slabs([2])
    for i, j in [(1, 1), (-1, 1), (0, 2), (0., 1), (True, 0)]:
        with pytest.raises(ValueError):
            p.interference(i, j)


def test_independent_plane_quadrature():
    from benchmarks.displacement_slabs import check

    r = check('water', frozen=1)
    for key in ('raman', 'hyper'):
        data = r['errors']
        assert max(data[128][key].values()) < 1.e-8
        assert data[32][key]['amplitude'] > 8*data[64][key]['amplitude']
        assert min(r[key]['signed']) < 0.
        assert_allclose(sum(r[key]['signed']), r[key]['strength'], atol=1.e-12)
        # The requested interval excludes part of the molecule.
        assert abs(r[key]['residual']) > .1
