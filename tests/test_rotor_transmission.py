"""Integrating nonlinear gas attenuation, including optically thick narrow lines."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ive, voigt_profile

from electrolites import rotor_profile as rp


@pytest.fixture(params=['cpu', 'gpu'])
def backend(request):
    if request.param == 'gpu':
        cp = pytest.importorskip('cupy')
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip('GPU required')
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip('GPU required')
    return request.param


def test_lorentz_curve_of_growth(backend):
    # Direct integral over the entire real line using scaled modified
    # Bessel functions, corrected for the two remote omitted tails.
    z = np.array([1.e-30, 1.e-8, 1.e-3, 1., 10., 100., 1.e4, 1.e8])
    c, g, m = 1600., 1.e-5, 1.e8
    edges = c+g*np.array([-m, m])
    p = rp.broaden([c], z[:, None]*np.pi*g*1.e-20, np.zeros(len(z)), gamma=g,
                   edges=edges, mass_u=18., column_m2=1.e24, backend=backend)
    t = rp.bin_transmission(p, backend=backend)
    exact = np.pi*g*z*(ive(0, z/2.)+ive(1, z/2.))-2.*g*z/m
    np.testing.assert_allclose(t['equivalent_width'], exact, atol=0., rtol=3.e-12)
    np.testing.assert_allclose(t['mean_transmission']+t['mean_absorptance'], 1., atol=1.e-14)
    assert t['mean_transmission'][0, 0] == 1. and t['mean_absorptance'][0, 0] > 0.
    np.testing.assert_allclose(t['mean_absorptance'][0], p['mean_optical_depth'][0],
                               rtol=1.e-13, atol=0.)
    assert t['mean_transmission'][-1, 0] > .999
    assert np.exp(-p['mean_optical_depth'][-1, 0]) < .21


def test_blank_dark_and_unresolved_limits(backend):
    edges = [1., 1.1, 1.5, 2., 3.]
    for nu, strength, column in (([], [], 1.e26), ([2.], [0.], 1.e26), ([2.], [1.], 0.)):
        p = rp.broaden(nu, strength, 0., mass_u=32., edges=edges, column_m2=column, backend=backend)
        z = rp.bin_transmission(p, backend=backend)
        np.testing.assert_equal(z['mean_transmission'], np.ones(4))
        np.testing.assert_equal(z['mean_absorptance'], np.zeros(4))
        assert z['equivalent_width'] == 0.
    # Positive line area and a delta profile do not determine a pointwise
    # optical depth to exponentiate.
    p = rp.broaden([2.], [1.], 0., mass_u=32., edges=edges, column_m2=1.e20, backend=backend)
    with pytest.raises(ValueError, match='finite-width'):
        rp.bin_transmission(p, backend=backend)


def test_both_complements_at_extreme_depths(backend):
    # The peak optical depth varies by less than 1e-14 across this bin.
    # Evaluate a small transmission independently of a unit absorptance,
    # and a small absorptance independently of a unit transmission.
    z = np.array([1.e-30, 690., 1000.])
    edges = 1000.+np.array([-1.e-9, 1.e-9])
    p = rp.broaden([1000.], np.pi*z[:, None], np.zeros(len(z)), gamma=1.,
                   mass_u=44., edges=edges, column_m2=1.e4, backend=backend)
    t = rp.bin_transmission(p, backend=backend)
    np.testing.assert_allclose(t['mean_transmission'][:, 0], np.exp(-z), atol=0., rtol=2.e-12)
    np.testing.assert_allclose(t['mean_absorptance'][:, 0], -np.expm1(-z), atol=0., rtol=1.e-12)


def test_nonuniform_bins_overlapping_voigts(backend):
    c = 2086.
    # Two blended lines on top of the wing of a third. The smallest
    # bins are narrower than the Doppler width, the outer bins much wider.
    nu = c+np.array([-.0003, .0005, .08])
    edges = c+np.array([-2., -.03, .0001, .0002, .012, .05, .2, 3.])
    line = np.array([2.e-21, 1.e-21, 8.e-22])
    args = dict(mass_u=27.98, gamma=[0., .001, .05], column_m2=2.e23, backend=backend)
    data = rp.broaden(nu, line, 298., edges=edges, **args)
    t = rp.bin_transmission(data, backend=backend)
    expected = []
    for a, b in zip(edges[:-1], edges[1:]):
        # Independent adaptive integral of the total transmission,
        # using coordinates relative to the origin of the test band.
        def integrand(x):
            v = voigt_profile(x-(nu-c), data['sigma'], data['gamma'])
            return np.exp(-2.e19*(line @ v))
        expected.append(quad(integrand, a-c, b-c, epsabs=1.e-28, epsrel=1.e-11)[0]/(b-a))
    np.testing.assert_allclose(t['mean_transmission'], expected, atol=2.e-14, rtol=2.e-11)
    assert np.all(t['mean_transmission'] >= np.exp(-data['mean_optical_depth'])-2.e-14)
    # Add areas before taking the exponential. Saturation makes the
    # equivalent width smaller than the sum of the isolated line widths.
    width = 0.
    for i in range(3):
        d = rp.broaden(nu, line*np.eye(3)[i], 298., edges=edges, **args)
        width += rp.bin_transmission(d, backend=backend)['equivalent_width']
    assert width > 1.05*t['equivalent_width']
    union = rp.broaden(nu, line, 298., edges=edges[[0, -1]], **args)
    q = rp.bin_transmission(union, backend=backend)
    np.testing.assert_allclose(q['equivalent_width'], t['equivalent_width'], rtol=2.e-12)
    assert q['panels'] > 1
    assert q['absorptance_error'][0] < 1.e-9


def test_narrow_saturated_gaussian_and_finite_dark_background(backend):
    x = 1300.
    edges = np.array([1200., 1210., 1400.])
    # The sampled line centre is many orders of magnitude narrower than
    # the parent bin. Gaussian equivalent width from an independent
    # integral in units of the thermal standard deviation.
    p = rp.broaden([x], [1.e-18], .001, mass_u=45., edges=edges,
                   column_m2=1.e28, backend=backend)
    t = rp.bin_transmission(p, backend=backend)
    sd = p['sigma'][0]
    peak = 1.e6/(sd*np.sqrt(2.*np.pi))
    w = 2*sd*quad(lambda y: -np.expm1(-peak*np.exp(-.5*y*y)), 0., 50.,
                  epsabs=1.e-13, epsrel=1.e-13)[0]
    np.testing.assert_allclose(t['equivalent_width'], w, rtol=1.e-11, atol=0.)
    assert t['mean_absorptance'][0] == 0.
    assert t['mean_transmission'][1] > .99999
    assert p['mean_optical_depth'][1] > 5000.
    with pytest.raises(RuntimeError, match='max_refine'):
        rp.bin_transmission(p, backend=backend, max_refine=0, atol=1.e-15, rtol=1.e-13)


def test_failure_guards_and_inconsistent_linear_control():
    p = rp.broaden([2.], [1.e-20], 200., mass_u=27., edges=[1., 3.], column_m2=1.e23)
    for bad in (None, {}, dict(p, sigma=[-.1]), dict(p, edges=[3., 1.]),
                dict(p, column_m2=-1.), dict(p, intensity=[[.1]])):
        with pytest.raises(ValueError):
            rp.bin_transmission(bad)
    for opts in (dict(rtol=0.), dict(atol=-1.), dict(backend='invalid'),
                 dict(max_refine=-1), dict(max_panels=True)):
        with pytest.raises(ValueError):
            rp.bin_transmission(p, **opts)
    with pytest.raises(RuntimeError, match='max_panels'):
        rp.bin_transmission(p, max_panels=10)
    with pytest.raises(ArithmeticError, match='optical depth'):
        rp.bin_transmission(dict(p, mean_optical_depth=p['mean_optical_depth']*2.))
    with pytest.raises(ArithmeticError, match='transparent'):
        rp.bin_transmission(dict(p, intensity=[0.]))
    with pytest.raises(ValueError, match='resolution'):
        rp.bin_transmission(dict(p, sigma=[1.e-20]))
