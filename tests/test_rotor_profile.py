"""Unit and normalization checks of thermal line shapes and bin integrals."""
import numpy as np
import pytest
from scipy.constants import Boltzmann, atmosphere, atomic_mass, c
from scipy.integrate import quad
from scipy.special import erf, voigt_profile

from benchmarks.rotor_band import co
from benchmarks.rotor_lte import d2o
from electrolites import rotor_profile as rp
from electrolites._rotor_profile_bins import _rule, probabilities
from electrolites.vibrational_rotor import SpinStatistics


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


def test_doppler_pressure_and_column_units(backend):
    # All temperatures are in K, and all pressures supplied in Pa.
    t = np.array([148., 296., 592.])
    p = np.array([0., atmosphere, atmosphere/2])
    air = rp.air_self(t, p, self_pa=p/4, gamma_air=[.04, .08], n_air=[.5, .7],
                      gamma_self=.12, delta_air=[.01, -.004])
    factor = np.sqrt(2.)
    np.testing.assert_allclose(air['gamma'], [[0., 0.], [.06, .09],
                                              [.03/factor, .045/2**.7]])
    np.testing.assert_allclose(air['shift'], [[0., 0.], [.01, -.004], [.005, -.002]])
    nu = np.array([1500., 1501.])
    mu = np.array([1.e-24, 2.e-24])
    x = np.array([1498., 1500., 1500.01, 1500.996, 1501., 1510.])
    column = np.array([1.e20, 5.e26, 1.e13])
    d = rp.broaden(nu, np.tile(mu, (3, 1)), t, grid=x, mass_u=18.01, **air,
                   column_m2=column, components=True, backend=backend)
    # HWHM computed using kg/molecule with the unshifted frequency.
    hwhm = nu*np.sqrt(2*np.log(2)*Boltzmann*t[:, None]/(18.01*atomic_mass*c**2))
    np.testing.assert_allclose(d['sigma']*np.sqrt(2*np.log(2)), hwhm)
    for i in range(3):
        centre = nu+air['shift'][i]
        f = voigt_profile(x-centre[:, None], d['sigma'][i, :, None], air['gamma'][i, :, None])
        np.testing.assert_allclose(d['components'][i], mu[:, None]*f, rtol=1.e-12, atol=0.)
        np.testing.assert_allclose(d['cross_section'][i], mu @ f, atol=0.)
    np.testing.assert_allclose(d['cross_section_m2'], 1.e-4*d['cross_section'], atol=0.)
    tau = d['cross_section']*column[:, None]/1.e4
    np.testing.assert_allclose(d['optical_depth'], tau)
    np.testing.assert_allclose(d['transmission'], np.exp(-tau), rtol=2.e-13, atol=0.)
    # The absorptance must retain all its digits even if transmission rounds to one.
    np.testing.assert_allclose(d['absorptance'][-1], tau[-1], rtol=2.e-13, atol=0.)
    assert d['transmission'][-1, -1] == 1. and d['absorptance'][-1, -1] > 0.


def test_zero_temperature_and_pure_widths(backend):
    edges = np.array([-5., 1., 3., 3.1, 5., 6., 7.])
    d = rp.broaden([1., 3., 3.05, 8.], [3., 2., 1., .5], 0., mass_u=28., edges=edges,
                   components=True, backend=backend)
    np.testing.assert_equal(d['line_fraction'], [.5+.5, 1., 1., 0.])
    np.testing.assert_equal(d['bin_area'], [1.5, 2.5, 2., 0., 0., 0.])
    np.testing.assert_allclose(d['bin_area'], np.diff(edges)*d['components'].sum(axis=0))
    outer = rp.broaden([1., 7.], [1., 1.], 0., mass_u=1., edges=edges[1:], backend=backend)
    np.testing.assert_equal(outer['line_fraction'], [.5, .5])
    # Positive pressure shift raises the peak, even in the pure Lorentz limit.
    a = rp.broaden([3.], [1.], 0., mass_u=2., gamma=.04, shift=.1, grid=edges,
                   backend=backend)
    assert a['cross_section'].argmax() == 3
    np.testing.assert_allclose(a['cross_section'][3], 1./(np.pi*.04))
    b = rp.broaden([3.], [1.], 0., mass_u=2., gamma=.04, shift=.1, edges=edges,
                   backend=backend)
    np.testing.assert_allclose(b['bin_area'], np.diff(np.arctan((edges-3.1)/.04))/np.pi,
                               rtol=2.e-13)
    assert b['line_fraction'][0] < 1.
    # A Gaussian centred inside a widely spaced bin is missed by point sampling.
    c = rp.broaden([3.05], [1.], 300., mass_u=30., grid=edges, backend=backend)
    np.testing.assert_equal(c['cross_section'], 0.)
    d = rp.broaden([3.05], [1.], 300., mass_u=30., edges=edges, backend=backend)
    assert d['bin_area'][2] == pytest.approx(1., abs=1.e-14)
    x = 3.05+d['sigma'][0]*np.array([-3., -1., 0., 1., 2.])
    y = rp.broaden([3.05], [1.], 300., mass_u=30., edges=x, backend=backend)
    np.testing.assert_allclose(y['bin_area'], .5*np.diff(erf((x-3.05)/d['sigma'][0]/np.sqrt(2.))))


def _quad(sigma, gamma, lo, hi):
    # Integrate the *point* profile. Invert coordinates for far tails.
    scale = max(sigma, gamma)
    if lo*hi > 0. and min(abs(lo), abs(hi)) >= 12.*scale:
        return quad(lambda x: voigt_profile(scale/x, sigma, gamma)*scale/x**2,
                    scale/hi, scale/lo, epsabs=1.e-280, epsrel=1.e-12)[0]
    return quad(lambda x: voigt_profile(x, sigma, gamma), lo, hi,
                epsabs=1.e-280, epsrel=1.e-12)[0]


def test_integrals_against_independent_adaptive_quadrature(backend):
    if backend == 'gpu':
        import cupy as xp
    else:
        xp = np
    rule = _rule(xp)
    edges = np.array([-1.e8, -1.e3, -47., -15., -10., -3., -1.81, -.402, -.07, -1.e-4,
                      -1.e-13, 0., 1.e-14, .641, 2., 5., 9., 15., 24., 27., 48., 1.e3, 1.e8])
    for gamma in (0., 1.e-24, 1.e-20, 1.e-10, 1.e-5, .01, .1, .5, 1.,
                  np.nextafter(np.sqrt(2.), 0.), np.sqrt(2.), 1.5, 20., 1.e6, 1.e11):
        x = max(1., gamma)*edges
        y = xp.asarray(x)
        p = probabilities(xp, y[:-1], y[1:], xp.diff(y), 1., gamma, rule)
        a = p if xp is np else p.get()
        b = [_quad(1., gamma, lo, hi) for lo, hi in zip(x[:-1], x[1:])]
        np.testing.assert_allclose(a, b, atol=1.e-260, rtol=2.e-12)
        assert np.all(a >= 0.)
        assert a.sum() <= 1.+1.e-14


def test_area_conservation_over_nonuniform_subdivisions(backend):
    # Nine P/R lines straddling different bins, one too narrow to sample.
    s = co()
    x = s['wavenumber']
    centre = x+np.linspace(-.05, .05, len(x))
    args = dict(temperature=[2., 50., 296.], mass_u=27.99491462, partition='model',
                shift=centre-x, components=True, column_m2=1.e17, backend=backend,
                gamma=[0., 1.e-16, 1.e-10, .0003, .003, .007, .03, .08, 1.])
    fine = np.unique(np.r_[centre, centre-1.e-7, centre+.01, 2100., 2200.])
    d = rp.spectrum(s, edges=fine, **args)
    a = rp.spectrum(s, edges=fine[[0, -1]], **args)
    intensity = d['lte']['intensity']
    np.testing.assert_allclose(d['line_fraction'], a['line_fraction'], atol=2.e-14, rtol=0.)
    np.testing.assert_allclose(d['components'] @ np.diff(fine), d['line_fraction']*intensity,
                               atol=0., rtol=2.e-13)
    np.testing.assert_allclose(d['bin_area'].sum(axis=1), a['bin_area'][:, 0], atol=0.)
    np.testing.assert_allclose(d['mean_optical_depth'], d['cross_section']*1.e13, atol=0.)
    assert 'transmission' not in d
    assert np.all(d['line_fraction'][:, -1] < .999)
    # Vary line strengths, using the same statistical state at each temperature.
    unit = rp.broaden(x, np.ones_like(intensity), args['temperature'],
                      mass_u=args['mass_u'], edges=fine, shift=args['shift'],
                      gamma=args['gamma'], backend=backend)
    np.testing.assert_equal(d['line_fraction'], unit['line_fraction'])


def test_exchange_species_and_missing_lines(backend):
    data = d2o()
    lines = data['lines']
    spin = SpinStatistics('2H', electronic_parity=1, vibrational_parity=1, exchange_axis=1)
    d = rp.spectrum(lines, 300., mass_u=20.0231, partition=3*349.6395, spin=spin,
                    edges=[9., 14., 22.], backend=backend)
    np.testing.assert_allclose(d['bin_area'], data['result']['intensity'], atol=0.)
    np.testing.assert_equal(d['lte']['ortho'], [False, True])
    dark = rp.broaden([], np.empty((2, 0)), [5., 10.], mass_u=27., edges=[1., 2., 3.],
                      components=True, backend=backend)
    np.testing.assert_equal(dark['cross_section'], np.zeros((2, 2)))
    assert dark['line_fraction'].shape == (2, 0) and dark['components'].shape == (2, 0, 2)


def test_bad_profiles_and_environment():
    for opts in (dict(grid=None), dict(edges=[0., 2.]), dict(grid=[1., 1.]),
                 dict(grid=None, edges=[2.]), dict(mass_u=0.), dict(shift=-1.),
                 dict(gamma=-1.e-6), dict(temperature=0.), dict(temperature=-1.),
                 dict(column_m2=-3.), dict(intensity=[-1.]), dict(intensity=[1., 2.]),
                 dict(intensity=[np.inf]), dict(wavenumber=[0.]), dict(backend='other'),
                 dict(components=1), dict(temperature=[300., 250.], intensity=[[1.]])):
        args = dict(wavenumber=[1.], intensity=[.1], temperature=300., mass_u=7., grid=[1.])
        with pytest.raises(ValueError):
            rp.broaden(**dict(args, **opts))
    for opts in (dict(self_pa=1.), dict(gamma_air=-.2), dict(temperature=0.),
                 dict(self_pa=2.e5, gamma_self=.1), dict(pressure_pa=-1.),
                 dict(reference=0.), dict(delta_air=np.nan), dict(gamma_air=[.1, .2], n_air=[1]*3)):
        args = dict(temperature=296., pressure_pa=1.e5, gamma_air=.07, n_air=.6)
        with pytest.raises(ValueError):
            rp.air_self(**dict(args, **opts))
