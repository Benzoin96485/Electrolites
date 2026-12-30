"""Band inversions and Raman profiles, including independent intermediate-state sums."""
import json

import numpy as np
import pytest
from pyscf.data import nist
from scipy.integrate import quad_vec
from scipy.special import factorial

from benchmarks import asa as benchmark
from electrolites import asa, rraman

CASES = json.loads(benchmark.DATA.read_text())['cases']
GRID = np.linspace(15500., 22500., 141)
WN = nist.HARTREE2WAVENUMBER


@pytest.mark.parametrize('name', CASES)
def test_orca_asa(name):
    r = benchmark.compare(CASES[name])
    assert r['absorption'] < 5.e-5
    assert r['converged'] and r['rank'] == r['nvar']
    assert max(r.get('e00_absolute', 0.), r.get('energy_absolute', 0.)) < .005
    assert r['dipole_absolute'] < .00003
    assert max(r['gamma_absolute'], r['sigma_absolute']) < .04
    assert r['fit_absorption'] < 3.e-5
    if name in benchmark.IMDHO:
        assert r['displacement_absolute'] < 1.e-5
        assert r['raman'] < .00018
        assert r['fit_raman'] < .00013


def test_voigt_components_and_strength():
    x = np.linspace(12000., 24000., 1201)
    a = asa.bands(x, [17500., 19000.], [.73, .18], gamma=[0., 85.], sigma=[320., 0.])
    expected = a['fosc'][0]*np.exp(-.5*((x-17500.)/320.)**2)/(320*np.sqrt(2*np.pi))
    lorentz = a['fosc'][1]*85/np.pi/((x-19000.)**2+85**2)
    np.testing.assert_allclose(a['components'].sum(axis=1), a['absorption'])
    # Conventional integrated oscillator strength conversion.
    np.testing.assert_allclose(4.32e-9*a['components']*a['energy']/x[:, None],
                               np.column_stack((expected, lorentz)), rtol=.002, atol=1e-20)


@pytest.mark.parametrize('sigma', [0., 7., 18., 200.])
def test_inhomogeneous_profiles_against_poles(sigma):
    # One independent Poisson sum for each detuning, then a static average
    # over the gap. The same ensemble must be used for both final states.
    x = np.array([1400., 18110., 18540., 19200., 21530.])
    freq, k, e, mu, gamma = 950., -.95, 18500., .62, 160.
    a = asa.profiles([freq], [k], e, mu, grid=GRID, laser=x, gamma=gamma, sigma=sigma, order=2)
    np.testing.assert_array_equal(a['band'], [[0, -1], [0, 0]])
    n = np.arange(24)
    d = k/np.sqrt(2.)
    prob = np.exp(-d*d)*d**(2*n)/factorial(n)
    coeff = np.column_stack((d-n/d, (d*d-2*n+n*(n-1)/(d*d))/np.sqrt(2.)))

    def poles(z):
        denom = e+z*sigma+n*freq-x[:, None]-1j*gamma
        activity = 12*mu**4*abs((prob*WN/denom) @ coeff)**2
        return np.exp(-z*z/2)/np.sqrt(2*np.pi)*activity

    expected = quad_vec(poles, -10., 10., epsrel=1.e-12)[0]
    np.testing.assert_allclose(a['activity'], expected, rtol=2.e-8)
    np.testing.assert_allclose(a['raman'], expected*(x/WN)[:, None]*
                               (np.maximum(x[:, None]-[freq, 2*freq], 0.)/WN)**3, rtol=2.e-8)
    assert a['raman'][0, 1] == 0.


def test_uniform_complex_scan_and_rotation():
    args = ([525., 700.], [-1.25, .6], 19000., [.3, .4, 0.])
    z = rraman.spectrum(*args, laser=GRID, gamma=125., sigma=85.)
    select = [0, 1, 24, 30, 110, 140]
    direct = rraman.spectrum(*args, laser=GRID[select], gamma=125., sigma=85.)
    np.testing.assert_allclose(z['polarizability'][select], direct['polarizability'], atol=1.e-10)
    a = asa.profiles(*args[:3], .5, grid=GRID, gamma=125., order=2)
    b = rraman.spectrum(*args, laser=GRID, gamma=125., sigma=0.)
    np.testing.assert_allclose(a['activity'], b['activity'])
    np.testing.assert_array_equal(a['shift'], b['frequency'])
    np.testing.assert_allclose(a['raman'], b['intensity']*GRID[:, None]/(GRID[:, None]-a['shift']))


def test_fixed_mask_and_contaminated_data():
    y = asa.bands(GRID, [17510., 19300.], [.7, .5], sigma=[390., 510.])['absorption']
    y[22] = 1.e8
    w = np.ones(len(y))
    w[22] = 0.
    fit = asa.fit_bands(GRID, y, [17450., 19300.], [.7, .43], sigma=[390., 510.], weights=w,
                        vary=dict(energy=[True, False], dipole=[False, True]),
                        bounds=dict(energy=(17000., 18000.)))
    assert fit['converged'] and fit['variables'] == ['energy[0]', 'dipole[1]']
    np.testing.assert_allclose(fit['energy'], [17510., 19300.], atol=1.e-7, rtol=0)
    np.testing.assert_allclose(fit['dipole'], [.7, .5], rtol=1.e-9)
    assert fit['absorption_residual'][22] < -1.e7
    limited = asa.fit_bands(GRID, y, 17450., .5, sigma=390., weights=w, max_nfev=1)
    assert not limited['converged']


def test_raman_only_shared_scale_and_displacement_sign():
    laser = np.linspace(18000., 20900., 71)
    a = asa.profiles([640., 875.], [.6, .9], 18750., .7, gamma=160., grid=GRID, laser=laser)
    r = asa.fit_profiles([640., 875.], [-.5, 1.], 18800., .4, gamma=150., grid=GRID,
                         laser=laser, raman=3*a['raman'])
    assert r['converged'] and r['dipole'] == .4
    np.testing.assert_allclose(r['displacement'], [-.6, .9], atol=1.e-7)
    assert r['raman_scale'] == pytest.approx(3*(.7/.4)**4)
    assert abs(r['e00']-18750.) < 1.e-5
    with pytest.raises(ValueError, match='cannot determine'):
        asa.fit_profiles([640., 875.], [.5, 1.], 18800., .4, gamma=150., grid=GRID,
                         laser=laser, raman=a['raman'], vary=dict(dipole=True))


def test_absorption_only_and_dark_band():
    y = asa.profiles([875.], [.65], 18750., .72, grid=GRID, gamma=0., sigma=200., order=0)
    r = asa.fit_profiles([875.], [.6], 18700., .63, grid=GRID, gamma=0., sigma=200.,
                         absorption=y['absorption'])
    assert 'raman' not in r and r['gamma'] == 0.
    np.testing.assert_allclose(r['displacement'], [.65])
    dark = asa.profiles([700.], [0.], 18750., .72, grid=GRID)
    np.testing.assert_array_equal(dark['raman'], 0.)
    with pytest.raises(ValueError, match='nonzero'):
        asa.profiles([700.], [0.], 18750., .72, grid=GRID, car=.5)


@pytest.mark.parametrize('kw', [
    dict(energy=[-1.]), dict(dipole=-.1), dict(gamma=-2.), dict(sigma=0.),
    dict(energy=[18000., 19000.], dipole=[.1, .2, .3]), dict(vary={}),
    dict(vary=dict(dipole=1)), dict(vary=dict(gamma=True)), dict(bounds=dict(a=(0., 1.))),
    dict(bounds=dict(energy=(20000., 21000.))), dict(weights=-1.), dict(weights=0.),
    dict(max_nfev=0), dict(absorption=GRID[:20]), dict(absorption=np.zeros_like(GRID)),
])
def test_bad_band_input(kw):
    args = dict(grid=GRID, absorption=GRID, energy=18100., dipole=.8, sigma=190.)
    with pytest.raises(ValueError):
        asa.fit_bands(**dict(args, **kw))


@pytest.mark.parametrize('kw', [
    dict(backend='cuda'), dict(order=True), dict(order=3), dict(gamma=0., sigma=180.), dict(sigma=-1.),
    dict(laser=[100., 99.]), dict(laser=[-1.]), dict(car=-.1), dict(order=0, laser=[19000.]),
])
def test_bad_profile_input(kw):
    with pytest.raises(ValueError):
        asa.profiles([600.], [.3], 18000., .5, grid=GRID, **kw)
