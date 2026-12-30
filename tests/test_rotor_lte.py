"""Einstein rates, thermal detailed balance and absolute rotor intensities."""
import numpy as np
import pytest
from scipy.constants import Boltzmann, Planck, c

from benchmarks.rotor_lte import CATALOG, convergence, ocs, ocs_lines
from electrolites import anharmonic as an, rotor_lines as rl, rotor_lte as lt


def _band(max_j=3):
    lower = dict(rotational=np.array([1.8, .93, .72])/an.CM)
    upper = dict(rotational=np.array([1.77, .95, .7])/an.CM)
    return rl.band(lower, upper, 45./an.CM, [.41, -.33, .16], max_j, distortion=False)


def test_ocs_catalogs_and_external_partition():
    x = ocs()
    # The CDMS intensity is the base-ten logarithm in nm^2 MHz to four places.
    np.testing.assert_allclose(x['computed'], x['logged'], atol=.00005, rtol=0.)
    np.testing.assert_allclose(x['direct'], x['published'], rtol=5.e-4, atol=0.)
    np.testing.assert_allclose(x['replay'], x['published'], rtol=3.e-5, atol=0.)
    assert .11 < x['coverage'] < .112
    s = ocs_lines()
    limited = lt.absorption(s, 300., partition='model')
    assert np.sum(limited['lower_population']) == pytest.approx(1.)
    np.testing.assert_allclose(limited['intensity']*x['coverage'],
                               10**x['computed']/CATALOG, atol=0., rtol=2.e-14)
    # A converged rigid-rotor sum is well over the 10-shell population.
    wide = lt.absorption(ocs_lines(150), 300., partition='model')
    assert wide['edge_population'] < 1.e-8
    assert abs(wide['partition']/1028.6544-1) < 1.e-3


def test_linear_oscillator_strength_and_stimulated_emission():
    s = ocs_lines(5)
    t = np.array([0., 1.e-315, 6., 80., 1.e20])
    d = lt.absorption(s, t, partition='model')
    j = np.arange(1, 6)
    # NIST atomic unit E1 conversion with wavelength in angstrom.
    expected = 2.0261e18*s['strength']/((1.e8/s['wavenumber'])**3*(2*j+1))
    np.testing.assert_allclose(d['einstein_a'], expected, rtol=2.e-5, atol=0.)
    np.testing.assert_equal(d['upper_weight'], 2*j+1)
    np.testing.assert_equal(d['lower_weight'], 2*j-1)
    np.testing.assert_equal(d['intensity'][1], d['intensity'][0])
    np.testing.assert_equal(d['intensity'][0, 1:], 0.)
    assert d['intensity'][0, 0] > 0.
    assert d['partition'][0] == 1
    assert d['partition'][-1] == pytest.approx(36.)
    # Direct subtraction at kT >> h nu loses every digit. The leading
    # linear-in-frequency term survives with expm1.
    nu = s['wavenumber']
    z = Planck*100*c*nu/Boltzmann/t[-1]
    assert np.all(1-np.exp(-z) == 0.)
    high = d['einstein_a']*(2*j+1)*z/(8*np.pi*100*c*nu**2*36)
    np.testing.assert_allclose(d['intensity'][-1], high, rtol=1.e-14, atol=0.)


def test_band_balance_and_full_manifolds():
    s = _band()
    t = 30.
    d = lt.absorption(s, t, partition='model')
    lo, hi = s['lower'], s['upper']
    gl, gu = d['lower_weight'], d['upper_weight']
    pl, pu = d['lower_population'][lo], d['upper_population'][hi]
    assert set(s['branch']) == set('PQR')
    assert np.sum(d['lower_population'])+np.sum(d['upper_population']) == pytest.approx(1.)
    # Net absorption as the difference of the two Einstein B terms.
    # Each group population already includes its full degeneracy.
    cross = (pl*gu/gl-pu)*lt.einstein_a(s)/(8*np.pi*100*c*s['wavenumber']**2)
    np.testing.assert_allclose(d['intensity'], cross, atol=0., rtol=2.e-13)
    np.testing.assert_allclose(np.log(pl/pu*gu/gl), Planck*100*c*s['wavenumber']/Boltzmann/t)
    assert np.all(d['intensity'] > 0)
    # Removing all observable lines must leave the level partition unchanged.
    dark = dict(s, **{k: s[k][:0] for k in ('lower', 'upper', 'strength', 'wavenumber')})
    result = lt.absorption(dark, [t], partition='model')
    assert result['intensity'].shape == (1, 0)
    np.testing.assert_allclose(result['partition'], [d['partition']])
    np.testing.assert_equal(result['lower_population'][0], d['lower_population'])
    assert lt.einstein_a(rl.spectrum(dict(rotational=[.2]*2), 1., 0,
                                     distortion=False)).size == 0


def test_multiplet_sums_and_thermal_limits():
    t = dict(rotational=[1./an.CM]*3)
    s = rl.spectrum(t, [1., 0., 0.], 2, distortion=False)
    # The J=1 level has three K and three M values. The moment sum
    # out of J=0 is unity. Divide it by nine for the downward A.
    np.testing.assert_equal(s['levels']['degeneracy'], [1, 9, 25])
    x = lt.absorption(s, 0., partition='model')
    y = lt.absorption(rl.spectrum(dict(rotational=[1./an.CM]*2), 1., 2, distortion=False),
                      0., partition='model')
    assert x['einstein_a'][0]/y['einstein_a'][0] == pytest.approx(1/3)
    assert x['intensity'][0]/y['intensity'][0] == pytest.approx(1.)
    assert x['edge_population'] == 0.


def test_spin_multiplicity_abundance_and_energy_reference():
    s = _band(1)
    t = np.array([0., 75.])
    a = lt.absorption(s, t, partition='model')
    b = lt.absorption(s, t, partition='model', spin_weight=6, abundance=.13)
    np.testing.assert_allclose(b['partition'], a['partition']*6)
    np.testing.assert_allclose(b['intensity'], a['intensity']*.13, atol=0.)
    np.testing.assert_equal(b['einstein_a'], a['einstein_a'])
    np.testing.assert_equal(b['lower_weight'], a['lower_weight']*6)
    c2 = Planck*c*100/Boltzmann
    z = lt.absorption(s, t, partition=b['partition'], spin_weight=6,
                      energy_offset=400./an.CM)
    np.testing.assert_equal(z['intensity'][0], 0.)
    np.testing.assert_allclose(z['intensity'][1], a['intensity'][1]*np.exp(-400*c2/t[1]),
                               atol=0., rtol=1.e-13)
    np.testing.assert_equal(lt.absorption(s, t, partition='model', abundance=0.)['intensity'], 0.)


def test_invalid_parameters_and_mismatched_levels():
    s = ocs_lines()
    for temp in ([-1], [[2]], np.nan):
        with pytest.raises(ValueError):
            lt.absorption(s, temp, partition='model')
    for bad in ('full', 0., -1., np.inf, [5., 3.], 1.):
        with pytest.raises(ValueError):
            lt.absorption(s, 300., partition=bad)
    for option in (dict(abundance=-1.), dict(abundance=1.1), dict(energy_offset=.1),
                   dict(spin_weight=True), dict(spin_weight=.5), dict(spin_weight=0)):
        with pytest.raises(ValueError):
            lt.absorption(s, 300., partition='model', **option)
    for changed in (dict(wavenumber=s['wavenumber']*100), dict(strength=-s['strength']),
                    dict(upper=s['lower']), dict(lower=s['lower']+3)):
        with pytest.raises(ValueError):
            lt.einstein_a(dict(s, **changed))


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
def test_hdo_reference(backend):
    if backend == 'gpu':
        cp = pytest.importorskip('cupy')
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip('GPU required')
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip('GPU required')
    (s, d), (_, extended) = convergence(backend == 'gpu', cutoffs=(4, 8))
    assert (s['lower'] == 0).sum() == 2
    assert (d['intensity'][0] > 0.).sum() == 2
    assert d['partition'][0] == 6
    assert np.all(d['intensity'] >= 0.)
    ratio = d['intensity'].sum(axis=1)/extended['intensity'].sum(axis=1)
    np.testing.assert_allclose(ratio[:2], 1., rtol=1.e-12)
    assert d['edge_population'][-1] > .1 and ratio[-1] < .9
    if backend == 'gpu':
        base, ref = next(convergence())
        for key in ('lower', 'upper'):
            np.testing.assert_equal(s[key], base[key])
        for key in ('partition', 'einstein_a', 'intensity'):
            error = abs(d[key]-ref[key]).max()/ref[key].max()
            print(key, 'max error relative to peak', error)
            assert error < 1.e-7
