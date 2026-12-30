"""Einstein rates, thermal detailed balance and absolute rotor intensities."""
from dataclasses import replace

import numpy as np
import pytest
from pyscf.data import nist
from scipy.constants import Boltzmann, Planck, c
from scipy.linalg import expm

from benchmarks.rotor_lte import CATALOG, convergence, d2o, ocs, ocs_lines, separated, water
from electrolites import anharmonic as an, rotor_lines as rl, rotor_lte as lt
from electrolites import rotor_distortion as rd
from electrolites.vibrational_rotor import SpinStatistics, ensemble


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
    dark = dict(s, **{k: s[k][:0] for k in ('lower', 'upper', 'strength', 'wavenumber', 'energy')})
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
    for changed in (dict(wavenumber=s['wavenumber']*100), dict(energy=s['energy']*2),
                    dict(strength=-s['strength']), dict(lower_levels=s['levels']),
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


def test_d2o_ortho_para_catalog():
    x = d2o()
    # The printed Eq. 2 coefficient is slightly smaller than the SI value.
    np.testing.assert_allclose(x['computed'], x['logged'], atol=5.5e-5, rtol=0.)
    np.testing.assert_allclose(x['replay'], x['logged'], atol=5.e-5, rtol=0.)
    np.testing.assert_allclose(x['computed']-x['replay'], 7.21e-6, atol=1.e-7, rtol=0.)
    s, d = x['lines'], x['result']
    np.testing.assert_equal(d['ortho'], [False, True])
    np.testing.assert_equal(d['upper_weight'], [9, 18])
    np.testing.assert_equal(d['lower_weight'], [9, 6])
    np.testing.assert_equal(s['levels']['parity'], [1, -1, 1, -1])
    np.testing.assert_allclose(s['strength']/(s['dipole'] @ s['dipole']), [1.5, 1.])


def test_separate_external_spin_partitions():
    z = separated()
    np.testing.assert_allclose(z['computed'], z['logged'], atol=.00005, rtol=0.)
    np.testing.assert_allclose(z['ground'], [2.1142, 348.4580], atol=.00014, rtol=0.)
    spin = SpinStatistics('2H', electronic_parity=1, vibrational_parity=1, exchange_axis=1)
    s = d2o()['lines']
    temps = np.array([0., 1.e-300, 5., 300.])
    q = dict(ortho=6*np.array([1., 1., 1.0090, 116.1527]),
             para=3*np.array([3., 3., 3.1443, 123.1026]))
    eq = lt.absorption(s, temps, partition=q, spin=spin)
    combined = eq['partition']
    np.testing.assert_allclose(combined[:2], 6.)
    np.testing.assert_allclose(combined[2:], z['ground']*3.)
    joint = lt.absorption(s, temps, partition=combined, spin=spin)
    for key in ('lower_population', 'upper_population', 'intensity'):
        np.testing.assert_allclose(eq[key], joint[key], atol=0., rtol=2.e-13)
    ortho, para, mixed = (lt.absorption(s, temps, partition=q,
                                        spin=replace(spin, ortho_fraction=x))
                          for x in (1., 0., .25))
    assert mixed['partition'] is None
    np.testing.assert_allclose(mixed['intensity'],
                               .25*ortho['intensity']+.75*para['intensity'], atol=0.)
    np.testing.assert_equal(mixed['intensity'][0], mixed['intensity'][1])
    np.testing.assert_allclose(mixed['ortho_population'][:2], .25)
    np.testing.assert_allclose(mixed['para_population'][:2], .75)
    # At 2.725 K the rounded para Q printed to four decimal places falls
    # slightly below the included two para levels, using these term values.
    for bad in (dict(ortho=6*1.0001, para=3*3.0113), dict(ortho=10.)):
        with pytest.raises(ValueError):
            lt.absorption(s, 2.725, spin=spin, partition=bad)
    with pytest.raises(ValueError, match='separate'):
        lt.absorption(s, temps, partition=q)


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_exact_exchange_blocks(axis):
    for j in range(1, 6):
        x, y = rl._half_turn(j, axis)
        rotation = expm(-1j*np.pi*rd._angular(j)[axis])
        np.testing.assert_allclose(x @ x.T-y @ y.T, rotation, atol=1.e-13)
        np.testing.assert_allclose(x @ x.T+y @ y.T, np.eye(2*j+1), atol=1.e-13)
    # A spherical shell is exactly degenerate. Its two exchange species
    # must stay separate even when energy_tol exceeds the complete spread.
    t = dict(rotational=[1.]*3)
    s = rl.band(t, t, 30., np.eye(3)[axis], 3, distortion=False, exchange_axis=axis,
                energy_tol=1.e-8)
    for group in ('lower_levels', 'upper_levels'):
        z = s[group]
        for j in range(z['j'].max()+1):
            for sign in (1, -1):
                keep = (z['j'] == j) & (z['parity'] == sign)
                number = sum((-1)**abs(k) == sign for k in range(-j, j+1))
                assert z['degeneracy'][keep].sum() == (2*j+1)*number
    np.testing.assert_equal(s['lower_levels']['parity'][s['lower']],
                            s['upper_levels']['parity'][s['upper']])
    np.testing.assert_allclose(s['strength_sum'], s['lower_levels']['degeneracy'])


def _top(axis):
    # An invariant quartic with a mixed pair of body components.
    m = np.array([[.71, .21, -.15], [.21, .54, .32], [-.15, .32, .35]])
    sign = np.where(np.arange(3) == axis, 1, -1)
    other = sign[:, None]*m*sign
    tau = -2.e-4*(np.einsum('ij,kl->ijkl', m, m)+np.einsum('ij,kl->ijkl', other, other))
    return dict(rotational=np.array([2.89, 1.69, 1.03])/an.CM, tau=tau/an.CM)


@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize('isotope,n,statistics', [('1H', 2, -1), ('2H', 3, 1)])
def test_project_nuclear_products_and_quartic_states(axis, isotope, n, statistics):
    t = _top(axis)
    spin = SpinStatistics(isotope, electronic_parity=1, vibrational_parity=1,
                          exchange_axis=axis)
    s = rl.spectrum(t, np.eye(3)[axis], 3, exchange_axis=axis)
    plain = rl.spectrum(t, np.eye(3)[axis], 3)
    for key in ('wavenumber', 'strength'):
        np.testing.assert_allclose(s[key], plain[key], rtol=1.e-10, atol=1.e-12)
    # Explicit pair-spin product representation of the permutation.
    # Project the unreduced rotational matrix times each spin basis vector
    # onto the required total exchange character.
    swap = np.eye(n*n)[np.arange(n*n).reshape(n, n).T.ravel()]
    energies, weights = [], []
    for j in range(4):
        u = expm(-1j*np.pi*rd._angular(j)[axis])
        projector = .5*(np.eye(n*n*(2*j+1))+statistics*np.kron(swap, u))
        h, q = rd.block(t, j)
        value, coefficients = np.linalg.eigh(h+q)
        for e, v in zip(value, coefficients.T):
            basis = np.kron(np.eye(n*n), v[:, None])
            energies.append(e*an.CM)
            weights.append((2*j+1)*np.trace(basis.conj().T @ projector @ basis).real)
    p = lt.absorption(s, 22., partition='model', spin=spin)
    w = np.array(weights)*np.exp(-np.array(energies)*100*Planck*c/Boltzmann/22.)
    np.testing.assert_allclose(p['lower_weight'], np.array(weights)[s['lower']])
    np.testing.assert_allclose(p['upper_weight'], np.array(weights)[s['upper']])
    np.testing.assert_allclose(p['partition'], w.sum())
    np.testing.assert_allclose(p['lower_population'], w/w.sum())
    np.testing.assert_allclose(p['ortho_population']+p['para_population'], 1.)


@pytest.mark.parametrize('isotope', ['1H', '2H'])
def test_cold_and_fixed_composition(isotope):
    s = d2o()['lines']
    spin = SpinStatistics(isotope, electronic_parity=1, vibrational_parity=1, exchange_axis=1)
    temps = [0., 1.e-300, 5., 300.]

    def calc(x):
        return lt.absorption(s, temps, partition='model', spin=replace(spin, ortho_fraction=x))

    eq, mix, ortho, para = (calc(f) for f in (None, .23, 1., 0.))
    assert eq['ortho_population'][0] == float(isotope == '2H')
    assert eq['partition'][0] == (6 if isotope == '2H' else 1)
    assert mix['partition'] is None
    np.testing.assert_allclose(mix['ortho_population'], .23)
    np.testing.assert_allclose(mix['para_population'], .77)
    np.testing.assert_allclose(mix['intensity'], .23*ortho['intensity']+.77*para['intensity'],
                               rtol=1.e-13, atol=0.)
    np.testing.assert_equal(mix['intensity'][0], mix['intensity'][1])
    assert np.all(mix['intensity'][0] > 0.)
    assert np.count_nonzero(eq['intensity'][0]) == 1
    np.testing.assert_equal(ortho['intensity'][:, ~ortho['ortho']], 0.)
    np.testing.assert_equal(para['intensity'][:, para['ortho']], 0.)


def test_rigid_limit_against_spin_ensemble():
    # The independent tridiagonal rotor uses PySCF's conversion of kT
    # to hartree. Match absolute kT to the wavenumber calculation here.
    temp = np.array([0., 8., 56.])
    scale = Boltzmann/(100*Planck*c*an.CM)/(nist.BOLTZMANN/nist.HARTREE2J)
    b = np.array([31., 18., 11.])/an.CM
    s = rl.spectrum(dict(rotational=b), [0., 1., 0.], 14, distortion=False, exchange_axis=1)
    for electron, vibration in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        spec = SpinStatistics('1H', exchange_axis=1, electronic_parity=electron,
                              vibrational_parity=vibration)
        ref = ensemble(b, temp*scale, spin=spec, rtol=1.e-12)
        out = lt.absorption(s, temp, spin=spec, partition='model')
        np.testing.assert_allclose(out['partition'], ref['partition'], rtol=2.e-13)
        np.testing.assert_allclose(out['ortho_population'], ref['ortho']['fraction'], atol=1.e-14)
        assert out['ortho_population'][0] == float(electron != vibration)


def test_odd_transition_and_exchange_guards():
    t = _top(1)
    spin = SpinStatistics('1H', electronic_parity=1, vibrational_parity=1, exchange_axis=1)
    s = rl.band(t, t, 62./an.CM, [.81, 0., -.2], 3, exchange_axis=1)
    x = lt.absorption(s, [0., 50.], partition='model', spin=spin, upper_vibrational_parity=-1)
    lower = s['lower_levels']['parity'][s['lower']]
    upper = s['upper_levels']['parity'][s['upper']]
    np.testing.assert_equal(lower, -upper)
    np.testing.assert_equal(x['ortho'], lower == -1)
    assert not np.any(x['intensity'][0, x['ortho']])
    for value in (1, None, False, 'odd'):
        with pytest.raises(ValueError):
            lt.absorption(s, 1., partition='model', spin=spin, upper_vibrational_parity=value)
    with pytest.raises(ValueError, match='requires spin'):
        lt.absorption(s, 1., partition='model', upper_vibrational_parity=-1)
    with pytest.raises(ValueError, match='mode symmetry'):
        lt.absorption(dict(s, mode=0), 1., partition='model', spin=replace(spin, odd_mode=0),
                      upper_vibrational_parity=1)
    for bad in (False, 4, 'b'):
        with pytest.raises(ValueError, match='exchange_axis'):
            rl.spectrum(t, np.eye(3)[1], 2, exchange_axis=bad)
    with pytest.raises(ValueError, match='half-turn'):
        rl.spectrum(t, np.eye(3)[2], 2, exchange_axis=2)
    with pytest.raises(ValueError, match='nonlinear'):
        rl.spectrum(dict(rotational=[1.]*2), 1., 1, distortion=False, exchange_axis=1)
    with pytest.raises(ValueError, match='H2O or D2O'):
        lt.water_pair({}, electronic_parity=1)
    hdo = dict(rotor='nonlinear', atoms=[8, 1, 1], mass=[15.995, 1.007825, 2.014102],
               coords=np.zeros((3, 3)), rotational=t['rotational'])
    with pytest.raises(ValueError, match='identical isotope masses'):
        lt.water_pair(hdo, electronic_parity=1)
    lone = rl.spectrum(t, np.eye(3)[1], 0, exchange_axis=1)
    with pytest.raises(ValueError, match='increase max_j'):
        lt.absorption(lone, 0., partition='model', spin=replace(spin, ortho_fraction=.75))
    with pytest.raises(ValueError, match='fixed'):
        lt.absorption(lone, 0., partition=5., spin=replace(spin, ortho_fraction=0.))
    s = d2o()['lines']
    for bad in (replace(spin, exchange_axis=0), replace(spin, isotope='auto'),
                replace(spin, vibrational_parity='thermal')):
        with pytest.raises(ValueError):
            lt.absorption(s, 3., partition='model', spin=bad)
    with pytest.raises(ValueError, match='exchange_axis'):
        lt.absorption(rl.spectrum(t, np.eye(3)[1], 2), 1., partition='model', spin=spin)


@pytest.mark.parametrize('deuterated', [True, False])
def test_water_fundamental_symmetry(deuterated):
    for i, (s, p) in enumerate(water(deuterated)):
        assert p['ortho'].sum() == (15 if deuterated else 12)
        assert p['intensity'].shape == (3, 27)
        assert np.count_nonzero(p['intensity'][0]) == 1
        assert p['ortho_population'][0] == float(deuterated)
        initial = s['lower_levels']['parity'][s['lower']]
        final = s['upper_levels']['parity'][s['upper']]
        np.testing.assert_equal(initial*final, -1 if i == 2 else 1)
        np.testing.assert_allclose(p['ortho_population']+p['para_population'], 1.)
