"""Independent thermal KHD sums, signed channels and electronic-surface adapters."""
import json

import numpy as np
import pytest
from pyscf.data import nist
from scipy.special import voigt_profile

from _esd_backend import spectral_backend_fixture  # noqa: F401
from benchmarks import asa_ht_orca, rraman, rraman_thermal as thermal
from electrolites import asa, rraman as rr

CASES = json.loads(rraman.DATA.read_text())['cases']
HT = json.loads(asa_ht_orca.DATA.read_text())['cases']
WN = nist.HARTREE2WAVENUMBER
KT = nist.BOLTZMANN*WN/nist.HARTREE2J


@pytest.mark.parametrize('gamma,sigma,tensor,temp', [
    (115., 145., 'isotropic', 240.), (0., 145., 'symmetric', 240.),
    (115., 0., 'norm', 240.), (0., 145., 'isotropic', 0.)])
def test_direct_thermal_poles(gamma, sigma, tensor, temp, spectral_backend):
    kw = dict(thermal.example(), gamma=gamma, sigma=sigma, tensor=tensor, temperature=temp)
    result = rr.spectrum(**kw, resolve=True, backend=spectral_backend)
    ref = thermal.align(thermal.reference(kw), result)
    assert result['omitted_population'] <= kw['thermal_tol']
    assert result['spectral_backend'] == spectral_backend
    np.testing.assert_allclose(result['quanta_change'] @ kw['frequency'], result['frequency'])
    for key, y in ref.items():
        # Compare each line on its own scale, including weak anti-Stokes lines.
        axes = (0, 1, 3, 4) if y.ndim == 5 else (0,)
        largest = np.max(abs(y), axis=axes)
        assert np.all(abs(result[key]-y).max(axis=axes) < 2.e-8*largest+1.e-10)
    if temp:
        assert result['polarizability'] is None
    else:
        np.testing.assert_array_equal(result['polarizability'], result['weighted_polarizability'][:, 0])
        np.testing.assert_array_equal(result['activity'][:, 5:], 0.)


def test_dark_exact_thermal_overtones(spectral_backend):
    # With no displacement or constant dipole, the sole path to n+2 is
    # through n+1. Geometric averaging of (n+1)(n+2)/4 gives (1-q)^-2/2.
    d = np.array([.1, -.12, .27])
    x = np.array([18500., 19240., 19670.])
    w, gap, gamma, temperature = 460., 18920., 166., 525.
    q = np.exp(-w/(KT*temperature))
    r = rr.spectrum([w], [0.], gap, np.zeros(3), laser=x, gamma=gamma, sigma=0.,
                    dipole_derivative=[d], branches='all', temperature=temperature,
                    thermal_tol=1e-13, backend=spectral_backend)
    scale = 6*(d @ d)**2*WN**2/(1.-q)**2
    target = np.zeros_like(r['activity'])
    target[:, 1] = scale/((gap+w-x)**2+gamma**2)
    target[:, 3] = q*q*scale/((gap-w-x)**2+gamma**2)
    np.testing.assert_allclose(r['activity'], target, rtol=2e-9, atol=1e-19)
    assert 'weighted_polarizability' not in r


@pytest.mark.parametrize('linear', [True, False])
def test_reciprocal_pairs_and_scattered_power(linear, spectral_backend):
    x = 20128.
    delta = np.array([635., 925., 1270., 1560., 1850., 290.])
    kw = dict(thermal.example(), laser=np.r_[x, x-delta, 435.], thermal_tol=1e-6)
    if not linear:
        for key in ('dipole_derivative', 'duschinsky', 'excited_frequency'):
            kw.pop(key)
    r = rr.spectrum(**kw, resolve=True, backend=spectral_backend)
    q = np.exp(-delta/(KT*kw['temperature']))
    np.testing.assert_array_equal(r['frequency'], np.r_[delta, -delta])
    a = r['weighted_polarizability']
    for i, shift in enumerate(delta):
        # Reverse the path and lower the incident photon energy by the shift.
        # Reciprocity transposes the ordered components without conjugating.
        np.testing.assert_allclose(a[i+1, :, i+6], np.sqrt(q[i])*a[0, :, i].swapaxes(-1, -2),
                                   rtol=1e-9, atol=2e-10)
        ratio = r['intensity'][i+1, i+6]/r['intensity'][0, i]
        np.testing.assert_allclose(ratio, q[i]*(x/(x-shift))**4, rtol=1e-9)
    np.testing.assert_array_equal(r['intensity'][-1, :5], 0.)
    assert np.all(r['intensity'][-1, 5:] > 0.)


def test_dipole_origin_and_mode_signs(spectral_backend):
    kw = dict(thermal.example(), temperature=160.)
    ref = rr.spectrum(**kw, resolve=True, backend=spectral_backend)
    k, j, d = kw['displacement'], kw['duschinsky'], kw['dipole_derivative']
    g = np.array([-1., 1.])
    # Change one ground sign and one excited sign, shift the dipole origin
    # and flip the electronic phase. The overall vibrational sign survives.
    other = dict(kw, displacement=k*g, duschinsky=g[:, None]*j*g[::-1],
                 dipole_derivative=-g[:, None]*d, dipole_origin='ground',
                 transition_dipole=k @ d-kw['transition_dipole'])
    r = rr.spectrum(**other, resolve=True, backend=spectral_backend)
    sign = (-1.)**abs(ref['quanta_change'][:, 0])
    np.testing.assert_allclose(r['weighted_polarizability'],
                               ref['weighted_polarizability']*sign[:, None, None], atol=2e-10)
    np.testing.assert_allclose(r['activity'], ref['activity'], rtol=2e-10)


def test_weak_reverse_fundamentals_survive_base_cutoff(spectral_backend):
    kw = dict(thermal.example(), temperature=50., thermal_tol=1e-6, order=1)
    r = rr.spectrum(**kw, resolve=True, backend=spectral_backend)
    cold = rr.spectrum(**dict(kw, temperature=0., branches='stokes'), backend=spectral_backend)
    assert len(r['population']) == 1 and 0. < r['omitted_population'] < kw['thermal_tol']
    np.testing.assert_array_equal(r['quanta_change'], [[1, 0], [0, 1], [-1, 0], [0, -1]])
    np.testing.assert_allclose(r['weighted_polarizability'][:, 0, :2],
                               np.sqrt(r['population'][0])*cold['polarizability'], atol=1e-9)
    assert np.all(r['activity'][:, 2:] > 0.)


def test_asa_homogeneous_limit_only(spectral_backend):
    x = np.linspace(17700., 20600., 9)
    common = dict(frequency=[655.], displacement=[.55], e00=19000., laser=x, order=2,
                  gamma=150., tensor='isotropic', dipole_derivative=[[.22, .16, -.09]],
                  temperature=254., branches='all', backend=spectral_backend)
    for sigma in (0., 180.):
        a = asa.profiles(**common, dipole=.63, grid=x, sigma=sigma)
        b = rr.spectrum(**common, transition_dipole=[.63, 0., 0.], sigma=sigma)
        np.testing.assert_array_equal(a['shift'], b['frequency'])
        if sigma == 0.:
            np.testing.assert_allclose(a['activity'], b['activity'], rtol=1e-10)
            ratio = 1.-b['frequency']/x[:, None]
            np.testing.assert_allclose(b['intensity'], a['raman']*ratio, rtol=1e-10)
        else:
            # RR averages complex amplitudes. The ASA static gap model
            # keeps the variance and therefore produces a larger power.
            assert np.all(a['activity'] >= b['activity']-1e-9)
            assert a['activity'].max() > 1.1*b['activity'].max()


@pytest.mark.parametrize('gamma,sigma', [(5., 0.), (0., 3.), (5., 3.), (1.e-8, 3.)])
def test_signed_voigt_lines(gamma, sigma, spectral_backend):
    r = rr.spectrum([423.], [.8], 18000., [1., .2, 0.], temperature=325., branches='all',
                    backend=spectral_backend)
    grid = np.linspace(-1000., 1000., 2801)
    result = rr.profile(r, grid, gamma=gamma, sigma=sigma, intensity=True, backend=spectral_backend)
    target = r['intensity'] @ voigt_profile(grid-r['frequency'][:, None], sigma, gamma)
    np.testing.assert_allclose(result, target, rtol=5e-12, atol=1e-15)


def test_complete_thermal_shells(spectral_backend):
    kw = dict(frequency=[500., 500.], displacement=[.5, .3], e00=10800.,
              transition_dipole=[.1, .2, .1], branches='all', temperature=300.,
              thermal_tol=.1, backend=spectral_backend)
    with pytest.raises(ValueError, match='max_states'):
        rr.spectrum(**kw, max_states=2)
    result = rr.spectrum(**kw, max_states=3)
    assert len(result['frequency']) == 10  # no elastic exchanges of equal-frequency modes
    q = np.exp(-500./(KT*300.))
    np.testing.assert_allclose(result['population'], (1-q)**2*np.array([1., q, q]))
    np.testing.assert_allclose(result['omitted_population'], 1.-(1.-q)**2*(1.+2*q))


def test_weighted_tensor_across_level_and_line_blocks(spectral_backend):
    # Only mode zero is active. The five spectators stay in their vacuum
    # at this cutoff, so their missing thermal weight must remain missing.
    f = np.array([470., 1210., 1350., 1450., 1700., 1830.])
    d = np.zeros((len(f), 3))
    d[0] = [.22, -.09, .05]
    kw = dict(e00=18750., transition_dipole=[.65, -.1, .3], laser=[18100., 18800.],
              gamma=225., sigma=260., branches='all', temperature=120., thermal_tol=1e-6,
              resolve=True, backend=spectral_backend)
    r = rr.spectrum(f, [.47, 0., 0., 0., 0., 0.], dipole_derivative=d, **kw)
    one = rr.spectrum(f[:1], [.47], dipole_derivative=d[:1], **kw)
    assert r['weighted_polarizability'].shape == (2, 3, 84, 3, 3)
    vacuum = np.prod(1.-np.exp(-f[1:]/(120.*KT)))
    target = np.zeros_like(r['weighted_polarizability'])
    target[:, :, [0, 6, 42, 48]] = np.sqrt(vacuum)*one['weighted_polarizability']
    np.testing.assert_allclose(r['weighted_polarizability'], target, rtol=5e-10, atol=5e-10)


@pytest.mark.parametrize('options', [
    dict(temperature=-1.), dict(temperature=np.inf), dict(thermal_tol=1.), dict(thermal_tol=0.),
    dict(max_states=True), dict(max_states=0), dict(max_states=2.5), dict(resolve='yes'),
    dict(branches='reverse'), dict(dipole_origin='unknown'), dict(tensor='unknown'),
    dict(dipole_derivative=[.1, .2, .3]), dict(dipole_derivative=[[.1, .2, np.nan]]),
    dict(dipole_derivative=[[.1, .2, 1j]]), dict(backend='auto')])
def test_invalid_thermal_parameters(options):
    with pytest.raises((ValueError, NotImplementedError)):
        rr.spectrum([900.], [.1], 18000., [1., 0., 0.], **options)


def test_unresolvable_narrow_width(spectral_backend):
    with pytest.raises(RuntimeError, match='quadrature failed to converge'):
        rr.spectrum([900.], [.1], 18000., [1., 0., 0.], temperature=260.,
                    gamma=1e-6, sigma=0., backend=spectral_backend)


@pytest.mark.parametrize('options', [
    dict(ht_step=0.), dict(ht_step=.01, dipole_derivative=np.eye(3)),
    dict(dipole_origin='excited'), dict(spectral_backend='auto'), dict(excited_mol=object()),
    dict(excited_mol=object(), excited_hessian=object(), adiabatic_energy=.2, cutoff=1.)])
def test_invalid_electronic_parameters(options):
    with pytest.raises(ValueError):
        rr.resonance_raman(None, **options)


@pytest.mark.parametrize('name', ['h2', 'h2o', 'zz', 'xz', 'mixj'])
def test_ordered_ht_amplitudes_and_orca_controls(name, spectral_backend):
    row = HT[name]
    kw = thermal.ht_input(row)
    result = rr.spectrum(**kw, tensor='symmetric', backend=spectral_backend)
    # Integrate FC + incident + outgoing + double derivative separately.
    args = dict(asa_ht_orca._options(row, row), gamma=row['gamma'], laser=row['laser'])
    alpha = sum(asa_ht_orca._terms(args))
    assert thermal.relative(result['polarizability'], alpha) < 2e-10
    first, second = asa_ht_orca._errors(row, result['activity'])
    if name in ('h2', 'h2o'):
        assert first < .001 and .28 < second < .31
    elif name in ('zz', 'xz'):
        assert max(first, second) < .005
    else:
        assert .013 < first < .014
        factor = np.linalg.det(row['duschinsky'])**-2
        first, second = asa_ht_orca._errors(row, factor*result['activity'])
        assert first < 5e-5 and .19 < second < .20


def test_thermal_gradient_cutoff_and_mode_labels(spectral_backend):
    mol, h, mass = rraman.inputs(CASES['h2o'])
    gradient = np.array([[0., .02, .01], [0., .01, 0.], [0., -.03, -.01]])
    d = np.array([[.01, -.04, .02], [.03, .05, .04]])
    opts = dict(temperature=650., laser=[66500., 68000.], gamma=220., sigma=180.,
                branches='all', dipole_derivative=d, backend=spectral_backend)
    r = rr.vertical_gradient(mol, h, .3, gradient, [.32, 0., 0.], mass=mass, cutoff=2000., **opts)
    np.testing.assert_array_equal(r['mode_index'], [1, 2])
    np.testing.assert_array_equal(r['band'][:6], [[1, -1], [2, -1], [1, 1], [1, 2], [2, 2], [2, 1]])
    np.testing.assert_array_equal(r['band'][6:], r['band'][:6])
    np.testing.assert_allclose(r['quanta_change'] @ r['mode_frequency'], r['frequency'])
    direct = rr.spectrum(r['mode_frequency'], r['displacement'], r['e00'], r['transition_dipole'], **opts)
    np.testing.assert_allclose(r['activity'], direct['activity'], rtol=1e-10)


def test_two_minima_thermal_derivatives(spectral_backend):
    row = CASES['mixj']
    mol, h, mass = rraman.inputs(row)
    excited, he, _ = rraman.inputs(row['es'])
    opts = dict(temperature=520., laser=row['laser'], gamma=510., sigma=235.,
                branches='all', dipole_derivative=np.eye(3)*.02, dipole_origin='excited', resolve=True)
    r = rr.adiabatic_hessians(mol, h, excited, he, row['adiabatic_cm']/WN, [.3, .2, -.1],
                              mass=mass, backend=spectral_backend, **opts)
    ref = rr.spectrum(r['mode_frequency'], r['displacement'], r['e00'], r['transition_dipole'],
                      excited_frequency=r['excited_frequency'], duschinsky=r['duschinsky'], **opts)
    np.testing.assert_allclose(r['weighted_polarizability'], ref['weighted_polarizability'], atol=1e-9)
    np.testing.assert_allclose(r['activity'], ref['activity'], rtol=1e-9)


@pytest.mark.parametrize('name,origin', [('h2', 'ground'), ('h2o', 'excited'), ('mixj', 'ground')])
def test_tracked_transition_on_surfaces(name, origin):
    r = thermal.td_surface(name, gpu=False, backend='cpu', origin=origin)
    assert r['backend'] == r['spectral_backend'] == 'cpu'
    assert r['state'] == 1 and r['temperature'] == 600.
    assert len(r['population']) > 1 and np.all(r['activity'] >= 0.)
    assert np.min(abs(r['ht_overlaps'])) > .7
    assert r['dipole_origin'] == origin
    if name == 'h2':
        # Independent ORCA points for |mu| at +/-0.05 along the bond.
        mu = r['transition_dipole']
        slope = np.sign(r['displacement'][0])*r['dipole_derivative'][0] @ mu/np.linalg.norm(mu)
        np.testing.assert_allclose(slope, (1.35613-1.34054)/.1, atol=5e-5)
    if name == 'h2o':
        assert r['ht_center_root'] == 1 and abs(r['ht_center_overlap']) > .7
    if name == 'mixj':
        assert 'gradient' not in r
        np.testing.assert_allclose(r['e00'], r['adiabatic_energy']+r['zero_point_shift'])
        np.testing.assert_allclose(abs(r['duschinsky']), np.abs(CASES[name]['duschinsky']), atol=1e-5)
        assert abs(r['e00']-r['vertical_energy']) > 100.
    other = thermal.td_surface(name, gpu=False, backend='cpu', origin=origin, step=.005)
    assert thermal.relative(other['activity'], r['activity']) < 5.e-6


def test_electronic_excited_center_on_aligned_surface():
    # Follow the projected displacement, then independently compute the
    # transition on the actual excited geometry after mass-weighted alignment.
    r = thermal.td_surface('mixj', gpu=False, backend='cpu', origin='excited')
    mol, _, mass = rraman.inputs(CASES['mixj'])
    excited, _, _ = rraman.inputs(CASES['mixj']['es'])
    xyz = excited.atom_coords()
    aligned = (xyz-np.average(xyz, axis=0, weights=mass)) @ r['rotation']
    aligned += np.average(mol.atom_coords(), axis=0, weights=mass)
    moved = mol.set_geom_(aligned, unit='Bohr', inplace=False)
    reference = rraman.td_driver(CASES['h2o'], moved, gpu=False)
    mu = reference.transition_dipole()[r['ht_center_root']-1]
    tracked = r['transition_dipole']
    np.testing.assert_allclose(np.outer(mu, mu), np.outer(tracked, tracked), atol=1e-7)


@pytest.mark.parametrize('label', ['fc', 'ht'])
def test_explicit_temperature_reset_in_orca(label, spectral_backend):
    from benchmarks import rraman_temperature_orca

    pairs = json.loads(rraman_temperature_orca.DATA.read_text())['cases']
    base, hot = pairs[label+'-0'], pairs[label+'-600']
    assert base['input'].replace(' temp 0', ' temp 600') == hot['input']
    assert base['requested'] == base['used'] == hot['used'] == 0 and hot['requested'] == 600
    assert not base['warnings'] and 'reseting temperature' in hot['warnings'][0]
    assert base['points'] == hot['points'] == 262144
    assert base['spectra'] == hot['spectra'] and len(hot['spectra']) == 4
    assert base['model'] == hot['model']
    assert max(s['archived_error'] for s in hot['spectra'].values()) < 1.3e-4
    # On these same printed inputs, explicitly averaging initial states
    # changes the Stokes powers and adds populated anti-Stokes lines.
    kw = thermal.ht_input(hot['model'])
    zero = rr.spectrum(**kw, backend=spectral_backend)
    warm = rr.spectrum(**kw, temperature=600., branches='all', backend=spectral_backend)
    deviation = thermal.relative(warm['activity'][:, :9], zero['activity'])
    assert 5.e-4 < deviation < 6.e-4 and np.max(warm['activity'][:, 12:]) > 0.
