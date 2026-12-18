"""Thermal Raman transitions, rotated ASA fits and their validation boundaries."""
import json

import numpy as np
import pytest
from pyscf.data import nist

from benchmarks import asa_surfaces, asa_thermal
from electrolites import asa, rraman, vibronic

DATA = asa_surfaces.DATA.with_name('asa_modes_orca7.json')
CASES = json.loads(DATA.read_text())['cases']
MODEL = dict(frequency=[530., 905.], displacement=[.7, -.96], dipole=.83,
             grid=np.linspace(16500., 21900., 43), e00=18600., gamma=195.,
             laser=[17810., 18610., 19235., 20450.], order=2)
KT = nist.BOLTZMANN*nist.HARTREE2WAVENUMBER/nist.HARTREE2J


@pytest.mark.parametrize('name', [k for k, v in CASES.items() if not v['returncode']])
def test_orca_asa(name):
    r = asa_surfaces.compare(CASES[name])
    assert r['converged'] and r['nvar'] == r['rank'] and r['withheld'] == 80
    assert r['absorption'] < 5.4e-5 and r['fit_absorption'] < 1.2e-5
    assert r.get('raman', 0.) < 1.1e-4 and r.get('fit_raman', 0.) < 4.e-5
    assert r['e00_absolute'] < .008 and r['displacement_absolute'] < 2e-5
    assert r['dipole_absolute'] < 4.e-5 and r['gamma_absolute'] < .022 and r['sigma_absolute'] < .013
    if CASES[name]['kind'] == 'absorption':
        assert r['fit_absorption'] < 5.e-6


def test_failed_controls_have_completed_counterparts():
    failed = [k for k, row in CASES.items() if row['kind'] == 'failure']
    assert len(failed) == 12
    for key in failed:
        r = CASES[key]
        species, temp, order = key.split('-')
        assert r['returncode'] == 1 and 'SetCol' in r['error']
        assert 'raman' not in r and 'absorption' not in r
        assert 'absorption' in CASES[f'{species}-{temp}-0']
        assert 'raman' in CASES[f'{species}-0-2']
        opts = asa_surfaces.parameters(r['input'])
        assert opts['temperature'] == float(temp) and opts['order'] == int(order)


def test_projected_esd_conventions():
    results = list(asa_thermal.esd())
    assert {d['case'] for d in results} == {'flat', 'mixj'}
    for r in results:
        assert r['raman_shape'] < 3.1e-5 and r['raman_excitation'] < 2.2e-5
        assert r['absorption'] < .0068 and r['raman_scale'] < .0134
        assert r['absorption_excited'] < 8e-6 < r['absorption_limit'] < r['absorption_ground']
        assert r['raman_excited'] < 3.5e-5 < r['raman_scale'] < r['raman_ground']


@pytest.mark.parametrize('tensor', ['norm', 'isotropic'])
@pytest.mark.parametrize('disorder', ['independent', 'shared'])
def test_signed_profiles_against_coordinate_integrals(disorder, tensor):
    kw = asa_thermal.example(disorder, tensor)
    # Include a nonorthogonal projection and a reversal of one excited mode.
    kw['duschinsky'][1, :, 0] *= -.985
    ref = asa_thermal.reference(**kw, levels=20, tail=1e-19)
    actual = asa.profiles(**kw, order=2, branches='all', thermal_tol=1e-10)
    assert len(actual['shift']) == 12
    np.testing.assert_allclose(actual['quanta_change'] @ kw['frequency'], actual['shift'])
    np.testing.assert_allclose(actual['absorption'], ref['absorption'], rtol=1e-10)
    for key, data in asa_thermal.align(ref, actual['quanta_change']).items():
        # Normalize each individual profile, including very weak reverse lines.
        assert np.max(abs(actual[key]-data)/data.max(axis=0)) < 1.e-9
    assert actual['raman'].min() >= 0.
    np.testing.assert_allclose(actual['raman_diagonal']+actual['raman_interference'], actual['raman'])


@pytest.mark.parametrize('kind', ['parallel', 'rotated', 'shared'])
def test_detailed_balance_at_paired_incident_energies(kind):
    opts = asa_thermal.example('shared' if kind == 'shared' else 'independent')
    if kind == 'parallel':
        opts.pop('duschinsky')
        opts.pop('excited_frequency')
    # Even very small reverse intensities must retain the Boltzmann factor.
    x = 20111.
    delta = np.array([700., 1040., 1400., 1740., 2080., 340.])
    opts['laser'] = np.sort(np.r_[x, x-delta])
    r = asa.profiles(**opts, order=2, branches='all', thermal_tol=1e-5)
    np.testing.assert_array_equal(r['shift'], np.r_[delta, -delta])
    idx = np.searchsorted(r['laser'], x-delta)
    factor = np.exp(-delta/(KT*opts['temperature']))
    ratio = r['activity'][idx, 6+np.arange(6)]/r['activity'][-1, :6]
    np.testing.assert_allclose(ratio, factor, rtol=1e-8, atol=0.)
    intensity = r['raman'][idx, 6+np.arange(6)]/r['raman'][-1, :6]
    np.testing.assert_allclose(intensity, factor*(x/(x-delta))**2, rtol=1e-8, atol=0.)


@pytest.mark.parametrize('width', [0., 12., 115.])
def test_parallel_modes_laguerre_limit(width):
    opts = dict(MODEL, temperature=315., sigma=width, branches='all')
    hot = asa.profiles(**opts)
    direct = asa.profiles(**opts, duschinsky=np.eye(2))
    np.testing.assert_allclose(hot['activity'], direct['activity'], rtol=1e-9, atol=1e-13)
    stokes = asa.profiles(**dict(opts, branches='stokes'))
    np.testing.assert_allclose(hot['raman'][:, :5], stokes['raman'], rtol=1e-10)
    assert np.all(hot['population'] > 0.) and hot['omitted_population'] <= 1e-8


@pytest.mark.parametrize('angle', [0., -.24])
def test_cold_limits_and_closed_stokes_channels(angle):
    opts = dict(MODEL, laser=[250., 17850., 19400.], excited_frequency=[580., 850.], sigma=0.)
    cold = asa.profiles(**opts, mode_angles=[angle], branches='all')
    reference = dict(opts, duschinsky=cold['duschinsky'], transition_dipole=[0., 0., opts['dipole']])
    reference.pop('dipole')
    grid = reference.pop('grid')
    rr = rraman.spectrum(**reference)
    reference.pop('order')
    reference.pop('laser')
    absorption = vibronic.spectrum(**reference, grid=grid, temperature=0.)
    np.testing.assert_allclose(cold['activity'][:, :5], rr['activity'], rtol=1e-10)
    np.testing.assert_allclose(cold['absorption'], absorption['absorption'], rtol=1e-10)
    np.testing.assert_array_equal(cold['raman'][:, 5:], 0.)
    np.testing.assert_array_equal(cold['raman'][0], 0.)
    assert cold['omitted_population'] == 0.
    hot = asa.profiles(**opts, mode_angles=[angle], branches='all', temperature=280.)
    np.testing.assert_array_equal(hot['raman'][0, :6], 0.)
    assert (hot['raman'][0, 6:] > 0).all()


def test_soft_mode_convergence_and_population_cap():
    opts = dict(MODEL, temperature=500., frequency=[30.], displacement=[1.55], branches='all')
    a = asa.profiles(**opts)
    b = asa.profiles(**opts, thermal_tol=1e-10)
    assert len(a['population']) == 214
    assert b['omitted_population'] < a['omitted_population'] <= 1e-8
    assert np.max(abs(b['raman']-a['raman'])/b['raman'].max(axis=0)) < 1e-7
    with pytest.raises(ValueError, match='max_states'):
        asa.profiles(**opts, max_states=10)
    # The absorption trace is independent of the population cutoff.
    opts.pop('laser')
    c = asa.profiles(**dict(opts, branches='stokes', order=0, max_states=1))
    np.testing.assert_array_equal(a['absorption'], c['absorption'])


def test_population_order_complete_shells_and_degenerate_exchanges():
    kw = dict(MODEL, temperature=290., frequency=[630., 630.], branches='all')
    result = asa.profiles(**kw)
    q = np.exp(-630./(KT*kw['temperature']))
    levels = result['base_quanta']
    energy = levels.sum(axis=1)
    assert len(np.unique(levels, axis=0)) == len(levels)
    np.testing.assert_array_equal(np.bincount(energy), np.arange(1, energy.max()+2))
    np.testing.assert_allclose(result['population'], (1.-q)**2*q**energy)
    np.testing.assert_allclose(result['population'].sum()+result['omitted_population'], 1.)
    assert len(result['shift']) == 10 and (result['shift'] != 0.).all()
    r = asa.profiles(**dict(kw, order=1))
    np.testing.assert_allclose(r['raman'], result['raman'][:, [0, 1, 5, 6]])


def test_fit_signed_shift_and_angle_from_zero():
    kw = dict(MODEL, excited_frequency=[485., 1020.], temperature=105., branches='all')
    data = asa.profiles(**kw, mode_angles=[-.22], car=.33)
    fit = asa.fit_profiles(**dict(kw, displacement=[.0, -.96]), mode_angles=[-.16],
                           raman=data['raman'], absorption=data['absorption'],
                           vary=dict(displacement=[True, False], mode_angles=True),
                           bounds=dict(mode_angles=(-.5, 0.), displacement=(-1., 1.)))
    assert fit['rank'] == 2 and fit['converged']
    np.testing.assert_allclose(fit['mode_angles'], [-.22], atol=1e-7)
    np.testing.assert_allclose(fit['displacement'], kw['displacement'], atol=1e-7)
    np.testing.assert_allclose(fit['raman'], data['raman'], rtol=1e-6)
    np.testing.assert_allclose(fit['raman_scale'], data['raman_scale'], rtol=1e-6)


@pytest.mark.parametrize('change', [
    dict(temperature=-1.), dict(temperature=True), dict(temperature=np.nan),
    dict(duschinsky=np.zeros((2, 2))), dict(duschinsky=np.eye(3)), dict(mode_angles=[.2, .3]),
    dict(mode_angles=[np.nan]), dict(branches='cold'), dict(thermal_tol=0.), dict(thermal_tol=1.),
    dict(max_states=0), dict(max_states=2.5), dict(max_states=True),
])
def test_invalid_modes(change):
    with pytest.raises(ValueError):
        asa.profiles(**MODEL, **change)


def test_plane_order_and_state_specific_mixing():
    kw = dict(frequency=[680., 820., 1230.], displacement=[[.7, -.9, 1.1], [-.35, .5, .63]],
              e00=[18100., 19000.], dipole=[.66, .81], gamma=230., grid=MODEL['grid'],
              laser=MODEL['laser'], order=2, temperature=120.)
    angles = np.array([[.15, -.26, .18], [-.12, .07, -.27]])
    base = np.eye(3)[[0, 2, 1]]
    explicit = []
    for row in angles:
        j = base
        for (a, b), t in zip(((0, 1), (0, 2), (1, 2)), row):
            plane = np.eye(3)
            c, s = np.cos(t), np.sin(t)
            plane[np.ix_([a, b], [a, b])] = [[c, -s], [s, c]]
            j = j @ plane
        explicit.append(j)
    actual = asa.profiles(**kw, duschinsky=base, mode_angles=angles)
    np.testing.assert_allclose(actual['duschinsky'], explicit, atol=1.e-14)
    expected = asa.profiles(**kw, duschinsky=explicit)
    np.testing.assert_allclose(actual['raman'], expected['raman'], rtol=1e-10)
    np.testing.assert_allclose(actual['absorption'], expected['absorption'], rtol=1e-10)


def test_release_zero_angle_for_absorption_only():
    opts = dict(MODEL, temperature=300., excited_frequency=[475., 934.], order=0)
    opts.pop('laser')
    ref = asa.profiles(**opts, mode_angles=[-.16])
    fit = asa.fit_profiles(**opts, mode_angles=[0.], absorption=ref['absorption'],
                           vary={'mode_angles': True}, bounds={'mode_angles': (-.3, .3)})
    assert fit['variables'] == ['mode_angles[0]'] and fit['converged']
    np.testing.assert_allclose(fit['mode_angles'], [-.16], atol=1.e-7)


def test_weak_anti_stokes_below_population_cutoff():
    # The first excited population is far below thermal_tol. A truncation
    # applied directly to the initial level would erase the reverse line.
    kw = dict(MODEL, frequency=[3000.], displacement=[.81], temperature=180., order=1,
              laser=[15500., 18500.], thermal_tol=1e-6, branches='all')
    a = asa.profiles(**kw)
    assert len(a['population']) == 1
    ratio = a['activity'][0, 1]/a['activity'][1, 0]
    np.testing.assert_allclose(ratio, np.exp(-3000./(KT*180.)), rtol=1.e-10, atol=0.)


def test_fit_two_thermal_surfaces_against_independent_data():
    opts = asa_thermal.example(temperature=110.)
    opts['sigma'][:] = 0.
    ref = asa_thermal.reference(**opts, levels=18, tail=1e-17)
    kw = dict(opts, order=2, branches='all', thermal_tol=1e-9)
    model = asa.profiles(**kw)
    target = asa_thermal.align(ref, model['quanta_change'])
    kw.pop('duschinsky')
    fit = asa.fit_profiles(**kw, mode_angles=[[.21], [-.15]], vary={'mode_angles': True},
                           absorption=ref['absorption'], raman=target['raman'])
    assert fit['rank'] == 2 and fit['converged']
    np.testing.assert_allclose(fit['mode_angles'], [[.28], [-.19]], atol=1.e-7)
