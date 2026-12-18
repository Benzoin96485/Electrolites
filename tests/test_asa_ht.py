"""Linear transition dipoles at both Raman vertices, with independent sums and ORCA controls."""
import json

import numpy as np
import pytest
from pyscf.data import nist

from benchmarks import asa_ht, asa_ht_orca, asa_thermal
from electrolites import asa, vibronic

WN = nist.HARTREE2WAVENUMBER
CASES = json.loads(asa_ht_orca.DATA.read_text())['cases']
MODEL = dict(frequency=[840.], displacement=[-.69], e00=18100., dipole=.71,
             grid=np.linspace(16600., 21500., 33), laser=np.linspace(17000., 20200., 19),
             gamma=220., order=2, dipole_derivative=[[.137, -.082, 0.]])


@pytest.mark.parametrize('tensor', ['norm', 'isotropic', 'symmetric'])
@pytest.mark.parametrize('disorder', ['independent', 'shared'])
def test_thermal_rotated_coordinate_integrals(tensor, disorder):
    kw = asa_ht.example(disorder, tensor)
    kw['duschinsky'][0, :, 0] *= -.99
    ref = asa_thermal.reference(**kw, levels=20, tail=1.e-18)
    actual = asa.profiles(**kw, order=2, branches='all', thermal_tol=1.e-10)
    np.testing.assert_allclose(actual['absorption'], ref['absorption'], rtol=1.e-10)
    for key, y in asa_thermal.align(ref, actual['quanta_change']).items():
        assert np.max(abs(actual[key]-y)/y.max(axis=0)) < 2.e-9
    assert np.all(actual['raman'] >= 0.)
    assert actual['raman_interference'].min() < 0. < actual['raman_interference'].max()


@pytest.mark.parametrize('tensor', ['norm', 'isotropic', 'symmetric'])
def test_zero_shift_exact_two_poles(tensor):
    # Only v=0 and v=1 can be reached from the ground vacuum. The two
    # fundamental amplitudes live in different Cartesian components.
    d, mu = .14, MODEL['dipole']
    kw = dict(MODEL, displacement=[0.], tensor=tensor, dipole_derivative=[[0., d, 0.]])
    r = asa.profiles(**kw)
    e = kw['e00']-kw['laser']-1j*kw['gamma']
    a = mu*d*WN/(np.sqrt(2)*e)
    b = mu*d*WN/(np.sqrt(2)*(e+840.))
    power = 7*abs(a+b)**2/16
    if tensor == 'norm':
        power = abs(a)**2+abs(b)**2
    if tensor == 'isotropic':
        power += 5*abs(a-b)**2/16
    np.testing.assert_allclose(r['activity'][:, 0], 12*power, rtol=1e-10)
    np.testing.assert_allclose(r['activity'][:, 1], 12*abs(b*d/mu)**2, rtol=1e-10)
    dark = asa.profiles(**dict(kw, dipole=0.))
    np.testing.assert_allclose(dark['activity'][:, 0], 0., atol=1e-21)
    np.testing.assert_allclose(dark['activity'][:, 1], r['activity'][:, 1], rtol=1e-10)
    band = asa.bands(kw['grid'], kw['e00']+840., d/np.sqrt(2.), gamma=kw['gamma'])
    np.testing.assert_allclose(dark['absorption'], band['absorption'], rtol=1e-10)


@pytest.mark.parametrize('tensor', ['norm', 'isotropic', 'symmetric'])
def test_reverse_line_uses_original_initial_phase(tensor):
    kw = asa_ht.example('shared', tensor)
    x = 20311.
    delta = np.array([700., 1040., 1400., 1740., 2080., 340.])
    kw['laser'] = np.sort(np.r_[x, x-delta])
    r = asa.profiles(**kw, order=2, branches='all', thermal_tol=1e-6)
    idx = np.searchsorted(r['laser'], x-delta)
    kt = nist.BOLTZMANN*WN*kw['temperature']/nist.HARTREE2J
    ratio = r['activity'][idx, 6+np.arange(6)]/r['activity'][-1, :6]
    np.testing.assert_allclose(ratio, np.exp(-delta/kt), rtol=1e-8, atol=0.)


@pytest.mark.parametrize('temperature', [0., 216.])
def test_condon_limit_and_broadcast(temperature):
    kw = asa_ht.example(temperature=temperature)
    kw.pop('dipole_derivative')
    a = asa.profiles(**kw, order=2)
    b = asa.profiles(**kw, order=2, dipole_derivative=np.zeros((2, 3)))
    assert b['dipole_derivative'].shape == (2, 2, 3)
    for key in ('components', 'activity', 'raman_diagonal'):
        np.testing.assert_allclose(b[key], a[key], rtol=1e-10, atol=1e-12)


def test_channel_blocks_and_unpopulated_reverse_lines():
    freq = np.arange(6)*143.+700.
    d = np.zeros((6, 3))
    d[0] = MODEL['dipole_derivative'][0]
    kw = dict(MODEL, frequency=freq, displacement=[-.69, 0., 0., 0., 0., 0.],
              dipole_derivative=d, branches='all', laser=[17852., 18010.])
    r = asa.profiles(**kw)
    ref = asa.profiles(**dict(MODEL, frequency=freq[:1], laser=kw['laser']))
    y = np.zeros((2, 84))
    y[:, [0, 6]] = ref['activity']
    np.testing.assert_allclose(r['activity'], y, rtol=1e-10, atol=1e-20)


def test_phase_origin_and_cartesian_invariance():
    kw = asa_ht.example(tensor='isotropic', temperature=0.)
    ref = asa.profiles(**kw, order=2)
    d = kw['dipole_derivative']
    mu = kw['direction']*kw['dipole'][:, None]+np.einsum('sm,smj->sj', kw['displacement'], d)
    axis, _ = np.linalg.qr([[3., 4., -2.], [2., 0., 3.], [7., -2., 1.]])
    # Only the first state changes electronic phase.
    sign = np.array([-1., 1.])[:, None]
    other = dict(kw, direction=(sign*mu) @ axis, dipole=np.linalg.norm(mu, axis=1),
                 dipole_origin='excited', dipole_derivative=(sign[:, :, None]*d) @ axis)
    rotated = asa.profiles(**other, order=2)
    for key in ('components', 'activity', 'raman_interference'):
        np.testing.assert_allclose(ref[key], rotated[key], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('origin', ['excited', 'ground'])
def test_absorption_only(origin):
    kw = dict(MODEL, dipole_origin=origin, excited_frequency=[900.], temperature=275.,
              order=0, gamma=0., sigma=138.)
    kw.pop('laser')
    r = asa.profiles(**kw)
    mu = [kw.pop('dipole'), 0., 0.]
    kw.pop('order')
    ref = vibronic.spectrum(**kw, transition_dipole=mu)
    np.testing.assert_allclose(r['absorption'], ref['absorption'], rtol=1e-9)
    assert 'activity' not in r


def test_signed_inverse_from_zero_and_withheld_lines():
    kw = dict(MODEL, dipole_origin='excited')
    ref = asa.profiles(**kw)
    obs = 1.8*ref['raman']
    obs[2] = 0.
    fit = asa.fit_profiles(**dict(kw, displacement=[-.6], dipole_derivative=[[0., -.082, 0.]]),
                           raman=obs, absorption=ref['absorption'],
                           raman_weights=(np.arange(len(obs)) != 2)[:, None],
                           vary=dict(dipole_derivative=[[True, False, False]], displacement=True),
                           bounds=dict(dipole_derivative=(-.2, .2), displacement=(-1., .3)))
    assert fit['converged'] and fit['rank'] == 2
    assert fit['variables'] == ['displacement[0]', 'dipole_derivative[0,0]']
    np.testing.assert_allclose(fit['displacement'], kw['displacement'], atol=1e-8)
    np.testing.assert_allclose(fit['dipole_derivative'], kw['dipole_derivative'], atol=1e-8)
    np.testing.assert_allclose(fit['raman'][2], 1.8*ref['raman'][2], rtol=1e-8)
    assert fit['raman_scale'] == pytest.approx(1.8, abs=1e-8)


def test_raman_only_anchor():
    obs = asa.profiles(**MODEL)['raman']
    with pytest.raises(ValueError, match='absolute dipole scale'):
        asa.fit_profiles(**MODEL, raman=obs,
                         vary=dict(dipole=True, dipole_derivative=[[True, True, False]]))
    with pytest.raises(ValueError, match='absolute dipole scale'):
        asa.fit_profiles(**dict(MODEL, dipole=0.), raman=obs)
    fit = asa.fit_profiles(**dict(MODEL, dipole=.66), raman=obs, vary=dict(dipole=True))
    assert fit['converged'] and fit['dipole'] == pytest.approx(.71, abs=1e-8)


@pytest.mark.parametrize('change', [
    dict(dipole=-1.), dict(dipole=0., dipole_derivative=[[0., 0., 0.]]),
    dict(dipole_derivative=[0., 1., 2.]), dict(dipole_derivative=[[0., 1.]]),
    dict(dipole_derivative=np.zeros((2, 1, 3))),
    dict(dipole_derivative=[[np.nan, 0., 0.]]), dict(dipole_origin='center'),
])
def test_bad_derivatives(change):
    with pytest.raises(ValueError):
        asa.profiles(**dict(MODEL, **change))


def test_complex_moments_unsupported():
    with pytest.raises(NotImplementedError, match='must be real'):
        asa.profiles(**dict(MODEL, dipole_derivative=[[1j, 0., 1.]]))


def test_old_esd_absorption():
    rows = list(asa_ht_orca.absorption())
    assert {v['case'] for v in rows} == {'h2-ht', 'h2o-ht'}
    for v in rows:
        assert v['absorption'] < .00039 and v['extrapolated'] < 2.8e-5


def test_esd_exit_code_is_insufficient():
    row = CASES['hz']
    assert row['returncode'] == 0 and row['failure'] == 'BLAS_InvertMatrix'
    assert 'profiles' not in row and 'profiles' not in row['coarse']


@pytest.mark.parametrize('first,second,factor', [('hh', 'zz', 7/16), ('xz', 'xx', 7/16), ('xx2', 'xx', 4.)])
def test_orca_zero_displacement_ratios(first, second, factor):
    for tier in ('fine', 'coarse'):
        a, b = CASES[first], CASES[second]
        assert a['derivative'] == b['derivative'] and not any(a['displacement']+b['displacement'])
        if tier == 'coarse':
            a, b = a['coarse'], b['coarse']
        assert a['grid'] == b['grid']
        np.testing.assert_allclose(a['profiles'], np.array(b['profiles'])*[factor, 1.], rtol=3.e-6)


@pytest.mark.parametrize('name', [k for k, v in CASES.items() if 'failure' not in v])
def test_orca_diagnostic_controls(name):
    row = CASES[name]
    assert row['npoints'] == 4*row['coarse']['npoints'] == 262144
    metrics = asa_ht_orca.compare(row)
    one, two = metrics['symmetric']
    if 'integral' in metrics:
        assert metrics['integral'] < 1.e-10
    if name == 'mixj':
        # Compare the normalization of the projected Hessians separately.
        assert .013 < one < .014 and .20 < two < .21
        assert metrics['unconverted'][0] > .10
        assert metrics['excited_measure'][0] < 4.e-5 and metrics['excited_measure'][1] > .19
        assert metrics['twice_in'][1] < 4.e-5 and metrics['twice_out'][1] > .36
        return
    assert one < .0045
    if name in ('hh', 'xz'):
        assert metrics['isotropic'][0] > .6 and max(one, two) < 6.e-5
    if name in ('h2', 'h2o', 'tdhf', 'h2o-pbe0', 'parallel', 'transverse', 'y', 'hx') or name.startswith('m'):
        assert two > .26 and metrics['twice_out'][1] > .49
        assert metrics['twice_in'][1] < .009
        assert metrics['twice_in'][1] < .4*metrics['coarse_twice_in'][1]
        assert metrics['twice_in'][0] > .10
    elif name in ('rot', 'ry'):
        assert metrics['isotropic'][0] > .06 and .42 < two < .44
        assert metrics['twice_in'][1] < .00021
    else:
        assert two < .0021
