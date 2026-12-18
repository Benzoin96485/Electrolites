"""Unequal curvatures, coherent electronic paths and independent ASA inversions."""
import json

import numpy as np
import pytest

from benchmarks import asa_poles, asa_surfaces
from electrolites import asa, rraman, vibronic

CASES = json.loads(asa_surfaces.DATA.read_text())['cases']
GRID = np.linspace(15800., 23000., 121)
PAIR = dict(frequency=[740., 1220.], e00=[18500., 19160.], dipole=[.85, .62],
            displacement=[[.7, 1.1], [-.85, .55]], gamma=[140., 180.], grid=GRID,
            direction=[[1., 0., 0.], [.6, .8, 0.]], order=2)
FA = [[610., 1450.], [880., 1090.]]


@pytest.mark.parametrize('name', [n for n, c in CASES.items() if not c['returncode']])
def test_asa_controls(name):
    row = CASES[name]
    result = asa_surfaces.compare(row)
    assert result['absorption'] < 6e-5
    if row['kind'] == 'diagnostic':
        assert result['raman'] > .1
        assert result['unbroadened_cross'] < .00016
        assert result['pole_check'] < 1e-9
        assert result['pole_full'] < 1e-9
        assert result['physical_minimum'] >= 0.
        return
    if 'raman' in row:
        assert result['raman'] < .00014
    if row['kind'] == 'symmetry':
        return
    assert result['withheld'] == 80 and result['converged']
    assert result['rank'] == result['nvar']
    assert result['fit_absorption'] < 2.5e-5
    assert result.get('fit_raman', 0.) < 7e-5
    assert result['e00_absolute'] < .005
    assert result['dipole_absolute'] < 5e-5
    assert result['displacement_absolute'] < 6e-5
    assert result['gamma_absolute'] < .08 and result['sigma_absolute'] < .03
    assert result.get('excited_frequency_absolute', 0.) < .008


def test_failed_references_excluded():
    for row in CASES.values():
        if row['kind'] == 'failure':
            assert row['returncode'] == 1 and 'SetCol' in row['error']
            assert 'absorption' not in row and 'raman' not in row


def test_orca_cancellation_evidence():
    np.testing.assert_array_equal(CASES['diffparallel']['raman'], CASES['diffswap']['raman'])
    np.testing.assert_array_equal(CASES['cancel']['raman'][:2], 0.)
    row = CASES['broadcancel']
    data = np.array(row['raman'])
    assert (data < 0.).sum() == 126
    assert data[1, 90] == data.min() == -3505.576888
    args = asa_surfaces.parameters(row['input'])
    for disorder in ('independent', 'shared'):
        out = asa.profiles(**args, disorder=disorder, grid=np.linspace(*row['grid']))
        assert np.all(out['raman'] >= 0.)
        if disorder == 'shared':
            np.testing.assert_array_equal(out['raman'][:, :2], 0.)
        else:
            assert np.all(out['raman'][:, :2] > 0.)


def test_separated_origins_and_grid_refinement():
    coarse = np.asarray(CASES['split']['raman'])
    fine = np.asarray(CASES['split-fine']['raman'])
    assert (coarse < 0.).sum() == 56 and (fine < 0.).sum() == 223
    assert np.min(CASES['split-zero']['raman']) >= 0.
    same = fine[:, ::4]
    # CAR normalizes each output to its sampled peak, which changes with the grid.
    np.testing.assert_allclose(coarse/coarse.max(), same/same.max(), rtol=0., atol=1e-10)


def test_shared_shift_by_direct_integration():
    from scipy.integrate import quad_vec

    x = np.array([17660., 18512., 19123.])
    opts = dict(PAIR, frequency=[740.], displacement=[[.76], [-.55]],
                excited_frequency=[[670.], [823.]], laser=x, disorder='shared')
    r = asa.profiles(**opts, sigma=160.)

    def integrand(z):
        energies = np.asarray(opts['e00'])+160*z
        homogeneous = asa.profiles(**dict(opts, e00=energies, grid=x), sigma=0.)
        return homogeneous['raman']*np.exp(-.5*z*z)/np.sqrt(2*np.pi)

    expected = quad_vec(integrand, -9., 9., epsrel=1e-9)[0]
    np.testing.assert_allclose(r['raman'], expected, rtol=2e-8)


@pytest.mark.parametrize('tensor', ['norm', 'isotropic'])
@pytest.mark.parametrize('disorder', ['independent', 'shared'])
def test_direct_pole_fit(disorder, tensor):
    out = asa_poles.synthetic(disorder, tensor)
    assert out['converged'] and out['rank'] == out['nvar'] == (16 if disorder == 'independent' else 15)
    for name in ('raman', 'absorption'):
        assert out['truncation_'+name] < 1e-9
        assert out[name] < 1e-9
        assert out['fit_'+name] < 1e-7
    assert out['excited_frequency_absolute'] < .001
    assert out['displacement_absolute'] < 1e-6


@pytest.mark.parametrize('k', [[.7, -.9], [0., 0.]])
def test_general_duschinsky_limit(k):
    args = ([550., 1145.], k, 18000.)
    opts = dict(gamma=105., sigma=0., excited_frequency=[760., 950.])
    mu = [.3, -.4, 0.]
    laser = np.array([400., 17555., 18602., 21521.])
    a = asa.profiles(*args, .5, grid=GRID, laser=laser, order=2, **opts)
    reference = rraman.spectrum(*args, mu, laser=laser, order=2, **opts)
    np.testing.assert_allclose(a['activity'], reference['activity'], rtol=1e-10, atol=1e-12)
    v = vibronic.spectrum(*args, mu, grid=GRID, temperature=0., **opts)
    np.testing.assert_allclose(a['absorption'], v['absorption'], rtol=1e-10)
    if not np.any(k):
        np.testing.assert_array_equal(a['raman'][:, [0, 1, 3]], 0.)
        assert (a['raman'][1:, [2, 4]] > 0).all()
    np.testing.assert_array_equal(a['raman'][0], 0.)


@pytest.mark.parametrize('s', [0., 6., 170.])
def test_orientation_and_sign(s):
    opts = dict(PAIR, sigma=s, excited_frequency=FA, laser=[18512.])
    a = asa.profiles(**opts)
    rotation, _ = np.linalg.qr(np.random.default_rng(401).normal(size=(3, 3)))
    for change in (dict(direction=np.array(opts['direction'])*[[-1.], [2.]]),
                   dict(direction=opts['direction'] @ rotation),
                   dict(displacement=np.array(opts['displacement'])*[-1., 1.])):
        b = asa.profiles(**dict(opts, **change))
        np.testing.assert_allclose(a['raman'], b['raman'], rtol=1e-11)
    opposite = asa.profiles(**dict(opts, displacement=[[.7, 1.1], [.85, .55]]))
    np.testing.assert_allclose(a['absorption'], opposite['absorption'])
    np.testing.assert_allclose(a['raman_interference'], opposite['raman_interference']*[-1, 1, 1, -1, 1],
                               atol=1e-12)
    assert abs(a['raman_interference'][0, 0]) > 1e-6


def test_tensor_conventions():
    orthogonal = dict(PAIR, direction=np.eye(3)[:2])
    a = asa.profiles(**orthogonal)
    b = asa.profiles(**orthogonal, tensor='isotropic')
    c = asa.profiles(**dict(PAIR, direction=[1., 0., 0.]))
    np.testing.assert_allclose(a['raman_interference'], 0., atol=1e-12)
    np.testing.assert_allclose(b['raman_interference'], c['raman_interference']/8., atol=1e-12)
    np.testing.assert_allclose(a['components'].sum(axis=1), b['absorption'])


def test_fit_signed_coordinate_through_zero_and_relative_dipole():
    data = asa.profiles(**PAIR, car=.7)
    args = dict(PAIR, displacement=[[.7, 1.1], [.0, .55]], dipole=[.85, .58])
    result = asa.fit_profiles(**args, raman=data['raman'],
                              vary=dict(displacement=[[False, False], [True, False]], dipole=[False, True]),
                              bounds=dict(displacement=(-1.5, .5)))
    assert result['variables'] == ['dipole[1]', 'displacement[1,0]']
    np.testing.assert_allclose(result['dipole'], PAIR['dipole'], atol=1e-8)
    np.testing.assert_allclose(result['displacement'], PAIR['displacement'], atol=1e-8)
    np.testing.assert_allclose(result['raman_diagonal']+result['raman_interference'], data['raman'],
                               atol=1e-6)


@pytest.mark.parametrize('change', [
    dict(gamma=[140., 0.], sigma=80.), dict(sigma=[90., 70.], disorder='shared'),
    dict(disorder='random'), dict(tensor='signed'), dict(direction=[0., 0., 0.]),
    dict(direction=[.2, .3]), dict(direction=1.), dict(displacement=[.1, .3]),
    dict(excited_frequency=[[1.], [1.]]), dict(excited_frequency=[[100., 200.], [0., 400.]]),
    dict(e00=[18000., -140.]), dict(dipole=[.4, .3, .1]),
])
def test_bad_surfaces(change):
    with pytest.raises(ValueError):
        asa.profiles(**dict(PAIR, **change))
