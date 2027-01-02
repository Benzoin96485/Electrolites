"""Native LPB salt, inverse-length and no-screening references."""
from functools import lru_cache
import json

import numpy as np
import pytest

from benchmarks import moist_lpb_orca as ref


@lru_cache(maxsize=1)
def data():
    return ref.read()


def verify(name, gpu=False):
    result = ref.compare(name, data(), gpu)
    case, mode = name.split('/')
    assert result['points'] == dict(cation=192, anion=110, neutral=255)[case]
    assert abs(result['energy']) < 5.e-10
    assert result['gradient'] < 1.5e-9
    for key in ('distance', 'area', 'switch', 'width', 'potential', 'weight', 'apparent'):
        assert result[key] < 2.e-9
    if mode == 'ief':
        return
    assert abs(result['kappa']-ref._kappa(name)) < 1.e-9
    parameters, errors = result['parameters'], result['errors']
    assert set(errors) == dict(salt={'eps', 'ionic_strength', 'temperature'},
                               direct={'eps', 'kappa'}, sqrt0={'sqrt_ionic_strength'},
                               kappa0={'kappa'})[mode]
    for key, error in errors.items():
        tol = dict(eps=3.e-11, kappa=8.e-9, ionic_strength=2.e-9, temperature=5.e-13,
                   sqrt_ionic_strength=2.e-9)
        assert abs(error) < tol[key]
    if mode == 'sqrt0':
        assert parameters['ionic_strength'] is None and parameters['temperature'] == 0.
    if mode == 'salt':
        assert parameters['temperature'] > 0. and parameters['ionic_strength'] < 0.
        direct = ref.derivatives(data()['jobs'], case+'/direct')
        for key in ('kappa', 'eps'):
            value = parameters['kappa' if key == 'kappa' else 'eps_fixed_kappa']
            assert abs(value-direct[key]) < (2.e-9 if key == 'kappa' else 3.e-11)


@pytest.mark.parametrize('name', ref.CENTERS)
def test_self_consistent(name):
    verify(name)


@pytest.mark.parametrize('name', list(ref.GRIDS))
def test_zero_salt_grid(name):
    row = ref.compare(name, data())
    assert abs(row['energy']) < 5.e-10 and row['gradient'] < 2.e-9


def test_native_priority_and_rejections():
    jobs = data()['jobs']
    assert len(jobs) == 142 and len(ref.REJECTED) == 7
    assert sum(row.get('points', 0) for row in jobs.values()) == 2785
    for group in (['cation/salt', 'default', 'solvent', 'over-salt', 'over-temp', 'over-both'],
                  ['override', 'over-kappa', 'both', 'reverse', 'ignored'],
                  ['zero', 'cation/sqrt0', 'cation/kappa0']):
        for key in ('energy', 'gradient', 'kappa'):
            assert all(jobs[name][key] == jobs[group[0]][key] for name in group)
    assert abs(jobs['rounded']['energy']-jobs['default']['energy']-1.019708e-6) < 1.e-11
    for name, (_, message) in ref.REJECTED.items():
        assert jobs[name]['message'] == message


@pytest.mark.parametrize('case', list(ref.MEDIUM))
def test_native_units_and_zero_limit(case):
    jobs = data()['jobs']
    salt, direct, zero, k0 = (jobs[case+'/'+mode] for mode in ('salt', 'direct', 'sqrt0', 'kappa0'))
    assert abs(salt['energy']-direct['energy']) < 5.e-12
    assert np.max(np.abs(np.subtract(salt['gradient'], direct['gradient']))) < 5.e-12
    assert salt['kappa'] == direct['kappa'] > 0. and salt['energy'] < zero['energy']
    for key in ('kappa', 'energy', 'gradient', 'surface'):
        assert zero[key] == k0[key]
    # LPB and IEF-PCM discretize the continuum zero-salt limit differently.
    diff = []
    for grid in (50, 110, 170, 302, 590):
        prefix = case+'/' if grid == 110 else f'{case}/{grid}/'
        diff.append(jobs[prefix+'kappa0']['energy']-jobs[prefix+'ief']['energy'])
    if case == 'anion':
        assert np.max(np.abs(diff)) < 1.e-11
    elif case == 'cation':
        assert -4.7e-6 < diff[0] < -4.5e-6
        assert 1.4e-7 < diff[1] < 1.41e-7
        assert abs(diff[1]) < abs(diff[3]) and abs(diff[4]) < 2.4e-7
    else:
        assert 3.8e-7 < diff[0] < 3.9e-7 and 9.e-9 < diff[4] < 1.e-8


@pytest.mark.parametrize('bad', ['units', 'step', 'forward', 'input', 'rejection', 'screening',
                                 'nonfinite', 'gradient', 'model', 'owner', 'points', 'missing'])
def test_bad_archive(bad):
    raw = json.loads(ref.DATA.read_text())
    job = raw['jobs']['cation/salt']
    if bad == 'units':
        raw['units']['input_kappa'] = 'bohr^-1'
    elif bad == 'step':
        raw['steps']['kappa'] *= 2.
    elif bad == 'forward':
        raw['forward'].pop()
    elif bad == 'input':
        raw['jobs']['neutral/salt/temperature+2']['input'] = job['input']
    elif bad == 'rejection':
        raw['jobs']['missing']['message'] = 'accepted'
    elif bad == 'screening':
        job['kappa'] /= .529
    elif bad == 'nonfinite':
        raw['jobs']['anion/direct/eps-1']['energy'] = np.nan
    elif bad == 'gradient':
        raw['jobs']['neutral/590/kappa0']['gradient'].pop()
    elif bad == 'model':
        raw['jobs']['anion/ief']['kappa'] = 0.
    elif bad == 'owner':
        job['surface']['lpb'][0][8] = 2.
    elif bad == 'points':
        job['points'] = 0
    elif bad == 'missing':
        del raw['jobs']['cation/sqrt4']
    with pytest.raises(ValueError):
        ref._validate(raw)
