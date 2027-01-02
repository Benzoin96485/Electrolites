"""ORCA records for native GFN coupled to the MOIST linear field models."""
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import gfn_moist_orca as ref
from test_gfn import gfn, require_data


@lru_cache(maxsize=1)
def archive():
    return ref.read()


def test_independent_native_energy_derivatives():
    rows = archive()['rows']
    assert len(rows) == 178
    assert sum('surface' in row for row in rows.values()) == 143
    assert sum(row['points'] for row in rows.values() if 'surface' in row) == 53671
    for model in ref.METHODS:
        e = [rows[f'2/{model}/scan{k:+d}']['energy'] for k in (-2, -1, 1, 2)]
        fd = np.dot([1., -8., 8., -1.], e)/(12*ref.pv.STEP)
        assert abs(fd-rows[f'2/{model}/water']['gradient'][1][0]) < 7.e-10
        for level in (1, 2):
            prefix = f'{level}/{model}/'
            p = rows[prefix+'water']
            mixed = rows[prefix+'mix']
            # Compression alters the density even on the same geometric surface.
            assert p['volume'] == mixed['volume']
            assert abs(p['polarization']-mixed['polarization']) > 1.e-8
            assert abs(p['energy']-rows[prefix+'gaussian']['energy']) > 1.e-8


def test_native_spin_controls():
    rows = archive()['rows']
    failed = [k for k, c in ref.CASES.items() if c.failed]
    assert len(failed) == 3
    for key in failed:
        assert 'energy' not in rows[key] and 'gradient' not in rows[key]
        with pytest.raises(ValueError, match='no converged'):
            ref.compare(key, archive())
    cpcm = rows['control/cpcm/auto']
    for mixer in ('true', 'false'):
        trial = rows['control/cpcm/'+mixer]
        assert 'UseXTBMixer '+mixer in trial['input']
        assert trial['energy'] == cpcm['energy']
        assert trial['orbitals'] == cpcm['orbitals']
        assert [v[0] for v in trial['orbitals'][1][2:4]] == [.5001, .4999]
    for model in ref.METHODS:
        heated = rows[f'2/{model}/oh']
        assert 'SmearTemp 600' in heated['input'] and heated['temperature'] == 600
        assert .5 < heated['orbitals'][1][2][0] < .505


@pytest.mark.parametrize('field', ['input', 'weight', 'area', 'gradient', 'static', 'failed'])
def test_invalid_record(field):
    data = ref.read()
    row = data['rows']['1/cpcm/mix']
    if field == 'input':
        row['input'] = row['input'].replace('SVDW-DROP', 'ISWIG')
    elif field == 'weight':
        row['surface']['cpcm'][1][5] += .01
    elif field == 'area':
        row['surface']['pv'][2][3] += .0001
    elif field == 'gradient':
        row['moist_gradient'][0][0] = np.nan
    elif field == 'static':
        row['static'] = 0.
    else:
        data['rows']['control/nle/auto']['energy'] = 0.
    with pytest.raises(ValueError):
        ref._validate(data)


def verify(key, device):
    case = ref.CASES[key]
    if case.name == 'oh':
        require_data()
    out = ref.compare(key, archive(), device)
    assert abs(out['energy']) < 5.e-9 and out['gradient'] < 8.e-9
    assert abs(out['host']) < 2.e-13 and abs(out['polarization']) < 4.e-10
    assert abs(out['one_electron']) < 3.e-9
    assert out['moist_gradient'] < 3.e-9
    assert max(out['charge'], out.get('spin', 0.)) < 7.e-7
    assert out['occupation'] < 5.1e-5 and out['orbital'] < 7.e-7
    assert max(abs(out[k]) for k in ('total_area', 'radii', 'volume')) < 6.e-10
    if 'distance' in out:
        assert out['distance'] < 1.e-9
        assert max(out['area'], out['width']) < 6.e-10 and out['switch'] < 2.e-13
        assert out['potential'] < 4.e-8
        assert max(out['weight'], out.get('apparent', 0.)) < 5.e-9
    if case.joint:
        assert max(abs(out[k]) for k in ('compression', 'static')) < 2.e-10
        assert out['normal'] < 6.e-10 and out['omega'] < 2.e-9
        assert max(out['gost_g'], out['gost_f']) < 7.e-11
        assert out['gost_amplitude'] < 4.e-9 and out['gost_energy'] < 8.e-13
        assert out['pv_element'] < 1.e-12 and out['volume_element'] < 8.e-13


@pytest.mark.parametrize('key', [k for k, c in ref.CASES.items() if not c.failed])
def test_native_moist(gfn, key):
    verify(key, 'cpu')
