"""Audit the actual ORCA point identities and displaced field controls."""
from functools import lru_cache
import json

import numpy as np
import pytest

from benchmarks import moist_iswig_orca as ref


@lru_cache(maxsize=1)
def data():
    return ref.read()


def test_controls_and_precedence():
    cases = data()
    assert cases.keys() == ref.CASES.keys()
    assert sum(len(r['rows']) for r in cases.values()) == 60
    assert sum(r['rows'][0]['points'] for r in cases.values()) == 5246
    assert sum('frequency' in r for r in cases.values()) == 4
    for a, b in [('default', 'zero-area'), ('area', 'override')]:
        assert cases[a]['rows'][0] == cases[b]['rows'][0]
    assert cases['default']['rows'][0]['points'] == 248
    assert cases['tiny']['rows'][0]['points'] == 273
    assert cases['loose']['rows'][0]['points'] == 160
    assert cases['override']['rows'][0]['points'] == 199
    assert 'Cut_F 0.5' in cases['override']['input']
    assert 'Cut_A 0.01' in cases['override']['input']
    assert 'Cut_F' not in cases['area']['input']
    assert 'Cut_A' not in cases['default']['input']


@pytest.mark.parametrize('field', ['offset', 'input', 'index', 'owner', 'surface', 'width',
                                   'missing', 'step', 'hessian', 'pressure', 'invalid'])
def test_archive_rejections(tmp_path, field):
    record = json.loads(ref.DATA.read_text())
    row = record['cases']['mix']
    center = row['rows'][0]
    if field == 'offset':
        row['rows'][1]['offset'] = 7
    elif field == 'input':
        row['input'] = row['input'].replace('Cut_A', 'Cut_F')
    elif field == 'index':
        center['active'][0] = center['active'][1]
    elif field == 'owner':
        center['surface']['cpcm'][0][8] = 2
    elif field == 'surface':
        center['surface']['pv'].pop()
    elif field == 'width':
        center['surface']['cpcm'][0][7] = np.inf
    elif field == 'missing':
        del row['coarse']
    elif field == 'step':
        row['frequency']['step'] *= 2.
    elif field == 'hessian':
        row['coarse']['hessian'][0][1] = np.nan
    elif field == 'pressure':
        del center['surface']['gostshyp']
    else:
        record['rejected']['one-switch']['input'] = row['input']
    path = tmp_path/'bad.json'
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        ref.read(path)


def verify(name, gpu=False):
    result = ref.compare(name, data()[name], gpu=gpu)
    assert abs(result['energy']) < 3.e-9
    assert result['gradient'] < 1.e-8
    assert result['cutoff_margin'] > 1.e-6
    assert max(result['area'], result['distance']) < 1.e-9
    if name not in ('pv', 'gost'):
        assert max(result['width'], result['switch']) < 1.e-9
        assert max(result['weight'], result['potential'], result.get('apparent', 0.)) < 5.e-9
    if name in ('gost', 'pv', 'mix'):
        assert 3.e-10 < result['pressure_shift'] < 1.3e-9
        assert abs(result['energy']-result['pressure_shift']) < 4.e-10
    if name in ('pv', 'mix'):
        assert result['volume_element'] < 2.e-9
        assert result['pv_element'] < 1.e-10
    if name in ('gost', 'mix'):
        assert result['omega'] < 2.e-7
        assert result['gost_amplitude'] < 1.e-7
        assert max(result['gost_g'], result['gost_f'], result['gost_energy']) < 5.e-10
    if name == 'crossing':
        assert result['changes'] == [-2, -1, 2]
        assert abs(result['slope']) > 6.e-5
        assert abs(result['inner_slope']) < 2.e-8
    elif name == 'tiny':
        assert result['changes'] == [-2]
        assert result['counts'][1] == 272
        assert abs(result['inner_slope']) < 2.e-8
    elif 'slope' in result:
        assert result['changes'] == []
        assert abs(result['slope']) < 2.e-8
    if ref.CASES[name].freq:
        assert result['hessian'] < 1.5e-6
        assert 3.7 < result['coarse_hessian']/result['hessian'] < 4.3
        assert result['extrapolated_hessian'] < 1.e-8
        if name != 'pv':
            assert result['gradient_derivative'] < 1.e-8
            assert result['extrapolated_dipole'] < 1.e-8
            assert result['frequency'] < .006
            assert result['ir'] < .0002


@pytest.mark.parametrize('name', list(ref.CASES))
def test_native(name):
    verify(name)
