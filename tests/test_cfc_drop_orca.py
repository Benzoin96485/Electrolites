"""Check the ORCA 7 CFC surface, active anchors, parameter and stencil records."""
from functools import lru_cache
import json

import numpy as np
import pytest

from benchmarks import cfc_drop_orca as ref
from electrolites import drop, pressure


@lru_cache(maxsize=1)
def data():
    return ref.read()


def test_control_counts_and_defaults():
    samples = data()
    assert samples.keys() == ref.CASES.keys()
    assert sum(len(item['rows']) for item in samples.values()) == 85
    assert sum(len(item)-2 for item in samples.values()) == 11
    assert sum(item['rows'][0]['points'] for item in samples.values()) == 5748
    assert samples['default']['rows'][0] == samples['explicit']['rows'][0]
    assert samples['default']['rows'][0]['points'] == 248
    assert samples['zero']['rows'][0]['points'] == 255
    assert samples['p4']['rows'][0]['points'] == 222
    assert '%drop' not in samples['default']['input']
    assert 'CFC_A1 -15.0' in samples['explicit']['input']
    assert 'CFC_A2 -8.0' in samples['iefpcm']['input']
    assert 'CFC_C 8.0' in samples['pv']['input']
    for name, item in samples.items():
        rows = item['rows']
        if len(rows) > 1:
            # The innermost two-step stencil stays on the center's point set.
            step = min(abs(row['offset']) for row in rows[1:])
            inner = [row for row in rows[1:] if abs(row['offset']) <= 2.*step]
            assert len(inner) == 4
            assert all(row['active'] == rows[0]['active'] for row in inner), name


@pytest.mark.parametrize('field', ['parameter', 'offset', 'alpha', 'index', 'owner', 'point',
                                   'mask', 'incomplete', 'numerical', 'step', 'reject'])
def test_corrupt_controls(field, tmp_path):
    record = json.loads(ref.DATA.read_text())
    mix = record['cases']['mix']
    row = mix['rows'][0]
    if field == 'parameter':
        mix['input'] = mix['input'].replace('CFC-DROP', 'SVDW-DROP')
    elif field == 'offset':
        mix['rows'][1]['offset'] = .25
    elif field == 'alpha':
        row['surface']['cpcm'][0][7] = np.inf
    elif field == 'index':
        row['active'][0] = -1
    elif field == 'owner':
        row['surface']['cpcm'][0][8] = 2
    elif field == 'point':
        row['surface']['cpcm'][0][2] += .2
    elif field == 'mask':
        row['surface']['gostshyp'].pop()
    elif field == 'incomplete':
        del mix['widest']
    elif field == 'numerical':
        mix['outer']['hessian'][0][1] = np.nan
    elif field == 'step':
        mix['frequency']['step'] = mix['coarse']['step']
    else:
        del record['rejected']['c']
    path = tmp_path/'bad.json'
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        ref.read(path)


def test_pressure_window_and_masks():
    """Explain the coarse NumFreq discrepancy independently of the Hessian."""
    mol = ref.iso._geometry('mix')

    def surface(delta):
        obj = mol.set_geom_(mol.atom_coords()+delta.reshape(3, 3), unit='Bohr', inplace=False)
        grid = drop.for_molecule(obj, 110, method='CFC-DROP')
        return dict(zip(grid['anchor'], grid['area']))

    ref_areas = surface(np.zeros(9))
    for tag, (step, _) in ref.CASES['mix'].increments().items():
        crossings = 0
        largest_change = 0.
        for axis in np.eye(9):
            for sign in (-1., 1.):
                areas = surface(sign*step*axis)
                for k in areas.keys() ^ ref_areas.keys():
                    largest_change = max(largest_change, areas.get(k, 0.), ref_areas.get(k, 0.))
                for k in areas.keys() & ref_areas.keys():
                    for threshold in pressure.AREA_WINDOW:
                        crossings += int((areas[k]-threshold)*(ref_areas[k]-threshold) < 0.)
        assert crossings == (6 if tag == 'widest' else 0)
        if tag in ('frequency', 'coarse'):
            assert largest_change == 0.
        else:
            assert 0. < largest_change < 7.e-10


def verify(name, gpu=False):
    r = ref.compare(name, data()[name], gpu)
    assert r['cutoff_margin'] > 1.e-6
    assert max(r['distance'], r['area']) < 1.e-9
    assert abs(r['energy']) < 2.e-9
    assert r['gradient'] < 1.e-8
    if name not in ('pv', 'gost'):
        assert r['width'] < 2.e-9 and r['switch'] < 5.e-10
        assert max(r['potential'], r['weight'], r.get('apparent', 0.)) < 5.e-9
    if name in ('pv', 'mix', 'gost'):
        assert r['normal'] < 1.e-9
        assert 3.e-10 < r['pressure_shift'] < 1.3e-9
        assert abs(r['energy']-r['pressure_shift']) < 5.e-10
    if name in ('pv', 'mix'):
        assert r['volume_element'] < 5.e-10 and r['pv_element'] < 2.e-11
    if name in ('gost', 'mix'):
        assert r['omega'] < 7.e-6 and r['gost_amplitude'] < 1.e-7
        assert max(r['gost_g'], r['gost_f'], r['gost_energy']) < 5.e-10
    if ref.CASES[name].stencil:
        assert abs(r['slope']) < 2.e-8
        assert abs(r.get('inner_slope', 0.)) < 2.e-8
        assert abs(r.get('small_slope', 0.)) < 2.e-8
        if name in ('default', 'mix'):
            assert r['changes'] == [1, 2]
        if name == 'sharp':
            assert r['changes'] == [-2, -1, -.25]
    if ref.CASES[name].freq:
        assert r['hessian'] < 1.5e-6
        assert 3.7 < r['coarse_hessian']/r['hessian'] < 4.3
        assert r['extrapolated_hessian'] < 1.e-8
        assert r['gradient_derivative'] < 4.e-8
        if name != 'pv':
            assert r['inner_gradient_derivative'] < 2.e-8
            assert r['extrapolated_dipole'] < 2.e-8
            assert r['frequency'] < .005 and r['ir'] < .0002
    if name == 'mix':
        assert r['extrapolations'][-1] > 2.e-6
        assert max(r['extrapolations'][:-1]) < 1.e-8
        assert np.all(np.diff(r['step_errors']) > 0.)


@pytest.mark.parametrize('name', list(ref.CASES))
def test_native(name):
    verify(name)
