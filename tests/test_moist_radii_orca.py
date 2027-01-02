"""Reference radii, full surface identity, energies and nuclear response."""
from functools import lru_cache
import json

import numpy as np
import pytest

from benchmarks import moist_radii_orca as ref


@lru_cache(maxsize=1)
def data():
    return ref.read()


def test_all_native_tables():
    archive = data()
    errors = ref.compare_tables(archive)
    assert len(archive['tables']) == 60
    assert {k: row['count'] for k, row in errors.items()} == dict(
        gauss=118, orca_radii=118, cpcm_radii=118, cosmo_radii=94,
        smd=118, bondi=44, d3=94)
    for row in errors.values():
        assert max(row['angstrom'], row['bohr']) < 5.00001e-5
        assert row['cpcm_bohr'] < 5.0001e-10


def test_native_precedence():
    cases = data()['cases']
    assert len(cases) == 27
    assert sum(row['points'] for row in cases.values()) == 6244
    assert sum('fine' in row for row in cases.values()) == 3
    for a, b in [('both', 'reverse'), ('zn-atom', 'zn-element'),
                 ('water-cpcm_radii', 'water-cosmo_radii')]:
        for key in ('radii', 'points', 'energy', 'gradient', 'surface'):
            assert cases[a][key] == cases[b][key]
    assert cases['nacl-cpcm_radii']['radii'][0] == 3.316469349
    assert cases['nacl-cosmo_radii']['radii'][0] == 3.401507024
    assert cases['nacl-cpcm_radii']['energy'] != cases['nacl-cosmo_radii']['energy']
    assert cases['scale-overrides']['radii'] == [3.159622096, 2.862935093, 2.740102894]
    assert cases['zero-based']['radii'][0] == 3.968424881
    assert cases['duplicate']['radii'][1] == 3.401507041
    assert cases['both']['radii'] == [3.446860451, 2.834589201, 2.645616587]
    assert cases['mixed']['points'] == 229


@pytest.mark.parametrize('key', list(ref.REJECTED))
def test_rejected_inputs(key):
    case, message = ref.REJECTED[key]
    assert data()['rejected'][key] == dict(input=case.deck(), message=message)
    with pytest.raises(ValueError):
        case.radii().resolve(case.mol())


@pytest.mark.parametrize('item', [
    'input', 'atomic number', 'radius', 'invalid', 'pressure', 'owner', 'area',
    'surface', 'step', 'mass', 'hessian', 'intensity', 'missing',
])
def test_bad_archive(tmp_path, item):
    raw = json.loads(ref.DATA.read_text())
    case = raw['cases']['mixed']
    if item == 'input':
        case['input'] = raw['cases']['element']['input']
    elif item == 'atomic number':
        raw['tables']['gauss-1']['rows'][1][0] = 1
    elif item == 'radius':
        raw['tables']['smd-1']['rows'][0][2] += .01
    elif item == 'invalid':
        del raw['rejected']['index']
    elif item == 'pressure':
        del case['surface']['pv']
    elif item == 'owner':
        case['surface']['cpcm'][0][8] = 3
    elif item == 'area':
        case['surface']['pv'][0][3] = -1.
    elif item == 'surface':
        case['surface']['gostshyp'].pop()
    elif item == 'step':
        case['half']['step'] *= 2.
    elif item == 'mass':
        case['quarter']['mass'][1] += .02
    elif item == 'hessian':
        case['fine']['hessian'][2][3] = np.nan
    elif item == 'intensity':
        case['coarse']['ir'].pop()
    else:
        del case['half']
    path = tmp_path/'changed.json'
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        ref.read(path)


def verify(name, gpu=False):
    errors = ref.compare(name, data()['cases'][name], gpu=gpu)
    assert errors['radii'] < 5.0001e-10
    assert abs(errors['energy']) < 3.e-9
    assert errors['gradient'] < 8.e-9
    if name == 'contour':
        assert errors['distance'] < 2.e-8
        assert errors['area'] < 1.e-8
        assert errors['width'] < 5.e-8
    else:
        assert max(errors['distance'], errors['area'], errors['width']) < 1.e-9
    assert errors['switch'] < 1.e-9
    assert max(errors['potential'], errors['weight'], errors.get('apparent', 0.)) < 6.e-9
    if name == 'mixed':
        assert errors['normal'] < 1.e-9
        assert 5.e-10 < errors['pressure_shift'] < 8.e-10
        assert abs(errors['energy']-errors['pressure_shift']) < 4.e-10
        assert errors['volume_element'] < 1.e-10 and errors['pv_element'] < 1.e-11
        assert errors['omega'] < 1.e-6
        assert errors['gost_amplitude'] < 1.e-7
        assert max(errors['gost_g'], errors['gost_f'], errors['gost_energy']) < 5.e-10
    if ref.CASES[name].freq:
        assert errors['hessian'] < (5.e-6 if name == 'mixed' else 6.e-7)
        small, half, fine, coarse = errors['step_errors']
        assert small < half and 3.5 < fine/half < 4.4 and 3.7 < coarse/fine < 4.3
        assert errors['extrapolations'][1] < 3.e-8
        assert errors['extrapolated_hessian'] < (2.e-7 if name == 'mixed' else 1.e-8)
        assert errors['dipole'] < 2.5e-7 and errors['extrapolated_dipole'] < 1.2e-7
        assert errors['frequency'] < .009 and errors['ir'] < .0006


@pytest.mark.parametrize('name', list(ref.CASES))
def test_native(name):
    verify(name)
