"""Native Eps_inf, index, local limit and Table 2.103 comparisons."""
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import moist_nle_material_orca as ref


@lru_cache(maxsize=1)
def archive():
    return ref.read()


def test_native_limits():
    data = archive()
    fields = data['fields']
    assert len(data['table']) == 24 and len(fields) == 65
    n = sum(row.get('points', 0) for row in data['table'].values())
    assert n == 6808
    assert sum(row.get('points', 0) for row in fields.values()) == 894
    # Equality at ORCA's printed precision, including Cartesian derivatives.
    for names in [('default', 'exact_water', 'refr'), ('explicit', 'priority'),
                  ('local', 'short', 'long')]:
        for name in names[1:]:
            assert fields[name]['energy'] == fields[names[0]]['energy']
            np.testing.assert_allclose(fields[name]['gradient'], fields[names[0]]['gradient'],
                                       rtol=0., atol=1.e-10)
    assert abs(fields['explicit']['energy']-fields['default']['energy']) > 1.e-4
    for name in ref.REJECTED:
        assert fields[name]['message'] == ref.REJECTED[name][2]


def test_native_pairs():
    table = archive()['table']
    for key, (ief, nle) in ref.MANUAL.items():
        local = table[f'{key}/ief']
        mixed = table[f'{key}/fixed']
        default = table[f'{key}/default']
        optical = table[f'{key}/optical']
        assert len({r['gas'] for r in (local, mixed, default, optical)}) == 1
        assert local['dg'] < mixed['dg'] < optical['dg']
        assert abs(mixed['dg']-default['dg']) > 1.e-6
        if key in ('Na', 'F', 'Cl'):
            assert abs(ref.KCAL*local['dg']-ief) < .05
            # The F- row differs from the manual by 0.069 kcal/mol.
            assert abs(ref.KCAL*mixed['dg']-nle) < .07


@pytest.mark.parametrize('kind', ['input', 'surface', 'phase', 'steps', 'gradient'])
def test_reject_modified_archive(kind):
    data = ref.read()
    row = data['table']['acetamide/fixed']
    if kind == 'input':
        row['input'] = ref.table_deck('acetamide/default')
    elif kind == 'surface':
        row['surface']['nonlocal'][0][8] = 99
    elif kind == 'phase':
        row['dg'] += 1.e-4
    elif kind == 'steps':
        data['steps']['eps_inf'] *= 2.
    else:
        data['fields']['water/index/center']['gradient'][-1] = np.inf
    with pytest.raises(ValueError):
        ref._validate(data)


def verify_parameters(name, gpu=False):
    result = ref.compare_parameters(name, archive(), gpu)
    assert abs(result['energy']) < 3.e-10
    assert result['gradient'] < 2.e-9
    for key in ('distance', 'area', 'width', 'switch', 'potential', 'weight'):
        assert result[key] < 2.e-9
    assert result['errors'].keys() == ref.SCAN[name].keys()
    assert max(map(abs, result['errors'].values())) < 1.e-9


def verify_table(name, gpu=False):
    case, mode = ref.TABLE[name]
    ion = case in ref.IONS
    result = ref.compare_table(name, archive(), gpu)
    for phase in ('gas', 'solution'):
        assert abs(result[phase]) < (5.e-5 if ion else 1.5e-4)
    assert abs(result['dg']) < (4.e-8 if ion else 2.e-7)
    # TightSCF can terminate with an orbital gradient > 1e-5 in the neutral cases.
    assert abs(result['model']) < (4.e-8 if ion else 1.1e-6)
    if mode in ('fixed', 'ief'):
        assert result['points'] == archive()['table'][name]['points']
        for key in ('distance', 'area', 'width', 'switch', 'weight'):
            assert result[key] < 3.e-7
        assert result['potential'] < (5.e-8 if ion else 1.1e-5)
        if mode == 'ief':
            assert result['apparent'] < 3.e-7


@pytest.mark.parametrize('name', list(ref.SCAN))
def test_parameter_scan(name):
    verify_parameters(name)


@pytest.mark.parametrize('name', [k for k, (case, _) in ref.TABLE.items() if case in ref.IONS]
                         + ['acetamide/fixed'])
def test_gsolv(name):
    verify_table(name)


def test_native_convergence_and_phase_controls():
    data = ref.read(ref.CONTROL_DATA, controls=True)
    assert len(data['table']) == 10
    for name, row in data['table'].items():
        variant, key = ref.CONTROLS[name]
        original = archive()['table'][key]
        if variant == 'tight':
            assert row['orbital'] < 1.e-9
            assert abs(row['dg']-original['dg']) < 2.e-8
            if key == 'acetamide/fixed':
                assert original['orbital'] > 8.e-5
                assert abs(row['model']-original['model']) > 9.e-7
        else:
            assert row['gas'] < original['gas'] and row['solution'] < original['solution']
            xyz = row['geometry']
            assert np.max(np.abs(np.subtract(xyz['gas'], xyz['solution']))) > 1.e-4
    # Optimized geometries do not identify which column the manual reported.
    example = data['table']['opt/acetamide/ief']
    assert abs(ref.KCAL*example['model']+9.767) < .001
    assert abs(ref.KCAL*example['dg']+7.902) < .001
    example['geometry']['gas'][0][1] = np.nan
    with pytest.raises(ValueError, match='coordinates'):
        ref._validate(data, controls=True)


@pytest.mark.parametrize('name', ['tight/acetamide/fixed', 'opt/NH4/fixed'])
def test_phase_replay(name):
    data = ref.read(ref.CONTROL_DATA, controls=True)
    result = ref.compare_table(name, data)
    assert abs(result['gas']) < 5.e-5 and abs(result['solution']) < 5.e-5
    assert abs(result['model']) < 4.e-8
    assert abs(result['dg']) < 4.e-8
