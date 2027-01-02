"""ORCA 7 Native-GFN pV intervals, equal-state comparisons and per-point work."""
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import gfn_pv_orca as ref
from test_gfn import gfn, require_data


@lru_cache(maxsize=1)
def archive():
    return ref.read()


def test_pressure_and_gradient_archive():
    data = archive()
    rows = data['rows']
    assert len(rows) == 114 and sum('optimization' in row for row in rows.values()) == 18
    assert sum(r['points'] for r in rows.values() if 'surface' in r) == 29104
    for level in (1, 2):
        bar, gpa = [rows[f'{level}/water/{key}'] for key in ('bar', 'gpa')]
        assert bar['energy'] == gpa['energy'] and bar['gradient'] == gpa['gradient']
        assert rows[f'{level}/water/override']['pv'] == 5.
        for mode in ('gas', *ref.CAVITIES):
            key = f'{level}/water/{mode}'
            assert abs(ref.stencil(data, key)-rows[key]['gradient'][1][0]) < 1.e-9

    for key, case in ref.CASES.items():
        if case.optimize or case.offset or case.pv is None:
            continue
        row = rows[key]
        gas = rows[f'{case.gfn}/{case.name}/gas']
        if case.gfn == 2 and case.name == 'oh':
            gas = rows['2/mixer/off/gas']
        assert abs(row['energy']-gas['energy']-row['work']) < 2.e-12
        np.testing.assert_allclose(np.subtract(row['gradient'], gas['gradient']),
                                   row['pressure_gradient'], atol=4.e-9, rtol=0.)
        np.testing.assert_array_equal(row['populations'], gas['populations'])
        np.testing.assert_allclose(row['orbitals'], gas['orbitals'], atol=2.1e-6, rtol=0.)


def test_regular_scf_changes_the_oh_solution_at_zero_pressure():
    rows = archive()['rows']
    gas = rows['2/oh/gas']
    equal = rows['2/mixer/off/gas']
    assert gas['xtb_mixer'] and not equal['xtb_mixer']
    assert abs(gas['energy']-equal['energy']+.000282703001) < 1.e-12
    assert [x[0] for x in gas['orbitals'][1][2:4]] == [.9436, .0564]
    for label in ('auto', 'on', 'off'):
        zero = rows[f'2/mixer/{label}/zero']
        assert zero['work'] == 0. and not zero['xtb_mixer']
        assert zero['energy'] == equal['energy']
        assert [x[0] for x in zero['orbitals'][1][2:4]] == [.5, .5]


def test_pressure_conformers_and_frame():
    rows = archive()['rows']
    differences = []
    for level in ('gas', 'mid', 'six'):
        g, t = (rows[f'2/opt/{name}/{level}'] for name in ('gauche', 'trans'))
        differences.append(g['energy']-t['energy'])
        if level != 'gas':
            assert g['volume'] < t['volume']
    assert differences[0] > differences[1] > differences[2] > 0.
    case = '2/opt/water/high'
    _, xyz = ref._coords(ref._geometry(ref.CASES[case], rows[case]))
    g = np.asarray(rows[case]['gradient'])
    # Angular discretization leaves a torque. Keep it in Cartesian comparisons.
    assert abs(g).max() > 6.e-4
    assert abs(ref.projected(xyz, g)).max() < 4.e-6


def test_tightening_native_optimization():
    from scipy.spatial.distance import pdist
    rows = archive()['rows']
    for key, case in ref.CASES.items():
        if not case.very_tight:
            continue
        row = rows[key]
        base = key.replace('/tight/', '/opt/')
        _, x = ref._coords(ref._geometry(case, row))
        _, y = ref._coords(ref._geometry(ref.CASES[base], rows[base]))
        assert abs(ref.projected(x, np.array(row['gradient']))).max() < 5.e-6
        assert row['energy'] <= rows[base]['energy']+1.e-10
        if key == '2/tight/trans/mid':
            assert .0076 < ref.BOHR*abs(pdist(x)-pdist(y)).max() < .0078


@pytest.mark.parametrize('field', ['input', 'pressure', 'owner', 'volume', 'gradient',
                                   'mixer', 'geometry'])
def test_corrupted_archive(field):
    data = ref.read()
    row = data['rows']['2/water/svdw']
    if field == 'input':
        row['input'] = row['input'].replace('25GPa', '1GPa')
    elif field == 'pressure':
        row['atomic_pressure'] *= 10.
    elif field == 'owner':
        row['surface']['pv'][8][-1] = 10
    elif field == 'volume':
        row['surface']['pv'][3][7] += .002
    elif field == 'gradient':
        row['pressure_gradient'][1][0] = np.nan
    elif field == 'mixer':
        row['xtb_mixer'] = True
    else:
        data['rows']['2/opt/water/high']['optimization']['geometry'] = ref.SYSTEMS['water'][2]
    with pytest.raises(ValueError):
        ref._validate(data)


def verify(name, device='cpu'):
    case = ref.CASES[name]
    if case.name == 'oh':
        require_data()
    d = ref.compare(name, archive(), device=device)
    assert abs(d['energy']) < 1.e-8
    assert d['gradient'] < 1.e-8
    assert max(d['charge'], d.get('spin', 0.)) < 7.e-7
    assert d['occupation'] < 5.e-5 and d['orbital'] < 2.e-6
    if 'relaxation' in d:
        # Difference of two independently converged GFN states.
        assert abs(d['relaxation']+.000282703001) < 2.e-9
        assert d['default_energy'] < -2.8e-4
    if case.optimize:
        assert d['internal_max'] < 4.e-5
    if case.pv is None:
        return
    assert abs(d['work']) < 6.e-9 and abs(d['work_residual']) < 1.e-13
    assert d['pressure_gradient'] < 1.e-9
    for key in ('area', 'volume', 'radii'):
        assert abs(d[key]) < 6.e-10
    if not case.offset:
        assert d['distance'] < 1.e-9 and d['normal'] < 6.e-10
        assert d['volume_element'] < 1.e-12 and d['pv_element'] < 3.e-11


@pytest.mark.parametrize('name', list(ref.CASES))
def test_orca_pv(gfn, name):
    verify(name)


@pytest.mark.parametrize('name', ['1/opt/water/bar', '2/opt/water/high'])
def test_independent_optimization(gfn, name):
    result = ref.optimize(name, archive())
    assert result['max_gradient'] < 1.e-7
    assert result['max_distance_error'] < .0003
    assert abs(result['energy_error']) < 2.e-6
