"""Independent native electronic, pressure, and finite-displacement checks."""
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import gfn_gostshyp_orca as ref
from test_gfn import gfn, require_data


@lru_cache(maxsize=1)
def archive():
    return ref.read()


def test_pressure_derivatives_from_native_scf():
    rows = archive()['rows']
    assert len(rows) == 99
    assert sum(r['points'] for r in rows.values() if 'surface' in r) == 23081
    assert sum(r['off'] for r in rows.values() if 'surface' in r) == 2928

    def stencil(prefix, h):
        energy = [rows[f'{prefix}{k:+d}']['energy'] for k in (-2, -1, 1, 2)]
        return np.dot([1, -8, 8, -1], energy)/(12*h)

    for level in (1, 2):
        base = rows[f'{level}/water/svdw']
        for mode in (*ref.pv.CAVITIES, 'mix'):
            point = rows[f'{level}/water/{mode}']
            fd = stencil(f'{level}/scan/{mode}', ref.pv.STEP)
            assert abs(fd-point['gradient'][1][0]) < 1.e-9
        # At a stationary electronic density the derivative with respect
        # to pressure is the electronic work divided by pressure.
        slope = stencil(f'{level}/pressure/', ref.D_PRESSURE)
        assert abs(slope-base['work']/base['gostshyp']) < 1.e-11
        assert abs(slope-ref.pv.GPA2018*base['volume']) > .001
        joint = rows[f'{level}/water/mix']
        assert abs(joint['energy']-base['energy']-joint['static']) < 2.e-12
        assert abs(joint['work']-base['work']) < 1.e-13


def test_native_failures_have_no_reference_energy():
    rows = archive()['rows']
    failed = [k for k, c in ref.CASES.items() if c.failed]
    assert len(failed) == 7
    assert rows['oh/long']['scf'] == 'SCF NOT CONVERGED AFTER 1499 CYCLES'
    for key in failed:
        assert 'energy' not in rows[key] and 'gradient' not in rows[key]
        with pytest.raises(ValueError, match='no converged'):
            ref.compare(key, archive())
    for t in (600, 1500):
        for mode in (*ref.pv.CAVITIES, 'mix'):
            heated = rows[f'oh/{mode}/t{t}']
            assert 'SmearTemp '+str(t) in heated['input']
            assert [o[0] for o in heated['orbitals'][1][2:4]] == [.5, .5]


@pytest.mark.parametrize('what', ('energy', 'density', 'pressure', 'off', 'failed'))
def test_invalid_reference(what):
    data = ref.read()
    row = data['rows']['1/water/mix']
    if what == 'energy':
        row['work'] += .0001
    elif what == 'density':
        row['surface']['gostshyp'][1][8] += .02
    elif what == 'pressure':
        row['atomic_pressure'] *= 10.
    elif what == 'off':
        row['off'] += 1
    else:
        data['rows']['oh/long']['energy'] = 0.
    with pytest.raises(ValueError):
        ref._validate(data)


def verify(key, device):
    if ref.CASES[key].name == 'oh':
        require_data()
    d = ref.compare(key, archive(), device=device)
    assert abs(d['energy']) < 1.e-8 and d['gradient'] < 5.e-9
    assert max(d['charge'], d.get('spin', 0.)) < 7.e-7
    assert d['occupation'] < 5.e-5 and d['orbital'] < 3.e-6
    assert max(abs(d[k]) for k in ('work', 'static')) < 4.e-10
    assert d['gradient_pressure'] < 1.e-9
    assert max(abs(d[k]) for k in ('volume', 'total_area', 'radii')) < 6.e-10
    if 'distance' in d:
        assert d['distance'] < 1.e-9 and d['normal'] < 6.e-10 and d['area'] < 6.e-10
        assert d['omega'] < 6.e-9
        assert d['gost_amplitude'] < 1.e-8 and d['gost_energy'] < 2.e-12
        assert d['gost_f'] < 3.e-10 and d['gost_g'] < 8.e-11
        if ref.CASES[key].mode == 'mix':
            assert d['volume_element'] < 1.e-12 and d['pv_element'] < 2.e-12


@pytest.mark.parametrize('key', [k for k, c in ref.CASES.items() if not c.failed])
def test_native(gfn, key):
    verify(key, 'cpu')
