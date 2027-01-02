"""Matched native XTBFOD jobs with and without the printed population table."""
from copy import deepcopy
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import gfn_moist_fod_orca as ref
from test_gfn import gfn, require_data


@lru_cache(maxsize=1)
def archive():
    return ref.read()


KEYS = [key for key, case in ref.CASES.items() if not case.failed]


def test_archive():
    rows = archive()['rows']
    assert len(rows) == 200 and len(KEYS) == 198 and len(ref.STEPS) == 12
    assert sum('fod' in row for row in rows.values()) == 186
    for key in ('GFN1/oh/alpb', 'spGFN1/oh/alpb'):
        assert set(rows[key]) == {'input', 'scf', 'temperature'}
        assert 'Startup' in rows[key]['scf']
        with pytest.raises(ValueError, match='no converged'):
            ref.compare(key, archive())
    for key in ref.STEPS:
        center = rows[key]
        off = rows[key+'/off']
        assert center['energy'] == off['energy']
        assert center['gradient'] == off['gradient']
        assert center['orbitals'] == off['orbitals']
        # Native output replaces the charge column with the valence
        # reference minus FOD. The spin column still uses the SCF.
        on = np.array(center['populations'])
        old = np.array(off['populations'])
        assert abs(old[:, 0].sum()) < 3.e-6
        assert abs(on[:, 0].sum()) > 1.
        np.testing.assert_array_equal(on[:, 1:], old[:, 1:])
    a = rows['spGFN2/fecl2/gas']
    b = rows['spGFN2/fecl2/pv']
    assert a['fod'] == b['fod'] and a['reduced'] == b['reduced']
    assert a['energy'] != b['energy']


def test_archive_guards(tmp_path):
    for field, value in [('temperature', 500), ('fod', np.nan), ('fod_by_spin', [1., 2.]),
                         ('reduced', [[0.]*9]*3), ('input', '')]:
        data = deepcopy(archive())
        data['rows']['spGFN2/fecl2/joint'][field] = value
        with pytest.raises(ValueError):
            ref._validate(data)
    (tmp_path/'old').touch()
    with pytest.raises(ValueError, match='empty folder'):
        ref.generate(tmp_path, exe=tmp_path/'no')


def verify(key, device):
    c = ref.CASES[key]
    if c.spin or c.model == 'alpb':
        require_data()
    out = ref.compare(key, archive(), device)
    assert abs(out['energy']) < 9.e-8 and out['gradient'] < 6.e-8
    assert out['occupation'] < 5.1e-5 and out['orbital'] < 7.e-7
    if c.spin:
        assert out['spin'] < 1.e-6
    if c.fod:
        assert abs(out['fod']) < 2.e-6 and out['column'] < 1.5e-6
        assert out['reduced'] < 9.e-7
        if c.spin:
            assert out['fod_spin'] < 2.e-6
    else:
        assert out['charge'] < 8.e-7
    if key in ref.STEPS:
        assert out['curvature'] > .1 and out['residual'] < 1.e-8
        assert abs(out['d_energy']) < 3.e-11 and abs(out['d2_energy']) < 4.e-13
        assert abs(out['d_fod']) < 1.1e-8 and out['d_reduced'] < 1.1e-8


@pytest.mark.parametrize('key', KEYS)
def test_native_xtbfod(gfn, key):
    verify(key, 'cpu')
