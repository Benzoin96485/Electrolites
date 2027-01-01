"""Native ORCA 7 cube metadata, paired controls, and thermal stencils."""
from copy import deepcopy
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import gfn_fod_grid_orca as ref
from test_gfn import gfn, require_data


@lru_cache(maxsize=1)
def archive():
    return ref.read()


def test_archive():
    rows = archive()['rows']
    assert len(rows) == 80 and len(ref.CENTERS) == 20
    assert sum(len(row) for row in rows.values()) == 211
    assert sum(len(v['sample']) for row in rows.values() for v in row.values()) == 50561
    for key in ref.native.STEPS:
        for field, record in rows[key+'/off'].items():
            assert rows[key][field] == record
        c = ref.native.CASES[key]
        xyz = ref.points(archive(), key)
        np.testing.assert_allclose(xyz[[0, -1]], [-ref.extent(c)/2, ref.extent(c)/2])
    broken = deepcopy(archive())
    broken['rows']['spGFN2/fecl2/gas/off']['density']['sha256'] = 'a'*64
    with pytest.raises(ValueError, match='affected'):
        ref._validate(broken)


def verify(key, device):
    c = ref.native.CASES[key]
    if c.spin or c.model == 'alpb':
        require_data()
    result = ref.compare(key, archive(), device)
    for field in ref.fields(c):
        assert result[field] < (5.5e-6 if field == 'density' else 6.e-7)
        assert result[field+'_l2'] < 1.e-5
        if key in ref.native.STEPS:
            assert result['d_'+field] < (2.e-7 if field == 'density' else 2.5e-8)
            assert result['d_'+field+'_excess'] < 5.e-11


@pytest.mark.parametrize('key', ref.CENTERS)
def test_native_grid(gfn, key):
    verify(key, 'cpu')
