"""Reproduce native field differences without requiring ORCA."""
import json
from itertools import permutations

import numpy as np
import pytest

from benchmarks.moist_electric_orca import CASES, DATA, compare, estimates, hessians, read


def test_stencil_integrity(tmp_path):
    data = read()
    assert set(data) == set(CASES)
    assert sum(len(x['rows']) for x in data.values()) == 854
    obj = json.loads(DATA.read_text())
    obj['cases']['nh2']['rows'][1][0] = 0.
    path = tmp_path/'bad.json'
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match='field series'):
        read(path)


def test_directional_cubic():
    rows = np.asarray(read()['slic']['rows'])
    fields = rows[:, :3]
    raw = np.random.default_rng(22).normal(size=(3, 3, 3))
    beta = sum(raw.transpose(indices) for indices in permutations(range(3)))/6.
    rows[:, 3] = -np.einsum('ijk,ai,aj,ak->a', beta, fields, fields, fields)/6.
    rows[:, 13:16] = .5*np.einsum('ijk,aj,ak->ai', beta, fields, fields)
    out = estimates(dict(rows=rows))['extrap2']
    np.testing.assert_allclose(out['energy_beta'], beta, atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(out['beta'], beta, atol=1.e-13, rtol=0.)


@pytest.mark.parametrize('name', list(CASES))
def test_field_controls(name):
    mixed = CASES[name].key == 'nle'
    data, nuclear = read()[name], hessians()[name]
    out = compare(name, data, nuclear, source='mixed' if mixed else None)
    assert out['orbital'] < 4.e-10
    assert out['beta_check'] < 1.e-7
    assert out['translation'] < 2.e-8
    assert abs(out['energy']) < 2.e-9
    assert out['center_dipole'] < 1.e-7
    assert out['center_gradient'] < 1.e-7
    err = out['extrap2']
    radical = name == 'nh2'
    assert err['energy_alpha'] < 2.e-6
    assert err['polarizability'] < (2.e-6 if radical else 3.e-7)
    assert err['apt'] < (1.e-6 if radical else 1.e-7)
    assert err['energy_beta'] < 5.e-4
    assert err['beta'] < (.002 if radical else 1.e-4)
    assert err['derivative'] < (.0004 if radical else 2.e-5)
    assert err['activity'] < .0003 and err['depolarization'] < 2.e-6
    if mixed:
        default = compare(name, data, nuclear)['extrap2']
        assert default['beta'] > .01 and default['polarizability'] > .0003
        assert default['derivative'] > .002 and default['activity'] > .04
