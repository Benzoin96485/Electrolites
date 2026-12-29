"""Replay ORCA 7.0.0 compatibility checks and field controls without a binary."""
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.skala_orca_response import inputs


def archive(name):
    base = Path(__file__).parents[1]/'benchmarks/data'
    return json.loads((base/f'skala_response_{name}.json').read_text())


@pytest.mark.parametrize('grid,uncut', [(2, False), (3, False), (2, True), (3, True)])
def test_skala_orca_requests(grid, uncut):
    key = 'orca7'+('_grid3' if grid == 3 else '')+('_uncut' if uncut else '')
    ref = archive(key)
    assert ref['orca'] == '7.0.0' and ref['grid'] == f'DefGrid{grid}'
    assert ref['weight_cut'] == (0. if uncut else 1.e-14)
    jobs = list(inputs(grid, uncut))
    assert len(jobs) == len(ref['cases']) == (28 if grid == 2 and not uncut else 4)
    for label, text, kind, field in jobs:
        row = ref['cases'][label]
        if field is None:
            assert row['status'] == 25 and ref['requests'][kind] in text
            explanation = 'Polarizabilities' if kind == 'polar' else 'excited state calculations'
            assert row['warning'].endswith('not compatible with '+explanation)
            assert not {'energy', 'dipole'}.intersection(row)
        else:
            assert row['status'] == 0 and row['ngrid'] > 0
            assert np.isfinite(row['energy']) and len(row['dipole']) == 3
            assert np.isfinite(row['dipole']).all()
            np.testing.assert_array_equal(row['field'], field)


def _field_pair(records, name, first):
    a, b = (records[f'{name}-field-{j}'] for j in (first, first+1))
    assert a['ngrid'] == b['ngrid']
    np.testing.assert_array_equal(a['field'], -np.array(b['field']))
    h = np.max(b['field'])
    axis = np.argmax(b['field'])
    v = (np.array(b['dipole'])-a['dipole'])/(2*h)
    if first != 0:
        base = records[f'{name}-field-0']
        mu = (a['energy']-b['energy'])/(2*h)
        alpha = (2*base['energy']-a['energy']-b['energy'])/h**2
        assert abs(mu-base['dipole'][axis]) < 2.e-4
        assert abs(alpha-v[axis]) < .04
    return v


@pytest.mark.parametrize('name', ['water', 'amidogen'])
def test_skala_grid_dependence(name):
    ref = archive('orca7')['cases']
    alpha = np.stack([_field_pair(ref, name, i) for i in (3, 7, 9)], axis=1)
    assert np.max(abs(alpha-alpha.T)) < .006
    for i in (1, 5):
        np.testing.assert_allclose(_field_pair(ref, name, i), alpha[:, 0], atol=.006, rtol=0)
    x3 = _field_pair(archive('orca7_grid3')['cases'], name, 0)
    x2u = _field_pair(archive('orca7_uncut')['cases'], name, 0)
    x3u = _field_pair(archive('orca7_grid3_uncut')['cases'], name, 0)
    grid_change = abs(x3[0]-alpha[0, 0])
    assert max(abs(x2u[0]-alpha[0, 0]), abs(x3u[0]-x3[0])) < .008 < grid_change

    grids = {**archive('grids')['cases'], **archive('grids_fine')['cases']}
    prev = 0
    for level in range(1, 7):
        row = grids[f'{name}-{level}']
        assert row['level'] == level and row['ngrid'] > prev
        prev = row['ngrid']
        assert row['residual'] < 2.e-7 and row['reciprocity_error'] < 2.e-7
        if level in (3, 6):
            a, b = row['field_x']
            assert (a['step'], b['step']) == (-.002, .002)
            x = (np.array(b['dipole'])-a['dipole'])/.004
            np.testing.assert_allclose(x, np.asarray(row['alpha'])[:, 0], rtol=0, atol=.002)
    # Check the observed bracketing for this data set. The quadratures
    # of the two codes differ and need not approach from one side.
    lo, hi = sorted((alpha[0, 0], x3[0]))
    assert lo < grids[f'{name}-6']['alpha'][0][0] < hi
