"""Physical and assignment checks on the canonical-matrix control archive."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.local_uee_pair_external import ADAPT, CASES, CUTS, DATA


@pytest.fixture(scope='module')
def cases():
    data = json.loads(DATA.read_text())
    assert data['options'] == ADAPT
    assert data['aux'] == 'def2-svp-ri' and data['frozen'] == 1
    assert set(data['rows']) == set(CASES)
    return data['rows']


@pytest.mark.parametrize('name', CASES)
def test_canonical_controls(cases, name):
    row = cases[name]
    assert row['selection'] == CUTS
    assert row['limit_residual'] < 1e-9
    assert max(row['matrix'].values()) < 1e-8
    assert set(row['matrix']) == {'dense_roots', 'left', 'right', 'pair', 'effective'}
    assert 0 < row['strong_blocks'] <= row['blocks']
    assert min(row['min_gap']) > .01
    assert min(row['right_norm']+row['left_norm']) > .001
    assert all(v['seconds'] > 0 and v['peak'] > 0 for v in row['cost'].values())
    a, b = [row[mode]['steps'][0] for mode in ('amplitude', 'residual')]
    assert a['dim'] == b['dim'] < row['full']
    assert_allclose(a['energy'], b['energy'], atol=1e-8, rtol=0.)
    assert_allclose(a['spectrum'], b['spectrum'], atol=1e-8, rtol=0.)
    assert np.all(np.abs(a['shift']) <= np.array(row['bound'])+1e-9)
    # The Cauchy bound controls the model only. At least one exact
    # retained-to-full difference exceeds it on each starting projection.
    assert np.any(abs(np.subtract(a['energy'], row['limit'])) > row['bound'])
    for mode in ('amplitude', 'residual'):
        steps = row[mode]['steps']
        dims = [x['dim'] for x in steps]
        assert np.all(np.diff(dims) > 0)
        assert dims[-1] <= row['full']
        assert_allclose(steps[-1]['energy'], row['limit'], atol=1e-6, rtol=0.)
        assert steps[-1]['residual'] < ADAPT['target'] < steps[-2]['residual']
        for i, x in enumerate(steps):
            assert x['projected'] < 1e-9 and x['cache'] > 0
            assert_allclose(max(x['right']+x['left']), x['residual'], atol=1e-9, rtol=1e-5)
            if i:
                assert sorted(x['order']) == list(range(len(x['energy'])))
                assert len(x['scores']) == len(x['accepted']) == len(x['energy'])
                assert min(x['scores']) >= 0. and max(x['scores']) <= 1.+1e-8


def test_omitted_strong_pairs(cases):
    row = cases['small']
    z = row['amplitude']['steps'][0]
    assert row['strong_blocks'] < row['blocks']
    assert .35 < row['strong_shifts'][1]/z['shift'][1] < .38
    row = cases['qro']
    z = row['amplitude']['steps'][0]
    assert row['strong_blocks'] == row['blocks']
    assert_allclose(z['shift'], row['strong_shifts'], atol=1e-9, rtol=0.)
    assert min(np.abs(row['strong_shifts'])) > .008


def test_nh_degeneracies_and_root_exchange(cases):
    row = cases['nh']
    x, y = row['amplitude']['steps'][:2]
    assert x['dim'] == 136 and row['full'] == 542
    assert min(row['subspaces'][0]+row['subspaces'][2]) > .97
    match = row['local_to_full']
    assert match['accepted'][2] and match['order'][2] == 2
    assert not any(match['accepted'][k] for k in (0, 1, 3, 4))
    assert not match['accepted'][5] and match['scores'][5] < .6
    assert y['accepted'][2] and y['order'][2] == 4 and y['scores'][2] > .95
    diag = np.add(x['energy'], x['shift'])
    assert diag[2] > diag[3] and x['energy'][2] < x['energy'][3]
    assert row['limit'][2] < row['limit'][3]
    warnings = row['amplitude']['warnings']
    assert any('near-degenerate roots 1 and 2' in msg for msg in warnings)
    assert any('exchange the order of roots 3 and 4' in msg for msg in warnings)
    assert any('previous root 3 now matches root 5' in msg for msg in warnings)
    assert any('unresolved match' in msg for msg in warnings)


def test_nh_candidate_ties(cases):
    sym = cases['nh']['symmetry']
    a, b = sym['boundary']
    assert {tuple(a['label']), tuple(b['label'])} == {(0, 0, 2, 0), (0, 0, 3, 0)}
    assert a['counts'] == b['counts'] == [1]
    assert 1e-12 < 1.-b['weight']/a['weight'] < sym['tie_tol']
    x, y = sym['strict'][3], sym['tied'][3]
    assert y['dim'] == x['dim']+3
    assert min(x['cosines']+y['cosines']) > .97
    assert max(x['splits']) > 1.e-4
    assert max(max(row['splits']) for row in sym['tied']) < 1e-10
    assert sym['strict'][-1]['dim'] == sym['tied'][-1]['dim'] == cases['nh']['full']
