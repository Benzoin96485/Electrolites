"""Root checks and common determinant budgets for spin-pair Lambda selection."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.local_ueom_pair_goal import CAPS, DATA, POLICY, WINDOW
from benchmarks.local_ueom_pair_response import DATA as DENSE, TAGS


@pytest.fixture(scope='module')
def records():
    data = json.loads(DATA.read_text())
    assert data['selection'] == POLICY and data['window_gap'] == WINDOW
    assert data['labels'] == [f'{tag}_{k+1}' for tag in TAGS for k in
                              range(3 if tag == 'EE' else 2)]
    return data


@pytest.mark.parametrize('name', CAPS)
def test_independent_fields(records, name):
    control = json.loads(DENSE.read_text())[name]
    row = records[name]
    for key in ('energy', 'values'):
        ref = np.concatenate([control['targets'][tag][key] for tag in TAGS])
        assert_allclose(row[key], ref, atol=1e-8, rtol=0.)
    assert row['full_dim'] == control['full_dim']
    assert min(row['window_gaps']) > WINDOW
    assert max(row['eom_residual']) > .1
    errors = np.array([row[tag]['error'][0] for tag in records['labels']])
    for tag in ('residual', 'amplitude'):
        assert_allclose(row[tag]['error'][0], errors, atol=1e-10, rtol=1e-6)
    # The charged sensitivity is affine, so the first-order estimator
    # must agree with a separate forward induced Lambda solve.
    for tag in TAGS[:-1]:
        raw, _, combined = control['initial'][tag]
        shifts = np.subtract(combined['values'], raw['values'])
        actual = [row[f'{tag}_{i+1}']['shift'][0] for i in range(2)]
        assert_allclose(actual, shifts, atol=1e-9, rtol=1e-6)


@pytest.mark.parametrize('name', CAPS)
def test_common_budgets(records, name):
    row = records[name]
    assert row['cap'] == CAPS[name]
    for tag in ('residual', 'amplitude', *records['labels']):
        path = row[tag]
        dim = path['dim']
        assert 1 < len(dim) <= POLICY['max_steps']
        assert dim[0] == row['residual']['dim'][0] and np.all(np.diff(dim) > 0)
        assert dim[-1] <= row['cap'] < row['full_dim']
        assert not path['converged'] and path['full'][-1] > POLICY['target']
        assert path['projected'] < POLICY['tol'] and path['cache'] > 0
        assert len(dim) == len(path['error']) == len(path['full'])
        if tag in records['labels']:
            assert path['dual_calls'] and path['dual_residual'] < POLICY['tol']
            assert path['gap'] > WINDOW and path['gradient'] > 0
            assert len(path['bound']) == len(path['shift']) == len(dim)
            assert np.all(abs(np.array(path['shift'])) <= np.array(path['bound'])*1.000001)
    if 'complete' in row:
        x = row['complete']
        assert x['converged'] and x['full'][-1] < POLICY['target']
        assert abs(x['error'][-1]) < 1e-9
        assert row['cap'] < x['dim'][-1] <= row['full_dim']


def test_limits_of_targeting(records):
    errors = np.array([[records[c][k]['error'][-1],
                        records[c]['amplitude']['error'][-1][i],
                        records[c]['residual']['error'][-1][i]]
                       for c in CAPS for i, k in enumerate(records['labels'])])
    a, b, c = np.abs(errors).T
    assert np.count_nonzero(a < b) == 33
    assert np.count_nonzero(a < c) == 37
    assert min(a/b) < .01 and max(a/b) > 10
    small = records['small']
    assert small['IP_alpha_1']['dim'][-1] == small['amplitude']['dim'][-1]
    # The model bound does not bound the actual truncation error.
    x = small['IP_alpha_2']
    assert x['bound'][0] < abs(x['error'][0])


def test_nh_trace_and_rotation(records):
    row = records['nh']
    for i in (0, 3):
        x = row[f'cluster_{i+1}']
        assert abs(row['energy'][i]-row['energy'][i+1]) < 1e-10
        assert any('equal weights' in z for z in x['warnings'])
        assert max(x['projection']) < 1e-8
        assert x['pair_difference'] < 1e-10 and x['difference'] < 1e-10
        assert_allclose(x['exact'], sum(row['strengths'][i:i+2]), atol=2e-12, rtol=0.)
        err = abs(x['exact']-np.array(x['value']))
        assert err[-1] < err[0] and x['full'][-1] > POLICY['target']
