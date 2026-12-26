"""Compare the UHF Lambda archive to independent dense fields and earlier solves."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.local_uee_pair import AUX, CASES, DATA as PAIR
from benchmarks.local_uee_pair_density import DATA as DENSITY
from benchmarks.local_ueom_pair_response import DATA, EOM, OPTIONS, SELECT, TAGS


@pytest.fixture(scope='module')
def records():
    data = json.loads(DATA.read_text())
    assert data['auxiliary'] == AUX and data['selection'] == SELECT
    assert data['bra'] == OPTIONS and data['eom'] == EOM
    assert tuple(data['labels']) == TAGS
    return data


@pytest.mark.parametrize('name', CASES)
def test_fixed_roots(records, name):
    row = records[name]
    control = json.loads(PAIR.read_text())['rows'][name]
    density = json.loads(DENSITY.read_text())[name]
    assert row['reference']['name'] == name
    assert row['full_dim'] == control['neutral']['full']
    assert_allclose(row['reference']['energy'], control['energy'], atol=1e-8, rtol=0)
    for tag, target in row['targets'].items():
        if tag == 'EE':
            t = density['full_full' if name == 'limit' else 'local_full']
            values = t['f']
        else:
            t = control['charged'][tag]
            values = t['exact_residue']
        assert target['dim'] == t['dim']
        assert_allclose(target['energy'][:2], t['energy'], atol=1e-8, rtol=0)
        assert_allclose(target['values'][:2], values, atol=1e-8, rtol=0)
    if name == 'limit':
        assert max(max(x['residual']) for x in row['targets'].values()) < 1e-8
    else:
        assert max(row['targets']['EE']['residual']) > .1


def _response(info, targets):
    assert info['projected'] < 1e-10 and info['response'] < 1e-10
    assert info['cache'] > 0 and not info['warnings']
    for field, key in [('residual', 'full'), ('norm', 'external_norm')]:
        value = np.hypot(info['strong'][field], info['weak'][field])
        assert_allclose(value, info[key], atol=1e-10, rtol=1e-5)
    for tag in TAGS:
        assert len(info[tag]) == 3
        for estimate in info[tag]:
            assert estimate['fixed'] < 1e-8
            error = np.max(np.abs(np.subtract(estimate['values'], targets[tag]['values'])))
            assert_allclose(error, estimate['error'], atol=2e-12, rtol=1e-5)
            if tag == 'EE':
                assert estimate['trace'] < 1e-10


@pytest.mark.parametrize('name', CASES)
def test_correction(records, name):
    row = records[name]
    t = row['initial']
    _response(t, row['targets'])
    if name == 'limit':
        assert t['external_norm'] == t['induced_norm'] == 0 and t['minimum_gap'] is None
        for key in TAGS:
            assert t[key][0] == t[key][1] == t[key][2]
            assert t[key][2]['error'] < 1e-8
        return
    assert t['minimum_gap'] > 1. and t['external_norm'] > t['induced_norm'] > 0
    if name in ('qro', 'rohf'):
        assert t['weak']['count'] == 0 and t['strong']['residual'] > .06
    else:
        assert t['weak']['residual'] > .2 > t['strong']['residual'] > .01
    assert t['IP_alpha'][0]['error'] > t['IP_alpha'][2]['error']
    if name == 'small':
        # The oscillator-strength estimate can get worse despite better densities.
        assert t['EE'][0]['error'] < t['EE'][2]['error'] < t['EE'][1]['error']
        assert t['EE'][0]['field'] > t['EE'][2]['field']


@pytest.mark.parametrize('name', [x for x in CASES if x != 'limit'])
def test_diagnostics_and_selection(records, name):
    row = records[name]
    for key in ('residual', 'amplitude', 'warm'):
        trajectory = row[key]
        steps = trajectory['steps']
        assert trajectory['converged'] == (key == 'warm')
        assert steps[0]['dim'] == row['initial']['dim']
        assert np.all(np.diff([step['dim'] for step in steps]) > 0)
        assert max(step['projected'] for step in steps) < 1e-10
        final = steps[-1]
        assert final['dim'] <= row['full_dim']
        if key == 'warm':
            assert final['full'] < 1e-8 and final['lambda_error'] < 1e-8
            assert max(final['errors']) < 1e-10
            assert max(final['fields']) < 1e-8
            for cold, warm in zip(row['amplitude']['steps'], steps):
                assert cold['dim'] == warm['dim']
                assert_allclose(cold['errors'], warm['errors'], atol=1e-9, rtol=1e-5)
        else:
            last = trajectory['last']
            _response(last, row['targets'])
            assert len(steps) == 4 and last['dim'] == final['dim']
            assert last['full'] == final['full'] > 1e-3
            assert_allclose([last[k][0]['error'] for k in TAGS], final['errors'], atol=1e-10)
    assert row['amplitude']['last']['full'] < row['residual']['last']['full']
