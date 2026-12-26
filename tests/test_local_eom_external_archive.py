"""Verify archived charged paths against both old controls and all overlaps."""
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import linear_sum_assignment

from benchmarks.local_eom_external import CASES, DATA, SCAN


def _check_assignment(m, n):
    scores = np.array(m['matrix']).reshape(2, n)
    rows, cols = linear_sum_assignment(-scores)
    assert_array_equal(m['order'], cols)
    assert sorted(cols) == [0, 1]
    assert_allclose(scores[rows, cols], m['scores'], atol=1e-8)
    assert np.min(m['scores']) > .87
    assert all(m['accepted'])
    for i, j in zip(rows, cols):
        assert scores[i].argmax() == j and scores[:, j].argmax() == i


def test_paths():
    saved = json.loads(DATA.read_text())
    old = json.loads(SCAN.read_text())['records']
    count = dense = 0
    for label in CASES:
        case = saved[label]
        archive = None
        if label.startswith('nh2'):
            archive = old[case['basis']]['rows']['coarse_'+case['frame']]
            assert_allclose(case['reference'], archive['reference'], atol=1e-8, rtol=0.)
        for name, ch in case.items():
            if not name.startswith(('IP', 'EA')):
                continue
            count += 1
            dense += ch['method'] == 'dense'
            exact = np.array(ch['exact'])
            assert len(exact) == 4 and np.min(np.diff(exact)) > 0.
            assert ch['control_residual'] < 1e-8
            if archive is not None:
                check = archive[name]
                assert ch['full'] == check['full']
                assert_allclose(exact[:2], check['restored']['energy'], atol=1e-7, rtol=0.)
                assert_allclose(ch['selected']['steps'][0]['energy'], check['selected']['energy'],
                                atol=1e-7, rtol=0.)
            a, b = (ch[k]['steps'] for k in ('uniform', 'selected'))
            assert_allclose(a[0]['energy'], b[0]['energy'], atol=1e-9, rtol=0.)
            assert b[-1]['size'] < a[-1]['size']
            assert b[-1]['error'] < 4e-6 and b[-1]['adjusted'] < 1e-6
            for path in (a, b):
                assert path[-1]['residual'] <= .005
                assert np.min(np.diff([x['size'] for x in path])) > 0
                for i, x in enumerate(path):
                    assert x['projected'] < 1e-8
                    assert x['action'] > 0
                    _check_assignment(x['control'], 4)
                    if i:
                        _check_assignment(x['previous'], 2)
                    delta = x['energy']-exact[x['control']['order']]
                    assert_allclose(x['error'], abs(delta).max(), atol=2e-10, rtol=1e-5)
                    assert_allclose(x['adjusted'], abs(delta+x['shift']).max(),
                                    atol=2e-10, rtol=1e-5)
                    assert np.max(abs(np.array(x['shift']))) <= x['bound']*(1.+1e-5)+1e-10
                    if x['size'] < ch['full']:
                            assert x['gap'] > .01
                            # NH2 beta IP can decouple from the last 33
                            # coordinates with a vanishing external shift.
                            if x['bound'] <= 1e-15:
                                assert x['adjusted'] < 1e-10
                            else:
                                assert x['adjusted'] < x['error']
                    else:
                        assert x['gap'] is None and x['bound'] == 0.
    assert (count, dense) == (10, 6)


def test_nh2_exchanges():
    saved = json.loads(DATA.read_text())
    for name, expected in [('nh2_631g', [1, 2]), ('nh2_svp', [1])]:
        seq = saved[name]['IP_alpha']['selected']
        rows = seq['steps']
        swaps = [i for i, x in enumerate(rows) if i and x['previous']['order'] == [1, 0]]
        assert swaps == expected
        assert any('estimated energies exchange' in w for w in rows[0]['warnings'])
        for k in swaps:
            assert any(f'step {k}, previous root 1 now matches root 2' in w for w in seq['warnings'])
    trajectory = saved['nh2_631g']['IP_alpha']['selected']['steps']
    assert trajectory[0]['error'] > .079 and trajectory[0]['adjusted'] > .028
    assert trajectory[0]['control']['order'] == [0, 1]
    assert trajectory[1]['control']['order'] == [1, 0]
    assert trajectory[2]['control']['order'] == [0, 1]
    assert saved['nh2_svp']['IP_alpha']['selected']['steps'][0]['control']['order'] == [1, 0]
