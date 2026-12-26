"""Check the orbital-multiplet archive against all explicit local spectra."""
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from benchmarks.local_eom_multiplets import CASES, DATA, GAP


def test_boundaries_and_paths():
    data = json.loads(DATA.read_text())
    for name, cases in CASES.items():
        for label, (n, cut, count) in cases.items():
            z = data[name][label]
            control, x = np.array(z['dense']), z['checked']
            assert len(control) == count+1 and len(x['energy']) == count
            assert z['discrepancy'] < 1e-9
            assert_allclose(control[:-1], x['energy'], atol=1e-9, rtol=0.)
            assert_allclose(control[-1]-control[-2], x['edge'], atol=1e-9, rtol=0.)
            assert x['edge'] > GAP
            if cut:
                assert cut == z['cut'] and abs(control[cut]-control[cut-1]) < GAP
                assert any('near-degenerate' in w for w in z['warnings'])
            limit = z['limit']
            assert limit['full'] < 1e-9 and limit['imag'] == 0.
            assert_array_equal(limit['energy'], limit['spectrum'])
            for path in (z['plain'], z['tied']):
                assert 2 <= len(path) <= 4
                assert_allclose(path[0]['energy'], control[:n], atol=1e-9, rtol=0.)
                assert path[-1]['dim'] <= limit['dim']
                assert np.all(np.diff([y['dim'] for y in path]) > 0)
                for j, y in enumerate(path):
                    assert y['edge'] > GAP and y['projected'] < 1e-9
                    assert y['imag'] < 1e-8
                    if j:
                        assert sorted(y['order']) == list(range(n))
                        assert len(y['accepted']) == n and min(y['scores']) > .5
                        assert min(y['cosines']) > .85 and max(y['cosines']) <= 1.
                if label.startswith('EA'):
                    assert path[-1]['dim'] == limit['dim']
                    assert_allclose(path[-1]['energy'], limit['energy'], atol=1e-9, rtol=0.)
    assert 'external gap -' in data['nh']['IPbeta']['denominator']


def test_competing_sources_of_splitting():
    data = json.loads(DATA.read_text())
    for label in ('S', 'T'):
        case = data['hf'][label]
        for key in ('unchecked', 'checked'):
            assert abs(np.diff(case[key]['energy'][:2])[0]) < 1e-9
        assert np.diff(case['unchecked']['spectrum'][:2])[0] > .0016
        assert np.diff(case['checked']['spectrum'][:2])[0] < 1e-9
    for name, label, j, delta, gap in (('hf', 'S', 3, 50, 4e-6), ('hf', 'T', 2, 74, 4e-4),
                                       ('hf', 'IP', 1, 2, 2e-4), ('nh', 'IPalpha', 1, 1, .008)):
        case = data[name][label]
        x, y = [case[key][j] for key in ('plain', 'tied')]
        assert y['dim']-x['dim'] == delta
        assert np.diff(x['energy'])[0] > gap and np.diff(y['energy'])[0] < 1e-9
        assert not any(y['accepted'])
        assert min(y['cosines']) > .97
    ea = data['hf']['EA']
    first = ea['tied'][1]
    assert first['order'][:3] == [0, 3, 4]
    assert first['accepted'] == [True, True, True, False, False]
    assert any('exchange' in w for w in ea['warnings'])
