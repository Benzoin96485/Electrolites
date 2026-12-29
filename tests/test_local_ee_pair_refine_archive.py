"""Replay adaptive EE accuracy, resource and state-identity diagnostics."""
import json

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.local_ee_pair_refine import DATA, FIXED


def test_independent_controls():
    saved = json.loads(DATA.read_text())
    water = json.loads(FIXED.read_text())['water']
    for spin in ('S', 'T'):
        control = water['EE1e-05_'+spin]
        mono = saved[spin]['water']
        assert_allclose(mono['exact'], control['full']['energy'], atol=1e-10, rtol=0.)
        assert_allclose(mono['ref'], control['reference'], atol=1e-10, rtol=0.)
        if spin == 'S':
            last = mono['all']['steps'][-1]
            assert_allclose(last['f'], control['full']['f'], atol=1e-7, rtol=0.)
        for name in ('water', 'dimer'):
            row = saved[spin][name]
            assert row['ref'] == saved['S'][name]['ref']
            assert row['selected']['converged']
            for label in ('all', 'selected'):
                path = row[label]
                last = path['steps'][-1]
                assert path['converged'] == (last['full_residual'] <= row['target'])
                assert np.all(np.diff([x['size'] for x in path['steps']]) > 0)
                for i, x in enumerate(path['steps']):
                    assert x['size'] <= row['full']
                    assert x['root_bytes'] == 8*2*4*x['size']
                    assert x['projected_residual'] < 1e-8
                    delta = np.array(x['energy'])-row['exact']
                    assert_allclose(x['error'], np.abs(delta).max(), atol=1e-9, rtol=1e-5)
                    assert_allclose(x['adjusted'], np.abs(delta+x['shift']).max(),
                                    atol=1e-9, rtol=1e-5)
                    assert np.max(np.abs(x['shift'])) <= x['bound']*(1.+1e-5)+1e-10
                    if x['size'] == row['full']:
                        assert x['min_gap'] is None and x['bound'] == 0.
                    else:
                        assert x['min_gap'] > .01
                    if i:
                        assert x['accepted'] and x['min_match'] > .9
                        assert x['assignment'] == [0, 1, 2, 3]
                    if name == 'dimer':
                        assert x['min_control_overlap'] > .9
                        assert x['control_indices'] == [0, 1, 2, 3]


def test_selected_and_uniform_domains():
    saved = json.loads(DATA.read_text())
    for spin in ('S', 'T'):
        mono, dimer = (saved[spin][key] for key in ('water', 'dimer'))
        for row in (mono, dimer):
            a, b = (row[k]['steps'] for k in ('all', 'selected'))
            assert_allclose(a[0]['energy'], b[0]['energy'], atol=1e-9, rtol=0.)
            assert a[0]['error'] > .06 and a[0]['adjusted'] > .01
            assert b[-1]['error'] < .0001
            assert b[-1]['adjusted'] < b[-1]['error']
        assert mono['all']['steps'][-1]['size'] == mono['full']
        assert mono['selected']['steps'][-1]['size'] > .95*mono['full']
        base = dimer['all']['steps'][-1]
        marked = dimer['selected']['steps'][4]
        assert len(dimer['all']['steps']) == 4
        for key in ('size', 'links', 'root_bytes', 'error', 'adjusted'):
            assert marked[key] < base[key]
        assert marked['size'] < .25*dimer['full']
