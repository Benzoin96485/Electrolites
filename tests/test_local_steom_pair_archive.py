"""Numerical replay controls for the pair STEOM and original ORCA 7 archives."""
import json

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.local_steom_pair import DATA, ORCA


def test_water_archive():
    current = json.loads(DATA.read_text())['water']
    original = json.loads(ORCA.read_text())
    assert original['meta']['orca'] == '7.0.0'
    assert set(current) == {p+k for p in ('DL', 'BT') for k in ('1e-05', '1e-06', '1e-07', '0')}
    for key, values in current.items():
        full = original['host'][key]
        assert values['error'] < 1e-7
        for k, x in values['spectrum'].items():
            assert_allclose(x, full[k], atol=1e-7, rtol=0.)
        for label, target in (('canonical', original['host']['C4']),
                              ('orca_tight', original['external'][key[:2]+'4'])):
            for k in ('S', 'T', 'f'):
                diff = np.max(abs(np.array(values['spectrum'][k])-target[k]))
                assert_allclose(diff, values[label][k], atol=1e-10, rtol=1e-5)
        # At 1e-7 the EA domains already span every virtual, while IP
        # still lacks twelve components. Test the actual rank per sector.
        for sec, size, err, dim in zip(('IP', 'EA'), values['sizes'],
                                       values['max_residual'], current['BT0']['sizes']):
            assert size == full[sec+'_sizes'][-1] <= dim
            if size == dim:
                assert err < 1e-8
            else:
                assert err > 1e-4
    for k in ('S', 'T', 'IH', 'f', 'f_dressed'):
        assert_allclose(current['DL0']['spectrum'][k], current['BT0']['spectrum'][k],
                        atol=1e-8, rtol=0.)
    for p in ('BT', 'DL'):
        for k in ('S', 'T'):
            assert current[p+'0']['canonical'][k] < 1e-8
            assert current[p+'0']['orca_tight'][k] > 1e-5


def test_clusters_archive():
    clusters = json.loads(DATA.read_text())['clusters']
    assert set(clusters) == {'1', '2', '3', '4'}
    for n, row in clusters.items():
        o, v = row['occupied'], row['virtual']
        assert row['singles'] == o*v
        assert row['ip'] < row['full_ip'] and row['ea'] < row['full_ea']
        assert row['projected']['links'] == 8*o*v*(2*v+2*o+4)
        modes = ['projected', 'direct'] if int(n) <= 2 else ['projected']
        for k in modes:
            assert row[k]['residual'] < 1e-9
            assert max(row[k]['error'], row[k]['action_error']) < 1e-7
            assert row[k]['amplitude_bytes'] < row['expanded']['amplitude_bytes']
        if 'direct' in row:
            assert row['direct']['links'] == 0
