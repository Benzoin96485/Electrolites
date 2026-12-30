"""Full RI pair supports and native ORCA controls, independent of the CC driver."""
import json

import numpy as np
import pytest

from benchmarks.dlpno_hfc import ARCHIVE, CASES, mean_field
from benchmarks.dlpno_hfc_projection import _pair, projection


def test_antisymmetric_channel_survives_a_zero_density():
    k = np.zeros((4, 4))
    k[0, 2], k[2, 0] = 1., -1.
    eps = np.array([.2, .6, 1.])
    args = k, eps, [-.7, -.2], [-.5, .1], (eps, np.r_[eps, .1]), np.zeros(3)
    empty, _ = _pair(*args, 1e-14)
    full, _ = _pair(*args, 0.)
    assert empty['rank'] == 0 and full['rank'] == len(eps)
    assert empty['singlet'] == 0. and empty['triplet'] > 0.
    assert empty['triplet'] == pytest.approx(-empty['viab'], abs=1e-15)
    assert empty['aa'] > 0. and empty['ab'] > 0.
    assert abs(empty['augmented']) < 1e-14
    assert abs(full['loss']) < 1e-14


@pytest.mark.parametrize('name', list(CASES))
def test_whole_space_pair_loss(name):
    r = projection(mean_field(name))
    native = json.loads(ARCHIVE.read_text())[name]
    ref = native['1e-11']
    assert abs(r['viab']-ref['viab']) < 3e-8
    assert abs(r['loss']-ref['viab_loss']) < 4e-9
    assert abs(r['loss']-r['triplet']-r['singlet']) < 1e-15
    assert abs(r['singlet']) < 1e-10
    assert abs(r['augmented']) < 1e-13
    np.testing.assert_allclose([r['aa'], r['ab'], 0.], ref['ump2_loss'], atol=4e-9, rtol=0)
    assert native['0']['viab_loss'] == 0.
    # One SOMO augments each native ip pair's external virtual space.
    assert native['0']['ip_count'] == sum(q['dimension']+1 for q in r['pairs'])
    assert ref['ip_count'] == sum(q['rank']+1 for q in r['pairs'])
    if name in ('nh2', 'ch3'):
        p = r['parity']
        np.testing.assert_allclose(p['occupied'], [1., 1., 1., 1., -1.], atol=1e-8, rtol=0)
        for pair in r['pairs']:
            assert pair['rank'] == 2*p['odd']+1 < pair['dimension']
            assert pair['trace'] == pytest.approx(1., abs=1e-12)
        assert r['loss'] > 5e-4
        assert ref['ip_trace'] == 1.
        for control in ('tiny', 'singles'):
            assert native[control]['ip_count'] == ref['ip_count']
            assert native[control]['viab_loss'] == ref['viab_loss']
        core = r['pairs'][0]
        assert native['core']['ip_count'] == ref['ip_count']+core['dimension']-core['rank']
        assert abs(r['loss']-core['loss']-native['core']['viab_loss']) < 4e-9
    elif name == 'ch3_pyramidal':
        assert r['parity'] is None
        assert r['loss'] < 1e-8
