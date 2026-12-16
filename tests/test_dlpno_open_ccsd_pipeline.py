"""CPU checks for the host side of the sharded CCSD transpose."""
import threading

import numpy as np
import pytest

from electrolites.dlpno import open_ccsd_batch as batch
from electrolites.dlpno import reverse as ad


def _graph():
    rng = np.random.default_rng(896)
    x = ad.Variable(rng.normal(size=4*3*2))
    rows = []
    for count in (1, 4, 2, 3):
        t = x.reshape(4, 3, 2)[:count]
        left = rng.normal(size=(count, 5, 3))
        right = rng.normal(size=(count, 2, 35))
        rows.append((left @ t @ right).ravel())
    return ad.Linearization([ad.concatenate(rows)], [x])


@pytest.mark.parametrize('count', [1, 2, 4])
@pytest.mark.parametrize('pipeline', [False, True])
def test_multishard_batches(pipeline, count):
    linear = _graph()
    owners = [3 % count, 0, 2 % count, 1 % count]
    caller = threading.current_thread()
    parts = []

    def install(i, ix, view, plan):
        assert i == len(parts) and threading.current_thread() is caller
        assert plan.statistics == batch.BatchPlan(view, estimate=True).statistics
        parts.append((ix, plan))

    stats = batch.build_shards(linear, owners, install, pipeline=pipeline)
    assert stats['pipeline'] == (pipeline and count > 1)
    assert 0 <= stats['install_overlap_seconds'] <= stats['overlap_seconds'] <= stats['wall_seconds']
    if not stats['pipeline']:
        assert stats['overlap_seconds'] == 0
    assert len(parts) == count
    size = linear.outputs[0].value.size
    np.testing.assert_array_equal(np.sort(np.concatenate([ix for ix, _ in parts])), np.arange(size))
    rng = np.random.default_rng(1223)
    for v in (rng.normal(size=size), np.zeros(size), rng.normal(size=size)):
        got = sum(plan.apply_numpy(v[ix]) for ix, plan in parts)
        np.testing.assert_allclose(got, linear([v])[0], rtol=1e-12, atol=1e-11)


@pytest.mark.parametrize('failure', [None, 'install', 'trace'])
def test_lookahead_is_bounded_and_joined(monkeypatch, failure):
    linear = _graph()
    entered = threading.Event()
    proceed = threading.Event()
    calls, installed = [], []
    trace = batch.BatchPlan._trace

    def controlled(self, view, estimate):
        calls.append(threading.current_thread())
        if len(calls) == 2:
            entered.set()
            assert proceed.wait(10)
            if failure == 'trace':
                raise RuntimeError('trace')
        trace(self, view, estimate)

    def install(i, *args):
        installed.append(i)
        if i == 0:
            try:
                assert entered.wait(10)
                assert len(calls) == 2
                if failure == 'install':
                    raise RuntimeError('install')
            finally:
                proceed.set()

    monkeypatch.setattr(batch.BatchPlan, '_trace', controlled)
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            batch.build_shards(linear, range(4), install, pipeline=True)
        assert installed == [0] and len(calls) == 2
    else:
        stats = batch.build_shards(linear, range(4), install, pipeline=True)
        assert installed == [0, 1, 2, 3] and stats['overlap_seconds'] > 0
    assert calls[0] is threading.current_thread()
    assert all(not t.is_alive() for t in calls[1:])


def test_product_offsets_above_32_bits():
    plan = batch.BatchPlan(_graph(), estimate=True)
    base = 2**32+123
    plan.products[0, 1, 1] = [(True, base, 2*base, 3*base, 3, 5, 7, 2),
                              (False, 4*base, base, 5*base, 2, 3, 5, 3)]
    (_, _, offsets), = plan.product_groups(0)
    np.testing.assert_array_equal(offsets[:, 1:4], [
        [base, 2*base, 3*base], [base+21, 2*base+35, 3*base+15],
        [4*base, base, 5*base], [4*base+15, base+10, 5*base+6],
        [4*base+30, base+20, 5*base+12]])
