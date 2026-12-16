"""Source-worker dependencies, bounded work, failures and selected RI bars."""
from threading import Event

import numpy as np
import pytest

from electrolites.dlpno import reverse as ad
from electrolites.dlpno.open_source_window import HostSources, source_window


def test_worker_defaults_respect_cpu_allocation_and_blas(monkeypatch):
    import os
    monkeypatch.delenv('DLPNO_OPEN_SOURCE_WORKERS', raising=False)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda _: set(range(8)), raising=False)
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        monkeypatch.setenv(k, '1')
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '8')
    assert source_window({}, 'numpy') is None
    assert source_window({}, 'cupy').workers == 3
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '2')
    assert source_window({}, 'cupy') is None
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '8')
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '2')
    assert source_window({}, 'cupy') is None
    monkeypatch.setenv('DLPNO_OPEN_SOURCE_WORKERS', '1')
    assert source_window({}, 'cupy').workers == 1


def test_disabled_and_incompatible_windows(monkeypatch):
    monkeypatch.setenv('DLPNO_OPEN_SOURCE_WORKERS', '0')
    assert source_window({}) is None
    monkeypatch.setenv('DLPNO_OPEN_SOURCE_WORKERS', '2')
    monkeypatch.setenv('DLPNO_OPEN_SOURCE_MIB', '0')
    with pytest.raises(ValueError, match='positive'):
        source_window({})
    x = ad.Variable(np.ones(3))
    y = x*x
    window = HostSources(1, 2, 256, {})
    graph = ad.Linearization([y], [x])
    with pytest.raises(ValueError, match='consuming graph'):
        graph([x.v], source_window=window)
    y._record.async_pullback = lambda *args: pytest.fail('unexpected submit')
    with pytest.raises(ValueError, match='asynchronous'):
        ad.Linearization([y], [x])([x.v], release_graph=True, source_window=window)


def test_deferred_half_fit_and_ring_share_metric_and_repeated_columns():
    from electrolites.dlpno.deferred_reads import DeferredRead
    from electrolites.dlpno.open_adjoint import _cholesky
    from electrolites.dlpno.open_projection import ring_projection
    from electrolites.dlpno.open_ri import _project

    rng = np.random.default_rng(1738)
    window = HostSources(3, 8, 16 << 20, {})
    n, m = 48, 32
    q = ad.Variable(rng.normal(size=(n, m, m)))
    h = rng.normal(size=(n, n))
    metric = ad.Variable(h @ h.T + np.eye(n))
    factor = _cholesky(metric)
    coefs = [ad.Variable(rng.normal(size=(m, k))) for k in (7, 4, 5, 6)]
    weights = ad.Variable(rng.normal(size=(n, 3)))
    ix = np.ix_(np.arange(n), np.arange(m), np.arange(m) % 17)
    read = DeferredRead([q], [(ix, slice(None))], q.shape, q.shape)
    x = window.register(_project(read, factor), 4*q.v.nbytes)
    args = (None, None, None, *coefs)
    fitted = ring_projection(x, *args, None, weights, dict(host_vv=0), window)
    raw = ring_projection(q, *args, factor, weights, dict(host_vv=0), window)
    graph = ad.Linearization([raw, fitted], [metric, q, *coefs, weights])
    seeds = [rng.normal(size=k.shape) for k in (raw, fitted)]
    expected = graph(seeds)
    with window:
        actual = graph(seeds, release_graph=True, release_inputs=True, source_window=window)
    assert window.stats['submitted'] == 3
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=3e-13, atol=3e-12)


@pytest.mark.parametrize('limit,budget', [(1, 1024), (8, 100), (8, 1024)])
def test_shared_parents_and_selected_bars(limit, budget):
    rng = np.random.default_rng(229)
    a, b = rng.normal(size=(2, 6)), rng.normal(size=(6, 4))
    z = rng.normal(size=(2, 4))
    window = HostSources(2, limit, budget, {})
    x, y = ad.Variable(a), ad.Variable(b)
    unused = ad.Variable(rng.normal(size=(2, 4)))
    shared = x+x
    first = window.register(shared @ y, 80)
    second = window.register(shared @ (-y), 80)
    last = window.register(first * first, 80)
    # An operation costing more than the window must run synchronously.
    out = window.register(last+second+unused, 2048)
    graph = ad.Linearization([out], [x], boundary=[unused, y])
    ref, = graph([z])
    with window:
        actual, = graph([z], release_graph=True, source_window=window)
    np.testing.assert_allclose(actual, ref, atol=2e-13)
    assert graph.last_statistics['skipped_parent_pullbacks'] > 0
    assert window.stats['oversized'] == 1
    assert window.stats['submitted'] == 3
    assert window.stats['max_pending'] <= limit
    assert window.stats['peak_bytes'] <= budget
    assert all(r.value is None for r in graph.records if r not in graph.stops)
    with pytest.raises(RuntimeError, match='consumed'):
        graph([z])


def test_async_sources_merge_in_order_before_indexed_parent():
    window = HostSources(2, 2, 128, {})
    x = ad.Variable(np.arange(7.))
    common = x*x
    arrived = Event()

    def block(ix, wait):
        def reverse(seed):
            if wait:
                assert arrived.wait(5)
            else:
                arrived.set()
            return (ad.IndexedCotangent((7,), ix, seed),)
        return window.register(ad.operation(common.v[ix], [common], reverse), 64)

    i, j = np.array([0, 1, 1, 3]), np.array([6, 3, 1, 6])
    out = block(i, True) + block(j, False)
    z = np.arange(4.)+1
    ref = np.zeros(7)
    np.add.at(ref, i, z)
    np.add.at(ref, j, z)
    with window:
        got, = ad.Linearization([out], [x])([z], release_graph=True, source_window=window)
    np.testing.assert_array_equal(got, 2*x.v*ref)
    assert window.stats['max_pending'] == 2


@pytest.mark.parametrize('worker', [False, True])
def test_exception_joins_running_sibling(worker):
    started, release, finished = Event(), Event(), Event()
    x = ad.Variable(np.ones(5))
    window = HostSources(2, 2, 128, {})

    def slow(z):
        started.set()
        assert release.wait(5)
        finished.set()
        return (z,)

    def fail(z):
        assert started.wait(5)
        release.set()
        raise RuntimeError('injected source failure')

    one = window.register(ad.operation(x.v, [x], slow), 64)
    two = ad.operation(x.v, [x], fail)
    if worker:
        window.register(two, 64)
    graph = ad.Linearization([one+two], [x])
    with pytest.raises(RuntimeError, match='injected source failure'), window:
        graph([np.ones(5)], release_graph=True, source_window=window)
    assert finished.is_set()
    assert not window.costs
