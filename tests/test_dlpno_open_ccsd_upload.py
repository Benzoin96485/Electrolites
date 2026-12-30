"""Strided CCSD constants and streaming the single-device transpose."""
import numpy as np
import pytest

from electrolites.dlpno import open_ccsd_batch as batch
from electrolites.dlpno import reverse as ad


def _residual():
    rng = np.random.default_rng(7946)
    x = ad.Variable(rng.normal(size=36))
    t = x.reshape(6, 6)
    a = rng.normal(size=(6, 13))[:, 1::2]
    b = rng.normal(size=(6, 6))[:, ::-1]
    c = rng.normal(size=(4, 6, 6))
    rows = [a @ t @ b, b @ t @ a, ad.einsum('Qac,cd,Qbd->ab', c, t, c)]
    return ad.Linearization([ad.concatenate([r.ravel() for r in rows])], [x])


def test_delayed_packing_preserves_constant_views():
    graph = _residual()
    plan = batch.BatchPlan(graph, defer_pack=True)
    assert any(not b.flags.c_contiguous for b in plan.constants)
    expected = np.concatenate([v.ravel() for v in plan.constants])
    plan._pack()
    np.testing.assert_array_equal(plan.constants, expected)
    assert plan.statistics == batch.BatchPlan(graph, estimate=True).statistics
    rng = np.random.default_rng(227)
    for _ in range(3):
        seed = rng.normal(size=graph.outputs[0].value.size)
        np.testing.assert_allclose(plan.apply_numpy(seed), graph([seed])[0], atol=2e-12, rtol=0.)


@pytest.mark.parametrize('elements', [7, 36, 79, 100_000])
def test_tiled_constant_upload_and_gpu_transpose(monkeypatch, elements):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('requires a CUDA device')
    from electrolites.dlpno import open_ccsd_gpu as gpu

    graph = _residual()
    plan = batch.BatchPlan(graph)
    tiled = max(plan.statistics['fixed_bytes'], plan.statistics['scatter_bytes']) > 8*elements
    monkeypatch.setattr(gpu, '_TABLE_TILE_BYTES', 8*elements)
    if tiled:
        def reject(*args):
            pytest.fail('a streamed plan must not concatenate the fixed table')

        monkeypatch.setattr(batch.BatchPlan, '_pack', reject)
    action = gpu.BatchedTranspose(graph)
    try:
        np.testing.assert_array_equal(action.fixed.get(), plan.constants)
        assert action.statistics.get('table_tile_bytes') == (8*elements if tiled else None)
        rng = np.random.default_rng(228)
        for _ in range(3):
            seed = rng.normal(size=graph.outputs[0].value.size)
            np.testing.assert_allclose(action(seed), graph([seed])[0], atol=2e-12, rtol=0.)
    finally:
        action.close()


def test_device_capacity_checked_before_packing(monkeypatch):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('requires a CUDA device')
    from electrolites.dlpno import open_ccsd_gpu as gpu

    def reject(*args):
        pytest.fail('an impossible plan should stop before host packing')

    monkeypatch.setattr(batch.BatchPlan, '_pack', reject)
    monkeypatch.setattr(batch.BatchPlan, '_pack_scatters', reject)
    monkeypatch.setattr(cp.cuda.runtime, 'memGetInfo', lambda: (8, 8))
    with pytest.raises(MemoryError, match='exceed device capacity'):
        gpu.BatchedTranspose(_residual())


def test_large_unsigned_scatter_offsets_survive_shared_tile():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('requires a CUDA device')
    from electrolites.dlpno import open_ccsd_gpu as gpu

    tile = gpu._pinned(5)
    keys = np.arange(46, dtype=np.uint32) + np.uint32(2**32-46)
    values = np.linspace(-1., 1., 28)
    stream = cp.cuda.Stream(non_blocking=True)
    for a in (keys, values, keys[::-1]):
        blocks = [a[:2], a[2:6], a[6:8], a[8:]]
        with stream:
            result = gpu._upload_table(blocks, len(a), tile.view(a.dtype), stream)
        np.testing.assert_array_equal(result.get(), a)


def test_failed_streaming_install_drains_stream_and_releases_storage(monkeypatch):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('requires a CUDA device')
    from electrolites.dlpno import open_ccsd_gpu as gpu

    actions = []
    ready = cp.cuda.Event()
    current = cp.cuda.get_current_stream()
    original = gpu.BatchedTranspose._install

    def install(self, plan):
        actions.append(self)
        original(self, plan)

    def interrupt(blocks, size, tile, stream):
        assert stream == cp.cuda.get_current_stream()
        assert stream != current
        target = cp.empty_like(actions[0].work[:tile.size])
        target.set(tile[:target.size], stream=stream)
        ready.record(stream)
        raise RuntimeError('interrupted upload')

    monkeypatch.setattr(gpu, '_TABLE_TILE_BYTES', 8*7)
    monkeypatch.setattr(gpu, '_upload_table', interrupt)
    monkeypatch.setattr(gpu.BatchedTranspose, '_install', install)
    with pytest.raises(RuntimeError, match='interrupted upload'):
        gpu.BatchedTranspose(_residual())
    assert cp.cuda.get_current_stream() == current and ready.done
    action, = actions
    assert action.work is action.fixed is action.seed is action.result is None
    assert not action.steps and action.graph is None
    action.close()


def test_shard_close_continues_after_stream_failure():
    cp = pytest.importorskip('cupy')
    if not cp.is_available() or cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip('requires two CUDA devices')
    from electrolites.dlpno import open_ccsd_gpu as gpu

    released = []
    current = cp.cuda.Device().id
    sharded = object.__new__(gpu.ShardedTranspose)
    sharded.parts = []

    class Stream:
        def synchronize(self):
            released.append(cp.cuda.Device().id)
            assert len(sharded.parts) == 2
            if len(released) == 1:
                raise RuntimeError('stream failure')

    actions = []
    for device in (1, 0):
        action = object.__new__(gpu.BatchedTranspose)
        action.stream = Stream()
        action.graph = object()
        action.steps = [object()]
        action.statistics = {'graph': {'released': False}}
        actions.append(action)
        sharded.parts.append((device, None, action, None, None))
    with pytest.raises(RuntimeError, match='stream failure'):
        sharded.close()
    assert cp.cuda.Device().id == current
    assert released == [1, 0] and not sharded.parts
    for action in actions:
        assert action.work is action.fixed is action.seed is action.result is None
        assert not action.steps and action.graph is None
        assert action.statistics['graph']['released']
    sharded.close()
