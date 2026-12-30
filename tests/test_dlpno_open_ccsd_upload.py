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
