"""Mixed-ring projection and complete source VJPs against the spin equations."""
import numpy as np
import pytest

from electrolites.dlpno import reverse as ad
from electrolites.dlpno.open_adjoint import OpenAdjoint
from electrolites.dlpno.open_ring_parallel import mixed_rings, RingTile


def _model(somo):
    rng = np.random.default_rng(761)
    inputs = []

    def var(shape):
        x = ad.Variable(rng.normal(size=shape))
        inputs.append(x)
        return x

    st = object.__new__(OpenAdjoint)
    st._Lcache, st._np = {}, {}
    st._group_spin_blocks = False
    st.so = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]
    st.pao = [np.array(x) for x in ([4, 0, 2], [1, 2], [0, 3, 4, 3], [1, 2, 3])]
    st.somo_domains = [np.array(a if somo else [], int) for a in ([2, 3], [], [3], [3, 2])]
    st.ribfs = [np.array([2, 3, 0, 1]), np.array([1, 3, 2])]
    st.qab, st.qia, st.qij = var((4, 5, 5)), var((4, 4, 5)), var((4, 4, 4))
    metric = var((4, 4))
    st.J2c = metric.T @ metric + np.eye(4)
    st.Xa = [var((len(u), n)) for u, n in zip(st.pao, (2, 1, 2, 3))]
    st.Xb = [var((len(u)+len(s), n)) for u, s, n in zip(st.pao, st.somo_domains, (2, 2, 3, 1))]
    st.cc = []
    rings = {}
    for p in (0, 1):
        n, a = st.nv(p), len(st.ribfs[p])
        st.cc.append(dict(B=var((a, 5+n, 5+n)), Bov=var((a, 5, n)), pos={i: i for i in range(5)}))
        for q in (2, 3):
            rows = [(0, 3), (1, 3), (1, 0), (3, 1), (4, 1)]
            rings[p, q] = {(k, j): [(p, k, j, q), (p+4, k, j, q)] for k, j in rows}
    return st, inputs, rings, rng


def _compare(somo, devices):
    st, inputs, rings, rng = _model(somo)
    expected, keys = [], []
    for (p, q), group in rings.items():
        ks = list(dict.fromkeys(k for k, j in group))
        ov, vv = st._reference_ov(p, ks, q), st._reference_vv(p, p, q)
        for (k, j), aliases in group.items():
            keys.append(aliases)
            d = st.cc[p]
            expected.append(d['Bov'][:, j].T @ ov[:, ks.index(k)] -
                            ad.einsum('Q,Qbc->bc', d['B'][:, k, j], vv))
    stats = mixed_rings(st, rings, devices)
    assert not rings and stats['domains'] == 4
    assert all(st._np[a] is st._np[b] for a, b in keys)
    actual = [st._np[a] for a, _ in keys]
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_allclose(x.v, y.v, atol=2e-12, rtol=1e-13)
    new, ref = [ad.Linearization(rows, inputs) for rows in (actual, expected)]
    for _ in range(2):
        seeds = [rng.normal(size=x.shape) for x in actual]
        for x, y in zip(new(seeds), ref(seeds), strict=True):
            np.testing.assert_allclose(x, y, atol=3e-11, rtol=3e-12)
    for shard in stats['shards']:
        assert shard['forward_rows'] and shard['reverse_rows'] == 2*shard['forward_rows']


@pytest.mark.parametrize('somo', [False, True])
def test_mixed_ring_pullback(somo):
    _compare(somo, ())


def test_mixed_ring_workspace():
    st, _, rings, _ = _model(True)
    with pytest.raises(ValueError, match='positive'):
        mixed_rings(st, rings, (), limit=0)
    assert mixed_rings(st, rings, (), limit=1)['fallback_domains'] == 4
    assert len(rings) == 4 and not st._np
    limit = max(RingTile(st, p, [(q, g)]).estimate for (p, q), g in rings.items())
    rings[0, 0] = {}
    stats = mixed_rings(st, rings, (), limit=limit)
    assert stats['waves'] > 2
    assert stats['largest_tile_bytes'] <= limit
    assert list(rings) == [(0, 0)]


def test_gpu_mixed_ring_devices(monkeypatch):
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() < 2:
            pytest.skip('Two CUDA devices required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA device required')
    from electrolites.dlpno.open_ring_parallel import ring_devices
    current = cp.cuda.Device().id
    for value in ('1,1', '-1', str(cp.cuda.runtime.getDeviceCount())):
        monkeypatch.setenv('DLPNO_OPEN_RING_DEVICES', value)
        with pytest.raises(ValueError, match='distinct'):
            ring_devices()
    _compare(True, (1, 0))
    _compare(False, (0,))
    assert cp.cuda.Device().id == current
