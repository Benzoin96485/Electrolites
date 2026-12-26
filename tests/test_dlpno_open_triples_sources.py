"""Independent checks of the open-shell triples source contraction."""
import numpy as np
import pytest

from electrolites.dlpno.open_triples_sources import _work


def _random_tile():
    rng = np.random.default_rng(3407)
    # Two spatial domains, three triples sharing the first one, distinct
    # alpha ranks, and a rectangular pair-to-triplet projection.
    g, b, n, a, m, q, p = dims = 2, 4, 5, 4, 6, 7, 3
    labels = np.array([[0, 1, 2, 0, 2, 1], [0, 2, 3, 0, 2, 2],
                       [1, 2, 3, 0, 2, 2], [4, 5, 6, 1, 3, 0]])

    def block(*shape):
        return rng.normal(scale=.21, size=shape)

    fields = dict(ov=block(g, q, a, n), vv=block(g, q, n, n), oo=block(g, q, m, a),
                  f=block(g*a, n), e=(block(g, n)+.8)[..., None]*np.eye(n), diag=block(g*a)-1.,
                  s=block(g*a, m, n, p), t=block(g*a, m, p, p),
                  ss=block(g*a, n, p), t1=block(g*a, p, 1))
    return dims, fields, labels


@pytest.mark.parametrize('save', [True, False])
def test_each_source_with_independent_seeds(save):
    dims, fields, labels = _random_tile()
    rng = np.random.default_rng(404)

    def fun(x):
        return _work(np, dims, x, labels, save)

    seed = rng.normal(size=fun(fields).shape)
    bars = _work(np, dims, fields, labels, save, seed)
    for name, array in fields.items():
        direction = rng.normal(size=array.shape)
        if name == 'e':
            # The Fock matrix is given in its eigenbasis.
            direction *= np.eye(dims[2])
        h = 2.e-5
        plus = fun(dict(fields, **{name: array+h*direction}))
        minus = fun(dict(fields, **{name: array-h*direction}))
        fd = seed @ (plus-minus)/(2*h)
        actual = np.sum(direction*bars[name])
        np.testing.assert_allclose(actual, fd, rtol=2e-7, atol=3e-9, err_msg=name)


def test_truncated_spin_domains_match_scalar_pullback():
    """Exercise the packing and scatter with arbitrary, non-energy seeds."""
    from benchmarks.dlpno_open_local import driver
    from electrolites.dlpno import reverse as ad
    from electrolites.dlpno.open_triples_sources import triples_sources

    d = driver()
    d.kernel()
    state = d.nuc_grad_method()._response(d, 't1')
    state.total_energy()
    assert len({state.nv(q) for q in state.tp}) > 1
    inputs = [*state.T1, *state.T2.values(), state.Fa_lmo, state.Fb_lmo,
              state.Fa_lp, state.Fb_lp, *state.Xa, *state.Xb,
              *(e.fock for e in state.ea+state.eb)]
    inputs = list({x._record: x for x in inputs if isinstance(x, ad.Variable)}.values())

    def outputs(energy):
        return [energy, state.e_ijk] + [
            table[key] for _, key in state.sot for table in (state.W3, state.V3, state.D3)]

    reference = outputs(state._reference_t0(save=True))
    actual = outputs(triples_sources(state, save=True))
    for lhs, rhs in zip(actual, reference, strict=True):
        np.testing.assert_allclose(lhs.v, rhs.v, rtol=0., atol=2e-12)
    new = ad.Linearization(actual, inputs)
    old = ad.Linearization(reference, inputs)
    rng = np.random.default_rng(413)
    for _ in range(2):
        seeds = [rng.normal(size=x.shape) for x in actual]
        for x, y in zip(new(seeds), old(seeds), strict=True):
            np.testing.assert_allclose(x, y, rtol=2e-12, atol=2e-11)


def test_gpu_repeated_source_seeds():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('CUDA device required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA device required')
    dims, fields, labels = _random_tile()
    device = {k: cp.asarray(v) for k, v in fields.items()}
    rng = np.random.default_rng(406)
    for save in (False, True):
        y = _work(np, dims, fields, labels, save)
        actual = _work(cp, dims, device, labels, save).get()
        np.testing.assert_allclose(actual, y, rtol=0., atol=2e-12)
        for _ in range(2):
            seed = rng.normal(size=y.shape)
            ref = _work(np, dims, fields, labels, save, seed)
            bars = _work(cp, dims, device, labels, save, cp.asarray(seed))
            for name in fields:
                np.testing.assert_allclose(bars[name].get(), ref[name],
                                           rtol=0., atol=2e-11, err_msg=name)


def _check_projected_sources(devices):
    from benchmarks.dlpno_open_local import driver
    from electrolites.dlpno import reverse as ad
    from electrolites.dlpno.open_triples_projected import projected_sources
    from electrolites.dlpno.open_triples_sources import _batches, _source_tile
    d = driver()
    d.kernel()
    st = d.nuc_grad_method()._response(d, 't1')
    st.total_energy()
    limit = 256 << 20
    batches = list(_batches(st, limit))
    assert len(batches) >= 2
    rng = np.random.default_rng(267)
    for save in (False, True):
        st._share_tno = True
        st._prescreen = not save
        stats = dict(tiles=0, spin_triples=0, estimated_peak_tile_bytes=0, forward_seconds=0.,
                     reverse_seconds=0., reverse_tiles=0, reverse_spin_triples=0)
        baseline = [_source_tile(st, group, save, dict(stats)) for group in batches]
        actual = [out for _, out in projected_sources(st, batches, save, limit, stats, devices)]
        assert stats['unprojected_tiles'] == 0
        for x, y in zip(actual, baseline, strict=True):
            np.testing.assert_allclose(x.v, y.v, atol=2e-12, rtol=0.)
        inputs = [*st.T1, *st.T2.values(), st.orb.S_pao, *st.Xa, *st.Xb,
                  *(e.fock for e in st.ea+st.eb),
                  st.Fa_lp, st.Fb_lp, st.Fb_lmo, st.Fa_lmo,
                  *(x for group in batches for b in group for x in (b.vv, b.ov, b.oo))]
        inputs = list({x._record: x for x in inputs if isinstance(x, ad.Variable)}.values())
        if not save:
            # A screened energy in one tile must not backpropagate through
            # a retained tile on the other device.
            ad.Linearization(actual[:1], inputs)([np.ones(actual[0].shape)])
            assert stats['reverse_tiles'] == 1
        new = ad.Linearization(actual, inputs)
        old = ad.Linearization(baseline, inputs)
        for _ in range(2):
            seeds = [rng.normal(size=x.shape) for x in actual]
            for x, y in zip(new(seeds), old(seeds), strict=True):
                np.testing.assert_allclose(x, y, atol=2e-11, rtol=2e-12)
        assert all(s['reverse_rows'] >= 2*s['forward_rows'] > 0 for s in stats['shards'])


def test_projected_source_bars():
    _check_projected_sources(())


def test_gpu_projected_source_bars():
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() < 2:
            pytest.skip('Two GPUs required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA device required')
    current = cp.cuda.Device().id
    _check_projected_sources((1, 0))
    assert cp.cuda.Device().id == current
