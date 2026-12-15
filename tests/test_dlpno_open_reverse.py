"""Independent source and amplitude checks for the grouped open-shell residuals."""
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.dlpno_open_local import driver
from electrolites.dlpno import reverse as ad
from electrolites.dlpno.open_adjoint import OpenAdjoint
from electrolites.dlpno.open_overlap import _tile, spin_overlap, triples_residual


def _compare(actual, reference, inputs, rng, atol=3e-12):
    np.testing.assert_allclose(actual.v, reference.v, atol=atol, rtol=2e-13)
    new = ad.Linearization([actual], inputs)
    old = ad.Linearization([reference], inputs)
    for _ in range(2):
        seed = [rng.normal(size=actual.shape)]
        for x, y in zip(new(seed), old(seed), strict=True):
            np.testing.assert_allclose(x, y, atol=atol, rtol=2e-12)


@pytest.mark.parametrize('labels', [None, [[3, 7], [7, 5]], [[3, 7], [5, 6]]])
def test_spin_overlap_rectangular_sparse_metric(labels):
    rng = np.random.default_rng(173)
    state = object.__new__(OpenAdjoint)
    state.somo_domains = labels
    state.pao = [np.array([0, 2, 4]), np.array([4, 1])]
    state._S = {}
    state.orb = SimpleNamespace(S_pao=ad.Variable(rng.normal(size=(5, 5))))
    state.Xa = [ad.Variable(rng.normal(size=s)) for s in ((3, 2), (2, 1))]
    state.Xb = [ad.Variable(rng.normal(size=s)) for s in ((5, 4), (4, 3))]
    inputs = [state.orb.S_pao, *state.Xa, *state.Xb]
    _compare(spin_overlap(state, 0, 1), state._reference_overlap(0, 1), inputs, rng)
    _compare(spin_overlap(state, 0, 0), state._reference_overlap(0, 0), inputs, rng)


def _check_links(device):
    rng = np.random.default_rng(180)
    for m, n in ((2, 4), (4, 3)):
        # No antisymmetry. Exercise repeated sources, destinations and
        # Fock entries, including the f=0 case where df can be nonzero.
        s, u = [ad.Variable(rng.normal(size=(m, n))) for _ in range(2)]
        t, v = [ad.Variable(rng.normal(size=(n,)*3)) for _ in range(2)]
        f, g = ad.Variable(.21), ad.Variable(0.)
        rows = [(0, s, t, f, -1), (0, u, v, g, 1), (1, s, v, f, 1), (0, s, v, f, -1)]
        stats = dict(reverse_links=0, reverse_seconds=0.)
        keys, actual = _tile(rows, device, stats)
        expected = [0., 0.]
        for key, a, x, w, sign in rows:
            expected[key] += sign*w*ad.einsum('aA,bB,cC,ABC->abc', a, a, a, x)
        reference = ad.concatenate([expected[k][None] for k in keys])
        for inputs in ([s, u, f, g], [t, v], [s, u, t, v, f, g]):
            _compare(actual, reference, inputs, rng, atol=4e-11)
        assert stats['reverse_links'] == len(rows)*4


def test_triples_link_sources():
    _check_links(False)


def test_gpu_triples_link_sources():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('CUDA device required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA device required')
    _check_links(True)


def test_grouped_residuals_match_scalar_sources(monkeypatch):
    # Compare derivatives of arbitrary combinations of the *residuals*,
    # independently of the energy derivative and lambda solution.
    rng = np.random.default_rng(921)
    d = driver()
    d.kernel()
    state = d.nuc_grad_method()._response(d, 't1')
    state.total_energy()
    masks = {k: block.v != 1. for k, block in state.D3.items()}
    numeric = state._triples_state()
    reference = ad.concatenate([state._triples_residual(k, masks)[m] for k, m in masks.items()])
    for limit in (1, 64 << 20):
        actual = triples_residual(state, numeric, masks, limit=limit)
        info = state.diagnostics['triples_links']
        assert info['scalar_links' if limit == 1 else 'links'] > 0
        inputs = [state.Fa_lmo, state.Fb_lmo, *state.T3.values(), *state.W3.values(),
                  *state.D3.values(), *state._S.values()]
        _compare(actual, reference, inputs, rng)

    # An off-root amplitude vector prevents cancellations at convergence.
    singles = [state._vslice(state.pl.ij[p, p], spin) for p, spin in state.so]
    doubles = {}
    for i, j in state.sop:
        p = state._sp((i, j))
        if i < j and state.strong[p]:
            mask = state._spin_mask(p, state.so[i][1], state.so[j][1])
            doubles[i, j] = np.where(np.triu(mask, 1))
    count = sum(sl.stop-sl.start for sl in singles)+sum(len(a) for a, _ in doubles.values())
    x = ad.Variable(rng.normal(scale=.08, size=count))
    state._assign_pairs(x, singles, doubles)
    monkeypatch.setenv('DLPNO_OPEN_CCSD_GROUPS', '0')
    ref = state._cc_rows(state._cc_sources, singles, doubles)
    monkeypatch.setenv('DLPNO_OPEN_CCSD_GROUPS', '1')
    out = state._cc_rows(state._cc_sources, singles, doubles)
    inputs = [x, *state._S.values(), *state._np.values()]
    for block in state.cc:
        inputs.extend([block['B'], block['f']])
        inputs.extend(a for (k, l), a in block['exchange'].items() if k < l)
    inputs = list({a._record: a for a in inputs if isinstance(a, ad.Variable)}.values())
    _compare(out, ref, inputs, rng, atol=2e-11)
    assert state.diagnostics['ccsd_groups']['ladder_pairs'] > 0
    assert state.diagnostics['ccsd_groups']['ring_pairs'] > 0


@pytest.mark.parametrize('somos', [([1, 3], [3]), ([], [2]), ([3], []), ([], [])])
def test_spatial_fitted_blocks_match_projected_solve(somos):
    """Different PAO, auxiliary and SOMO domains, without integral symmetries."""
    from electrolites.dlpno.open_fitted import FittedBlocks
    rng = np.random.default_rng(103)
    st = object.__new__(OpenAdjoint)
    st._group_spin_blocks = True
    st._Lcache = {}
    st.ribfs = [np.array([0, 2, 3, 5, 6]), np.array([1, 2, 4, 6])]
    st.somo_domains = tuple(np.asarray(labels, dtype=int) for labels in somos)
    st.pao = [np.array([0, 2, 4]), np.array([4, 1])]
    st.so = [(0, 0), (1, 0), (2, 0), (0, 1), (2, 1)]
    occ = [2, 0, 3, 1, 4]

    def variable(*shape):
        return ad.Variable(rng.normal(size=shape))

    st.Xa = [variable(3, 2), variable(2, 1)]
    st.Xb = [variable(len(p)+len(i), n+len(i))
             for p, i, n in zip(st.pao, somos, (2, 1))]
    st.qia, st.qij, st.qab = variable(7, 4, 5), variable(7, 4, 4), variable(7, 5, 5)
    metric = rng.normal(size=(7, 7))
    st.J2c = ad.Variable(metric @ metric.T + np.eye(7))
    inputs = [st.qia, st.qij, st.qab, st.J2c, *st.Xa, *st.Xb]
    st._fitted = FittedBlocks({})
    for p in (0, 1):
        _compare(st._B_ov(p, occ, 1), st._reference_ov(p, occ, 1), inputs, rng)
        _compare(st._B_oo(p, occ), st._reference_oo(p, occ), inputs, rng)
        for q in (0, 1, 1):
            _compare(st._B_vv(p, 0, q), st._reference_vv(p, 0, q), inputs, rng)
    assert st._fitted.stats['hits'] >= 2
    assert not st._fitted.stats['fallbacks']
    st._fitted = FittedBlocks({}, limit=400)
    _compare(st._B_vv(0, 0, 1), st._reference_vv(0, 0, 1), inputs, rng)
    _compare(st._B_oo(1, occ), st._reference_oo(1, occ), inputs, rng)
    assert st._fitted.stats['evictions'] > 0
    assert st._fitted.stats['cache_bytes'] <= 400

    # A strongly truncated space should project before the auxiliary solve.
    # Both spins keep one virtual. Use only alpha occupied rows in the OV block.
    st.pao[0] = np.arange(5)
    st.Xa[0] = variable(5, 1)
    st.Xb[0] = variable(5+len(somos[0]), 1)
    st._fitted = FittedBlocks({})
    inputs = [st.qia, st.qij, st.qab, st.J2c, st.Xa[0], st.Xb[0]]
    _compare(st._B_ov(1, [1, 2], 0), st._reference_ov(1, [1, 2], 0), inputs, rng)
    _compare(st._B_vv(1, 0, 0), st._reference_vv(1, 0, 0), inputs, rng)
    assert st._fitted.stats['fallbacks'] == 2
    assert st._fitted.stats['builds'] == 0
