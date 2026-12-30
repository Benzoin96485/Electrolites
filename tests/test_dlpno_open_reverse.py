"""Independent source and amplitude checks for the grouped open-shell residuals."""
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.dlpno_open_local import driver
from electrolites.dlpno import reverse as ad
from electrolites.dlpno.open_adjoint import OpenAdjoint, _frame
from electrolites.dlpno.open_overlap import _spin_links, _tile, spin_overlap, triples_residual


def _compare(actual, reference, inputs, rng, atol=3e-12):
    np.testing.assert_allclose(actual.v, reference.v, atol=atol, rtol=2e-13)
    new = ad.Linearization([actual], inputs)
    old = ad.Linearization([reference], inputs)
    for _ in range(2):
        seed = [rng.normal(size=actual.shape)]
        for x, y in zip(new(seed), old(seed), strict=True):
            np.testing.assert_allclose(x, y, atol=atol, rtol=2e-12)


@pytest.mark.parametrize('compiled', [False, True])
def test_fused_ri_half_fit_repeated_columns_and_selected_pullback(compiled):
    from electrolites.dlpno.deferred_reads import DeferredRead
    from electrolites.dlpno.open_adjoint import _cholesky, _half_solve
    from electrolites.dlpno.open_ri import _project

    rng = np.random.default_rng(1327)
    a = rng.normal(size=(6, 6))
    metric = ad.Variable(a @ a.T + np.eye(6))
    factor = _cholesky(metric)
    left = ad.Variable(rng.normal(size=(4, 5, 6)))
    right = ad.Variable(rng.normal(size=(3, 3, 2)))
    index = np.ix_([2, 0, 2], [1, 3, 1], [5, 5])
    # Exercise a full atom, a noncontiguous row selection and repeated labels.
    parts = [(index, np.array([1, 3, 5])), (None, slice(0, 6, 2))]
    read = DeferredRead([left, right], parts, (6, 3, 2), (6, 3, 2))
    raw = ad.concatenate([right, left[index]])[[0, 3, 1, 4, 2, 5]]
    _compare(_project(read, compiled=compiled), raw, [left, right], rng)
    reference = _half_solve(factor, raw.reshape(6, -1), lower=True).reshape(raw.shape)
    fitted = _project(read, factor, compiled=compiled)
    assert fitted._record.parents == (factor._record, left._record, right._record)
    for inputs in ([left, right, metric], [left], [metric]):
        _compare(fitted, reference, inputs, rng)


@pytest.mark.parametrize('aux, v, limit, use', [
    (13, 6, None, True), (11, 6, None, False), (132, 65, None, False),
    (154, 77, 77, True), (153, 77, 77, False), (204, 102, 102, False),
    (13, 6, 5, False), (13, 6, -1, False)])
def test_three_virtual_source_selection(monkeypatch, aux, v, limit, use):
    from electrolites.dlpno.open_ccsd_sources import prepare
    from electrolites.dlpno.setup import PairList
    rng = np.random.default_rng(88)
    st = object.__new__(OpenAdjoint)
    st.pl = PairList(1, np.ones((1, 1), dtype=bool), sparse=True)
    st.so, st.sop, st.strong = [(0, 0), (0, 1)], [(0, 1), (1, 0)], [False]
    st.backend, st.diagnostics = 'numpy', {}
    st.nv = lambda p: v
    b = ad.Variable(rng.normal(size=(aux, 2+v, 2+v)))
    d = dict(occ=[0, 1], o=2, pos={0: 0, 1: 1}, B=b, Bov=b[:, :2, 2:])
    st.cc = [d]
    key = 'DLPNO_OPEN_CCSD_EXTERNAL_MAX_RANK'
    monkeypatch.delenv(key, raising=False)
    if limit is not None:
        monkeypatch.setenv(key, str(limit))
        if limit < 0:
            with pytest.raises(ValueError, match=key):
                prepare(st, external=True)
            return
    prepare(st, external=True)
    info = st.diagnostics['ccsd_sources']
    assert info['external_max_rank'] == (64 if limit is None else limit)
    assert ('external' in d) == use
    assert info['external_fallbacks'] == int(not use)
    assert info['external_bytes'] == (16*v**3 if use else 0)
    if use:
        for k in d['occ']:
            ref = ad.einsum('Qac,Qd->acd', b[:, 2:, 2:], b[:, k, 2:])
            _compare(d['external'][k], ref, [b], rng)


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('labels', [None, [[3, 7], [7, 5]], [[3, 7], [5, 6]]])
def test_spin_overlap_rectangular_sparse_metric(labels, compiled):
    rng = np.random.default_rng(173)
    state = object.__new__(OpenAdjoint)
    state.somo_domains = labels
    state.qia = SimpleNamespace(compiled=compiled)
    state.pao = [np.array([0, 2, 4]), np.array([4, 4 if compiled else 1])]
    state._S = {}
    state.orb = SimpleNamespace(S_pao=ad.Variable(rng.normal(size=(5, 5))))
    state.Xa = [ad.Variable(rng.normal(size=s)) for s in ((3, 2), (2, 1))]
    state.Xb = [ad.Variable(rng.normal(size=s)) for s in ((5, 4), (4, 3))]
    inputs = [state.orb.S_pao, *state.Xa, *state.Xb]
    _compare(spin_overlap(state, 0, 1), state._reference_overlap(0, 1), inputs, rng)
    _compare(spin_overlap(state, 0, 0), state._reference_overlap(0, 0), inputs, rng)


def test_spin_resolved_links_with_rectangular_blocks():
    # Neither T nor its cotangent has any permutation symmetry. Even at a
    # spin-diagonal S the unrestricted off-diagonal derivatives can be nonzero.
    rng = np.random.default_rng(199)
    ranks = [(2, 3), (1, 2), (3, 2)]
    dims = list(map(sum, ranks))
    t = [ad.Variable(rng.normal(size=(d,)*3)) for d in dims]
    masks = {i: rng.random(x.shape) < .6 for i, x in enumerate(t)}
    masks[0][:2, :2, :2] = False
    masks[1][1:, :1, 1:] = False
    f = {(1, 0): ad.Variable(.4), (2, 0): ad.Variable(0.)}
    s = {}
    for i, j in [(0, 1), (2, 1), (1, 2)]:
        x = rng.normal(size=(dims[i], dims[j]))
        a, b = ranks[i][0], ranks[j][0]
        x[:a, b:] = x[a:, :b] = 0.
        s[i, j] = ad.Variable(x)
    rows = [[(0, 1, 0, 1, 1, 0, -1), (2, 1, 2, 1, 1, 0, 1)],
            [(0, 1, 0, 1, 2, 0, 1)], [(1, 2, 1, 2, 1, 0, -1)]]
    st = SimpleNamespace(T3=t, tp=range(3), _sot_trip=range(3), backend='numpy',
                         _vslice=lambda q, b: (slice(None, ranks[q][0]), slice(ranks[q][0], None))[b],
                         S=lambda p, q: s[p, q], _fock_oo=lambda l, i: f[l, i])
    stats = dict(links=4, reverse_links=0, reverse_seconds=0.)
    actual = _spin_links(st, masks, rows, stats)
    expected = [0.]*3
    for tile in rows:
        for dst, src, p, q, l, i, sign in tile:
            a = s[p, q]
            expected[dst] += sign*f[l, i]*ad.einsum('aA,bB,cC,ABC->abc', a, a, a, t[src])
    reference = ad.concatenate([expected[i][m] for i, m in masks.items()])
    sources = [*s.values(), *f.values()]
    for inputs in (t, sources, t+sources):
        _compare(actual, reference, inputs, rng)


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


@pytest.mark.parametrize('o,v', [(4, 7), (6, 2)])
def test_rectangular_dressing_sources_and_amplitude_transpose(o, v):
    from electrolites.dlpno.open_ccsd_batch import BatchPlan
    from electrolites.dlpno.open_ccsd_blocks import _dress_fock, _dress_ri
    rng = np.random.default_rng(53)
    # Deliberately nonsymmetric RI blocks and independent incoming seeds.
    b = ad.Variable(rng.normal(size=(13, o+v, o+v)))
    tn = ad.Variable(rng.normal(size=(o, v)))
    tau = ad.Numpy().zeros((o+v, o+v))
    tau[o:, :o] = tn.T
    eye = np.eye(o+v)
    ri = ad.einsum('pr,Qrs,sq->Qpq', eye-tau, b, eye+tau)
    gam = ad.einsum('Qkc,kc->Q', b[:, :o, o:], tn)
    fock = (ad.einsum('Q,Qpq->pq', gam, b)
            - ad.einsum('Qpc,kc,Qkq->pq', b[:, :, o:], tn, b[:, :o, :]))
    for new, ref in ((_dress_ri(b, tn), ri), (_dress_fock(b, tn), fock)):
        for inputs in ([tn], [b], [b, tn]):
            _compare(new, ref, inputs, rng)
        plan = BatchPlan(ad.Linearization([new], [tn]))
        for _ in range(2):
            z = rng.normal(size=new.shape)
            expected, = ad.Linearization([ref], [tn])([z])
            np.testing.assert_allclose(plan.apply_numpy(z), expected, atol=2e-12, rtol=2e-13)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('s,t', [(0, 0), (1, 0), (0, 2), (2, 3)])
def test_reduce_mixed_ring_before_projection(fit, s, t):
    from electrolites.dlpno.open_adjoint import _cholesky, _half_solve
    from electrolites.dlpno.open_fitted import _vv
    from electrolites.dlpno.open_projection import ring_projection
    rng = np.random.default_rng(392)
    q, u, v = 18, 5, 7

    def variable(*shape):
        return ad.Variable(rng.normal(size=shape)) if all(shape) else None

    xs = (variable(q, u, v), variable(q, s, v), variable(q, t, u), variable(q, s, t),
          variable(u, 4), variable(v, 3), variable(u+s, 5), variable(v+t, 6))
    x = rng.normal(size=(q, q))
    metric = ad.Variable(x @ x.T + np.eye(q))
    weights = variable(q, 4)
    # The primal OO spin mask can zero an entire column. Its derivative
    # as an independent operand must still survive the reordering.
    weights.v[:, 0] = 0.
    factor = _cholesky(metric) if fit else None
    full = _vv(*xs).reshape(q, -1)
    if fit:
        full = _half_solve(factor, full, lower=True)
    ref = weights.T @ full
    new = ring_projection(*xs, factor, weights, dict(host_vv=0)).reshape(4, -1)
    inputs = [x for x in xs if x is not None]+[weights, metric]
    _compare(new, ref, inputs, rng)
    _compare(new, ref, [weights, metric], rng)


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
    for limit, spin in ((1, '1'), (64 << 20, '0'), (64 << 20, '1')):
        monkeypatch.setenv('DLPNO_OPEN_TRIPLES_SPIN_BLOCKS', spin)
        actual = triples_residual(state, numeric, masks, limit=limit)
        info = state.diagnostics['triples_links']
        assert info['scalar_links' if limit == 1 else 'links'] > 0
        assert ('spin_block_links' in info) == (limit > 1 and spin == '1')
        inputs = [state.Fa_lmo, state.Fb_lmo, *state.T3.values(), *state.W3.values(),
                  *state.D3.values(), *state._S.values()]
        _compare(actual, reference, inputs, rng)

    _check_cc_sources(state, rng, monkeypatch)


@pytest.mark.parametrize('external', [True, False])
def test_independent_weak_pair_sources(monkeypatch, external):
    from benchmarks.dlpno_open_triples import model
    monkeypatch.setenv('DLPNO_OPEN_CCSD_EXTERNAL', str(int(external)))
    parent, _ = model('ch3')
    state = parent.nuc_grad_method()._response(parent, 'ccsd')
    state.total_energy()
    assert bool(state.diagnostics['ccsd_sources']['external_blocks']) == external
    rng = np.random.default_rng(435)
    weak = [k for k in state.sop if not state.strong[state._sp(k)]]
    assert weak
    # Treat each projected MP2 amplitude as an independent input. A
    # mistaken use of T_KJ = -T_JK would cancel after the MP2 pullback.
    for k in weak:
        state.T2[k] = ad.Variable(rng.normal(scale=.08, size=state.T2[k].shape))
    _check_cc_sources(state, rng, monkeypatch)


@pytest.mark.parametrize('occ, somo', [
    ([3, 1, 2, 0], [4, 2]), ([2, 0], []), ([3, 1], [2]), ([1, 2], [])])
def test_joint_fock_and_ri_assembly(occ, somo):
    """Match unstructured seeds for both off-diagonal blocks and arbitrary spins."""
    from electrolites.dlpno.open_ccsd_blocks import pair_matrices, virtual_fock
    rng = np.random.default_rng(913)
    state = object.__new__(OpenAdjoint)
    state._block_sources = False
    state.so = [(0, 0), (1, 1), (2, 0), (0, 1)]
    state.pao = [np.array([3, 2, 6, 0])]
    state.somo_domains = [np.array(somo, dtype=int)]

    def rand(*shape):
        return ad.Variable(rng.normal(size=shape))

    state.Fa_lmo, state.Fb_lmo = rand(5, 5), rand(5, 5)
    state.Fa_lp, state.Fb_lp = rand(5, 7), rand(5, 7)
    state.Xa, state.Xb = [rand(4, 2)], [rand(4+len(somo), 3)]
    fock = rand(2, 2), rand(3, 3)
    state.ea, state.eb = ([_frame(f+f.T)[0]] for f in fock)
    inputs = [state.Fa_lmo, state.Fb_lmo, state.Fa_lp, state.Fb_lp,
              *state.Xa, *state.Xb, *fock]
    _compare(virtual_fock(state, 0, occ), state._f_ov(0, occ), inputs, rng)
    o, v = len(occ), state.nv(0)
    blocks = rand(13, o, o), rand(13, o, v), rand(13, v, v)
    reference = state._cc_matrices(0, occ, *blocks)
    state._block_sources = True
    actual = pair_matrices(state, 0, occ, *blocks)
    _compare(actual[0], reference[0], blocks, rng)
    _compare(actual[1], reference[1], inputs, rng)


def _check_cc_sources(state, rng, monkeypatch):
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
    monkeypatch.setenv('DLPNO_OPEN_CCSD_BLOCKS', '1')
    out = state._cc_rows(state._cc_sources, singles, doubles)
    inputs = [x, *state._S.values(), *state._np.values()]
    inputs.extend(state.T2[k] for k in state.sop if not state.strong[state._sp(k)])
    for block in state.cc:
        inputs.extend([block['B'], block['f']])
        inputs.extend(a for (k, l), a in block['exchange'].items() if k < l)
    inputs = list({a._record: a for a in inputs if isinstance(a, ad.Variable)}.values())
    _compare(out, ref, inputs, rng, atol=2e-11)
    assert state.diagnostics['ccsd_groups']['ladder_pairs'] > 0
    assert state.diagnostics['ccsd_groups']['ring_pairs'] > 0
    blocks = state.diagnostics['ccsd_blocks']
    assert blocks['singles_rows'] > blocks['singles_products'] > 0
    assert blocks['ring_terms'] > blocks['ring_tiles'] > 0
    assert blocks['fock_terms'] > 0


@pytest.mark.parametrize('backend', [None, 'numpy'])
@pytest.mark.parametrize('somos', [([1, 3], [3]), ([], [2]), ([3], []), ([], [])])
def test_spatial_fitted_blocks_match_projected_solve(somos, backend):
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
    st._fitted = FittedBlocks({}, backend=backend)
    for p in (0, 1):
        _compare(st._B_ov(p, occ, 1), st._reference_ov(p, occ, 1), inputs, rng)
        _compare(st._B_oo(p, occ), st._reference_oo(p, occ), inputs, rng)
        for q in (0, 1, 1):
            _compare(st._B_vv(p, 0, q), st._reference_vv(p, 0, q), inputs, rng)
    assert st._fitted.stats['hits'] >= 2
    assert not st._fitted.stats['fallbacks']
    st._fitted = FittedBlocks({}, limit=400, backend=backend)
    _compare(st._B_vv(0, 0, 1), st._reference_vv(0, 0, 1), inputs, rng)
    _compare(st._B_oo(1, occ), st._reference_oo(1, occ), inputs, rng)
    assert st._fitted.stats['evictions'] > 0
    assert st._fitted.stats['cache_bytes'] <= 400

    # A strongly truncated space should project before the auxiliary solve.
    # Both spins keep one virtual. Use only alpha occupied rows in the OV block.
    st.pao[0] = np.arange(5)
    st.Xa[0] = variable(5, 1)
    st.Xb[0] = variable(5+len(somos[0]), 1)
    st._fitted = FittedBlocks({}, backend=backend)
    inputs = [st.qia, st.qij, st.qab, st.J2c, *st.Xa, *st.Xb]
    _compare(st._B_ov(1, [1, 2], 0), st._reference_ov(1, [1, 2], 0), inputs, rng)
    _compare(st._B_vv(1, 0, 0), st._reference_vv(1, 0, 0), inputs, rng)
    assert st._fitted.stats['fallbacks'] == 2
    assert st._fitted.stats['builds'] == 0
    if st._fitted.compact:
        # Nonzero beta-SOMO derivative, empty alpha list, repeated q/r.
        _compare(st._B_ov(1, [3, 4], 0), st._reference_ov(1, [3, 4], 0), inputs, rng)
        _compare(st._B_vv(1, 0, 1), st._reference_vv(1, 0, 1), inputs, rng)
        _compare(st._B_vv(1, 1, 0), st._reference_vv(1, 1, 0), inputs, rng)
        _compare(st._B_ov(1, occ, 0), st._reference_ov(1, occ, 0), inputs, rng)
        assert st._fitted.stats['host_vv'] >= 2
