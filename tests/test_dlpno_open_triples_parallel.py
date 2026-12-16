"""Rectangular spin sectors, one-way links and unrestricted source checks."""

from types import SimpleNamespace

import numpy as np
import pytest

from electrolites.dlpno.open_overlap import _link_bars
from electrolites.dlpno.open_transpose import OverlapTranspose
from electrolites.dlpno.open_triples_parallel import SpinTriples


def test_saved_spin_sector_gradients_and_displaced_energies():
    import json
    from itertools import combinations
    from pathlib import Path
    from benchmarks.dlpno_open_alkyl import check_derivative
    from benchmarks.dlpno_open_capacity import molecule
    from benchmarks.dlpno_open_spatial import displacement

    path = Path(__file__).parents[1] / 'benchmarks/data/dlpno_open_spin_parallel_20261216.json'
    data = json.loads(path.read_text())
    for case, seeds in [('c3', [472]), ('c5', [472, None])]:
        record = data['cases'][case]
        mol = molecule(case)
        np.testing.assert_allclose(mol.atom_coords(), record['geometry_bohr'], atol=1e-12, rtol=0.)
        runs = record['runs']
        assert {'base', 'one', 'dual'} <= runs.keys()
        joint = runs['jointwarm' if case == 'c3' else 'both']
        assert len(joint['ccsd_shards']) == 2
        for run in (joint, runs['dual']):
            for stage in ('forward', 'operator'):
                shards = run['triples'][stage]['shards']
                assert len(shards) == 2
                assert sum(x['variables'] for x in shards) == run['triples']['variables']
                assert len({tuple(s) for x in shards for s in x['sectors']}) == 8
            assert len(run['links']['source_shards']) == 2
            assert run['max_solver_residual'] < 1e-8
        gradients = [np.asarray(x['gradient']) for x in runs.values()]
        for g, other in combinations(gradients, 2):
            np.testing.assert_allclose(g, other, atol=2e-9, rtol=0.)
        assert [x['seed'] for x in record['fd']] == seeds
        for check in record['fd']:
            c, p, m = (check[k] for k in ('center', 'plus', 'minus'))
            assert p['delta'] == -m['delta'] == 1e-4 and c['delta'] == 0.
            for key in ('crude_prescreen', 'lmp2_pnos', 'mp2_ranks', 'signature', 'pivots', 'tno_passes'):
                assert p[key] == c[key] == m[key]
            assert all(s['scf_stable'] and s['min_overlap'] > .999 for s in (c, p, m))
            v = displacement(mol.natm, seed=check['seed'])
            for g in gradients:
                check_derivative(g, v, p['energy']['tot'], m['energy']['tot'], p['delta'])


def _example(large=False):
    rng = np.random.default_rng(218)
    keys = [(0, 1, 2), (0, 1, 3), (0, 2, 4), (0, 3, 4)]
    ranks = [(17, 16), (15, 17)] if large else [(2, 3), (4, 2)]
    so = [(i, h) for i, h in enumerate([0, 0, 1, 1, 1])]
    domains = dict(zip(keys, [0, 1, 0, 1]))
    masks = {}
    for k, q in domains.items():
        v = (np.arange(sum(ranks[q])) >= ranks[q][0]).astype(int)
        masks[k] = v[:, None, None]+v[None, :, None]+v[None, None, :] == sum(so[i][1] for i in k)
    s = {}
    for p, q in ((0, 1), (1, 0)):
        a = rng.normal(size=(sum(ranks[p]), sum(ranks[q])))*.17
        a[:ranks[p][0], ranks[q][0]:] = a[ranks[p][0]:, :ranks[q][0]] = 0.
        s[p, q] = a
    f = {(3, 2): .23, (2, 3): 0.}
    rows = {keys[0]: [(keys[1], (1, 3, 2)), (keys[1], (-1, 2, 3))],
            keys[1]: [(keys[0], (-1, 2, 3))], keys[2]: [(keys[3], (-1, 3, 2))]}

    def links(k, masks, indexed=False):
        for other, (sign, l, i) in rows.get(k, []):
            yield other, (sign, l, i) if indexed else sign*f[l, i]

    state = SimpleNamespace(so=so, tp=[0, 1], _sot_trip=domains, _triples_links=links,
                            nva=lambda p: ranks[p][0], nvb=lambda p: ranks[p][1],
                            S=lambda p, q: s[p, q], _fock_oo=lambda l, i: f[l, i],
                            _vslice=lambda p, h: (slice(0, ranks[p][0]), slice(ranks[p][0], None))[h])
    size = sum(int(m.sum()) for m in masks.values())
    return state, masks, 2.+rng.random(size), rng.normal(size=size), rng.normal(size=size)


def _apply(plan, x):
    out = plan.diagonal*x
    for shard in plan.shards:
        r = out[shard.indices]
        v = x[shard.indices]
        for dst, src, a, b, c, i, j, k, l, m, n, f, sign in shard.edges:
            s = shard.matrices
            y = np.einsum('aA,bB,cC,ABC->abc', s[a:a+i*l].reshape(i, l),
                          s[b:b+j*m].reshape(j, m), s[c:c+k*n].reshape(k, n),
                          v[src:src+l*m*n].reshape(l, m, n))
            r[dst:dst+i*j*k] += sign*plan.factors[f]*y.ravel()
        out[shard.indices] = r
    return out


@pytest.mark.parametrize('count', [1, 2, 4, 8])
def test_compact_spin_partition(count):
    state, masks, diag, x, z = _example()
    plan = SpinTriples(state, masks, diag, tuple(range(count)))
    assert len(plan.shards) == min(count, 6)
    np.testing.assert_array_equal(np.sort(np.concatenate([s.indices for s in plan.shards])),
                                  np.arange(len(diag)))
    assert sum(len(s.edges) for s in plan.shards) == 3*len(plan.rows)
    ref = OverlapTranspose(state, masks, diag, order=3)
    np.testing.assert_allclose(_apply(plan, x), ref.build(np, forward=True)(x), atol=1e-13, rtol=0.)
    np.testing.assert_allclose(z @ _apply(plan, x), x @ ref.build(np)(z), atol=1e-12, rtol=0.)


def test_partial_sector_rejected():
    state, masks, diag, *_ = _example()
    mask = next(iter(masks.values()))
    mask.flat[np.flatnonzero(mask)[0]] = False
    with pytest.raises(ValueError, match='spin sectors'):
        SpinTriples(state, masks, diag[1:], (0, 1))


@pytest.mark.parametrize('incorrect', [False, True])
def test_adjoint_fallback_and_independent_verification(incorrect):
    from electrolites.dlpno import reverse as ad
    from electrolites.dlpno.open_orbitals import implicit

    class Action:
        def __init__(self):
            self.statistics = {}
            self.closed = False

        def solve_adjoint(self, rhs, atol, rtol):
            assert (atol, rtol) == (1e-12, 1e-10)
            return (np.zeros_like(rhs), 1) if incorrect else None

        def __call__(self, v):
            return a.T @ v

        def close(self):
            self.closed = True

    action = Action()
    a = np.array([[1., 2.], [3., 1.]])
    x, source = ad.Variable(np.zeros(2)), ad.Variable(np.zeros(2))
    residual = a @ x + source
    info = {}
    root = implicit('triples', x, residual, np.diag(a), info, transpose=lambda _: action)
    if incorrect:
        with pytest.raises(RuntimeError, match='triples adjoint failed'):
            ad.gradients(root.sum(), [source])
    else:
        result, = ad.gradients(root.sum(), [source])
        np.testing.assert_allclose(result, np.linalg.solve(a.T, -np.ones(2)), atol=1e-14)
        assert info['triples']['adjoint_residual'] < 1e-12
    assert action.closed


def _unpack(x, masks):
    result = []
    for m in masks.values():
        block = np.zeros(m.shape)
        block[m], x = x[:m.sum()], x[m.sum():]
        result.append(block)
    return result


@pytest.mark.parametrize('workers', [1, 4])
def test_independent_host_check(monkeypatch, workers):
    pytest.importorskip('numba')
    from electrolites.dlpno.open_triples_host import host_check
    monkeypatch.setenv('DLPNO_OPEN_TRIPLES_HOST_CHECK', '1')
    state, masks, diag, x, z = _example()
    state._source_window = SimpleNamespace(workers=workers-1)
    ref = OverlapTranspose(state, masks, diag, order=3)
    # Repeated sources, unequal ranks, a zero Fock element, one-way links.
    tiles = [[(0, 1, 0, 0, -1), (0, 1, 0, 1, 1)], [(1, 0, 1, 1, 1), (2, 3, 0, 0, 1)]]
    stats = {}
    check = host_check(state, list(masks), tiles, _unpack(x, masks),
                       [state.S(0, 1), state.S(1, 0)], [.23, 0.], stats)
    assert stats['host_workers'] == workers
    for transpose, seed in ((False, x), (True, z)):
        result = check(_unpack(seed, masks), transpose)
        selected = np.concatenate([t[m] for t, m in zip(result, masks.values())])
        expected = ref.build(np, forward=not transpose)(seed)
        np.testing.assert_allclose(selected+diag*seed, expected, atol=1e-13, rtol=0.)


def _cuda(devices):
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() <= max(devices):
            pytest.skip('Not enough CUDA devices')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA device required')
    return cp


@pytest.mark.parametrize('sources', [False, True])
def test_gpu_joint_ccsd_and_triples_gradient(monkeypatch, sources):
    from benchmarks.dlpno_open_local import driver
    cp = _cuda((0, 1))
    monkeypatch.setenv('DLPNO_OPEN_CCSD_DEVICES', '0,1')
    monkeypatch.setenv('DLPNO_OPEN_CCSD_PIPELINE', '1' if sources else '0')
    monkeypatch.setenv('DLPNO_OPEN_TRIPLES_DEVICES', '0,1')
    if sources:
        monkeypatch.setenv('DLPNO_OPEN_RING_DEVICES', '0,1')
        monkeypatch.setenv('DLPNO_OPEN_TRIPLES_SOURCE_DEVICES', '1,0')
    d = driver()
    d.kernel()
    expected = d.nuc_grad_method(backend='numpy', ri_backend='cpu').kernel()
    gr = d.nuc_grad_method(backend='cupy', ri_backend='gpu')
    current = cp.cuda.Device().id
    np.testing.assert_allclose(gr.kernel(), expected, atol=2e-9, rtol=0.)
    assert cp.cuda.Device().id == current
    assert len(gr.diagnostics['ccsd']['operator']['shards']) == 2
    assert gr.diagnostics['ccsd']['operator']['build']['pipeline'] == sources
    for name in ('forward', 'operator'):
        assert len(gr.diagnostics['triples'][name]['shards']) == 2
    assert len(gr.diagnostics['triples_links']['source_shards']) == 2
    if sources:
        assert gr.diagnostics['ccsd_sources']['mixed_ring']['domains']
        stats = gr.diagnostics['triples_sources']
        assert len(stats['shards']) == 2
        assert sum(s['reverse_rows'] for s in stats['shards']) == stats['reverse_spin_triples']
    assert gr.diagnostics['triples']['adjoint_residual'] < 1e-8


@pytest.mark.parametrize('devices,large', [((0,), False), ((1, 0), False), ((0, 1), True)])
def test_gpu_spin_links_and_source_bars(devices, large):
    cp = _cuda(devices)
    current = cp.cuda.Device().id
    state, masks, diag, x, z = _example(large)
    plan = SpinTriples(state, masks, diag, devices)
    ref = OverlapTranspose(state, masks, diag, order=3)
    for forward in (True, False):
        action = plan.build(cp, forward=forward)
        try:
            expected = ref.build(np, forward=forward)
            for seed in (x, z):
                np.testing.assert_allclose(action(seed), expected(seed), atol=2e-12, rtol=0.)
            if not forward:
                lam, _ = action.solve_adjoint(z, atol=1e-12, rtol=1e-10)
                assert np.linalg.norm(expected(lam)-z) <= max(1e-12, 1e-10*np.linalg.norm(z))
        finally:
            action.close()
    pairs = {(0, 1): 0, (1, 0): 1}
    fock = {(2, 3): 0, (3, 2): 1}
    matrices = [state.S(*pq) for pq in pairs]
    blocks, seeds = _unpack(x, masks), _unpack(z, masks)
    stats = {}
    ds, df = plan.source_bars(blocks, seeds, pairs, fock, matrices, stats)
    assert bool(sum(r['global_links'] for r in stats['source_shards'])) == large
    ss = [np.zeros_like(s) for s in matrices]
    ff = np.zeros_like(df)
    for dst, src, p, q, l, i, sign in plan.rows:
        si, fi = pairs[p, q], fock[l, i]
        u, v = _link_bars(matrices[si][None], blocks[list(masks).index(src)][None],
                          seeds[list(masks).index(dst)][None])
        ss[si] += sign*state._fock_oo(l, i)*u[0]
        ff[fi] += sign*v[0]
    for actual, reference in zip(ds, ss):
        np.testing.assert_allclose(actual, reference, atol=2e-11, rtol=0.)
    assert abs(ff[0]) > 1e-8
    np.testing.assert_allclose(df, ff, atol=2e-11, rtol=0.)
    assert current == cp.cuda.Device().id
