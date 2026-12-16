"""Full source, amplitude-only and symbolic tests of the local CCSD VJPs."""
import numpy as np
import pytest

from electrolites.dlpno import reverse as ad
from electrolites.dlpno.open_ccsd_batch import BatchPlan
from electrolites.dlpno.open_ccsd_fused import occupied_term, ring_columns, virtual_ladder


def _compare(y, ref, parents, rng):
    np.testing.assert_allclose(y.v, ref.v, atol=2e-12, rtol=1e-13)
    seed = rng.normal(size=y.shape)
    for active in [parents]+[[p] for p in parents]:
        expect = ad.Linearization([ref], active)([seed])
        got = ad.Linearization([y], active)([seed])
        for g, e in zip(got, expect, strict=True):
            np.testing.assert_allclose(g, e, atol=2e-11, rtol=1e-13)


def test_fused_local_gradient_with_weak_pairs(monkeypatch):
    from benchmarks.dlpno_open_triples import model

    flags = ('CCSD_FUSED_VJP', 'CCSD_FUSED_RING', 'CCSD_SOURCE_CHECK',
             'SPIN_RI_PULLBACK', 'OVERLAP_GROUPS')
    d, _ = model('ch3')
    assert any(x != y and not d.strong[p] for p, (x, y) in enumerate(d.pl.pairs))
    results = []
    for setting in ('0', '1'):
        for flag in flags:
            monkeypatch.setenv('DLPNO_OPEN_'+flag, setting)
        grad = d.nuc_grad_method(level='t1', backend='numpy', ri_backend='cpu')
        results.append(grad.kernel())
        diag = grad.diagnostics
        assert diag['ccsd']['lambda_solves'] == 1
        assert diag['ccsd']['adjoint_residual'] < 1.e-8
        assert diag['ccsd'].get('verification_in_source_sweep', False) == (setting == '1')
        assert diag['ccsd_blocks']['fused_ring'] == (setting == '1')
        assert bool(diag['ccsd_blocks']['ring_column_groups']) == (setting == '1')
    np.testing.assert_allclose(*results, atol=2.e-9, rtol=0.)


def test_occupied_projection_repeated_spatial_labels():
    from electrolites.dlpno.open_projection import occupied_projection
    rng = np.random.default_rng(328)
    block = ad.Variable(rng.normal(size=(5, 4, 3)))
    pos, col = np.array([1, 3, 1, 2]), np.array([2, 2, 0])
    spin, other = np.array([1, 0, 0, 1]), np.array([1, 0, 0])
    ref = block[:, pos[:, None], col]*(spin[:, None] == other)
    _compare(occupied_projection(block, pos, col, spin, other), ref, [block], rng)


@pytest.mark.parametrize('j', [1, 2])
def test_antisymmetric_ov_shared_factor(j):
    from electrolites.dlpno.open_projection import antisymmetric_ov
    rng = np.random.default_rng(329)
    block = ad.Variable(rng.normal(size=(13, 4, 6)))
    a, b = block[:, 1], block[:, j]
    _compare(antisymmetric_ov(block, 1, j), a.T @ b-b.T @ a, [block], rng)


def test_ring_group_repeated_rows():
    rng = np.random.default_rng(321)
    b = ad.Variable(rng.normal(size=(17, 8, 8)))
    rows = [(1, 2), (0, 2), (1, 0), (1, 1), (1, 2)]
    y = ring_columns(b, 3, rows)
    ov = b[:, :3, 3:]
    ref = [b[:, k, j] @ ov.reshape(17, 15) -
           (b[:, :3, j].T @ b[:, k, 3:]).ravel() for k, j in rows]
    _compare(y, ad.concatenate(ref).reshape(y.shape), [b], rng)


def test_occupied_term_repeated_pairs():
    rng = np.random.default_rng(322)
    k, l = np.array([0, 2, 2, 1]), np.array([1, 0, 0, 1])
    n = 25
    x = ad.Variable(rng.normal(size=9+4*n+n))
    u = x[:9].reshape(3, 3)
    p = x[9:-n].reshape(4, n)
    t = x[-n:].reshape(5, 5)
    g = ad.Variable(rng.normal(size=(4, n)))
    y = occupied_term(u, k, l, g, p, t)
    w = u[k, l]-u[l, k]+.5*(g @ t.ravel())
    ref = (w @ p).reshape(t.shape)
    _compare(y, ref, [g, x], rng)
    z = rng.normal(size=n)
    plan = BatchPlan(ad.Linearization([y.ravel()], [x]))
    np.testing.assert_allclose(plan.apply_numpy(z), ad.Linearization([ref.ravel()], [x])([z])[0],
                               atol=2e-11, rtol=1e-13)


@pytest.mark.parametrize('spin', [0, 1, 2])
def test_spin_ladder_arbitrary_seeds(spin):
    rng = np.random.default_rng(323)
    q, n, cut = 11, 7, 3
    x = ad.Variable(rng.normal(size=(q+1)*n*n))
    label = (np.arange(n) >= cut).astype(int)
    same = label[:, None] == label
    allowed = label[:, None]+label == spin
    b = x[:-n*n].reshape(q, n, n)*same
    t = x[-n*n:].reshape(n, n)*allowed
    ref = ad.einsum('Qac,cd,Qbd->ab', b, t, b)*allowed
    y = virtual_ladder(b, t, cut, spin)
    _compare(y, ref, [b, t], rng)
    plan = BatchPlan(ad.Linearization([y.ravel()], [x]))
    for _ in range(2):
        z = rng.normal(size=n*n)
        got = plan.apply_numpy(z)
        expect = ad.Linearization([ref.ravel()], [x])([z])[0]
        np.testing.assert_allclose(got, expect, atol=2e-11, rtol=1e-13)


@pytest.mark.parametrize('wrong', [False, True])
def test_check_against_host_from_source_sweep(wrong):
    from electrolites.dlpno.open_orbitals import CCSDSourceCheck, implicit

    class Action:
        def __init__(self):
            self.statistics = {}
            self.closed = False

        def solve_adjoint(self, rhs, **kwargs):
            return (np.zeros_like(rhs) if wrong else np.linalg.solve(a.T, rhs)), 1

        def close(self):
            self.closed = True

    a = np.array([[2., -3.], [1., 4.]])
    b = np.array([[1., 2.], [3., 5.]])
    p = ad.Variable(np.array([.2, -.7]))
    x = ad.Variable(np.linalg.solve(a, -b @ p.v))
    check = CCSDSourceCheck(x)
    info, action = {}, Action()
    residual = a @ x + b @ p
    root = implicit('ccsd', x, residual, np.diag(a), info, transpose=lambda _: action,
                    source_check=check)
    obj = root @ p + .25*(p @ p)
    linear = ad.Linearization([obj], [p, x])
    if wrong:
        with pytest.raises(RuntimeError, match='ccsd adjoint failed'):
            check.sweep(linear, np.array(1.), None)
        assert info['ccsd']['lambda_solves'] == 0
    else:
        got, = check.sweep(linear, np.array(1.), None)
        ref = x.v+.5*p.v-b.T @ np.linalg.solve(a.T, p.v)
        np.testing.assert_allclose(got, ref, atol=1.e-13, rtol=0.)
        assert info['ccsd']['adjoint_residual'] < 1e-13
        assert info['ccsd']['verification_in_source_sweep']
    assert action.closed and not check.active and check.pending is None


def _panel_inputs():
    from types import SimpleNamespace
    rng = np.random.default_rng(712)
    def var(*shape):
        return ad.Variable(rng.normal(size=shape))
    pao = [np.array(i) for i in ([0, 2, 3], [4, 0], [2, 3, 1], [0, 1, 3])]
    somo = [np.array(i, dtype=int) for i in ([6, 4], [5, 6], [], [5])]
    a = [var(len(u), i) for u, i in zip(pao, (2, 1, 3, 1))]
    b = [var(len(u)+len(s), i) for u, s, i in zip(pao, somo, (3, 2, 1, 3))]
    state = SimpleNamespace(pao=pao, Xa=a, Xb=b, somo_domains=somo,
                            orb=SimpleNamespace(S_pao=var(5, 5)),
                            _somos=lambda p: somo[p], nva=lambda p: a[p].shape[1],
                            nv=lambda p: a[p].shape[1]+b[p].shape[1])
    pairs = {k: i for i, k in enumerate([(0, 1), (1, 0), (0, 2), (2, 1), (3, 3), (1, 3)])}
    return state, pairs, [state.orb.S_pao, *a, *b]


def _check_panel(devices):
    from electrolites.dlpno.open_overlap import spin_overlap
    from electrolites.dlpno.open_overlap_panels import link_overlaps
    state, pairs, leaves = _panel_inputs()
    stats = {}
    packed, actual, pack = link_overlaps(state, pairs, devices, stats, width=2)
    reference = [spin_overlap(state, *k) for k in pairs]
    for a, b in zip(actual, reference, strict=True):
        np.testing.assert_allclose(a, b.v, atol=2e-13, rtol=1e-13)
    g = ad.Linearization(packed, leaves)
    ref = ad.Linearization(reference, leaves)
    rng = np.random.default_rng(713)
    for _ in range(2):
        z = [rng.normal(size=r.shape) for r in reference]
        for x, y in zip(g(pack(z)), ref(z), strict=True):
            np.testing.assert_allclose(x, y, atol=2e-12, rtol=1e-13)
    d = stats['overlap_panels']
    assert sum(s['forward_rows'] for s in d['shards']) == len(pairs)
    assert sum(s['reverse_rows'] for s in d['shards']) == 2*len(pairs)
    assert d['largest_tile_bytes'] <= d['workspace_bytes']
    return d


def test_masked_overlap_panels():
    from electrolites.dlpno.open_overlap_panels import link_overlaps
    _check_panel(())
    state, pairs, _ = _panel_inputs()
    stats = {}
    assert link_overlaps(state, pairs, (), stats, limit=1) is None
    assert stats['panel_fallback']


@pytest.mark.parametrize('budget', [0, 1])
def test_gpu_link_residence(monkeypatch, budget):
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() < 2:
            pytest.skip('Two visible CUDA devices required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA device required')
    dev = cp.cuda.Device().id
    monkeypatch.setenv('DLPNO_OPEN_LINK_RESIDENT_MIB', str(budget))
    stats = _check_panel((1, 0))
    for shard in stats['shards']:
        assert shard['forward_rows'] and shard['resident_bytes'] <= budget << 20
        assert bool(shard['resident_bytes']) == bool(budget)
    assert cp.cuda.Device().id == dev


def test_ragged_ring_sum_with_repeated_input():
    from electrolites.dlpno.open_ccsd_fused import ring_sum
    rng = np.random.default_rng(737)
    v, n = 5, 3
    x = ad.Variable(rng.normal(size=2*n*n))
    links, parents = [], [x]
    for i, m in enumerate((3, 7, 4)):
        left, a, g, b = [ad.Variable(rng.normal(size=shape))
                         for shape in ((v, n), (n, m), (m, m), (m, v))]
        t = x[:n*n].reshape(n, n) if i != 1 else x[n*n:].reshape(n, n)
        links.append((left, t, a, g, b))
        parents.extend((left, a, g, b))
    ref = sum(.5*(l @ t @ (a @ g.T @ b)) for l, t, a, g, b in links)
    y = ring_sum(links)
    _compare(y, ref, parents, rng)
    z = rng.normal(size=v*v)
    plan = BatchPlan(ad.Linearization([y.ravel()], [x]))
    expected = ad.Linearization([ref.ravel()], [x])([z])[0]
    np.testing.assert_allclose(plan.apply_numpy(z), expected, atol=2e-11, rtol=1e-13)


def test_fock_pairs_rectangular():
    from electrolites.dlpno.open_ccsd_fused import fock_pairs
    rng = np.random.default_rng(740)
    s, g, x = [ad.Variable(rng.normal(size=shape))
               for shape in ((4, 3, 5), (4, 3, 3), (100,))]
    t = x.reshape(4, 5, 5)
    ref = .5*((s.transpose(0, 2, 1) @ g @ s)*t).sum(axis=(1, 2))
    y = fock_pairs(s, g, t)
    _compare(y, ref, [s, g, x], rng)
    z = rng.normal(size=4)
    plan = BatchPlan(ad.Linearization([y], [x]))
    expected = ad.Linearization([ref], [x])([z])[0]
    np.testing.assert_allclose(plan.apply_numpy(z), expected, atol=2e-11, rtol=1e-13)
