"""EA RI factor sharing at fixed, independently rotated particle frames."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import local_eom as rhf, local_ueom as uhf
from electrolites import local_eom_ri as ri, local_ueom_ri as uri
from electrolites import local_eom_pair as pair, local_ueom_pair as upair
from electrolites._local_eom_ri_action import _memory
from test_local_eom import water
from test_local_eom_pair import solver
from test_local_ueom_ri import nh2
from test_local_ueom_pair import _solver, source

# Pytest discovers imported fixtures on this module.
__all__ = ['water', 'solver', 'nh2', 'source']


def _frames(space, pattern):
    # Independent gauges. Test sharing only the primary, only the spectator
    # or both, including asymmetric rectangles and a partially filled wedge.
    rng = np.random.default_rng(497)

    def frame(q, axis):
        v = len(q)
        k = {'high': v-1, 'medium': 2*v//3, 'low': 2, 'all': v}[pattern[axis]]
        return np.linalg.qr(rng.normal(size=(v, k)))[0]

    if hasattr(space, 'spin'):
        blocks = tuple(tuple(frame(q, j) for j, q in enumerate(b)) for b in space.blocks)
    else:
        blocks = tuple(frame(q, 0) for q in space.blocks)
    return replace(space, blocks=blocks)


def _check(make, target, space, selected, backend='cpu'):
    rng = np.random.default_rng(448)
    x = rng.normal(size=(3, space.size))
    diag = target.diagonal(space)
    actions = [target.action(space, x, left=left) for left in (False, True)]
    stats = []
    for mode in ('local', 'auto', 'compact'):
        p = make(mode)
        assert p.ea_cache_info is None
        p.prepare(space)
        p.release_intermediates()
        info = p.ea_cache_info
        assert info.policy == mode
        assert info.factor_bytes+info.rotation_bytes+info.correlation_bytes <= p.action_bytes
        assert _memory(p._op.data)+diag.nbytes == p.action_bytes
        stats.append(p.action_bytes)
        if mode == 'auto' and selected is not None:
            assert info.shared == selected
        if backend == 'gpu':
            import cupy as cp
            if mode == 'local':
                assert info.links == info.link_batches
            else:
                assert info.link_batches < info.links

            def arrays(x):
                if isinstance(x, (tuple, list)):
                    for item in x:
                        yield from arrays(item)
                elif hasattr(x, 'nbytes'):
                    yield x

            assert all(isinstance(a, cp.ndarray) for a in arrays(p._op.data))
        assert_allclose(p.diagonal(space), diag, atol=3e-12, rtol=0.)
        for left, expected in enumerate(actions):
            y = p.action(space, x, left=left)
            assert_allclose(y, expected, atol=4e-12, rtol=0.)
            assert_allclose(p.action(space, x[1], left=left), expected[1], atol=4e-12, rtol=0.)
        assert p._h is p._fit is None
    assert stats[2] <= stats[1] <= stats[0]
    if selected:
        assert stats[-1] < stats[0]
    return stats


@pytest.mark.parametrize('rank', ('high', 'medium', 'low'))
def test_rhf_pair(solver, rank):
    ref = pair.from_dlpno(solver, missing='mp2')
    sp = _frames(ref.full_space('EA'), (rank,))

    def make(mode):
        return pair.Problem(ref, 'EA', mode='projected', ea_cache=mode, tile=5)

    stats = _check(make, pair.Problem(ref, 'EA'), sp, len(sp.blocks) if rank == 'high' else 0)
    if rank == 'medium':
        assert stats[2] < stats[1] == stats[0]
    elif rank == 'low':
        assert stats[0] == stats[2]


def test_rhf_repeated_identity(water):
    sp = rhf.full_space(water, 'EA')
    local, auto = [ri.Problem(water, 'EA', ea_cache=x).prepare(sp) for x in ('local', 'auto')]
    assert auto.ea_cache_info.shared == 0
    assert local.ea_cache_info.factor_bytes == auto.ea_cache_info.factor_bytes*len(sp.blocks)
    assert local.ea_cache_info.correlation_bytes == auto.ea_cache_info.correlation_bytes*len(sp.blocks)
    assert_allclose(local.matrix(sp), auto.matrix(sp), atol=1e-12, rtol=0.)


@pytest.fixture(scope='module')
def pair_ref(source):
    return upair.from_dlpno(_solver(source, 'qro'), missing='mp2')


@pytest.mark.parametrize('spin', ('alpha', 'beta'))
@pytest.mark.parametrize('pattern', (('high', 'high'), ('low', 'high'), ('high', 'low')))
def test_spin_pair(pair_ref, spin, pattern):
    sp = _frames(pair_ref.full_space(spin, sector='EA'), pattern)
    s = int(spin == 'beta')
    selected = ((sum(sp.nocc) if pattern[0] == 'high' else 0)
                + (sp.nocc[1-s] if pattern[1] == 'high' else 0))

    def make(mode):
        return upair.Problem(pair_ref, 'EA', mode='projected', ea_cache=mode, tile=3)

    _check(make, upair.Problem(pair_ref, 'EA'), sp, selected)


@pytest.mark.parametrize('spin', ('alpha', 'beta'))
def test_mixed_dense_and_compressed_spin(nh2, spin):
    sp = uhf.full_space(nh2, spin, sector='EA')
    partial = _frames(sp, ('high', 'medium'))
    s = int(spin == 'beta')
    blocks = list(partial.blocks)
    for j in (0, sp.nocc[s]):
        blocks[j] = sp.blocks[j]
    mixed = replace(sp, blocks=tuple(blocks))
    p = uri.Problem(nh2, 'EA', ea_cache='auto')
    assert p.prepare(mixed).ea_cache_info.shared == sum(sp.nocc)+1
    x = np.random.default_rng(932).normal(size=(2, mixed.size))
    ctrl = uhf.Problem(nh2, 'EA')
    for left in (False, True):
        assert_allclose(p.action(mixed, x, left=left), ctrl.action(mixed, x, left=left),
                        atol=2e-12, rtol=0.)
    assert_allclose(p.diagonal(mixed), np.diag(ctrl.matrix(mixed)), atol=2e-12, rtol=0.)


def test_validation_and_invalidation(water, solver):
    with pytest.raises(ValueError, match='ea_cache'):
        ri.Problem(water, 'EA', ea_cache='unknown')
    with pytest.raises(ValueError, match='projected EA'):
        ri.Problem(water, 'IP', ea_cache='compact')
    ref = pair.from_dlpno(solver)
    with pytest.raises(ValueError, match='projected EA'):
        pair.Problem(ref, 'EA', ea_cache='local')
    p = ri.Problem(water, 'EA')
    full = rhf.full_space(water, 'EA')
    p.prepare(_frames(full, ('high',)))
    assert p.ea_cache_info.shared == len(full.blocks)
    p.release_intermediates()
    empty = replace(full, blocks=tuple(x[:, :0] for x in full.blocks))
    p.prepare(empty)
    assert p.ea_cache_info.shared == p.ea_cache_info.legs == p.ea_cache_info.factor_bytes == 0


def test_inactive_pairs_are_exact():
    from electrolites._local_eom_ea_cache import active_rows

    d = np.array([[0., 0.], [1e-36, 0.], [1., 2.]])
    g = np.array([[3., 1.], [4., 1.], [0., 0.]])
    a, b = active_rows(d, g, 'auto')
    assert a.shape == b.shape == (1, 2)
    np.testing.assert_array_equal(a.T @ b, d.T @ g)
    assert active_rows(d, g, 'local')[0] is d


@pytest.mark.parametrize('spin', (None, 'alpha', 'beta'))
def test_equal_shapes_and_workspace_retry(monkeypatch, solver, pair_ref, spin):
    """Force the GPU link layout on NumPy and exhaust batched temporaries."""
    from electrolites import _local_eom_ea_links as links

    if spin is None:
        cls = pair
        ref = cls.from_dlpno(solver)
        sp = _frames(ref.full_space('EA'), ('high',))
        sp = replace(sp, blocks=(*sp.blocks[:-1], sp.blocks[-1][:, :-2]))
    else:
        cls, ref = upair, pair_ref
        sp = _frames(ref.full_space(spin, sector='EA'), ('low', 'high'))
        sp = replace(sp, blocks=(*sp.blocks[:-1], (sp.blocks[-1][0], sp.blocks[-1][1][:, :-2])))
    x = np.random.default_rng(82).normal(size=(3, sp.size))
    p = cls.Problem(ref, 'EA', mode='projected').prepare(sp)
    expected = [p.action(sp, x, left=side) for side in (False, True)]
    original = links.pack
    monkeypatch.setattr(links, 'pack', lambda keys, grid, tile, xp, policy:
                        original(keys, grid, tile, object(), policy))
    q = cls.Problem(ref, 'EA', mode='projected').prepare(sp)
    assert q.ea_cache_info.link_batches < q.ea_cache_info.links
    assert q.action_bytes == p.action_bytes
    for side, result in enumerate(expected):
        assert_allclose(q.action(sp, x, left=side), result, atol=2e-12, rtol=0.)
    product = links._product
    splits = []

    def single_only(panels, cols, terms, *args):
        if terms[0].shape[:2] != (1, 1):
            splits.append(terms[0].shape[:2])
            raise MemoryError
        return product(panels, cols, terms, *args)

    monkeypatch.setattr(links, '_product', single_only)
    for side, result in enumerate(expected):
        assert_allclose(q.action(sp, x, left=side), result, atol=2e-12, rtol=0.)
    assert splits
    def fail(*args):
        raise MemoryError

    monkeypatch.setattr(links, '_product', fail)
    with pytest.raises(MemoryError):
        q.action(sp, x)
    # A tile of one always uses the scalar path.
    assert not cls.Problem(ref, 'EA', tile=1, mode='projected').prepare(sp)._op.batched


def test_host_fallback_keeps_link_coefficients(monkeypatch):
    from electrolites import _local_eom_ea_links as links

    keys = [(4, 4, False)]*2
    grid = [(i, j, np.eye(4), np.eye(4), None, None) for i in range(2) for j in range(2)]

    def fail(*args):
        raise MemoryError

    monkeypatch.setattr(links.np, 'stack', fail)
    enabled, unchanged = links.pack(keys, grid, 5, object(), 'auto')
    assert not enabled and unchanged is grid


@pytest.mark.parametrize('batch', (1, 3))
@pytest.mark.parametrize('tile', (1, 7, 64))
def test_merged_large_products(batch, tile):
    from electrolites._local_eom_ea_cache import ladder

    rng = np.random.default_rng(23)
    c = rng.normal(size=(19, 28, 28))
    e = rng.normal(size=(19, 36, 36))
    x = rng.normal(size=(batch, 28, 36))
    y = rng.normal(size=x.shape)
    r = ladder(c, e, x, tile, np, merge=True)
    left = ladder(c.transpose(0, 2, 1), e.transpose(0, 2, 1), y, tile, np, merge=True)
    assert_allclose(r, ladder(c, e, x, tile, np), rtol=1.e-12, atol=2e-12)
    assert_allclose(np.vdot(r, y), np.vdot(x, left), rtol=1.e-12, atol=1e-10)


@pytest.mark.parametrize('spin', (None, 'alpha', 'beta'))
def test_omitted_weak_pairs(solver, source, spin):
    if spin is None:
        cls = pair
        ref = cls.from_dlpno(solver, missing='zero')
        space = ref.full_space('EA')
    else:
        cls = upair
        ref = cls.from_dlpno(_solver(source, 'qro'), missing='zero')
        space = ref.full_space(spin, sector='EA')
    p, q = [cls.Problem(ref, 'EA', mode='projected', ea_cache=m).prepare(space)
            for m in ('local', 'auto')]
    assert p.ea_cache_info.correlation_bytes > q.ea_cache_info.correlation_bytes
    x = np.random.default_rng(733).normal(size=(3, space.size))
    for left in (False, True):
        assert_allclose(p.action(space, x, left=left), q.action(space, x, left=left),
                        atol=1e-12, rtol=0.)
