"""Repeated neutral GPU EE contractions, graph budget and lifetime."""
import gc
from types import SimpleNamespace
import weakref

import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import local_ee_pair as ree, local_eom_pair as rp
from electrolites import local_uee_pair as uee, local_ueom_pair as up
from electrolites import local_eom_pair_dyson as rd, local_ueom_pair_dyson as ud
from test_local_eom_pair import solver, water
from test_local_ueom_pair import _mf, _solver, NH2

__all__ = ['solver', 'water']


@pytest.fixture(scope='module')
def torch():
    module = pytest.importorskip('torch')
    if not module.cuda.is_available() or not module.version.cuda:
        pytest.skip('a CUDA-enabled PyTorch installation is required')
    return module


@pytest.fixture(scope='module')
def systems(torch, solver):
    u = up.from_dlpno(_solver(_mf(NH2, '6-31g'), 'qro'))
    r = rp.from_dlpno(solver)
    for ref in (u, r):
        assert not ref.strong.all() and ref.missing == 'mp2'
    return {'uhf': (uee, u, {}), 'singlet': (ree, r, {}),
            'triplet': (ree, r, dict(triplet=True))}


@pytest.mark.parametrize('kind', ['uhf', 'singlet', 'triplet'])
def test_repeated_rows_and_release(systems, kind, torch):
    mod, ref, options = systems[kind]
    p = mod.Problem(ref, mode='projected', backend='torch', graph_mb=768., **options)
    host = mod.Problem(ref, mode='projected', **options)
    sp = p.local_space()
    p.prepare(sp)
    assert p.graph_info.eager == p.graph_info.replays == 0
    rng = np.random.default_rng(343)
    errors = []
    for n, left in [(2, False), (2, True), (5, True), (2, False), (1, True)]:
        for repeat in range(3):
            x = rng.normal(size=(n, sp.size))
            if repeat == 1:
                x = x[:, ::-1]
            if repeat == 2:
                x[:] = 0.
            if n == 1 and repeat == 1:
                x = x.copy()[::-1]  # contiguous flag with a negative stride
            elif n == 1:
                x = x[0]
            elif repeat == 2:
                x.flags.writeable = False
            a = host.action(sp, x, left=left)
            b = p.action(sp, x, left=left)
            errors.append(np.max(abs(a-b)))
            assert_allclose(a, b, atol=1e-10, rtol=0.)
    stats = p.graph_info
    assert stats.shapes == ((1, True), (2, False), (2, True), (5, True))
    assert stats.eager == 4 and stats.replays == 11 and not stats.fallback
    assert 0 < stats.retained_bytes <= stats.limit_bytes
    print(kind, 'max replay error', max(errors), stats)
    tensors = [weakref.ref(t) for slot in p._op.slots.values()
               for t in (slot.source, slot.image)]
    held = torch.cuda.memory_allocated()
    p.clear_graphs()
    gc.collect()
    assert not any(ref() is not None for ref in tensors)
    assert torch.cuda.memory_allocated() < held
    assert not p.graph_info.shapes and p.cache_bytes > 0
    x = rng.normal(size=sp.size)
    assert_allclose(p.action(sp, x), host.action(sp, x), atol=1e-10, rtol=0.)
    assert p.graph_info.shapes
    p.prepare(p.local_space())
    assert not p.graph_info.shapes
    p.clear_cache()
    assert p.graph_info is None and p.cache_bytes == 0


@pytest.mark.parametrize('limit', [0., 1e-6, .1])
def test_budget(systems, limit):
    mod, ref, _ = systems['uhf']
    p = mod.Problem(ref, mode='projected', backend='torch', graph_mb=limit)
    x = np.ones(p.local_space().size)
    sp = p.local_space()
    control = mod.Problem(ref).action(sp, x)
    for scale in (1., 3.):
        assert_allclose(p.action(sp, x*scale), control*scale, atol=1e-10, rtol=0.)
    assert p.graph_info.eager == 2 and p.graph_info.retained_bytes == 0
    assert p.graph_info.fallback == (((1, False),) if limit else ())


@pytest.mark.parametrize('phase', ['capture', 'replay', 'mismatch'])
def test_failure_keeps_correct_action(systems, torch, phase, monkeypatch):
    mod, ref, _ = systems['singlet']
    p = mod.Problem(ref, mode='projected', backend='torch', graph_mb=256.)
    sp = p.local_space()
    x = np.random.default_rng(1187).normal(size=sp.size)
    target = mod.Problem(ref).action(sp, x)
    p.prepare(sp)

    def failure(*args):
        raise torch.cuda.OutOfMemoryError('test graph allocation failure')

    if phase == 'replay':
        p.action(sp, x)
        p._op.slots[(1, False)].graph = SimpleNamespace(replay=failure)
    else:
        op = p._op.op
        original = op._contract

        def fail_inside(x, left):
            y = original(x, left)
            if torch.cuda.is_current_stream_capturing():
                if phase == 'capture':
                    failure()
                y *= 0.
            return y

        monkeypatch.setattr(op, '_contract', fail_inside)
    with pytest.warns(RuntimeWarning, match='eager GPU actions'):
        assert_allclose(p.action(sp, 2*x), 2*target, atol=1e-10, rtol=0.)
    assert_allclose(p.action(sp, 3*x), 3*target, atol=1e-10, rtol=0.)
    assert p.graph_info.fallback == ((1, False),)
    assert p.graph_info.retained_bytes == 0


@pytest.mark.parametrize('kind', ['uhf', 'singlet', 'triplet'])
def test_davidson_and_bra(systems, kind):
    mod, ref, options = systems[kind]
    host = mod.Problem(ref, mode='projected', **options)
    p = mod.Problem(ref, mode='projected', backend='torch', graph_mb=768., **options)
    sp = p.local_space()
    opts = dict(left=True, tol=1e-9, check_full=True,
                properties=False if kind == 'triplet' else 'fixed_t')
    a, b = (op.solve(sp, 2, **opts) for op in (host, p))
    print(kind, 'energy', max(abs(a.energies-b.energies)), p.graph_info)
    assert_allclose(a.energies, b.energies, atol=1e-9, rtol=0.)
    assert_allclose(a.full_residual, b.full_residual, atol=1e-8, rtol=0.)
    assert p.graph_info.replays > 2
    if kind != 'triplet':
        assert_allclose(a.absorption.f, b.absorption.f, atol=1e-8, rtol=0.)
        assert_allclose(a.absorption.lam, b.absorption.lam, atol=1e-8, rtol=0.)
        dy = ud if kind == 'uhf' else rd
        left = dy.solve_lambda(ref, mode='projected')
        right = dy.solve_lambda(ref, mode='projected', backend='torch', graph_mb=256.)
        assert_allclose(left.lam, right.lam, atol=1e-9, rtol=0.)
