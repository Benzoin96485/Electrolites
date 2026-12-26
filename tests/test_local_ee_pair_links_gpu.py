"""GPU checks of the batched projected neutral link contractions."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from test_local_ee_pair_links import KINDS, _payload, solver, systems, water

__all__ = ['solver', 'systems', 'water']


@pytest.fixture(scope='module', params=['gpu', 'torch'])
def backend(request):
    if request.param == 'torch':
        torch = pytest.importorskip('torch')
        if not torch.cuda.is_available() or not torch.version.cuda:
            pytest.skip('a CUDA build of torch is required')
        return dict(backend='torch', graph_mb=768.)
    cp = pytest.importorskip('cupy')
    try:
        n = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        n = 0
    if not n:
        pytest.skip('a CUDA device is required')
    return dict(backend='gpu')


@pytest.mark.parametrize('kind', KINDS)
def test_local_and_full(systems, kind, backend):
    mod, ref, opt = systems[kind]
    cpu = mod.Problem(ref, mode='projected', **opt)
    p = mod.Problem(ref, mode='projected', batch_mb=300., **backend, **opt)
    for sp in (p.local_space(), p.full_space()):
        p.prepare(sp)
        op = p._op.op if p.graph_info else p._op
        assert _payload(op.batch) == p.batch_info.retained_bytes > 0
        z = op.batch.grids[0].coef[0]
        if backend['backend'] == 'torch':
            assert z.is_cuda and p.graph_info.eager == 0
        else:
            assert hasattr(z, '__cuda_array_interface__')
        rng = np.random.default_rng(326)
        errors = []
        for left in (False, True):
            for _ in range(2):
                x = rng.normal(size=(3, sp.size))
                a = p.action(sp, x, left=left)
                b = cpu.action(sp, x, left=left)
                errors.append(np.max(abs(a-b)))
                assert_allclose(a, b, atol=1e-10, rtol=0.)
        print(kind, backend, sp.size, max(errors), p.batch_info, p.graph_info)
        if p.graph_info:
            assert p.graph_info.eager == p.graph_info.replays == 2
        assert p.batch_info.failures == 0
    p.clear_cache()
    assert p.batch_info is p.graph_info is None


def test_split_fallback_and_oom(systems, backend, monkeypatch):
    mod, ref, opt = systems['uhf']
    cpu = mod.Problem(ref, mode='projected', **opt)
    sp = cpu.local_space()
    z = mod.Problem(ref, mode='projected', batch_mb=128., **opt).prepare(sp).batch_info
    x = np.random.default_rng(22).normal(size=(5, sp.size))
    expected = cpu.action(sp, x, left=True)
    for n in (0, 2):
        budget = (z.retained_bytes+n*z.work_bytes_per_row+1.)/1e6
        p = mod.Problem(ref, mode='projected', batch_mb=budget, **backend, **opt)
        for scale in (1., -2.):
            y = p.action(sp, x*scale, left=True)
            assert_allclose(y, expected*scale, atol=1e-10, rtol=0.)
        assert p.batch_info.max_rows == n
        if p.graph_info:
            assert p.graph_info.replays == 1
    op = p._op.op if p.graph_info else p._op
    if p.graph_info:
        import torch
        oom = torch.cuda.OutOfMemoryError('graph link allocation')
    else:
        import cupy
        oom = cupy.cuda.memory.OutOfMemoryError(1024, 1024, 1024)

    def failure(*args):
        raise oom

    monkeypatch.setattr(op.batch.grids[-1], 'reduce', failure)
    assert_allclose(p.action(sp, x[0], left=True), expected[0], atol=1e-10, rtol=0.)
    assert p.batch_info.failures == 1 and p.batch_info.max_rows == 0
    # The previous five-row capture still owns its immutable packed links.
    assert_allclose(p.action(sp, 2*x, left=True), 2*expected, atol=1e-10, rtol=0.)
    if p.graph_info:
        assert p.graph_info.replays == 2


@pytest.mark.parametrize('kind', KINDS)
def test_solve_and_strengths(systems, kind, backend):
    mod, ref, opt = systems[kind]
    cpu = mod.Problem(ref, mode='projected', **opt)
    gpu = mod.Problem(ref, mode='projected', batch_mb=128., **backend, **opt)
    sp = gpu.local_space()
    opts = dict(left=True, tol=1e-9, check_full=True,
                properties=False if kind == 'triplet' else 'fixed_t')
    a, b = (op.solve(sp, 2, **opts) for op in (cpu, gpu))
    print(kind, backend, 'max energy error', np.max(abs(a.energies-b.energies)), gpu.graph_info)
    assert_allclose(a.energies, b.energies, atol=1e-9, rtol=0.)
    assert_allclose(a.full_residual, b.full_residual, atol=1e-8, rtol=0.)
    if kind != 'triplet':
        assert_allclose(a.absorption.f, b.absorption.f, atol=1e-8, rtol=0.)
        assert_allclose(a.absorption.lam, b.absorption.lam, atol=1e-9, rtol=0.)
    if gpu.graph_info:
        assert gpu.graph_info.replays and not gpu.graph_info.fallback
