"""Device-resident projected neutral UCCSD, Lambda and charged spin channels."""
import numpy as np
from numpy.testing import assert_allclose

from electrolites import local_uee_pair as ee, local_ueom_pair as pair
from electrolites import local_ueom_pair_dyson as dy
from test_local_ueom_pair_gpu import mf, refs, solver

__all__ = ['mf', 'refs', 'solver']


def test_device_neutral(refs):
    ref, _ = refs
    host = ee.Problem(ref, tile=19)
    gpu = ee.Problem(ref, mode='projected', tile=19, backend='gpu')
    for sp in (host.local_space(), host.full_space()):
        x = np.random.default_rng(3942).normal(size=(3, sp.size))
        for left in (False, True):
            a = host.action(sp, x, left=left)
            b = gpu.action(sp, x, left=left)
            print(ref.missing, 'EE', sp.size, left, 'max difference', np.max(abs(a-b)))
            assert_allclose(a, b, atol=2e-11, rtol=0)
        assert hasattr(gpu._op.h.c[0], '__cuda_array_interface__')
        assert hasattr(next(iter(gpu._op.ladders.values())), '__cuda_array_interface__')
    sp = host.local_space()
    control = ee.Problem(ref, mode='projected').solve(sp, 2, left=True, check_full=True)
    roots = gpu.solve(sp, 2, left=True, check_full=True)
    print(ref.missing, 'EE', roots.energies, 'max error',
          np.max(abs(roots.energies-control.energies)))
    assert_allclose(roots.energies, control.energies, atol=2e-9, rtol=0)
    assert_allclose(roots.full_residual, control.full_residual, atol=2e-8, rtol=0)
    assert roots.cache_bytes == control.cache_bytes > 0


def test_device_lambda_and_dyson(refs):
    ref, _ = refs
    options = dict(mode='projected', tol=1e-10, target=1e-7, add=2,
                   coverage=.9, max_steps=2, warm_start=True)
    a, b = (dy.refine_lambda(ref, backend=backend, **options) for backend in ('cpu', 'gpu'))
    assert len(a.steps) == len(b.steps) == 2
    for x, y in zip(a.steps, b.steps):
        assert y.cache_bytes == x.cache_bytes > 0
        assert x.space.size == y.space.size
        xp = x.space.project(y.space, y.lam)
        print(ref.missing, 'Lambda', y.space.size, 'max difference', np.max(abs(x.lam-xp)))
        assert_allclose(x.lam, xp, atol=1e-9, rtol=0)
        assert_allclose(x.full_residual, y.full_residual, atol=1e-9, rtol=0)
    for sector in ('IP', 'EA'):
        for spin in ('alpha', 'beta'):
            sp = ref.local_space(spin, sector=sector)
            results = []
            for backend, path in (('cpu', a), ('gpu', b)):
                p = pair.Problem(ref, sector, mode='projected', backend=backend)
                roots = p.solve_local(sp, 2, method='davidson', tol=1e-9)
                results.append((roots, dy.orbitals(path.steps[-1], roots)))
            (r, d), (q, g) = results
            assert_allclose(r.energies, q.energies, atol=1e-9, rtol=0)
            phase = np.sign(np.sum(r.right*q.right, axis=1))
            for name in ('charged_mo', 'ground_mo', 'charged_ao', 'ground_ao'):
                for v, w in zip(getattr(d, name), getattr(g, name)):
                    assert_allclose(v, phase[:, None]*w, atol=1e-8, rtol=0)
            print(ref.missing, 'Dyson', sector, spin, 'max error', np.max(abs(g.residue-d.residue)))
            assert_allclose(d.residue, g.residue, atol=1e-9, rtol=0)
