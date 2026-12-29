"""GPU projected Lambda and charged actions, independently checked on host."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import local_eom_pair as pair, local_eom_pair_dyson as dy
from test_local_eom_pair_gpu import mf, solver

__all__ = ['mf', 'solver']


@pytest.mark.parametrize('missing', ['zero', 'mp2'])
def test_device(solver, missing):
    ref = pair.from_dlpno(solver, missing=missing)
    host = dy.solve_lambda(ref, tile=7)
    options = dict(mode='projected', tol=1e-10, target=1e-6, add=2, coverage=.8, max_steps=2)
    a, b = (dy.refine_lambda(ref, backend=backend, **options) for backend in ('cpu', 'gpu'))
    assert len(a.steps) == len(b.steps) == 2
    assert_allclose(host.lam, b.steps[0].lam, atol=1e-9, rtol=0.)
    for x, y in zip(a.steps, b.steps):
        assert y.cache_bytes == x.cache_bytes > 0
        np.testing.assert_array_equal(x.space.domains.ranks, y.space.domains.ranks)
        # Compare operators, allowing SVD rephasings of the enlarged domains.
        xp = x.space.project(y.space, y.lam)
        assert_allclose(x.lam, xp, atol=1e-9, rtol=0.)
        assert_allclose(x.full_residual, y.full_residual, atol=1e-9, rtol=0.)
        print('Lambda', missing, x.space.size, 'max difference', np.max(abs(x.lam-xp)),
              'residuals', y.projected_residual, y.full_residual)
    for sector in ('IP', 'EA'):
        s = ref.local_space(sector)
        results = []
        for backend, path in (('cpu', a), ('gpu', b)):
            p = pair.Problem(ref, sector, mode='projected', backend=backend)
            roots = p.solve_local(s, 2, method='davidson', tol=1e-9)
            results.append((roots, dy.orbitals(path.steps[-1], roots)))
        (r, d), (q, g) = results
        assert_allclose(r.energies, q.energies, atol=1e-9, rtol=0.)
        phase = np.sign(np.sum(r.right*q.right, axis=1))
        for name in ('charged_mo', 'ground_mo', 'charged_ao', 'ground_ao'):
            assert_allclose(getattr(d, name), phase[:, None]*getattr(g, name),
                            atol=1e-8, rtol=0.)
        print('Dyson', sector, missing, 'max residue error', np.max(abs(g.residue-d.residue)))
        assert_allclose(d.residue, g.residue, atol=1e-9, rtol=0.)
