"""Device singlet solves with host-side external Lambda corrections."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import local_eom_pair as pair, local_eom_pair_dyson as dy
from electrolites import local_eom_pair_response as response
from test_local_eom_pair_gpu import mf, solver

__all__ = ['mf', 'solver']


@pytest.mark.parametrize('missing', ['mp2', 'zero'])
def test_device(solver, missing):
    ref = pair.from_dlpno(solver, missing=missing)
    roots = [pair.Problem(ref, sec, mode='projected', backend='gpu').solve_local(
        ref.local_space(sec), 2, method='davidson', tol=1e-9) for sec in ('IP', 'EA')]
    paths, answers = [], []
    for backend in ('cpu', 'gpu'):
        settings = dict(mode='projected', backend=backend, tol=1e-10)
        path = dy.refine_lambda(ref, weight='amplitude', warm_start=True,
                                target=1e-6, coverage=.9, max_steps=2, add=2, **settings)
        paths.append(path)
        answers.append(response.solve(ref, *roots, space=path.steps[-1].space, **settings))
    for a, b in zip(*(p.steps for p in paths)):
        np.testing.assert_array_equal(a.space.domains.ranks, b.space.domains.ranks)
        assert_allclose(a.lam, a.space.project(b.space, b.lam), atol=1e-9, rtol=0.)
        assert_allclose(a.full_residual, b.full_residual, atol=1e-9, rtol=0.)
    a, b = answers
    assert a.response_residual < 1e-10 and b.response_residual < 1e-10
    assert a.cache_bytes == b.cache_bytes > 0
    assert_allclose(a.minimum_gap, b.minimum_gap, atol=1e-10)
    for h, d in zip(a.shifts, b.shifts):
        print('response', missing, d.sector, b.bra.space.size, 'max residue shift error',
              np.max(abs(h.residue_shift-d.residue_shift)), 'residual', b.response_residual)
        for prop in ('external_mo', 'induced_mo', 'residue_shift'):
            assert_allclose(getattr(h, prop), getattr(d, prop), atol=1e-9, rtol=0.)
