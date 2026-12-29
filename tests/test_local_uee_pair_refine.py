"""Preserve degenerate singular modes at a UHF EE or Lambda selection cut."""
import numpy as np
import pytest

from electrolites._local_uee_pair_refine import Select
from electrolites._local_uee_pair_space import Space


@pytest.mark.parametrize('eps', [0., 3e-15, -3e-15])
def test_omitted_rectangular_lambda_block(eps):
    key = 0, 1, 0, 0
    frames = {key: (np.empty((3, 0)), np.empty((4, 0)))}
    sp = Space((np.eye(1), np.eye(1)), (3, 4), frames)
    error = np.zeros((1, 3, 4))
    np.fill_diagonal(error[0], [3., 1., .23])
    select = Select(sp, 2, .92)
    select.observe(sp.pairs[0], [error])
    # Make either leg the larger at the threshold, as in two BLAS reductions.
    w, pair, counts = select.candidates[-1]
    select.candidates[-1] = w*(1+eps), pair, counts
    q, r = select.finish().frames[key]
    assert (q.shape[1], r.shape[1]) == (2, 2)
    projected = q @ (q.T @ error[0] @ r) @ r.T
    np.testing.assert_allclose(np.linalg.norm(error[0]-projected), .23, atol=1e-14, rtol=0.)


def test_separate_masses_and_cap():
    key = 0, 1, 0, 0
    frames = {key: (np.empty((3, 0)), np.empty((4, 0)))}
    sp = Space((np.eye(1), np.eye(1)), (3, 4), frames)
    error = np.zeros((2, 3, 4))
    error[0, 0, 0] = 3.
    error[0, 1, 1] = 1.
    error[1, 1, 2] = .8
    for add, expected in [(1, (1, 1)), (2, (2, 1))]:
        select = Select(sp, add, .92)
        select.observe(sp.pairs[0], [error])
        q, r = select.finish().frames[key]
        assert (q.shape[1], r.shape[1]) == expected


def test_nh2_weak_pair_lambda_cutoff():
    from electrolites import local_ueom_pair as pair, local_ueom_pair_dyson as dy
    from test_local_ueom_pair import NH2, _mf, _solver

    ref = pair.from_dlpno(_solver(_mf(NH2, '6-31g'), 'qro'), missing='mp2')
    old, new = dy.refine_lambda(ref, target=1e-7, add=2, coverage=.9, max_steps=2,
                                mode='projected', tol=1e-10, warm_start=True).steps
    key = 0, 1, 3, 0
    assert old.space.size == 655 and new.space.size == 664
    q, r = new.space.frames[key]
    assert q.shape[1] == r.shape[1] == 2
    print('both legs', new.cache_bytes, new.full_residual)
    for m, n in ((1, 2), (2, 1)):
        frames = new.space.frames.copy()
        frames[key] = q[:, :m], r[:, :n]
        partial = Space(new.space.occupied, new.space.nvir, frames)
        bra = dy.solve_lambda(ref, partial, mode='projected', tol=1e-10)
        print(m, n, bra.cache_bytes, bra.full_residual)
        assert partial.size == 662
        assert new.full_residual < bra.full_residual
