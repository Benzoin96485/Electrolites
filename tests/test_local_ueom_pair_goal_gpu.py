"""Projected CPU and A100 selection at common orbital frames and roots."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.local_uee_pair_external import _reference
from benchmarks.local_ueom_pair_goal import POLICY, WINDOW, _projection
from electrolites import local_uee_pair as ee, local_ueom_pair as pair
from electrolites import local_ueom_pair_goal as goal
from test_local_ee_pair_links_gpu import backend
from test_local_ueom_pair_gpu import mf, solver

__all__ = ['backend', 'mf', 'solver']


def _compare(a, b):
    errors = np.zeros(5)
    for x, y in zip(a.steps, b.steps, strict=True):
        sp, other = x.bra.space, y.bra.space
        errors = np.maximum(errors, [
            _projection(sp, other),
            np.max(abs(x.bra.lam-sp.project(other, y.bra.lam))),
            np.max(abs(x.dual-sp.project(other, y.dual))),
            np.max(abs(x.pair_shifts-y.pair_shifts)),
            abs(x.value-y.value)])
        assert_allclose(x.pair_bounds, y.pair_bounds, atol=1e-9, rtol=0.)
        assert_allclose(x.full_residual, y.full_residual, atol=1e-9, rtol=0.)
        assert x.dual_residual < 1e-10 and y.dual_residual < 1e-10
    print([x.bra.space.size for x in a.steps], 'projector, bra, dual, contributions, value',
          errors)
    assert_allclose(errors, 0., atol=1e-8, rtol=0.)


def test_ion_selection(solver, backend):
    ref = pair.from_dlpno(solver)
    options = dict(POLICY, max_steps=4, max_size=800, batch_mb=128.)
    for sector, spin in (('IP', 'alpha'), ('EA', 'beta')):
        p = pair.Problem(ref, sector, mode='projected')
        sp = ref.local_space(spin, sector=sector)
        x = p.solve_local(sp, 2, tol=1e-9, max_space=72, max_cycle=160,
                          check_full=True, window_gap=WINDOW)
        w = [0., 1.] if sector == 'IP' else [1., 0.]
        a, b = [goal.refine(ref, x, weights=w, **options, **kw) for kw in ({}, backend)]
        assert not a.warnings and not b.warnings
        assert all(z.bra.space.size <= 800 for z in b.steps)
        print(backend['backend'], sector, spin)
        _compare(a, b)


def test_equal_weights(backend):
    """Mix both root directions in the true NH doublet of spatial components."""
    ref, _, _ = _reference('nh')
    p = ee.Problem(ref, mode='projected')
    x = p.solve(p.local_space(), 6, method='dense', left=True, window_gap=WINDOW)
    m = np.eye(6)
    m[:2, :2] = [[1.5, -.8], [.1, .65]]
    y = replace(x, right=m @ x.right, left=np.linalg.solve(m.T, x.left))
    options = dict(POLICY, max_steps=5, tol=1e-11, batch_mb=128.)
    w = [1., 1., 0., 0., 0., 0.]
    a = goal.refine(ref, x, weights=w, **options)
    b = goal.refine(ref, y, weights=w, **options, **backend)
    assert any('equal weights' in msg for msg in b.warnings)
    print(backend['backend'], 'NH, first cluster')
    _compare(a, b)
