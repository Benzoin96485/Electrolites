"""MS-MR PCG must distinguish indefiniteness from numerical breakdown."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.lib import logger

from benchmarks import qd_nevpt_bloch as native
from benchmarks.msmr_caspt2_pcg import audit
from benchmarks.msmr_caspt2_transitions import _rotated, _systems, check
from electrolites.mrpt2_multistate import _MSMR, MSCASPT2


def _solve(a, b, d, steps=12, tol=1.e-11, initial=None, perturb=False):
    p = _MSMR.__new__(_MSMR)
    p._nstates = len(b)
    p.backend, p.max_cycle, p.conv_tol = 'cpu', steps, tol
    calls = 0

    def coupling(_, x):
        nonlocal calls
        calls += 1
        y = a @ x[0] - d[:, :, None]*x[0]
        if perturb and calls == 2:
            y += .1*x[0]
        return [y]

    p._sigma_coupling = coupling
    if initial is None:
        initial = np.zeros_like(b)
    x, = p._pcg_ms(None, [-b[:, :, None]], [d[:, :, None]], [initial[:, :, None]],
                   logger.new_logger(p, 0))
    return p, x[:, :, 0]


def test_indefinite_and_converged_columns():
    a = np.array([[[2., .3], [.3, 3.]], [[-.5, .25], [.25, 2.]],
                  [[-1., .3], [.3, -2.]], [[-1., -.1], [-.1, 2.]]])
    d = np.diagonal(a, axis1=1, axis2=2).copy()
    d[1] = abs(d[1])
    b = np.array([[1., .5], [2., .1], [1., 0.], [0., 0.]])
    expected = np.linalg.solve(a, b[:, :, None])[:, :, 0]
    initial = np.zeros_like(b)
    initial[0] = expected[0]
    p, x = _solve(a, b, d, steps=2, initial=initial)
    assert p.converged and p.cycles == 2
    assert (p.signed_steps > 0).tolist() == [False, True, True, False]
    assert np.array_equal(x[0], initial[0])
    assert_allclose(x, expected, atol=1.e-13, rtol=0.)
    err = np.linalg.norm(b - (a @ x[:, :, None])[:, :, 0], axis=1)
    assert_allclose(p.residual_norm, err, atol=1.e-15, rtol=0.)
    assert np.max(p.relative_residual_norm) < 1.e-11


@pytest.mark.parametrize('d, a', [
    ((1., 1.), (1., -1.)),               # null curvature
    ((1., -1.), (1., 2.)),               # null preconditioned inner product
    ((1., 1.), (1.e-17, 1.e-17)),        # near-singular operator
    ((1., 1.), (1., -1.+1.e-15)),        # curvature cancellation
    ((1., -1.+1.e-15), (1., 2.)),        # preconditioner cancellation
])
def test_near_breakdown(d, a):
    b = np.ones((1, 2))
    p, x = _solve(np.diag(a)[None], b, np.array([d]))
    assert not p.converged and p.cycles == 0
    assert_allclose(p.relative_residual_norm, 1.)
    assert_allclose(x, 0.)


def test_nonfinite_and_singular():
    b = np.ones((1, 2))
    a = np.eye(2)[None]
    for value in (0., -1.e-17):
        with pytest.raises(np.linalg.LinAlgError, match='denominator'):
            _solve(a, b, np.array([[value, 1.]]))
    for bad in (np.nan, np.inf):
        with pytest.raises(FloatingPointError, match='denominator'):
            _solve(a, b, np.array([[bad, 1.]]))
        with pytest.raises(FloatingPointError, match='right-hand'):
            _solve(a, np.array([[1., bad]]), b)
        with np.errstate(invalid='ignore'), pytest.raises(FloatingPointError, match='residual'):
            _solve(a*bad, b, b)
    for cycles, tol in [(-1, 1.e-6), (False, 1.e-4), (2, 0.), (2, np.nan)]:
        with pytest.raises(ValueError, match='max_cycle'):
            _solve(a, b, b, steps=cycles, tol=tol)


def test_true_residual_and_restarts():
    b = np.ones((1, 1))
    a = np.array([[[-2.]]])
    for k, success in enumerate((False, False, True)):
        p, x = _solve(a, b, b, steps=k, perturb=True)
        assert p.converged == success and p.cycles == k
        assert_allclose(p.residual_norm, abs(-2*x[0]-1.), atol=1.e-15, rtol=0.)
    p, again = _solve(a, b, b, steps=0, initial=x)
    assert p.converged and p.cycles == 0
    assert_allclose(again, -.5)


@pytest.mark.parametrize('fit', [False, True])
def test_dense_determinant_matrix(fit):
    """Exercise the production recurrence on a different representation."""
    mc = native.reference('beh2', native.archived('beh2'), fit)
    # Only used to fix arbitrary signs in the separate Fock diagonalization.
    ms = SimpleNamespace(mc=mc, nfrozen=0, xms=True, zeta=None,
                         u_xms=np.eye(len(mc.ci))+1.e-14)
    _, refs, _, _ = _rotated(ms)
    _, systems = _systems(refs, {})
    _, w = np.linalg.eigh(systems[0][3])
    a = np.array([w.T@h@w for h, _, _, _ in systems])
    d = np.array([np.diag(w.T@den@w) for _, _, _, den in systems])
    b = np.array([-v@w for _, v, _, _ in systems])
    p, x = _solve(a, b, d, initial=b/d)
    assert p.converged and p.cycles <= 10
    assert (p.signed_steps > 0).tolist() == [False, False, True]
    for value, (h, v, _, _) in zip(x, systems, strict=True):
        assert_allclose(w@value, np.linalg.solve(h, -v), atol=1.e-10, rtol=0.)
        assert np.linalg.norm(h@w@value+v)/np.linalg.norm(v) < p.conv_tol


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('fit', [False, True])
def test_gpu_bare_beh2(fit):
    ms, rank, _, errors = check('beh2', 'bare', fitted=fit)
    p, = ms.pts
    assert rank == 166 and errors.max() < 1.e-9, errors
    assert (p.signed_steps > 0).tolist() == [False, False, True]
    assert np.max(p.relative_residual_norm) < p.conv_tol
    data = audit(ms)
    assert data[2, 0] < -.08 and data[2, 1] > .04
    assert data[2, 2] < 220 and data[2, 3] > .01
    assert np.max(data[:, 4:]) < 2.e-10, data
    alt = MSCASPT2(ms.mc, xms=True, msmr=True, backend='gpu', conv_tol=1.e-11,
                   h_class='blocks', h_block_size=1)
    alt.kernel()
    assert alt.converged and alt.pts[0].signed_steps[2] > 0
    assert_allclose(alt.heff_raw, ms.heff_raw, atol=2.e-11, rtol=0.)
    assert_allclose(alt.pts[0].norm_ms, p.norm_ms, atol=2.e-11, rtol=0.)
