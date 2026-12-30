"""Tie-breaking before Cholesky selection of a two-function PAO domain."""
import numpy as np
import pytest

from electrolites.dlpno.setup import orthogonalization_trace, pivoted_cholesky


def metrics():
    # At most a few ulps of asymmetry after forming and normalizing C.T S C.
    unit = np.finfo(float).eps
    for shift in (0., 4*unit, -4*unit):
        for sign in (1., -1.):
            off = sign*(1.-2.e-10)
            yield np.array([[1., off+shift], [off-shift, 1.+unit]])


def test_two_function_order_ignores_roundoff_but_keeps_rank_decision():
    trace = []
    token = orthogonalization_trace.set(trace)
    try:
        for metric in metrics():
            assert pivoted_cholesky(metric, 1.e-8) == [0]
            assert pivoted_cholesky(metric, 1.e-11) == [0, 1]
        # An unequal residual is still decisive on unnormalized input.
        assert pivoted_cholesky(np.diag([1.e-10, 1.]), 1.e-8) == [1]
    finally:
        orthogonalization_trace.reset(token)
    assert trace == [[2, [0], 1], [2, [0, 1], 2]]*6 + [[2, [1], 1]]


def test_two_function_order_on_padded_device_batch():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('needs a GPU')
    from electrolites.dlpno.linalg import orthonormal_domain

    mats = np.array(list(metrics()))
    n = len(mats)
    padded = np.zeros((n+1, 5, 5))
    padded[:n, :2, :2] = mats
    padded[n] = np.eye(5)
    trace = []
    token = orthogonalization_trace.set(trace)
    try:
        x, keep = orthonormal_domain(cp.asarray(padded), np.array([2]*n+[5]), 1.e-8)
    finally:
        orthogonalization_trace.reset(token)
    assert trace == [[2, [0], 1]]*n + [[5, list(range(5)), 5]]
    np.testing.assert_array_equal(cp.asnumpy(keep.sum(axis=1)), [1]*n+[5])
    assert not cp.any(x[:n, 1:])
    np.testing.assert_allclose(cp.asnumpy(cp.linalg.norm(x[:n, 0], axis=-1)), 1., atol=1.e-13)
