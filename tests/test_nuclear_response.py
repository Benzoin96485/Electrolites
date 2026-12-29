"""Absolute cutoffs in an unnormalized Krylov basis can truncate an orbital solve."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import _nuclear_response as nr
from electrolites._population import host


def _system(xp, n=41):
    # One occupied orbital, n virtuals and unit energy gaps. The VO
    # Jacobian has off-diagonal entries .499 and diagonal entries 1.
    c = xp.eye(n+1)
    orb = ([c[:, :1]], [c[:, 1:]], [xp.ones((n, 1))], True, 2.)
    v = xp.eye(n, k=1)*.499
    v = v + v.T
    b = xp.zeros((1, n, 1))
    b[0, 0, 0] = 1.

    def kernel(dm):
        q = xp.zeros_like(dm)
        q[:, 1:, 0] = (v @ dm[:, 1:, :1])[:, :, 0]*.5
        q[:, 0, 1:] = q[:, 1:, 0]
        return q

    return orb, b, v, kernel


def _check(xp):
    orb, b, v, kernel = _system(xp)
    u, f, residual = nr._coupled(None, orb, [b], xp, 1.e-11, 80, kernel=kernel)
    exact = np.linalg.solve(np.eye(len(v))+host(v), -host(b)[0])
    assert residual < 1.e-9
    assert_allclose(host(u[0][0]), exact, rtol=0, atol=1.e-8)
    assert_allclose(host(f[0, 0, 1:, :1]), host(v) @ exact, rtol=0, atol=1.e-8)


def test_hard_response():
    _check(np)


def test_independent_columns_and_true_residual(monkeypatch):
    orb, b, v, kernel = _system(np)
    b = np.concatenate((np.zeros_like(b), b), axis=0)
    calls = []
    solve = nr._normalized_solve

    def record(op, col, xp, tol, max_cycle):
        calls.append(col.copy())
        return solve(op, col, xp, tol, max_cycle)

    monkeypatch.setattr(nr, '_solve', lambda op, b, *args: np.zeros_like(b))
    monkeypatch.setattr(nr, '_normalized_solve', record)
    u, _, err = nr._coupled(None, orb, [b], np, 1e-11, 80, kernel=kernel)
    assert len(calls) == 1 and np.array_equal(calls[0], -b[1, :, 0])
    assert not u[0][0].any() and err < 1e-11
    with pytest.raises(RuntimeError, match='unconverged'):
        nr._coupled(None, orb, [b], np, 1e-11, 3, kernel=kernel)
    monkeypatch.setattr(nr, '_normalized_solve', lambda op, col, *args: np.zeros_like(col))
    with pytest.raises(RuntimeError, match='residual'):
        nr._coupled(None, orb, [b], np, 1e-11, 80, kernel=kernel)


def test_hard_response_device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA')
    pytest.importorskip('gpu4pyscf')
    _check(cp)
