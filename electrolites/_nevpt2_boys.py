"""Stationarity checks for small inactive Boys blocks in local NEVPT2."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from ._localize import _joint_diagonalize


MAX_NEWTON = 32


@dataclass(frozen=True)
class BoysReport:
    """Consecutive correlated inactive indices and their Boys diagnostics."""

    first: int
    size: int
    mode: str
    gradient: float
    steps: int = 0
    largest_curvature: float | None = None
    zero_modes: int | None = None
    initial_gradient: float | None = None
    initial_curvature: float | None = None


def _centers(r):
    return np.diagonal(r, axis1=1, axis2=2)


def derivatives(r, *, hessian=True):
    """Derivatives of sum_i |r_ii|^2 in exponential rotation coordinates.

    A positive variable x_ij places x at (j,i) and -x at (i,j) in K.
    The derivative of exp(-K) r exp(K) is [r,K]. The symmetrized second
    derivative of the right-invariant gradient is the chart Hessian.
    """
    n = r.shape[1]
    if hessian and n > MAX_NEWTON:
        raise ValueError(f"dense Boys Hessian limited to {MAX_NEWTON} orbitals")
    i, j = np.triu_indices(n, 1)
    d = r[:, i, i] - r[:, j, j]
    o = r[:, i, j]
    gradient = 4 * np.einsum("ai,ai->i", d, o)
    if not hessian:
        return gradient, None
    m = len(i)
    h = np.empty((m, m))
    # Keep only a small tile of commutators beside the dense Hessian.
    for start in range(0, m, 32):
        sl = slice(start, start + 32)
        t = np.arange(len(i[sl]))
        k = np.zeros((len(t), n, n))
        k[t, j[sl], i[sl]] = 1
        k[t, i[sl], j[sl]] = -1
        dr = r @ k[:, None] - k[:, None] @ r
        h[:, sl] = 4 * (
            np.einsum("kai,ai->ik", dr[:, :, i, i] - dr[:, :, j, j], o)
            + np.einsum("kai,ai->ik", dr[:, :, i, j], d)
        )
    return gradient, (h + h.T) * 0.5


def _step(g, w, vectors, radius):
    """Maximize a quadratic in a Euclidean trust region.

    Use the minimum-norm solution in a redundant direction. At positive
    curvature with no linear component in the largest eigenspace, use
    that direction to reach the boundary (the trust-region hard case).
    """
    v = vectors.T @ g
    left = max(0.0, w[-1])
    gap = left - w
    tiny = 16 * np.finfo(float).eps * max(1.0, np.max(abs(w)))
    flat = gap <= tiny
    p = np.divide(v, gap, out=np.zeros_like(v), where=~flat)
    if np.linalg.norm(v[flat]) <= tiny and np.linalg.norm(p) <= radius:
        if left > 0:
            p[-1] = np.copysign(np.sqrt(max(0.0, radius**2 - p @ p)), v[-1])
        return vectors @ p
    right = left + max(tiny, np.linalg.norm(g) / radius)
    for _ in range(80):
        middle = (right + left) * 0.5
        if middle == left or middle == right:
            break
        if np.linalg.norm(v / (middle - w)) > radius:
            left = middle
        else:
            right = middle
    return vectors @ (v / (right - w))


def refine(r, first=0, *, max_cycle=60):
    """Refine a Jacobi result, preserving its entire input subspace."""
    n = r.shape[1]
    if not 2 <= n <= MAX_NEWTON:
        raise ValueError(f"Boys refinement requires 2 to {MAX_NEWTON} orbitals")
    r = np.asarray(r, dtype=float).copy()
    if r.shape != (3, n, n) or not np.isfinite(r).all():
        raise ValueError("invalid projected Boys dipoles")
    r = (r + r.transpose(0, 2, 1)) * 0.5
    diagonal = np.arange(n)
    r[:, diagonal, diagonal] -= _centers(r).mean(axis=1)[:, None]
    x = r
    total = np.eye(n)
    radius = 0.15
    scale = max(1.0, np.sum(r * r))
    noise = 32 * np.finfo(float).eps * scale
    tol = max(1e-11, noise)
    i, j = np.triu_indices(n, 1)
    for cycle in range(max_cycle + 1):
        g, h = derivatives(x)
        w, vectors = np.linalg.eigh(h)
        norm = float(np.linalg.norm(g))
        largest = float(w[-1])
        if cycle == 0:
            g0, h0 = norm, largest
        if norm <= tol and largest <= tol:
            report = BoysReport(
                first,
                n,
                "newton",
                norm,
                cycle,
                largest,
                int(np.count_nonzero(abs(w) <= tol)),
                g0,
                h0,
            )
            return total, report
        if cycle == max_cycle:
            break
        p = _step(g, w, vectors, radius)
        k = np.zeros((n, n))
        k[j, i], k[i, j] = p, -p
        candidate = total @ expm(k)
        trial = candidate.T @ r @ candidate
        a, b = _centers(x), _centers(trial)
        gain = float(np.sum((b - a) * (b + a)))
        predicted = p @ g + 0.5 * p @ h @ p
        if gain < 0.1 * predicted - noise:
            radius *= 0.25
        else:
            total, x = candidate, trial
            if gain >= 0.75 * predicted:
                radius = min(0.15, radius * 2)
    raise RuntimeError(
        f"Boys refinement failed for block [{first}, {first+n}) "
        f"after {max_cycle} steps (gradient {norm:.3e}, curvature {largest:.3e})"
    )


def localize_block(r, first, mode):
    """Keep Jacobi for large blocks. Explicit Newton requests must fit."""
    n = r.shape[1]
    if mode == "newton" and n > MAX_NEWTON:
        raise ValueError(f"explicit Boys refinement limited to {MAX_NEWTON} orbitals")
    u = _joint_diagonalize(r, 1e-11, 96, "Boys")
    x = u.T @ r @ u
    if mode == "jacobi" or n > MAX_NEWTON:
        gradient, _ = derivatives(x, hessian=False)
        return u, BoysReport(first, n, "jacobi", float(np.linalg.norm(gradient)))
    correction, report = refine(x, first)
    return u @ correction, report
