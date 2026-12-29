"""Tiled spin-adapted RI contraction of semicanonical NEVPT2 class H.

The input is a host view of B[i,a,P] in the reference metric. Transfer
two panels at a time, even if the auxiliary axis needs its own tiling.
The same contraction is usable without CUDA.
"""

from dataclasses import dataclass
from math import isqrt
from numbers import Real

import numpy as np

from ._nevpt2_denominators import DyallDenominatorError, validate_shift


@dataclass(frozen=True)
class HPlan:
    """Explicit FP64 work arrays for the H contraction, excluding the input."""

    backend: str
    holes: int
    virtuals: int
    auxiliary: int
    tiles: int
    workspace_bytes: int
    host_staging_bytes: int


def _elements(q, p):
    # Two q-by-p panels, six q-by-q matrices, two gap vectors and scalars.
    return 2 * q * p + 6 * q * q + 2 * q + 16


def plan_h(nc, nv, naux, backend, workspace_mb):
    if backend not in ("cpu", "gpu"):
        raise ValueError("h_backend must be 'cpu', 'gpu' or None")
    if (
        isinstance(workspace_mb, bool)
        or not isinstance(workspace_mb, Real)
        or not 0 < workspace_mb < np.inf
    ):
        raise ValueError("h_workspace_mb must be positive and finite")
    if not nc or not nv:
        return HPlan(backend, 0, 0, 0, 0, 0, 0)
    if naux < 1:
        raise ValueError("expected nonempty RI factors")
    full = _elements(nc * nv, naux)
    available = full if workspace_mb >= full / 125_000 else int(workspace_mb * 125_000)
    if available < _elements(1, 1):
        raise MemoryError("insufficient h_workspace_mb for one RI matrix element")
    # Keep the auxiliary dimension intact where possible. When even a
    # small GEMM would be too large, stream it in partial sums too.
    base = min(nc * nv, 32, max(1, isqrt((available - 16) // 12)))
    p = min(naux, (available - _elements(base, 0)) // (2 * base))
    lo, hi = base, nc * nv
    while lo < hi:
        q = (lo + hi + 1) // 2
        if _elements(q, p) <= available:
            lo = q
        else:
            hi = q - 1
    # Favor full virtual panels to reuse the exchange transpose.
    h = min(nc, max(1, lo // nv))
    v = min(nv, lo // h)
    q = h * v

    def pairs(n, block):
        count = (n + block - 1) // block
        return count * (count + 1) // 2

    return HPlan(
        backend,
        h,
        v,
        p,
        pairs(nc, h) * pairs(nv, v),
        8 * _elements(q, p),
        8 * q * p if backend == "gpu" else 0,
    )


def _pairs(n, block):
    for i in range(0, n, block):
        for j in range(i, n, block):
            yield slice(i, min(i + block, n)), slice(j, min(j + block, n))


def _view(x, shape):
    size = 1
    for n in shape:
        size *= n
    return x[:size].reshape(shape)


def contract_h(
    factors,
    core,
    virtual,
    plan,
    *,
    imag_shift=0.0,
    allow_negative=False,
    return_projected=False,
    root=None,
):
    """H energy, squared norm, squared scaled residual and optional projection."""
    validate_shift(imag_shift)
    nc, nv, naux = factors.shape
    if (nc, nv) != (len(core), len(virtual)) or factors.dtype != np.float64:
        raise ValueError("expected real FP64 B[i,a,P] in semicanonical order")
    if not nc or not nv:
        return (0.0,) * (4 if return_projected else 3)
    gap = np.min(virtual) - np.max(core)
    if not np.isfinite([gap, np.max(virtual), np.min(core)]).all():
        raise ArithmeticError("nonfinite class H gap")
    if gap <= 0 and not (imag_shift or allow_negative):
        i, a = int(np.argmax(core)), int(np.argmin(virtual))
        raise DyallDenominatorError("H", (i, i), 0, (a, a), 2 * gap, root)
    if plan.backend == "gpu":
        import cupy as xp
    else:
        xp = np
    q, p = plan.holes * plan.virtuals, plan.auxiliary
    left, right = (xp.empty(q * p) for _ in range(2))
    raw, exchange, den, spin, trial, work = (xp.empty(q * q) for _ in range(6))
    gap1, gap2 = xp.empty(q), xp.empty(q)
    totals = xp.zeros(4)
    staging = np.empty(q * p) if xp is not np else None
    loaded = None

    def copy(buffer, host):
        target = _view(buffer, host.shape)
        if xp is np:
            np.copyto(target, host)
        else:
            panel = _view(staging, host.shape)
            np.copyto(panel, host)
            # Synchronous host staging, reused by the next transfer.
            target.set(panel)
        return target

    def coulomb(i, a, j, b, target):
        nonlocal loaded
        same = i == j and a == b
        dims = (i.stop - i.start, a.stop - a.start, j.stop - j.start, b.stop - b.start)
        matrix = (dims[0] * dims[1], dims[2] * dims[3])
        result = _view(target, matrix)
        for start in range(0, naux, p):
            k = slice(start, min(start + p, naux))
            # In particular, reuse the left panel for all subsequent
            # right holes if neither of the other two axes was split.
            if (i, a, k) != loaded:
                copy(left, factors[i, a, k])
                loaded = (i, a, k)
            x = _view(left, (matrix[0], k.stop - k.start))
            y = x if same else copy(right, factors[j, b, k]).reshape(matrix[1], -1)
            if start:
                partial = _view(work, matrix)
                xp.matmul(x, y.T, out=partial)
                result += partial
            else:
                xp.matmul(x, y.T, out=result)
        return result.reshape(dims)

    for i, j in _pairs(nc, plan.holes):
        for a, b in _pairs(nv, plan.virtuals):
            k = coulomb(i, a, j, b, raw)
            if a == b:
                kt = k.transpose(0, 3, 2, 1)
            elif i == j:
                kt = k.transpose(2, 1, 0, 3)
            else:
                kt = coulomb(i, b, j, a, exchange).transpose(0, 3, 2, 1)
            x = copy(gap1, virtual[a][None, :] - core[i, None])
            y = copy(gap2, virtual[b][None, :] - core[j, None])
            d = _view(den, k.shape)
            xp.add(x[:, :, None, None], y[None, None, :, :], out=d)
            # In the ordered spin sum, (K+K')/2 and sqrt(3)(K-K')/2
            # are the two normalized channels. Their squares are invariant
            # under either free swap, so a whole off-diagonal tile counts
            # twice on each distinct axis. Diagonal tiles contain all orders.
            weight = (1 if i == j else 2) * (1 if a == b else 2)
            source = _view(spin, k.shape)
            t, r = _view(trial, k.shape), _view(work, k.shape)
            if gap <= 0 and not imag_shift:
                xp.abs(d, out=r)
                if float(r.min()) == 0.0:
                    di, da, dj, db = np.unravel_index(int(r.argmin()), r.shape)
                    raise DyallDenominatorError(
                        "H",
                        (i.start + di, j.start + dj),
                        0,
                        (a.start + da, b.start + db),
                        0.0,
                        root,
                    )
            for operation, factor in ((xp.add, 0.5), (xp.subtract, 0.5 * np.sqrt(3.0))):
                operation(k, kt, out=source)
                source *= factor
                if imag_shift:
                    # Reuse the diagonal for the scaled source and
                    # restore it for the Hylleraas energy. No extra tile.
                    xp.hypot(d, imag_shift, out=r)
                    xp.divide(d, r, out=d)
                    d *= source
                    xp.divide(d, r, out=t)
                    r *= t
                    r -= d
                else:
                    xp.divide(source, d, out=t)
                    xp.multiply(t, d, out=r)
                    r -= source
                projected = -weight * xp.dot(t.ravel(), source.ravel())
                totals[1] += weight * xp.dot(t.ravel(), t.ravel())
                totals[2] += weight * xp.dot(r.ravel(), r.ravel())
                if imag_shift:
                    xp.add(x[:, :, None, None], y[None, None, :, :], out=d)
                    xp.multiply(d, t, out=r)
                    totals[0] += 2 * projected + weight * xp.dot(t.ravel(), r.ravel())
                    totals[3] += projected
                else:
                    totals[0] += projected
    values = totals if xp is np else xp.asnumpy(totals)
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite tiled class H result")
    if not imag_shift:
        values[3] = values[0]
    return tuple(map(float, values if return_projected else values[:3]))
