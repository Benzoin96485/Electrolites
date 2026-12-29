"""Batched two-sided projections for the packed local H equations.

Group edges of the retained pair graph by PNO ranks. Each chunk has
two strided batched matrix products. The Krylov vectors stay on the
host and the projection workspace is independent of graph size.
"""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from ._nevpt2_h_resident import resident_action


@dataclass(frozen=True)
class HProjectionPlan:
    """Storage for a batched projected H action, in bytes."""

    backend: str
    edges: int
    batches: int
    workspace_bytes: int
    overlap_bytes: int
    host_staging_bytes: int
    resident: bool = False


def _shape(r, s, channels, words):
    # Coalesce nearly equal ranks for larger batches, keeping padding
    # below a factor of two per index. Fall back to the exact dimensions
    # when a padded edge would exceed the workspace.
    padded = tuple(1 << (n - 1).bit_length() for n in (r, s))
    if channels * sum(padded) ** 2 <= words:
        return padded
    if channels * (r + s) ** 2 > words:
        raise MemoryError("insufficient h_workspace_mb for one H overlap projection")
    return r, s


def _batches(groups, channels, words):
    # S, X, S X and S X S^T, with both spin channels stacked on
    # the batch axis. Reserve at least half the budget for overlap
    # caching unless an individual edge needs more room.
    batches = []
    size = 0
    for (r, s), edges in groups.items():
        unit = channels * (r + s) ** 2
        count = max(1, words // (2 * unit))
        for i in range(0, len(edges), count):
            chunk = edges[i : i + count]
            batches.append((r, s, chunk))
            size = max(size, len(chunk) * unit)
    return batches, size


def _cache(groups, words):
    """Cache each unordered overlap only once, up to the remaining limit."""
    matrices = {}
    used = 0
    for group in groups.values():
        for _, _, u, v, _, _ in group:
            key = id(u), id(v)
            if u is v or key in matrices or used + u.shape[1] * v.shape[1] > words:
                continue
            s = u.T @ v
            matrices[key], matrices[key[::-1]] = s, s.T
            used += s.size
    return matrices, used


def _views(buffer, n, channels, r, s):
    m = n * channels
    offset = 0
    arrays = []
    for rows, cols in ((r, s), (s, s), (r, s), (r, r)):
        end = offset + m * rows * cols
        arrays.append(buffer[offset:end].reshape(m, rows, cols))
        offset = end
    return arrays


class HProjection:
    """Prepare a callable for Equation.solve and retain the plan only."""

    def __init__(self, backend, workspace_mb):
        if backend not in ("cpu", "gpu"):
            raise ValueError("h_backend must be 'cpu', 'gpu' or None")
        if (
            isinstance(workspace_mb, bool)
            or not isinstance(workspace_mb, Real)
            or not 0 < workspace_mb < np.inf
        ):
            raise ValueError("h_workspace_mb must be positive and finite")
        self.words = int(min(workspace_mb, np.iinfo(np.intp).max) * 125_000)
        self.plan = HProjectionPlan(backend, 0, 0, 0, 0, 0)

    def prepare(self, equation, sections, links, diag):
        if equation.cls != "H":
            raise ValueError("expected H pair equations")
        if not links:
            return lambda x: diag * x
        backend = self.plan.backend
        if backend == "gpu":
            resident = resident_action(equation, sections, links, diag, self.words)
            if resident is not None:
                action, total, entries, host = resident
                self.plan = HProjectionPlan(
                    backend,
                    len(links),
                    1,
                    8 * total,
                    8 * entries,
                    8 * host,
                    resident=True,
                )
                return action
        parity = equation.model.parity[:, None, None]
        channels = len(parity)
        groups = {}
        for key, other, weight, exchange in links:
            left = equation.blocks[key].domain.u
            right = equation.blocks[other].domain.u
            shape = _shape(left.shape[1], right.shape[1], channels, self.words)
            groups.setdefault(shape, []).append(
                (sections[key], sections[other], left, right, weight, exchange)
            )
        batches, size = _batches(groups, channels, self.words)
        cache, used = _cache(groups, self.words - size)
        host = np.empty(size)
        if backend == "gpu":
            import cupy as xp

            work = xp.empty(size)
        else:
            xp = np
            work = host
        self.plan = HProjectionPlan(
            backend,
            len(links),
            len(batches),
            8 * (size + used),
            8 * used,
            8 * size if work is not host else 0,
        )

        def action(x):
            y = diag * x
            for r, s, edges in batches:
                n = len(edges)
                overlap, trial, tmp, out = _views(work, n, channels, r, s)
                panel = _views(host, n, channels, r, s)
                a, b = panel[:2]
                a.fill(0.0)
                b.fill(0.0)
                for k, (_, source, u, v, weight, exchange) in enumerate(edges):
                    rows, cols = u.shape[1], v.shape[1]
                    block = slice(k * channels, (k + 1) * channels)
                    z = a[block, :rows, :cols]
                    matrix = cache.get((id(u), id(v)))
                    if u is v:
                        for item in z:
                            np.fill_diagonal(item, 1.0)
                    elif matrix is None:
                        np.matmul(u.T, v, out=z[0])
                        z[1:] = z[0]
                    else:
                        z[:] = matrix
                    rhs = x[source].reshape(channels, cols, cols)
                    t = b[block, :cols, :cols]
                    np.multiply(rhs, weight, out=t)
                    if exchange:
                        t *= parity
                if work is not host:
                    end = a.size + b.size
                    work[:end].set(host[:end])
                xp.matmul(overlap, trial, out=tmp)
                xp.matmul(tmp, overlap.swapaxes(1, 2), out=out)
                if work is not host:
                    out.get(out=panel[3])
                for k, (target, _, u, _, _, _) in enumerate(edges):
                    rows = u.shape[1]
                    block = slice(k * channels, (k + 1) * channels)
                    y[target].reshape(channels, rows, rows)[:] += panel[3][
                        block, :rows, :rows
                    ]
            return y

        return action
