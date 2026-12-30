"""Separate RHF singles and diagonal doubles spaces in an orthonormal union.

The ordinary kernels store a common basis on an ii block. Embed both
spaces isometrically and project the residuals *and* preconditioned
updates. Off-diagonal pairs need no extra storage or work.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Spaces:
    """Orthogonal projectors in each recanonicalized diagonal block."""

    singles: dict
    doubles: dict
    singles_ranks: tuple
    doubles_ranks: tuple
    singles_traces: tuple

    def project(self, singles, doubles):
        for i, projector in self.singles.items():
            singles[i] = projector @ singles[i]
        for p, projector in self.doubles.items():
            doubles[p] = projector @ doubles[p] @ projector


def _union(d, s, eps):
    """Embed two orthonormal frames in the same parent PAO coordinates."""
    if not (np.allclose(d.T @ d, np.eye(d.shape[1]), rtol=0., atol=2.e-7)
            and np.allclose(s.T @ s, np.eye(s.shape[1]), rtol=0., atol=2.e-7)):
        raise ValueError('Inconsistent diagonal PAO frame')
    # Preserve the entire doubles space, even at a small principal angle.
    # Use a second projection to avoid counting a shared vector twice.
    q = np.linalg.qr(d, mode='reduced')[0]
    residual = s-q @ (q.T @ s)
    residual -= q @ (q.T @ residual)
    v, w, _ = np.linalg.svd(residual, full_matrices=False)
    # Below this angle the defect in an overlap singular value is less
    # than roundoff. Inverting that direction creates spurious union vectors.
    keep = np.count_nonzero(w > np.sqrt(np.finfo(w.dtype).eps))
    if keep > len(eps)-q.shape[1]:
        raise ValueError('Invalid diagonal PNO union rank')
    union = np.column_stack((q, v[:, :keep]))
    union = np.linalg.qr(union, mode='reduced')[0]
    energies, rotation = np.linalg.eigh((union.T*eps) @ union)
    basis = union @ rotation
    qd = basis.T @ d
    qs = basis.T @ s
    if (np.linalg.norm(basis @ qd - d) > 1.e-7
            or np.linalg.norm(basis @ qs - s) > 1.e-7):
        raise ValueError('Diagonal PNO union lost a retained direction')
    return basis, energies, qd, qs


def _projector(frame):
    # Thin QR removes metric roundoff without changing the span.
    q = np.linalg.qr(frame, mode='reduced')[0]
    return q @ q.T


def build(solver):
    """Install union frames after doubles truncation and before CC integrals.

    Only diagonal PAO blocks are revisited. No additional density response
    is assumed for the semicanonical singles calculation.
    """
    plan = solver.fragment_plan
    singles, doubles = {}, {}
    ranks = tuple(x.shape[1] for x in solver.X)
    sing_ranks, traces = [], []
    for i in range(solver.n):
        p = solver.pl.ij[i, i]
        opt = plan.pair_options[p]
        x, eps, k, t = solver._K_pao(p)
        # Eq. (23) for the diagonal, with t = t^T.
        density = t @ t.T + t.T @ t
        w, v = np.linalg.eigh(density)
        cut = solver.cc_singles_scale * opt['T_CUT_PNO']
        if i < solver.ncore_scale:
            cut *= opt['T_CUT_PNO_CORE_SCALE']
        n = max(1, int(np.count_nonzero(w >= cut))) if cut else len(w)
        while n < len(w) and w[-n]-w[-n-1] <= 1.e-9*abs(w[-n]):
            n += 1
        sing_ranks.append(n)
        traces.append(float(w[-n:].sum()/w.sum()) if w.sum() > 0 else 1.)
        if n == ranks[p] == len(eps):
            continue
        pao = solver.pao[p]
        metric = solver.orb.S_pao[np.ix_(pao, pao)]
        d = x.T @ metric @ solver.X[p]
        basis, e, qd, qs = _union(d, v[:, -n:], eps)
        if n < len(e):
            singles[i] = _projector(qs)
        if ranks[p] < len(e):
            doubles[p] = _projector(qd)
        # K and the orbital energy operator must span the union. Embed
        # the existing T2 isometrically. Its truncation energy was already
        # counted in the original (narrower) space.
        solver._store_pair(p, x @ basis, e, basis.T @ k @ basis, qd @ solver.T[p] @ qd.T)
    solver._S = {}
    return Spaces(singles, doubles, tuple(sing_ranks), ranks, tuple(traces))


class DeviceSpaces:
    """Batched projectors on just the occupied diagonal entries."""

    def __init__(self, spaces, l1, l2, xp):
        def batches(projectors, layout):
            grouped = {}
            for i, projector in projectors.items():
                g, s = layout.group[i], layout.slot[i]
                grouped.setdefault(g, []).append((s, projector))
            for g, items in grouped.items():
                m = layout.shapes[g][0]
                b = np.zeros((len(items), m, m))
                for a, (_, p) in enumerate(items):
                    b[a, :len(p), :len(p)] = p
                yield g, xp.asarray([s for s, _ in items]), xp.asarray(b)

        self.singles = list(batches(spaces.singles, l1))
        self.doubles = list(batches(spaces.doubles, l2))

    def project(self, singles, doubles):
        for g, idx, p in self.singles:
            singles.data[g][idx] = p @ singles.data[g][idx]
        for g, idx, p in self.doubles:
            doubles.data[g][idx] = p @ doubles.data[g][idx] @ p
