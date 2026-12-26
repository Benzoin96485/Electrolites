"""Direct dipole estimates on separate PAO domains for local FIC-NEVPT2.

The estimates omit exchange. On retained pairs the solver includes
exchange and rotates both virtual labels into the pair's PAO union.
"""

import numpy as np


class AttachmentScreen:
    """Exchange-resolved test of the positive dipole input in class B.

    For distinct holes each order has unit weight. Combine the two
    permutations of the active indices before taking absolute values.
    Their relative sign is fixed by exchange parity, even when active
    orbitals or degenerate Koopmans roots change phase.
    """

    def __init__(self, model, n):
        self.blocks = []
        for sign in (1, -1):
            rows = model.parity == sign
            if not np.any(rows):
                continue
            i, j = np.triu_indices(n, 0 if sign == 1 else 1)
            scale = np.where(i == j, 0.5, np.sqrt(0.5))
            p = model.project[rows].reshape(-1, n, n)
            project = (p[:, i, j] + sign * p[:, j, i]) * scale
            self.blocks.append((sign, rows, i, j, scale, project))

    def bound(self, diagonal, upper):
        """Bound the positive-input SC quotient for any orbital phases.

        Antisymmetric projection can cancel a positive input completely.
        This bound does not cover the oriented dipoles, whose actual
        energy must be checked separately.
        """
        energy = 0.0
        for sign, rows, i, j, scale, project in self.blocks:
            trial = abs(upper[i, j] + sign * upper[j, i]) * scale
            gram = project.T @ (project / diagonal[rows, None])
            energy += float(trial @ abs(gram) @ trial)
        return energy


def direct_removal_bound(project, diagonal, upper):
    """Upper bound on one ordered E key within the direct dipole model.

    The SC energy magnitude (x.x)^2 / (x.D.x) is bounded by x.D^-1.x.
    With x = P k and |k| <= u, this in turn is bounded by
    u.T |P.T D^-1 P| u. Taking the absolute value after summing over
    roots preserves the cancellations fixed by the active-space metric.
    This also removes arbitrary orbital phases and rotations among roots
    sharing a denominator from the screening test.
    """
    energy = 0.0
    for start in range(0, upper.shape[1], 64):
        sl = slice(start, start + 64)
        u = upper[:, sl]
        gram = project.T @ (project[None, :, :] / diagonal[:, sl].T[:, :, None])
        energy += float(np.einsum("ta,atu,ua->", u, abs(gram), u))
    return energy


def angular_removal_bound(project, diagonal, left, right, distance):
    """Bound the oriented direct E energy for one ordered pair.

    left[:, a] and right[:, t] are the transition dipoles of i and j.
    For x = P right.T T left[:, a] / R^3, the dipole tensor T has
    spectral norm 2. Hence x.T D^-1 x is bounded by the largest
    eigenvalue of (P right.T).T D^-1 (P right.T), times 4 |left|^2/R^6.
    The SC estimate is no larger for positive D. The angular form
    retains the signs and geometry of all active transition dipoles.
    """
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("angular E bound needs a positive separation")
    if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
        raise ValueError("angular E bound needs positive finite denominators")
    moments = project @ right.T
    scale = 4.0 / distance**6
    energy = 0.0
    for start in range(0, left.shape[1], 64):
        sl = slice(start, start + 64)
        gram = moments.T @ (moments[None, :, :] / diagonal[:, sl].T[:, :, None])
        peak = np.linalg.eigvalsh(gram)[:, -1]
        energy += float(peak @ (left[:, sl] ** 2).sum(axis=0))
    return scale * energy


def inactive_pair(dipoles, fc, i, j, left, right, cutoff):
    """Packed H pair, counting both orders of the distinct occupied labels."""
    p, x = left
    q, y = right
    estimate = dipoles.estimate(i, j, x, y)
    if estimate is None:
        return None
    d = p.eps[:, None] + q.eps - fc[i, i] - fc[j, j]
    if np.any(d <= 0):
        return None
    upper, oriented = estimate
    if 4 * np.sum(upper**2 / d) >= cutoff:
        return None
    return -4 * float(np.sum(oriented**2 / d))


def removal_pair(dipoles, i, left, right, groups, cutoff):
    """Strongly contracted G estimate for one inactive hole, all removal roots."""
    if not groups:
        return None
    p, x = left
    q, y = right
    n = y.shape[1]
    dr = dipoles.centres[i] - dipoles.active_centres
    distances = np.linalg.norm(dr, axis=1)
    if np.min(distances) < 1e-10:
        return None
    # Each pair of exchange channels has a 1/sqrt(2!) normalization.
    # Retaining only the direct numerator needs both equivalent copies.
    project = np.sqrt(2.0) * np.vstack([g.model.project[:, :n] for g in groups])
    shifts = np.hstack([g.model.shifts for g in groups]) - groups[0].fc[i, i]
    if (
        len(shifts)
        and p.size
        and q.size
        and (np.min(p.eps) + np.min(q.eps) + np.min(shifts) <= 0)
    ):
        return None
    # Accumulate one contracted denominator per virtual tuple. Tile the
    # first index so two complete virtual domains do not require storing
    # a global active-by-virtual-by-virtual tensor.
    test = tail = 0.0
    for start in range(0, p.size, 32):
        sl = slice(start, start + 32)
        values = np.asarray(
            [dipoles._multipole(dr[t], x[:, sl], y[:, t]) for t in range(n)]
        )
        for k, mat in enumerate((abs(project), project)):
            amplitudes = mat @ values[:, k].reshape(n, -1)
            w = amplitudes**2
            norm = w.sum(axis=0)
            eps = (p.eps[sl, None] + q.eps).ravel()
            den = shifts @ w + eps * norm
            energy = np.divide(norm**2, den, out=np.zeros_like(den), where=den > 0)
            if k == 0:
                test += float(energy.sum())
                if test >= cutoff:
                    return None
            else:
                tail -= float(energy.sum())
    return tail
