"""A neutral transition-density dipole estimate for class D.

The direct source is split into a density fluctuation and the full
reference Fock matrix. Only the fluctuation is expanded in dipoles.
The omitted exchange and higher multipoles lie outside this model.
"""

import numpy as np


def centered_moments(model, density, aa):
    """Charge center, root transition moments and identity projections."""
    n = len(density)
    if aa.shape != (3, n, n) or model.project.shape[1] != 2 * n * n:
        raise ValueError("inconsistent D transition moments or active map")
    electrons = np.trace(density)
    if not electrons > 0:
        raise ValueError("D screening requires a nonempty active density")
    center = np.einsum("tu,xtu->x", density, aa) / electrons
    identity = np.eye(n)
    neutral = aa - center[:, None, None] * identity
    direct = model.project[:, : n * n]
    return (
        center,
        direct @ neutral.reshape(3, -1).T,
        direct @ identity.ravel() / electrons,
    )


def estimate_d(delta, cv, fock, moments, identity, diagonal):
    """Bound the direct dipole model and evaluate its oriented SC energy.

    For each virtual, the source is M z + b F, where z is the dipole
    tensor times the inactive transition moment. Its length is at most
    q = 2 |d| / R^3. With positive denominators D, the SC energy
    magnitude is bounded by the quadratic form in D^-1. Bound its
    quadratic and linear parts over the ball of radius q separately.
    """
    distance = np.linalg.norm(delta)
    if distance < 1.0 or not diagonal.size or np.min(diagonal) <= 0.0:
        return None
    direction = delta / distance
    tensor = (np.eye(3) - 3 * np.outer(direction, direction)) / distance**3
    bound = energy = 0.0
    for start in range(0, cv.shape[1], 64):
        sl = slice(start, start + 64)
        den = diagonal[:, sl]
        d = cv[:, sl]
        f = fock[sl]
        q = 2 * np.linalg.norm(d, axis=0) / distance**3
        scaled = moments.T[None, :, :] / den.T[:, None, :]
        gram = scaled @ moments
        eig = np.linalg.eigvalsh(gram)[:, -1]
        cross = np.linalg.norm(scaled @ identity, axis=1)
        constant = (identity**2) @ (1.0 / den)
        bound += np.sum(q * q * eig + 2 * q * abs(f) * cross + f * f * constant)
        source = moments @ (tensor @ d) + identity[:, None] * f
        w = source**2
        numerator = w.sum(axis=0) ** 2
        denominator = (w * den).sum(axis=0)
        energy -= np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
        ).sum()
    if not np.isfinite([bound, energy]).all() or -energy > bound * (1 + 1e-10) + 1e-25:
        raise ArithmeticError("inconsistent D dipole bound")
    return float(max(bound, -energy)), float(energy)


def screen_d(dipoles, domains, equation, density, cross, doi_cutoff, energy_cutoff):
    """Screen low-DOI inactive holes in their own virtual domains."""
    model = equation.model
    center, moments, identity = centered_moments(model, density, dipoles.aa)
    bounds, skipped = {}, {}
    nc = len(equation.fc)
    for i in range(nc):
        # This norm measures overlap with the entire active projector.
        if np.linalg.norm(domains.doi[i, nc:]) >= doi_cutoff:
            continue
        p = domains(i)
        diag = model.shifts[:, None] - equation.fc[i, i] + p.eps
        result = estimate_d(
            dipoles.centres[i] - center,
            dipoles.cv[:, i] @ p.u,
            p.u.T @ cross[:, i],
            moments,
            identity,
            diag,
        )
        if result is not None:
            bound, tail = result
            bounds[i,] = bound
            if bound < energy_cutoff:
                skipped[i,] = tail
    return bounds, skipped
