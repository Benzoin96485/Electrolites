"""Optional second-order contribution of discarded RHF EE pair coordinates."""
from dataclasses import dataclass

import numpy as np

from ._local_eom_external_checks import root_warnings


@dataclass(frozen=True)
class External:
    """Fixed-T external Fock model evaluated on biorthogonal EE roots.

    Shifts and Cauchy bounds are in Hartree for the approximate model.
    They do not bound the difference from the complete CCSD space.
    Pair arrays split off-diagonal contributions equally between the two
    ordered pairs. The amplitude norms use individually normalized roots.
    """
    pair_shifts: np.ndarray
    pair_bounds: np.ndarray
    right_norm: np.ndarray
    left_norm: np.ndarray
    minimum_gap: np.ndarray
    warnings: tuple[str, ...]

    @property
    def shift(self):
        return np.sum(self.pair_shifts, axis=(1, 2))

    @property
    def bound(self):
        return np.sum(self.pair_bounds, axis=(1, 2))


def _basis(f, q):
    """Semicanonicalize retained and discarded orbitals separately."""
    rank = q.shape[1]
    complement = np.linalg.qr(q, mode='complete')[0][:, rank:]
    eps, basis = [], []
    for u in (q, complement):
        e, x = np.linalg.eigh(u.T @ f @ u)
        eps.append(e)
        basis.append(u @ x)
    return np.concatenate(eps), np.column_stack(basis)


class FockModel:
    """Stream the second-order self-energy without storing external vectors."""
    def __init__(self, roots, min_gap, selector=None):
        if not np.isfinite(min_gap) or min_gap < 0:
            raise ValueError('min_gap must be finite and nonnegative')
        if roots.left is None:
            raise ValueError('the external model needs both sides')
        n, nr = roots.space.nocc, len(roots.energies)
        u = roots.space.occupied
        f = roots._reference._fock
        self.holes = np.diag(u.T @ f[:n, :n] @ u)
        self.f = f[n:, n:]
        self.energy, self.triplet = roots.energies, roots.triplet
        self.min_gap = min_gap
        self.selector = selector
        self.gap = np.full(nr, np.inf)
        self.shift = np.zeros((nr, n, n))
        self.bound = np.zeros_like(self.shift)
        self.norm2 = np.zeros((2, nr))
        # assess() supplies unit-norm rows. Restore biorthogonal products.
        self.scale = np.linalg.norm(roots.left, axis=1)*np.linalg.norm(roots.right, axis=1)
        self.scale /= np.sum(roots.left*roots.right, axis=1)

    def observe(self, p, samples):
        i, j, q = p.i, p.j, p.q
        v, k = q.shape
        if k == v or (self.triplet and i == j and v < 2):
            return
        e, u = _basis(self.f, q)
        mask = np.ones((v, v), dtype=bool)
        mask[:k, :k] = False
        if self.triplet and i == j:
            np.fill_diagonal(mask, False)
        gaps = (e[:, None]+e[None, :]-self.holes[i]-self.holes[j])[mask]
        delta = gaps[None]-self.energy[:, None]
        minimum = delta.min(axis=1)
        if np.any(minimum <= self.min_gap):
            root = np.argmin(minimum)
            raise RuntimeError(f'EE external gap {minimum[root]:.6g} at pair ({i},{j}) '
                               f'and root {root+1} is below the requested separation')
        self.gap = np.minimum(self.gap, minimum)
        product = np.zeros_like(self.energy)
        weights = np.zeros_like(self.norm2)
        scaled = ([], [])
        for a, b in zip(*samples):
            if a is None:
                continue
            y = (u.T @ a @ u)[:, mask]
            z = (u.T @ b @ u)[:, mask]
            product -= np.sum(y*z/delta, axis=1)
            for side, x in enumerate((y, z)):
                weights[side] += np.sum(x*x/delta, axis=1)
                amplitude = -x/delta
                self.norm2[side] += (1 if i == j else 2)*np.sum(amplitude**2, axis=1)
                if self.selector is not None:
                    t = np.zeros_like(a)
                    t[:, mask] = amplitude
                    scaled[side].append(u @ t @ u.T)
        self.shift[:, i, j] = self.shift[:, j, i] = product*self.scale
        bound = np.sqrt(weights[0]*weights[1])*abs(self.scale)
        self.bound[:, i, j] = self.bound[:, j, i] = bound
        if self.selector is not None:
            self.selector.observe(p, scaled)

    def finish(self):
        warnings = root_warnings(self.energy, self.shift.sum(axis=(1, 2)),
                                 self.bound.sum(axis=(1, 2)))
        return External(self.shift, self.bound, *np.sqrt(self.norm2), self.gap, warnings)
