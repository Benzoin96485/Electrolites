"""External Fock contribution to projected IP, EA and unrestricted EE, in streamed domains."""
from dataclasses import dataclass

import numpy as np

from ._local_eom_external_checks import split_fock
from ._local_eom_multiplets import Interaction
from ._local_eom_pair_selection import Bulk
from ._local_ueom_ri_action import ea_labels, ip_labels
from ._local_ueom_space import _spin


@dataclass(frozen=True)
class External:
    """Second-order shifts and bounds in Hartree, in space.blocks order.

    These are estimates for the specified Fock model. Neither the norms
    nor the Cauchy bounds guarantee the error of the CCSD energies.
    """
    block_shifts: np.ndarray
    block_bounds: np.ndarray
    right_norm: np.ndarray
    left_norm: np.ndarray
    minimum_gap: np.ndarray
    warnings: tuple[str, ...]
    effective: np.ndarray | None = None
    spectrum: np.ndarray | None = None

    @property
    def shift(self):
        return self.block_shifts.sum(axis=1)

    @property
    def bound(self):
        return self.block_bounds.sum(axis=1)


class FockFrames:
    """Shared semicanonical frames for omitted charged, EE and Lambda blocks."""
    def __init__(self, occupied, fock):
        self.holes, self.virtual = [], []
        self.full = {}
        for u, f in zip(occupied, fock):
            n = len(u)
            self.holes.append(np.diag(u.T @ f[:n, :n] @ u))
            self.virtual.append(f[n:, n:])

    def basis(self, spin, q):
        # Empty domains recur often. Cache at most one v-by-v rotation per spin.
        if q.shape[1] in (0, len(q)):
            if spin not in self.full:
                self.full[spin] = np.linalg.eigh(self.virtual[spin])
            return self.full[spin]
        return split_fock(self.virtual[spin], q)

    def omitted(self, s, t, q, r, wedge, holes):
        """Return both rotations, an independent external mask and Fock diagonal."""
        mask = np.ones((len(q), len(r)), dtype=bool)
        mask[:q.shape[1], :r.shape[1]] = False
        if wedge:
            mask = np.tril(mask, -1)
        if not mask.any():
            return None
        e, u = self.basis(s, q)
        f, v = (e, u) if t == s else self.basis(t, r)
        d = (e[:, None]+f[None, :]-holes)[mask]
        return u, v, mask, d


class FockBlocks(FockFrames):
    """A semicanonical Fock inverse on omitted determinant blocks."""
    def __init__(self, roots, occupied, fock, count, min_gap, norms, *, measure=False,
                 amplitude=False):
        if not np.isfinite(min_gap) or min_gap < 0:
            raise ValueError('min_gap must be finite and nonnegative')
        self.space = roots.space
        super().__init__(occupied, fock)
        self.energies, self.min_gap = roots.energies, min_gap
        self.mix = Interaction(roots, norms=norms, amplitude=amplitude)
        self.gap = np.full_like(self.energies, np.inf)
        self.shifts = np.zeros((len(self.energies), count))
        self.bounds = np.zeros_like(self.shifts)
        self.norm2 = np.zeros((2, len(self.energies)))

        self.measure = measure
        if measure:
            self.residuals = np.zeros((2, *self.shifts.shape))
            self.gaps = np.full_like(self.shifts, np.inf)

    def consume(self, p, y, diagonal, label=None):
        """Two normalized residuals in physical packed external coordinates."""
        gap = diagonal[None]-self.energies[:, None]
        minimum = gap.min(axis=1)
        if np.any(minimum <= self.min_gap):
            root = np.argmin(minimum)
            location = f'block {p}' if label is None else label
            raise RuntimeError(f'{self.space.sector} external gap {minimum[root]:.6g} at '
                               f'{location} and root {root+1} is at or below {self.min_gap:g}')
        self.gap = np.minimum(self.gap, minimum)
        z = -y/gap
        if self.measure:
            self.residuals[:, :, p] = np.linalg.norm(y, axis=2)
            self.gaps[:, p] = minimum
        self.mix.accumulate(y[1], z[0])
        self.shifts[:, p] = np.sum(y[1]*z[0], axis=1)*self.mix.scale
        pos = np.sum(y*y/gap, axis=2)
        self.bounds[:, p] = np.sqrt(pos[0]*pos[1])*abs(self.mix.scale)
        self.norm2 += np.sum(z*z, axis=2)
        return z

    def particles(self, p, s, t, q, r, wedge, holes, x, amplitude, label=None):
        """Consume a two-particle block, optionally returning estimated amplitudes."""
        data = self.omitted(s, t, q, r, wedge, holes)
        if data is None:
            return None
        u, v, mask, d = data
        z = self.consume(p, (u.T @ x @ v)[:, :, mask], d, label)
        if not amplitude:
            return x
        a = np.zeros_like(x)
        a[:, :, mask] = z
        if wedge:
            a -= a.swapaxes(-2, -1).copy()
        return self.mix.select(u @ a @ v.T)

    def finish(self):
        return self.mix.finish(self.shifts.sum(axis=1), self.bounds.sum(axis=1))


class Analysis:
    """Collect only per-block scalars and shortlisted orthogonal directions."""
    def __init__(self, roots, fock, min_gap, add, coverage, amplitude, tie_tol=None):
        self.space = space = roots.space
        self.selector = Bulk(space, add, coverage, tie_tol) if add else None
        self.estimate, self.amplitude = fock is not None, amplitude and add
        self.norms = np.linalg.norm(roots.right, axis=1), np.linalg.norm(roots.left, axis=1)
        if not self.estimate:
            return
        if hasattr(space, 'spin'):
            self.s = _spin(space.spin)
            self.labels = ip_labels(space) if space.sector == 'IP' else ea_labels(space)
            occ = space.occupied
        else:
            self.s = 0
            n = space.nocc
            self.labels = ([(0, i, j) for i in range(n) for j in range(n)]
                           if space.sector == 'IP' else [(0, j) for j in range(n)])
            occ, fock = (space.occupied,), (fock,)
        self.model = FockBlocks(roots, occ, fock, len(space.blocks), min_gap, self.norms,
                                amplitude=self.amplitude)

    def ip(self, slots, rows):
        """Consume one spin determinant block or a shared RHF pair domain."""
        q = self.space.blocks[slots[0]]
        k = q.shape[1]
        if k == len(q):
            return
        targets = []
        for p, side in zip(slots, rows):
            x = np.stack([a/b[:, None] for a, b in zip(side, self.norms)])
            if self.estimate:
                t, i, j = self.labels[p]
                e, u = self.model.basis(t, q)
                d = e[k:]-self.model.holes[self.s][i]-self.model.holes[t][j]
                z = self.model.consume(p, x @ u[:, k:], d)
                if self.amplitude:
                    x = self.model.mix.select(z @ u[:, k:].T)
            targets.append(x)
        if self.selector is not None:
            self.selector.ip(slots, q, targets)

    def ea(self, p, side):
        """Consume a spatial matrix, a packed wedge or two unlike particle legs."""
        frame = self.space.blocks[p]
        q, r = (frame[0], frame[-1]) if isinstance(frame, tuple) else (frame, frame)
        k, nr = q.shape[1], r.shape[1]
        if (k, nr) == (len(q), len(r)):
            return
        wedge = isinstance(frame, tuple) and len(frame) == 1
        x = np.stack([a/b[:, None, None] for a, b in zip(side, self.norms)])
        if self.estimate:
            t, j = self.labels[p]
            x = self.model.particles(p, self.s, t, q, r, wedge, self.model.holes[t][j],
                                     x, self.amplitude)
            if x is None:
                return
        if self.selector is not None:
            self.selector.ea(p, frame, x)

    def finish(self):
        space = self.selector.finish() if self.selector is not None else self.space
        if not self.estimate:
            return space, None
        m = self.model
        result = External(m.shifts, m.bounds, *np.sqrt(m.norm2), m.gap, *m.finish())
        return space, result
