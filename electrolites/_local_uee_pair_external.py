"""Stream the diagonal Fock model on omitted neutral spin determinants."""
from dataclasses import dataclass

import numpy as np

from ._local_eom_external import FockBlocks


@dataclass(frozen=True)
class External:
    """Fixed-T UHF EE estimates, per independent pair in space.pairs order.

    All pair tables have shape (nroots, npairs). The strong mask is the
    original ground-state classification. Pair residuals are norms on
    the omitted space, after unit normalization on each side. Cauchy
    bounds apply only to diagonal model shifts. The effective matrix acts
    within the requested root window and can have complex eigenvalues.
    Its spectrum is sorted by real part without any state assignment.
    """
    pair_shifts: np.ndarray
    pair_bounds: np.ndarray
    pair_gaps: np.ndarray
    pair_right_residual: np.ndarray
    pair_left_residual: np.ndarray
    strong: np.ndarray
    right_norm: np.ndarray
    left_norm: np.ndarray
    effective: np.ndarray
    spectrum: np.ndarray
    warnings: tuple[str, ...]

    @property
    def shift(self):
        return self.pair_shifts.sum(axis=1)

    @property
    def bound(self):
        return self.pair_bounds.sum(axis=1)

    @property
    def minimum_gap(self):
        return self.pair_gaps.min(axis=1)

    @property
    def right_residual(self):
        return np.linalg.norm(self.pair_right_residual, axis=1)

    @property
    def left_residual(self):
        return np.linalg.norm(self.pair_left_residual, axis=1)


class FockModel:
    """Accumulate scalars, optionally return one block of first-order vectors."""
    def __init__(self, roots, min_gap, amplitude=False):
        if roots.left is None:
            raise ValueError('the external estimate requires paired EE roots')
        ref, space = roots._reference, roots.space
        norms = tuple(np.linalg.norm(x, axis=1) for x in (roots.right, roots.left))
        self.model = FockBlocks(roots, space.occupied, ref._fock, len(space.pairs),
                                min_gap, norms, measure=True, amplitude=amplitude)
        self.strong = np.array([ref.strong[p.key[2:]] for p in space.pairs], dtype=bool)
        self.amplitude = amplitude

    def observe(self, index, p, samples):
        """Accept unit-normalized residuals of both sides for one occupied pair."""
        if (p.q.shape[1], p.r.shape[1]) == (len(p.q), len(p.r)):
            return None
        s, t, i, j = p.key
        holes = self.model.holes[s][i]+self.model.holes[t][j]
        label = f'{"ab"[s]}{"ab"[t]} pair ({i},{j})'
        return self.model.particles(index, s, t, p.q, p.r, p.same, holes,
                                    np.stack(samples), self.amplitude, label)

    def finish(self):
        m = self.model
        warnings, matrix, spectrum = m.finish()
        return External(m.shifts, m.bounds, m.gaps, *m.residuals, self.strong,
                        *np.sqrt(m.norm2), matrix, spectrum, warnings)
