"""Signed Franck–Condon overlaps in total-quanta truncated harmonic bases."""
from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import comb
from numbers import Integral

import numpy as np

from ._vibronic import _overlap


def dimension(nmode, limit):
    if not isinstance(limit, Integral) or isinstance(limit, bool) or limit < 0:
        raise ValueError('use a nonnegative integer maximum total occupation')
    return comb(nmode+int(limit), nmode)


@dataclass(frozen=True)
class Basis:
    quanta: np.ndarray
    roots: np.ndarray
    lower: np.ndarray

    def __len__(self):
        return len(self.quanta)


def basis(nmode, limit):
    """Every state has all its parents in earlier shells."""
    n = dimension(nmode, limit)
    if nmode == 1:
        q = np.arange(n)[:, None]
        return Basis(q, np.sqrt(q), np.maximum(q-1, 0))

    q = np.zeros((n, nmode), dtype=int)
    lower = np.zeros_like(q)
    positions = {tuple(q[0]): 0}
    row = 0
    for degree in range(1, limit+1):
        for modes in combinations_with_replacement(range(nmode), degree):
            row += 1
            state = q[row]
            state[:] = np.bincount(modes, minlength=nmode)
            for i in np.flatnonzero(state):
                state[i] -= 1
                lower[row, i] = positions[tuple(state)]
                state[i] += 1
            positions[tuple(state)] = row
    return Basis(q, np.sqrt(q), lower)


@dataclass(frozen=True)
class Surface:
    """Mass coordinates of a minimum in the ground frame, in wavenumber units.

    The relation between mass coordinates is Q_g = rotation @ Q_s + center.
    Dimensionless coordinates multiply each component by sqrt(frequency).
    """

    frequency: np.ndarray
    rotation: np.ndarray
    center: np.ndarray

    def shift(self, ground):
        """Convert a vertical gap to a 0-0 gap, both in inverse cm."""
        r = self.frequency*(self.rotation.T @ self.center)
        return .5*((self.frequency-ground.frequency).sum()-r @ r)


def overlaps(left, right, rows, cols):
    """Compute <left,i|right,j> with positive real vacuum overlaps.

    Differentiate the normalized Hermite generating function once in a
    populated direction, then take the remaining coefficient. Only the
    vacuum row needs a recurrence along the columns.
    """
    rot = left.rotation.T @ right.rotation
    k = np.sqrt(left.frequency)*(left.rotation.T @ (right.center-left.center))
    a, b, d, u, v, log_c2 = _overlap(left.frequency, right.frequency, rot, k, False)
    f = np.empty((len(rows), len(cols)))
    f[0, 0] = np.exp(.5*log_c2)
    for j in range(1, len(cols)):
        axis = cols.quanta[j].argmax()
        parent = cols.lower[j, axis]
        value = v[axis]*f[0, parent]
        value += (d[axis]*cols.roots[parent]) @ f[0, cols.lower[parent]]
        f[0, j] = value/cols.roots[j, axis]

    for i in range(1, len(rows)):
        axis = rows.quanta[i].argmax()
        parent = rows.lower[i, axis]
        value = u[axis]*f[parent]
        value += (a[axis]*rows.roots[parent]) @ f[rows.lower[parent]]
        value += (cols.roots*f[parent, cols.lower]) @ b[axis]
        f[i] = value/rows.roots[i, axis]
    if (not np.isfinite(f).all() or np.max(np.sum(f*f, axis=0)) > 1.+1.e-8
            or np.max(np.sum(f*f, axis=1)) > 1.+1.e-8):
        raise ArithmeticError('unstable harmonic overlap recurrence, check the oscillator basis')
    return f
