"""Directional Zeeman diagrams, branch tracking and dipole strengths.

The sorted energies are absolute shifts from the zero-field ground state.
Tracking is an additional diagnostic independent of the sorted spectrum.
See docs/M3_ANISO_ZEEM_SPECTRUM.md.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy.optimize import linear_sum_assignment

from .aniso import MUB_CM, _orientations, _real_grid


def _blocks(values, tol):
    # Bound the diameter, even for chains of nearly coincident levels.
    start = 0
    for i, x in enumerate(values):
        if x - values[start] > tol:
            yield slice(start, i)
            start = i
    yield slice(start, len(values))


@dataclass
class _Point:
    field: float
    energies: np.ndarray
    slopes: np.ndarray
    vectors: np.ndarray
    ties: list
    left_order: np.ndarray
    tolerance: float

    @property
    def unique(self):
        result = np.ones(len(self.energies), bool)
        for block in self.ties:
            result[block] = False
        return result


def _diagonalize(h0, k, field):
    h = h0 + field*k
    e, u = np.linalg.eigh(h)
    tol = 16*np.finfo(float).eps*max(1., abs(e).max())
    d = u.conj().T @ k @ u
    slopes = d.diagonal().real.copy()
    slope_tol = 16*np.finfo(float).eps*max(1., abs(d).max())
    ties, left = [], np.arange(len(e))
    for block in _blocks(e, tol):
        if block.stop - block.start == 1:
            continue
        slopes[block], rot = np.linalg.eigh(d[block, block])
        u[:, block] = u[:, block] @ rot
        # At B-delta the largest slope comes first. Equal slopes only
        # define a subspace. Never assign a physical order within it.
        groups = []
        for part in _blocks(slopes[block], slope_tol):
            group = slice(block.start+part.start, block.start+part.stop)
            groups.append(left[group])
            if part.stop - part.start > 1:
                ties.append(group)
        left[block] = np.concatenate(groups[::-1])
    return _Point(field, e, slopes, u, ties, left, tol)


def _assignment(a, b):
    score = abs(a.vectors.conj().T @ b.vectors)**2
    # Compare projectors where a basis for a multiple eigenvalue and
    # multiple first derivative is arbitrary.
    sizes = np.ones((2, len(score)))
    for j, (point, mat) in enumerate(((a, score), (b, score.T))):
        for group in point.ties:
            mat[group] = mat[group].sum(axis=0)
            sizes[j, group] = group.stop-group.start
    score /= np.minimum(sizes[0, :, None], sizes[1, None, :])
    expected = b.left_order
    rows, perm = linear_sum_assignment(-score)
    best, ordered = score[rows, perm], score[rows, expected]
    if np.allclose(best, ordered, rtol=0, atol=1e-13):
        perm, best = expected, ordered
    return perm, np.minimum(1., best)


def _split(a, b, perm):
    # A large endpoint overlap can miss a tiny avoided crossing. Estimate
    # its position from the endpoint gaps of an inverted pair.
    if a.field < 0 < b.field:
        return 0.
    ranks = np.argsort(b.left_order)[perm]
    for i in np.flatnonzero(np.diff(ranks) < 0):
        dl = a.energies[i+1] - a.energies[i]
        dr = b.energies[perm[i]] - b.energies[perm[i+1]]
        if dl > a.tolerance and dr > b.tolerance:
            t = dl/(dl+dr)
            mid = (1-t)*a.field + t*b.field
            if a.field < mid < b.field:
                return mid
    return a.field*.5 + b.field*.5


@dataclass(frozen=True)
class Transitions:
    """Pairs of distinct blocks. Indices are zero-based energy ranks."""
    initial: np.ndarray
    final: np.ndarray
    sizes: np.ndarray
    gap_cm: np.ndarray
    transverse_mu_b2: np.ndarray

    @property
    def unpolarized_mu_b2(self):
        """Mean over the two polarizations orthogonal to the static field."""
        return self.transverse_mu_b2/2


@dataclass(frozen=True)
class Spectrum:
    """Rows follow the input fields. Branch labels start at minimum field."""
    fields_t: np.ndarray
    direction: np.ndarray
    energies_cm: np.ndarray
    slopes_cm_t: np.ndarray
    branch_index: np.ndarray
    resolved: np.ndarray
    minimum_overlap: np.ndarray
    refinements: int
    _points: tuple
    _moment: np.ndarray

    @property
    def branch_energies_cm(self):
        return np.take_along_axis(self.energies_cm, self.branch_index, axis=1)

    @property
    def branch_slopes_cm_t(self):
        return np.take_along_axis(self.slopes_cm_t, self.branch_index, axis=1)

    def transitions(self, index, *, cluster_cm=0.):
        """Summed inter-block transverse squared moments, without populations.

        Optional clustering affects only this diagnostic. Gaps are differences
        between cluster centroids. Intra-cluster lines are excluded.
        """
        _check_real(cluster_cm)
        if cluster_cm < 0:
            raise ValueError('negative cluster width')
        p = self._points[index]
        groups = list(_blocks(p.energies, max(cluster_cm, p.tolerance)))
        starts = np.array([s.start for s in groups])
        sizes = np.array([s.stop-s.start for s in groups])
        centers = np.array([p.energies[s].mean() for s in groups])
        u, n = p.vectors, self.direction
        m = u.conj().T @ self._moment @ u
        m -= n[:, None, None] * np.einsum('a,aij->ij', n, m)
        weight = (abs(m)**2).sum(axis=0)
        weight = np.add.reduceat(np.add.reduceat(weight, starts, axis=0), starts, axis=1)
        i, j = np.triu_indices(len(starts), 1)
        return Transitions(starts[i], starts[j], np.stack((sizes[i], sizes[j]), axis=1),
                           centers[j]-centers[i], weight[i, j])


def _check_real(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x):
        raise ValueError('expected a finite real scalar')


def spectrum(model, fields, direction, *, ncut=None, minimum_overlap=.75, max_depth=32,
             max_refinements=4096):
    """Zeeman levels at signed fields (T) along one normalized direction.

    Use a fixed projected manifold if ncut is given. Canonical ascending-field
    overlap tracking subdivides uncertain intervals. A false resolved entry
    indicates a tied or unverified branch along the path from the lowest B.
    """
    _check_real(minimum_overlap)
    if not .5 < minimum_overlap <= 1:
        raise ValueError('minimum_overlap must be in (0.5, 1]')
    for value in (max_depth, max_refinements):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError('invalid refinement limit')
    if max_depth > 128:
        raise ValueError('maximum depth exceeds 128')
    if isinstance(direction, str):
        raise ValueError('give one field direction')
    n = _orientations(direction, 3)[0][0]
    fields = _real_grid(fields)
    if fields.ndim != 1:
        raise ValueError('give a one-dimensional field grid')
    if ncut is not None:
        if isinstance(ncut, bool):
            raise ValueError('invalid ncut')
        model = model.truncated(ncut)
    h0, m = np.diag(model.energies_cm), model.moment
    k = MUB_CM*np.einsum('a,aij->ij', n, m)
    grid, inverse = np.unique(fields, return_inverse=True)
    points = tuple(_diagonalize(h0, k, b) for b in grid)
    added = 0

    def connect(a, b, depth):
        nonlocal added
        perm, overlap = _assignment(a, b)
        ok = (perm == b.left_order) & (overlap >= minimum_overlap)
        if (not ok.all() and depth < max_depth and added < max_refinements):
            field = _split(a, b, perm)
            if a.field < field < b.field:
                added += 1
                mid = _diagonalize(h0, k, field)
                p, x, y = connect(a, mid, depth+1)
                q, z, w = connect(mid, b, depth+1)
                return q[p], x & z[p], np.minimum(y, w[p])
        return perm, ok & a.unique & b.unique[perm], overlap

    rank = [np.arange(len(h0))]
    valid = [points[0].unique]
    quality = [np.ones(len(h0))]
    for a, b in zip(points, points[1:]):
        p, ok, score = connect(a, b, 0)
        valid.append(valid[-1] & ok[rank[-1]])
        quality.append(np.minimum(quality[-1], score[rank[-1]]))
        rank.append(p[rank[-1]])
    rows = tuple(points[j] for j in inverse)
    return Spectrum(fields, n, np.stack([p.energies for p in rows]), np.stack([p.slopes for p in rows]),
                    np.stack(rank)[inverse], np.stack(valid)[inverse], np.stack(quality)[inverse],
                    added, rows, m)
