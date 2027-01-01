"""Transition paths and first passage in reversible spin population networks."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .aniso import KB_CM
from ._magrelax_kinetics import Population, _real_array, _scalar


def _set(values, n):
    a = np.atleast_1d(values)
    if (a.dtype.kind not in 'iu' or a.ndim != 1 or not a.size or (a < 0).any()
            or (a >= n).any() or np.unique(a).size != len(a)):
        raise ValueError('give distinct valid state indices')
    mask = np.zeros(n, bool)
    mask[a] = True
    return mask


def _connected(c, mask):
    known = mask.copy()
    while True:
        reached = known | (c[known] > 0).any(axis=0)
        if np.array_equal(known, reached):
            return reached
        known = reached


def _eliminate(c, unknown, rhs):
    """Positive star-to-mesh elimination for a weighted Dirichlet problem."""
    a = c.copy()
    rhs = rhs.copy()
    records = []
    for k in np.flatnonzero(unknown)[::-1]:
        edges = a[k].copy()
        pivot = edges.sum()
        if pivot <= 0.:
            raise ArithmeticError('singular path problem or conductance underflow')
        w = edges/pivot
        records.append((k, w, rhs[k]/pivot))
        a += np.outer(w, edges)
        a[k] = a[:, k] = 0.
        np.fill_diagonal(a, 0.)
        rhs += w*rhs[k]
    return reversed(records)


@dataclass(frozen=True)
class Route:
    """A sequence of states, its current (s^-1) and highest energy (cm^-1)."""
    states: tuple
    current: float
    highest_cm: float


@dataclass(frozen=True)
class Pathways:
    """Reversible A-to-B paths. Columns denote the states departed from.

    Committors are undefined on components touching neither boundary.
    First-passage times are infinite when the target cannot be reached.
    """
    source: np.ndarray
    target: np.ndarray
    energies_cm: np.ndarray
    committor: np.ndarray
    reactive_probability: np.ndarray
    net_current: np.ndarray
    frequency: float
    first_passage_s: np.ndarray
    mean_first_passage_s: float
    transition_time_s: float

    def routes(self, limit=10):
        """Extract successive widest paths of the residual net current.

        A decomposition can be nonunique. Each step subtracts the path
        bottleneck from all traversed edges before selecting the next path.
        """
        if not isinstance(limit, Integral) or isinstance(limit, bool) or limit < 1:
            raise ValueError('limit must be a positive integer')
        current = self.net_current.copy()
        routes = []
        for _ in range(limit):
            width = np.zeros(len(current), dtype=current.dtype)
            width[self.source] = np.inf
            pred = np.full(len(current), -1)
            seen = np.zeros(len(current), bool)
            while True:
                i = np.argmax(np.where(seen, -1., width))
                if seen[i] or width[i] <= 0.:
                    return tuple(routes)
                if self.target[i]:
                    break
                seen[i] = True
                cap = np.minimum(current[:, i], width[i])
                better = (cap > width) & ~seen
                width[better] = cap[better]
                pred[better] = i
            flow = width[i]
            states = [int(i)]
            while not self.source[i]:
                j = pred[i]
                current[i, j] -= flow
                states.append(int(j))
                i = j
            routes.append(Route(tuple(reversed(states)), flow, float(max(self.energies_cm[states]))))
        return tuple(routes)


def pathways(population, source, target):
    """Reversible transition-path statistics and first-passage times.

    Supply a Population, and an index or sequence of indices per boundary
    in its original state order. The initial law for mean_first_passage_s
    is the canonical distribution conditioned on source. Frequency counts
    completed forward events per second in global equilibrium.
    """
    if not isinstance(population, Population):
        raise TypeError('supply a Population, e.g. relaxation.total')
    p = population.equilibrium.astype(np.longdouble)
    n = len(p)
    a, b = _set(source, n), _set(target, n)
    if np.any(a & b):
        raise ValueError('source and target must be disjoint')
    if not np.isfinite(p).all() or (p <= 0).any():
        raise ArithmeticError('equilibrium population underflow')
    c = p[None, :]*population.generator
    np.fill_diagonal(c, 0.)
    if not np.isfinite(c).all() or np.any(c < 0) or not np.allclose(c, c.T, rtol=1.e-8, atol=0.):
        raise ValueError('positive off-diagonal rates must satisfy detailed balance')
    c = .5*(c+c.T)
    to_a, to_b = _connected(c, a), _connected(c, b)
    missing = ~(to_a | to_b)

    q = b.astype(c.dtype)
    back = a.astype(c.dtype)
    # Reconstruct differences directly. Subtraction of two nearly equal
    # committors can discard the entire flux through a fast internal bond.
    delta = np.subtract.outer(q, q)
    for i, w, _ in _eliminate(c, ~(a | b | missing), np.zeros_like(p)):
        q[i] = w @ q
        back[i] = w @ back
        delta[i] = w @ delta
        delta[:, i] = -delta[i]
        delta[i, i] = 0.
    current = c*np.maximum(delta, 0.)
    frequency = current[:, a].sum()
    reactive = p*q*back
    duration = reactive.sum()/frequency if frequency else np.nan
    q[missing] = np.nan

    time = np.zeros_like(p)
    for i, w, delay in _eliminate(c, to_b & ~b, p):
        time[i] = delay+w @ time
    time[~to_b] = np.inf
    mean = p[a] @ time[a]/p[a].sum()
    return Pathways(a, b, population.energies_cm.copy(), q, reactive, current,
                    frequency, time, mean, duration)


def magnetic_pathways(relaxation, minimum_mu_b, *, direction=None, degeneracy_cm=1.e-8):
    """Select positive to negative longitudinal moments at a finite bias.

    Use explicit boundaries via pathways() if the state labels are fixed
    by some additional physical model in a degenerate subspace.
    """
    threshold = _scalar(minimum_mu_b, 'minimum_mu_b')
    deg = _scalar(degeneracy_cm, 'degeneracy_cm', zero=True)
    if relaxation.magnetic_moments is None:
        raise ValueError('no magnetic moments supplied')
    axis = _real_array(relaxation.field if direction is None else direction, 'direction')
    if axis.shape != (3,) or not np.any(axis):
        raise ValueError('supply a nonzero direction or bias field')
    if np.any(np.diff(relaxation.total.energies_cm) <= deg):
        raise ValueError('magnetic labeling is ambiguous at a degenerate level')
    moment = (axis/np.hypot.reduce(axis)) @ relaxation.magnetic_moments
    return pathways(relaxation.total, np.flatnonzero(moment >= threshold),
                    np.flatnonzero(moment <= -threshold))


def activation_cm(temperatures, times_s):
    """Apparent activation energy from adjacent secants of ln(time) vs 1/T."""
    t = _real_array(temperatures, 'temperatures')
    tau = np.asarray(times_s)
    if tau.dtype.kind not in 'ifu' or not np.isfinite(tau).all():
        raise ValueError('times_s must be real and finite')
    tau = tau.astype(np.longdouble, copy=False)
    if (t.ndim != 1 or len(t) < 2 or t.shape != tau.shape or np.any(t <= 0)
            or np.any(tau <= 0) or not (np.all(np.diff(t) > 0) or np.all(np.diff(t) < 0))):
        raise ValueError('give strictly monotone positive temperatures and positive times')
    return KB_CM*np.diff(np.log(tau))/np.diff(1./t.astype(np.longdouble))
