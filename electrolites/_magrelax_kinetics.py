"""Reversible spin population kinetics, including thermally activated slow modes."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy.linalg.lapack import dgejsv

from .aniso import KB_CM


def _scalar(value, name, *, zero=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or (value < 0 if zero else value <= 0)):
        condition = "nonnegative" if zero else "positive"
        raise ValueError(f"{name} must be finite and {condition}")
    return float(value)


def _real_array(values, name):
    values = np.asarray(values)
    if values.dtype.kind not in "ifu" or not np.isfinite(values).all():
        raise ValueError(f"{name} must be real and finite")
    return values.astype(float, copy=False)


def _energies(values):
    e = _real_array(values, "energies_cm")
    if e.ndim != 1 or len(e) < 2 or np.any(e[1:] < e[:-1]):
        raise ValueError("expected at least two energies in ascending order")
    with np.errstate(over="raise"):
        return e - e[0]


def _factor(down, half):
    """Positive rank-one elimination of the symmetric rate Laplacian.

    down[i,j] = W(i <- j) for i < j, half[i,j] = exp((Ei-Ej)/2kT).
    Eliminate the highest remaining level. Its pivot is its exit rate,
    and the new rate j -> i via k is W(i <- k) W(k <- j)/pivot.
    Reconstructing every diagonal by summing exit rates preserves small
    contributions that subtraction of nearly equal terms would lose.
    """
    w = down.copy()
    n = len(w)
    a = np.zeros((n, n - 1))
    rank = 0
    for k in range(n - 1, 0, -1):
        exits = w[:k, k]
        pivot = float(exits.sum())
        if not pivot:
            continue
        branch = exits / pivot
        a[k, rank] = np.sqrt(pivot)
        a[:k, rank] = -a[k, rank] * branch * half[:k, k]
        rank += 1
        # Only strict upper triangles of w are read as rates.
        if k > 1:
            incoming = (exits * half[:k, k]) * half[:k, k]
            w[:k, :k] += np.outer(branch, incoming)
    return a[:, :rank]


def _modes(down, half):
    """Return positive decay rates and orthonormal population mode columns."""
    a = _factor(down, half)
    if not a.shape[1]:
        return np.empty(0), a
    if a.shape[1] == 1:
        norm = np.hypot.reduce(a[:, 0])
        if not 0 < norm <= np.sqrt(np.finfo(float).max) or norm * norm == 0:
            raise ArithmeticError("population rate outside floating-point range")
        return np.array([norm * norm]), a / norm
    # The columns differ mainly in scale. Jacobi SVD with JOBA='C'
    # preserves those scales. Rank truncation would erase activated modes.
    s, u, _, scale, _, info = dgejsv(a, joba=0, jobu=0, jobv=0)
    if info or np.any(s <= 0) or not np.isfinite(s).all():
        raise ArithmeticError(f"failed to resolve the population spectrum (info={info})")
    rates = (s[::-1] * (scale[0] / scale[1])) ** 2
    if not np.isfinite(rates).all() or np.any(rates <= 0):
        raise ArithmeticError("population rates outside floating-point range")
    return rates, u[:, ::-1]


@dataclass(frozen=True)
class Correlation:
    """Equilibrium autocovariance of a real, diagonal observable.

    Each term is weight * exp(-rate / s^-1 * time / s). The plateau
    measures memory in additional stationary components.
    """

    rates: np.ndarray
    weights: np.ndarray
    plateau: float

    @property
    def variance(self):
        return float(self.plateau + self.weights.sum())

    @property
    def integral_time(self):
        """Integrated normalized correlation in seconds."""
        if self.plateau > 0:
            return np.inf
        if not self.variance:
            raise ValueError("a constant observable has no correlation time")
        return float(np.sum(self.weights / self.rates) / self.variance)

    def at(self, seconds):
        """Autocovariance at one or more times in seconds."""
        t = _real_array(seconds, "time")
        if np.any(t < 0):
            raise ValueError("time must be nonnegative")
        # Extremely separated rates can overflow the exponent's argument
        # at a perfectly ordinary observation time for the slowest mode.
        with np.errstate(over="ignore"):
            decay = np.exp(-t[..., None] * self.rates)
        return self.plateau + decay @ self.weights

    def debye(self, hz):
        """Relaxing covariance in frequency space, with exp(+i omega t) drive."""
        f = _real_array(hz, "frequency")
        if np.any(f < 0):
            raise ValueError("frequency must be nonnegative")
        return (self.rates / (self.rates + 2j * np.pi * f[..., None])) @ self.weights


@dataclass(frozen=True)
class Population:
    """Column generator in s^-1, canonical equilibrium and all decaying modes.

    vectors diagonalize the symmetric representation, in order of increasing
    positive decay rate. Multiplication by sqrt(equilibrium) maps them to
    right eigenvectors where the equilibrium weights are representable.
    """

    temperature: float
    energies_cm: np.ndarray
    generator: np.ndarray
    equilibrium: np.ndarray
    rates: np.ndarray
    vectors: np.ndarray

    @property
    def stationary_count(self):
        return len(self.equilibrium) - len(self.rates)

    @property
    def gap_rate(self):
        """Population spectral gap in s^-1. Zero for disconnected networks."""
        return float(self.rates[0]) if self.stationary_count == 1 else 0.0

    @property
    def gap_time(self):
        """Inverse population spectral gap in seconds."""
        return 1.0 / self.gap_rate if self.gap_rate else np.inf

    def correlation(self, values):
        """Decay of equilibrium fluctuations sampled in the eigenstate basis."""
        x = _real_array(values, "observable")
        p = self.equilibrium
        if x.shape != p.shape:
            raise ValueError("give one observable value per state")
        x = x - x[0]
        centered = np.sqrt(p) * (x - p @ x)
        coeff = centered @ self.vectors
        plateau = 0.
        if self.stationary_count > 1:
            left = centered - self.vectors @ coeff
            plateau = float(left @ left)
            if plateau <= 1e-26 * (centered @ centered):
                plateau = 0.
        return Correlation(self.rates, coeff**2, plateau)

    def cut_bound(self, states):
        """Variational upper bound on the spectral gap for a two-set cut."""
        idx = np.asarray(states)
        n = len(self.equilibrium)
        if (idx.ndim != 1 or idx.dtype.kind not in 'iu' or not idx.size
                or np.any(idx < 0) or np.any(idx >= n)):
            raise ValueError("expected a nonempty set of valid state indices")
        mask = np.zeros(n, dtype=bool)
        mask[idx] = True
        p = self.equilibrium
        den = p[mask].sum() * p[~mask].sum()
        if den == 0:
            raise ValueError("both sides need nonzero equilibrium probability")
        return float(self.generator[np.ix_(~mask, mask)].sum(axis=0) @ p[mask] / den)


def population(energies_cm, downhill, temperature):
    """Solve a thermal master equation for a strict upper triangle of rates.

    downhill[i, j] gives the transition j -> i for i < j in s^-1, in
    ascending energy order. Within a degeneracy the two directions are
    identical. Detailed balance determines the upward rates. All diagonal
    and lower entries of the supplied array must be zero.
    """
    e = _energies(energies_cm)
    t = _scalar(temperature, "temperature")
    w = _real_array(downhill, "downhill")
    if w.shape != (len(e), len(e)) or np.any(w < 0) or np.any(np.tril(w)):
        raise ValueError("downhill must be nonnegative and strictly upper triangular")
    half = np.exp(-np.maximum(e[None, :] - e[:, None], 0) / (2 * KB_CM * t))
    p = half[0] ** 2
    p /= p.sum()
    r = w + (w * half * half).T
    np.fill_diagonal(r, -r.sum(axis=0))
    if not np.isfinite(r).all():
        raise ArithmeticError("total escape rate overflow")
    rates, modes = _modes(w, half)
    return Population(t, e, r, p, rates, modes)
