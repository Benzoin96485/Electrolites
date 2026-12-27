"""Shared weighted observables, dual solves and virtual direction scores."""
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import bt_eom
from ._local_eom_ri_factors import contract as ein
from ._local_eom_space import _array, _integer

if TYPE_CHECKING:
    from .local_eom_pair_dyson import Bra as RestrictedBra
    from .local_ueom_pair_dyson import Bra as SpinBra


def check_size(space, max_size):
    if max_size is not None and _integer(max_size, 'max_size') < space.size:
        raise ValueError('max_size is smaller than the starting Lambda space')


@dataclass(frozen=True)
class Step:
    """Observable, full bra equation and the retained dual solve.

    dual is the retained solution for the unscaled property gradient.
    dual_residual uses a unit gradient as in the iterative solve.
    pair_* and strong follow bra.space.pairs. pair_bounds bound the
    linearized Fock contributions only, not the actual observable error.
    """
    bra: 'RestrictedBra | SpinBra'
    values: np.ndarray
    weights: np.ndarray
    gradient_norm: float
    dual: np.ndarray
    dual_residual: float
    dual_calls: int
    pair_shifts: np.ndarray
    pair_bounds: np.ndarray
    pair_sensitivity: np.ndarray
    pair_residual: np.ndarray
    pair_external: np.ndarray
    pair_gaps: np.ndarray
    strong: np.ndarray
    selection_gap: float
    root_condition: np.ndarray
    warnings: tuple[str, ...]

    @property
    def value(self):
        return float(self.weights @ self.values)

    @property
    def full_residual(self):
        return self.bra.full_residual

    @property
    def linear_shift(self):
        return float(self.pair_shifts.sum())

    @property
    def linear_bound(self):
        return float(self.pair_bounds.sum())


@dataclass(frozen=True)
class Path:
    """Fixed-root sequence with independent active-space residual checks."""
    steps: tuple[Step, ...]
    target: float

    @property
    def converged(self):
        return bool(self.steps[-1].full_residual <= self.target)

    @property
    def warnings(self):
        return tuple(dict.fromkeys(msg for step in self.steps for msg in step.warnings))


def positive(x, label):
    if (isinstance(x, bool) or not isinstance(x, (int, float, np.number))
            or not np.isrealobj(x) or not np.isfinite(x) or x <= 0):
        raise ValueError(f'{label} must be finite and positive')


def target(roots, weights, resolution, allow_sensitive):
    """Check the supplied root window and flag basis-dependent selections."""
    if roots.left is None:
        raise ValueError('paired left and right roots are required')
    e, x, y = [_array(row, 'EOM roots') for row in (roots.energies, roots.right, roots.left)]
    if (e.ndim != 1 or not e.size or x.ndim != 2 or y.shape != x.shape or len(x) != len(e)
            or not np.allclose(y @ x.T, np.eye(len(e)), atol=1e-7, rtol=0.)):
        raise ValueError('expected biorthogonal paired left and right roots')
    positive(resolution, 'resolution')
    if not isinstance(allow_sensitive, bool):
        raise ValueError('allow_sensitive must be a bool')
    weights = np.ones_like(e) if weights is None else _array(weights, 'weights').copy()
    if weights.shape != e.shape or not weights.any():
        raise ValueError('supply one coefficient per root and at least one nonzero weight')
    warnings, sensitivity = [], []
    gap = np.inf
    for j, value in enumerate(e):
        for i in range(j):
            distance = abs(value-e[i])
            if weights[i] != weights[j]:
                gap = min(gap, distance)
                if distance <= resolution:
                    sensitivity.append(f'near-degenerate roots {i+1} and {j+1} carry '
                                       'different weights and are basis sensitive')
            elif weights[i] and distance <= resolution:
                warnings.append(f'near-degenerate roots {i+1} and {j+1} have equal weights. '
                                'Individual observables depend on the chosen basis.')
    if weights[e.argmax()]:
        edge = getattr(roots, 'window_separation', None)
        if edge is None:
            warnings.append('The upper root gap was not checked. Include a buffer root '
                            'or use window_gap in the EOM solver.')
        else:
            gap = min(gap, edge)
            if edge <= resolution:
                sensitivity.append('selected roots are not resolved at the upper window edge')
    condition = np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1)
    if np.any((condition > 1e6) & (weights != 0)):
        sensitivity.append('the selected oblique root projector has norm above 1e6')
    if sensitivity and not allow_sensitive:
        raise RuntimeError(sensitivity[0])
    return weights, float(gap), condition, tuple(warnings+sensitivity)


def dual(problem, space, singles, obj, tol, max_cycle, guess, pack, forward):
    """Solve P^T K P v = P^T g / ||g|| and return the gradient scale."""
    g, norm = pack(space, obj.singles, obj.pair, norm=True)
    if not np.isfinite(norm):
        raise RuntimeError('nonfinite observable gradient')
    if not norm:
        return np.zeros_like(g), norm, 0., 0
    calls = 0

    def apply(rows):
        nonlocal calls
        calls += len(rows)
        return forward(problem, space, singles, np.asarray(rows))

    v, err = bt_eom._lambda(apply, -g/norm, problem._diag, tol, max_cycle, guess=guess)
    return v, norm, float(err), calls


def dressed(one, t, x):
    """T1-transformed one-body field and derivative along the right singles."""
    n = len(t)
    v = one[:n, n:]
    oo = one[:n, :n]+v @ t.T
    vv = one[n:, n:]-t.T @ v
    g = (one[n:, :n]+one[n:, n:] @ t.T-t.T @ oo).T
    dg = (vv @ x.T-x.T @ oo).T
    return v, oo, vv, v @ x.T, -x.T @ v, g, dg


def field_action(occupied, virtual, i, d):
    """Act with the transformed field on one particle and one hole."""
    return virtual @ d[i]-ein('m,mab->ab', occupied[:, i], d)


def _rank(x, y, floor):
    """Weight a singular direction by its unsigned property contribution.

    Replace the diagonal probe by a Frobenius bound for a repeated
    singular value. This handles equal-spin skew pairs without choosing
    an orientation in their two-dimensional singular subspace.
    """
    if not x.size:
        return x
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    # Remove roundoff before taking square roots of direction scores.
    noise = 32*np.finfo(float).eps*max(x.shape)*s[0]
    cutoff = max(1e-13, noise)
    if s[0] <= cutoff:
        return np.zeros_like(x)
    keep = s > cutoff
    u, s, vt = u[:, keep], s[keep], vt[keep]
    pair = u.T @ y @ vt.T
    probe = np.abs(np.diag(pair))
    split = np.flatnonzero(-np.diff(s) > np.maximum(1e-10*s[:-1], noise))+1
    for a, b in zip(np.r_[0, split], np.r_[split, len(s)]):
        if b-a > 1:
            probe[a:b] = np.linalg.norm(pair[a:b, a:b])/np.sqrt(b-a)
    score = s*(probe+floor*s)
    return (u*np.sqrt(score)) @ vt


def importance(q, r, delta, gradient, floor, *, wedge=False):
    """Probe the singly omitted legs and the jointly omitted block separately."""

    def split(x):
        # Inputs are orthogonal to the retained product q (x) r.
        a, b = x @ r, q.T @ x
        return a, b, x-a @ r.T-q @ b

    a, b, c = split(delta)
    d, e, f = split(gradient)
    z = np.zeros_like(delta)
    if len(q) > q.shape[1]:
        z += _rank(a, d, floor) @ r.T
    if len(r) > r.shape[1]:
        z += q @ _rank(b, e, floor)
    if len(q) > q.shape[1] and len(r) > r.shape[1]:
        # A joint direction contributes on both missing legs.
        z += _rank(c, f, floor)/np.sqrt(2.)
    return .5*(z-z.T) if wedge else z
