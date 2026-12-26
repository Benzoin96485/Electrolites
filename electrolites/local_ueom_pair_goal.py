"""Adaptive spin-pair Lambda domains for a fixed weighted EOM observable.

Choose one spin of IP or EA for signed Dyson residues, or spin-conserving
neutral roots for signed oscillator strengths. Only Lambda is refined.
The convergence test uses its full equation. Estimates are diagnostics.
"""
from dataclasses import dataclass, replace

import numpy as np

from . import bt_eom, local_eom, local_uee_pair as ee, local_ueom_pair_dyson as dy
from . import local_ueom_ri as ri
from ._local_eom_multiplets import check_tolerance
from ._local_eom_space import _array, _integer
from ._local_uee_pair_refine import assess, check_size
from ._local_ueom_pair_goal import Charged, Model, Neutral, _pack, forward

__all__ = ['Step', 'Path', 'estimate', 'refine']


@dataclass(frozen=True)
class Step:
    """Observable, full bra equation and the retained dual solve.

    dual is the retained solution for the unscaled property gradient.
    dual_residual uses a unit gradient as in the iterative solve.
    pair_* and strong follow bra.space.pairs. pair_bounds bound the
    linearized Fock contributions only, not the actual observable error.
    """
    bra: dy.Bra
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


def _positive(x, label):
    if (isinstance(x, bool) or not isinstance(x, (int, float, np.number))
            or not np.isrealobj(x) or not np.isfinite(x) or x <= 0):
        raise ValueError(f'{label} must be finite and positive')


def _target(roots, weights, resolution, allow_sensitive):
    """Check the supplied root window and flag basis-dependent selections."""
    if not isinstance(roots, (ee.Roots, ri.LocalRoots, local_eom.Roots)):
        raise TypeError('expected unrestricted charged or spin-conserving neutral roots')
    if roots.left is None:
        raise ValueError('paired left and right roots are required')
    e, x, y = [_array(row, 'EOM roots') for row in (roots.energies, roots.right, roots.left)]
    if (e.ndim != 1 or not e.size or x.ndim != 2 or y.shape != x.shape or len(x) != len(e)
            or not np.allclose(y @ x.T, np.eye(len(e)), atol=1e-7, rtol=0.)):
        raise ValueError('expected biorthogonal paired left and right roots')
    _positive(resolution, 'resolution')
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


def _dual(problem, space, singles, obj, tol, max_cycle, guess):
    """Solve P^T K P v = P^T g / ||g|| and return the gradient scale."""
    g, norm = _pack(space, obj.singles, obj.pair, norm=True)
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


def _steps(reference, space, roots, weights, *, mode, backend, tile, cache_mb,
           graph_mb, batch_mb, resolution, allow_sensitive, min_gap, tol, max_cycle,
           target=None, add=0, coverage=1., max_steps=1, tie_tol=1e-12, floor=.01,
           warm_start=False, bra=None, max_size=None):
    _integer(max_cycle, 'max_cycle')
    _positive(tol, 'tol')
    w, gap, condition, messages = _target(roots, weights, resolution, allow_sensitive)
    p = ee.Problem(reference, mode=mode, backend=backend, tile=tile,
                   cache_mb=cache_mb, graph_mb=graph_mb, batch_mb=batch_mb)
    if space is None:
        space = p.local_space()
    check_size(space, max_size)
    singles = dy._singles(p._h)
    norm = float(np.sqrt(sum(np.sum(a*a) for a in singles)))
    steps, guess, v0 = [], None, None
    for index in range(max_steps):
        p.prepare(space)
        if bra is None:
            x, err, calls = dy._linear(p, space, singles, tol, max_cycle, guess)
            bra = dy.Bra(reference, space, x, err, None, norm, p.cache_bytes, calls)
        else:
            x = space._rows(bra.lam)
            if x.ndim != 1:
                raise ValueError('expected a single Lambda row')
            y = dy._transpose(p, space, singles, x[None])[0]+dy._source(p._h, space)
            err = float(np.linalg.norm(y))
            if not err <= tol:
                raise RuntimeError(f'supplied Lambda projected residual {err:g} exceeds {tol:g}')
            bra = replace(bra, projected_residual=err)

        cls = Neutral if isinstance(roots, ee.Roots) else Charged
        obj = cls(p._h, bra, roots, w)
        v, scale, check, count = _dual(p, space, singles, obj, tol, max_cycle, v0)
        number = add if index+1 < max_steps else 0
        model = Model(p._direct, singles, obj, scale, v, min_gap, floor, number)
        delta = dy._disconnected(space, x[None], singles)
        offsets = [f+d for f, d in zip(p._h.f, delta)]
        z, larger = assess(p._direct, (None, x[None]), offsets=offsets, model=model,
                           add=number, coverage=coverage, tie_tol=tie_tol, max_size=max_size,
                           keep_multiplets=True)
        bra = replace(bra, full_residual=float(z[0]), minimum_gap=model.minimum,
                      external_norm=float(np.sqrt(model.norm2)))
        warnings = messages
        if not scale:
            warnings += ('Zero observable gradient. Using the amplitude selector.',)
        strong = np.array([reference.strong[pair.key[2:]] for pair in space.pairs], dtype=bool)
        steps.append(Step(bra, obj.values, w, scale, scale*v, check, count,
                          model.shifts, model.bounds, model.dual, np.asarray(model.residuals),
                          np.asarray(model.norms), np.asarray(model.gaps),
                          strong, gap, condition, warnings))
        if target is None or bra.full_residual <= target or larger.size <= space.size:
            break
        if warm_start:
            guess = larger.project(space, x)
            v0 = larger.project(space, v)
        space, bra = larger, None
    return tuple(steps)


def estimate(bra, roots, *, weights=None, resolution=1e-7, allow_sensitive=False,
             min_gap=.01, mode='direct', backend='cpu', tile=32, cache_mb=None,
             graph_mb=None, batch_mb=None, tol=1e-9, max_cycle=100):
    """Decompose a first-order observable change by omitted spin pair.

    Pass a retained bra and fixed roots of one sector. The default is
    the sum over all roots. weights=[1., 0.] selects the first of two.
    Use equal weights over unresolved root groups. Only the supplied
    root window and an optional EOM window probe can be checked.
    """
    if not isinstance(bra, dy.Bra):
        raise TypeError('expected a spin pair Lambda bra from solve_lambda')
    return _steps(bra.reference, bra.space, roots, weights, bra=bra, mode=mode, backend=backend,
                  tile=tile, cache_mb=cache_mb, graph_mb=graph_mb, batch_mb=batch_mb,
                  resolution=resolution, allow_sensitive=allow_sensitive, min_gap=min_gap,
                  tol=tol, max_cycle=max_cycle)[0]


def refine(reference, roots, *, target, space=None, weights=None, resolution=1e-7,
           allow_sensitive=False, min_gap=.01, mode='direct', backend='cpu', tile=32,
           cache_mb=None, graph_mb=None, batch_mb=None, tol=1e-9, max_cycle=100,
           add=1, coverage=1., max_steps=10, tie_tol=1e-8, floor=.01, warm_start=False,
           max_size=None):
    """Choose spin-pair virtuals using the indicated fixed-root observable.

    The signed observable is the weighted sum of Dyson residues or
    oscillator strengths. floor adds positive amplitude weight in the
    normalized sensitivity metric. target always bounds the full
    Lambda residual in hartree. max_size caps the determinant count
    including singles. A tied set of singular directions can exceed add
    on a leg, subject to max_size. No correction is applied to the values.
    """
    ee._check_steps(target, add, coverage, max_steps, low=1)
    check_tolerance(tie_tol)
    _positive(floor, 'floor')
    if not isinstance(warm_start, bool):
        raise ValueError('warm_start must be a bool')
    steps = _steps(reference, space, roots, weights, mode=mode, backend=backend,
                   tile=tile, cache_mb=cache_mb, graph_mb=graph_mb, batch_mb=batch_mb,
                   resolution=resolution, allow_sensitive=allow_sensitive, min_gap=min_gap,
                   tol=tol, max_cycle=max_cycle, target=target, add=add, coverage=coverage,
                   max_steps=max_steps, tie_tol=tie_tol, floor=floor, warm_start=warm_start,
                   max_size=max_size)
    return Path(steps, target)
