"""Follow CIS target spaces through complete low-energy EE-ADC(2) windows.

The objective, residual bounds and differences from the ORCA 7 controls
are in docs/M3_ADC_CIS_HOMING.md.
"""
from copy import copy
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import adc_ee, radc_count, uadc_count
from ._population import array_module, host

__all__ = ['select', 'Selection', 'Window']


@dataclass(frozen=True)
class Window:
    """Group scores and bounds for one audited prefix, all indices zero based."""

    attempts: tuple
    adc_groups: tuple
    scores: np.ndarray
    errors: np.ndarray
    tail: np.ndarray
    assignment: tuple
    lower: float
    alternative_upper: float
    resolved: bool
    edge_count: int | None = None


@dataclass(frozen=True)
class Selection:
    """Unmodified energy-ordered ADC parent, CIS eigensystem and assignment."""

    adc: object
    cis_energy: np.ndarray
    cis_vectors: np.ndarray
    cis_groups: tuple
    windows: tuple

    @property
    def matches(self):
        """Whole ADC groups, in the order of the requested CIS groups."""
        last = self.windows[-1]
        return tuple(last.adc_groups[j] for j in last.assignment)

    @property
    def indices(self):
        """Index array for adc.E, adc.P, the columns of adc.U and other properties."""
        return np.asarray([i for group in self.matches for i in group], dtype=int)


def _integrals(adc, es, unrestricted, xp):
    # Reuse the same fitted or conventional transformation as the spectral
    # count, without constructing the virtual ladder for another property solve.
    if xp is np:
        parent = copy(adc)
        parent.compute_properties, parent.approx_trans_moments = False, True
        return parent.transform_integrals()
    if unrestricted:
        from .uadc_gpu import _eris
        model = copy(es)
        model.approx_trans_moments = True
        return _eris(model)
    return adc.transform_integrals() if adc.with_df is not None else adc._conventional(False)


def _cis_matrix(adc, triplet):
    """Independent first-order singles matrix with the ADC active orbitals and fit."""
    es = adc._adc_es
    unrestricted = hasattr(es, 'mo_energy_a')
    xp = array_module(es.mo_energy_a if unrestricted else es.mo_energy)
    eris = _integrals(adc, es, unrestricted, xp)

    def diagonal(eps, nocc, oovv, ovvo, weight):
        delta = (eps[nocc:]-eps[:nocc, None]).ravel()
        block = -xp.asarray(oovv[:]).transpose(0, 2, 1, 3)
        if weight:
            block += weight*xp.asarray(ovvo[:]).transpose(0, 1, 3, 2)
        matrix = block.reshape(len(delta), len(delta))
        idx = xp.arange(len(delta))
        matrix[idx, idx] += delta
        return matrix

    if unrestricted:
        i, j = es._nocc
        a = diagonal(es.mo_energy_a, i, eris.oovv, eris.ovvo, 0 if triplet else 1)
        if triplet:
            rows = getattr(adc, '_core_masks', None)
            if rows is not None:
                idx = xp.flatnonzero(xp.repeat(xp.asarray(rows[0]), es._nvir[0]))
                a = a[idx[:, None], idx]
            return a
        b = diagonal(es.mo_energy_b, j, eris.OOVV, eris.OVVO, 1)
        ab = xp.asarray(eris.ovVO[:]).transpose(0, 1, 3, 2).reshape(len(a), len(b))
        return xp.vstack((xp.hstack((a, ab)), xp.hstack((ab.T, b))))
    a = diagonal(es.mo_energy, es._nocc, eris.oovv, eris.ovvo, 2)
    if hasattr(adc, '_holes'):
        idx = xp.asarray(adc._space.singles)
        a = a[idx[:, None], idx]
    return a


def _cis(adc, triplet, targets, margin):
    matrix = _cis_matrix(adc, triplet)
    xp = array_module(matrix)
    if max(targets) >= len(matrix):
        raise ValueError(f'CIS indices must be smaller than {len(matrix)}')
    if not bool(xp.allclose(matrix, matrix.T, atol=1.e-10, rtol=0.)):
        raise RuntimeError('expected a real symmetric CIS matrix')
    energy, basis = xp.linalg.eigh(matrix)
    if (not float(xp.linalg.norm(matrix @ basis-basis*energy)) < 1.e-8
            or not bool(xp.allclose(basis.T @ basis, xp.eye(len(basis)), atol=1.e-10, rtol=0.))):
        raise RuntimeError('invalid CIS eigenpairs')
    values = host(energy)
    if np.any(np.diff(values) < 0):
        raise RuntimeError('unordered CIS energies')
    cuts = np.flatnonzero(np.diff(values) > 2*margin)+1
    groups = np.split(np.arange(len(values)), cuts)
    requested = tuple(dict.fromkeys(tuple(map(int, groups[np.searchsorted(cuts, i, side='right')]))
                                    for i in targets))
    return values, host(basis), requested


def _coordinates(adc, triplet):
    """Singles rows, full physical Gram and number of independent configurations."""
    u = adc.U
    gram = u.T @ u
    if hasattr(adc._adc_es, 'mo_energy_a'):
        if triplet:
            n = adc._nocc[0]*adc._nvir[0]
            singles = np.sqrt(.5)*(u[:n]-u[n:2*n])
            if hasattr(adc, '_core_masks'):
                singles = singles[np.repeat(adc._core_masks[0], adc._nvir[0])]
            return singles, gram, adc.triplet_dimension
        n = int(np.dot(adc._nocc, adc._nvir))
        return u[:n], gram, len(u)
    no, nv = adc._nocc, adc._nvir
    n = no*nv
    # The RHF doubles metric is I-Pab/2. Exchange one column at a time
    # so the extra storage is independent of the number of roots.
    doubles = u[n:]
    for j, col in enumerate(doubles.T):
        exchanged = col.reshape(no, no, nv, nv).swapaxes(2, 3)
        gram[:, j] -= .5*(doubles.T @ exchanged.ravel())
    if hasattr(adc, '_holes'):
        return u[adc._space.singles], gram, adc.dimension
    return u[:n], gram, n+n*(n+1)//2


def _projection(overlaps, gram, residuals, gap):
    """Squared norms of projections onto a computed span and its error bound."""
    if not gap > 0. or not np.isfinite(overlaps).all() or not np.isfinite(residuals).all():
        raise RuntimeError('invalid spectral gap or projector data')
    gram = .5*(gram+gram.T)
    smallest = np.linalg.eigvalsh(gram)[0]
    if not smallest > .5:
        raise RuntimeError('dependent ADC vectors in the physical metric')
    # The span is invariant under arbitrary rotations. Correct the observed
    # Gram rather than assuming exact orthonormality of the reported columns.
    z = np.linalg.solve(np.linalg.cholesky(gram), overlaps.T)
    score = np.sum(z*z, axis=0)
    error = np.linalg.norm(residuals)/(gap*np.sqrt(smallest))
    return np.clip(score, 0., 1.), float(min(1., error))


def _optimal(scores):
    """One column per row. Negative infinity forbids an edge."""
    if len(scores) > scores.shape[1]:
        return ()
    try:
        _, cols = linear_sum_assignment(scores, maximize=True)
    except ValueError:  # infeasible after removing a matched edge
        return ()
    return tuple(map(int, cols))


def _assign(scores, errors, tail, ranks, sizes, unseen, tolerance):
    """Maximum total projection with separate upper bounds on all competitors."""
    feasible = np.equal.outer(ranks, sizes)
    chosen = _optimal(np.where(feasible, scores, -np.inf))
    if not chosen:
        return (), 0., np.inf, False
    rows = np.arange(len(ranks))
    selected = np.maximum(0., scores[rows, chosen]-errors[list(chosen)])
    lower = float(np.sum(selected))
    upper = np.where(feasible, np.minimum(1., scores+errors), -np.inf)
    # Give each row its own possible unseen group. This relaxation also
    # covers all cases where several rows compete for the same unseen group.
    hidden = np.full((len(rows), len(rows)), -np.inf)
    hidden[rows, rows] = np.where(np.asarray(ranks) <= unseen, tail, -np.inf)
    upper = np.column_stack((upper, hidden))
    best = -np.inf
    for i, j in enumerate(chosen):
        keep = upper[i, j]
        upper[i, j] = -np.inf
        cols = _optimal(upper)
        if cols:
            best = max(best, float(np.sum(upper[rows, cols])))
        upper[i, j] = keep
    resolved = lower > best+tolerance and float(np.min(selected)) > tolerance
    return chosen, lower, best, resolved


def _window(adc, triplet, cis, groups, tolerance):
    report = adc.rank_check
    n = len(adc.E)
    if (not report['complete'] or not np.array_equal(report['order'], np.arange(n))
            or not np.array_equal(report['observed'], report['expected'])):
        raise RuntimeError('incomplete ADC energy window')
    singles, gram, dimension = _coordinates(adc, triplet)
    targets = np.column_stack([np.linalg.qr(cis[:, group])[0] for group in groups])
    overlap = targets.T @ singles
    ranks = list(map(len, groups))
    offsets = np.cumsum([0]+ranks)
    ranges, bounds = report['observed'], report['bounds']
    adc_groups = tuple(tuple(range(i, j)) for i, j in ranges)
    scores = np.empty((len(groups), len(ranges)))
    errors = np.empty(len(ranges))

    def average(weights):
        return np.add.reduceat(weights, offsets[:-1])/ranks

    for g, (i, j) in enumerate(ranges):
        # Counts rule out any omitted intermediate states, so the nearest
        # external eigenvalue must lie in the neighboring group or above
        # the last upper threshold. Use the weaker of the two separations.
        left = adc.E[i]-bounds[g-1, 1] if i else np.inf
        right = (bounds[g+1, 0] if j < n else bounds[g, 1])-adc.E[j-1]
        weights, errors[g] = _projection(overlap[:, i:j], gram[i:j, i:j],
                                        adc.residual[i:j], min(left, right))
        scores[:, g] = average(weights)
    tail = np.zeros(len(groups))
    if dimension > n:
        weights, error = _projection(overlap, gram, adc.residual, bounds[-1, 1]-adc.E[-1])
        tail = np.clip(1.-average(weights)+error, 0., 1.)
    outcome = _assign(scores, errors, tail, ranks, list(map(len, adc_groups)),
                      dimension-n, tolerance)
    return Window(adc.window_sizes, adc_groups, scores, errors, tail, *outcome), dimension


def select(mf, targets=(0,), *, nroots=None, max_roots=None, margin=1.e-6,
           assignment_tol=1.e-8, **options):
    """Match whole CIS groups to different equal-size EE-ADC(2) groups.

    targets are distinct zero-based CIS indices. Any member selects the
    whole group. Repeated groups are collapsed in first-request order.
    Both spectra use overlapping ±margin intervals in hartree. nroots
    defaults to the length of targets. max_roots limits energy-window
    expansion and defaults to max(2*nroots, nroots+8, max(targets)+4).
    assignment_tol is a positive minimum score and uniqueness margin.

    Other keywords go to adc_ee.solve, including frozen, auxbasis, gpu,
    triplet, solver and closed-shell CVS options. Rank checks are required.
    On success result.indices selects the assigned states from result.adc.
    The parent remains in adiabatic energy order. See result.windows for
    bounds on omitted weight and competing assignments. Raise RuntimeError
    if a unique match cannot be established within the requested budget.
    """
    if (not isinstance(targets, (list, tuple, np.ndarray)) or np.ndim(targets) != 1
            or not len(targets) or not all(isinstance(i, Integral) and not isinstance(i, bool)
                                           and i >= 0 for i in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError('provide distinct nonnegative CIS indices')
    targets = tuple(map(int, targets))
    n = len(targets) if nroots is None else nroots
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
        raise ValueError('nroots must be a positive integer')
    if max_roots is None:
        max_roots = max(2*int(n), int(n)+8, max(targets)+4)
    if 'verify_count' in options:
        raise ValueError('CIS homing always verifies spectral counts')
    tol = adc_ee._positive(assignment_tol, 'assignment_tol')
    triplet = options.get('triplet', False)
    windows = []
    while True:
        adc = adc_ee.solve(mf, n, max_roots=max_roots, margin=margin, **options)
        if not windows:
            energy, basis, groups = _cis(adc, triplet, targets, margin)
        window, dimension = _window(adc, triplet, basis, groups, tol)
        if window.resolved and len(adc.E) < dimension:
            # An omitted root just outside the last count interval could
            # join its multiplet in a larger solve. Require two additional
            # margins beyond the upper edge of the last enclosure.
            counter = uadc_count if hasattr(adc._adc_es, 'mo_energy_a') else radc_count
            edge = adc.rank_check['bounds'][-1, 1]+2*margin
            count = int(counter.below(adc, [edge])['count'][0])
            if not len(adc.E) <= count <= dimension:
                raise RuntimeError('inconsistent outer spectral count')
            window = replace(window, edge_count=count, resolved=count == len(adc.E))
        windows.append(window)
        if window.resolved:
            return Selection(adc, energy, basis, groups, tuple(windows))
        limit = min(dimension, max_roots)
        if len(adc.E) >= limit:
            raise RuntimeError(f'CIS assignment unresolved at {len(adc.E)} roots '
                               f'(lower {window.lower:.8g}, competitor upper '
                               f'{window.alternative_upper:.8g}). Check multiplicities, '
                               'residuals and max_roots.')
        n = min(limit, max(len(adc.E)+1, 3*len(adc.E)//2, window.edge_count or 0))
        del adc
