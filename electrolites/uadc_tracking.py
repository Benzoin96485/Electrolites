"""Follow UADC(2) transition character between molecular geometries.

Use UADCTracker.update(adc) after a converged PySCF or Electrolites
calculation with full moments. See docs/M3_UADC_TRACKING.md for the
one-to-one assignment and the separate whole-subspace mode.
"""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from numbers import Integral, Real

import numpy as np
from pyscf import gto
from scipy.optimize import linear_sum_assignment

from ._population import array_module, host
from .uadc_population import _backend, _check_roots, _groups

__all__ = ['UADCTracker', 'Selection']


@dataclass(frozen=True)
class Selection:
    """Indices in the current root order, or previous indices on rejection.

    overlaps[i,j] is signed and compares the last transported direction i
    to current raw root j. weights gives the squared one-body norms of all
    candidates. Right-multiply the selected columns by rotation to align
    their phases or transport the subspace. Rejection has no rotation.
    """
    indices: tuple
    accepted: bool
    weights: np.ndarray
    overlaps: np.ndarray | None = None
    rotation: np.ndarray | None = None
    principal_cosines: np.ndarray | None = None
    core_overlap: float | None = None
    reason: str | None = None

    @property
    def index(self):
        """The selected zero-based index for a single target."""
        return self.indices[0] if len(self.indices) == 1 else None

    @property
    def scores(self):
        """Absolute root overlaps, shape (number tracked, number computed)."""
        return None if self.overlaps is None else abs(self.overlaps)


@dataclass(frozen=True)
class _Frame:
    mol: object
    problem: tuple
    core: tuple
    moments: object
    gram: np.ndarray

    def aligned(self, indices, rotation):
        """Own a compact copy. Keep no references to the solver or its ISR."""
        xp = array_module(self.moments)
        chosen = self.moments[list(indices)]
        rotated = xp.asarray(rotation.T) @ chosen.reshape(len(chosen), -1)
        gram = rotation.T @ self.gram[np.ix_(indices, indices)] @ rotation
        return _Frame(self.mol.copy(), self.problem, self.core, rotated.reshape(chosen.shape), gram)


def _gram(left, right, overlap):
    """Spin direct sum with one AO metric for Dyson, two for EE."""
    xp = array_module(right)
    if xp is np:
        left = host(left)
    s = xp.asarray(overlap)
    projected = xp.asarray(left) @ s
    if projected.ndim == 4:
        projected = s.T @ projected
    a = projected.reshape(len(left), -1)
    b = right.reshape(len(right), -1)
    result = host(a @ b.T)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite ADC transition overlaps')
    return result


def _check_charged_transform(adc, es, xp):
    # A PySCF charged residual is recomputed via es.transform_integrals.
    # Its closure captures the parent ADC object, including the fit.
    if xp is np and es.method_type in ('ip', 'ea') and (
            es.with_df is not adc.with_df or es._scf is not adc._scf
            or es.transform_integrals != adc.transform_integrals):
        raise ValueError('charged ADC reference, fit or integral transform changed after the solve')


def _frame(adc):
    xp, es, _, label = _backend(adc, allow_ee_df=True, allow_charged_df=True)
    _check_charged_transform(adc, es, xp)
    e = host(es.E)
    if (e.ndim != 1 or not e.size or e.dtype.kind != 'f' or not np.isfinite(e).all()
            or es.U.ndim != 2 or es.U.shape[1] != len(e) or es.P.shape != e.shape
            or len(es.X) != 2 or len(es.mo_coeff) != 2):
        raise ValueError('expected a finite UADC spectrum and both spin blocks')
    _check_roots(adc, xp, es, list(range(len(e))))

    mol = es.mol
    ee = es.method_type == 'ee'
    overlap = xp.asarray(mol.intor_symmetric('int1e_ovlp'))
    shape = (len(e), 2, mol.nao) + ((mol.nao,) if ee else ())
    ao = xp.empty(shape, dtype=xp.float64)
    for spin, (c, x) in enumerate(zip(es.mo_coeff, es.X, strict=True)):
        if (c.ndim != 2 or c.shape[0] != mol.nao or c.dtype.kind != 'f'
                or not bool(xp.allclose(c.T @ overlap @ c, xp.eye(c.shape[1]),
                                        rtol=0., atol=1.e-7))):
            raise ValueError('expected real orthonormal active UHF orbitals')
        n = c.shape[1]
        if x.shape != ((len(e), n, n) if ee else (n, len(e))):
            raise ValueError('UADC transition moments do not match the active space')
        # Use the ordered particle-by-hole D_0k convention of uadc_population.
        ao[:, spin] = c @ x.swapaxes(1, 2) @ c.T if ee else x.T @ c.T
    gram = _gram(ao, ao, overlap)
    gram = .5 * (gram + gram.T)
    if ee:
        if not bool(xp.allclose(xp.einsum('nspq,pq->ns', ao, overlap), 0., atol=1.e-7)):
            raise ValueError('nonzero EE transition electron count')
        dip = xp.asarray(mol.intor('int1e_r', comp=3))
        mu = xp.einsum('nspq,xpq->nx', ao, dip)
        strength = 2./3 * e * host((mu**2).sum(axis=1))
    else:
        strength = gram.diagonal()
    if not np.allclose(strength, host(es.P), atol=1.e-8, rtol=1.e-7):
        raise ValueError('UADC transition moments disagree with their strengths')

    core = ()
    if label.startswith('CVS-'):
        # PySCF CVS-IP uses the active prefix. Electrolites also permits
        # noncontiguous spin-specific selections in the original orbitals.
        if hasattr(adc, '_core_masks'):
            indices = tuple(np.flatnonzero(mask) for mask in adc._core_masks)
        else:
            indices = (np.arange(es.ncvs),)*2
        core = tuple(host(c[:, idx]).copy() for c, idx in zip(es.mo_coeff, indices, strict=True))
    atoms = tuple((mol.atom_pure_symbol(i), mol.atom_charge(i)) for i in range(mol.natm))
    problem = (label, mol.charge, mol.spin, tuple(adc._scf.nelec), atoms,
               tuple(c.shape[1] for c in core), getattr(adc, 'correlate_core', None),
               getattr(adc, 'include_double_core', None))
    return e, _Frame(mol, problem, core, ao, gram)


def _unit(x):
    """Round unit cosines within numerical noise, including at threshold=1."""
    if not np.isfinite(x).all() or np.any(abs(x) > 1.+1.e-7):
        raise ValueError('invalid ADC transition cosine')
    return np.where(1.-abs(x) < 1.e-12, np.sign(x), x)


def _whitener(gram, floor, *, full=False):
    """Orthonormalize observable directions, or require a full inverse root."""
    w, v = np.linalg.eigh(gram)
    keep = w >= max(floor, 64 * np.finfo(float).eps * len(w) * max(1., w[-1]))
    if full:
        return (v / np.sqrt(w)) @ v.T if keep.all() else None
    return v[:, keep] / np.sqrt(w[keep])


def _isolated(scores, threshold, tie):
    """Maximum total overlap among injective assignments above threshold."""
    cost = np.where(scores >= threshold, -scores, np.inf)
    if len(cost) > cost.shape[1]:
        return None
    try:
        rows, cols = linear_sum_assignment(cost)
    except ValueError:  # infeasible
        return None
    # Any distinct assignment omits at least one winning edge.
    best = cost[rows, cols].sum()
    for i, j in zip(rows, cols, strict=True):
        value, cost[i, j] = cost[i, j], np.inf
        try:
            alt = linear_sum_assignment(cost)
            if cost[alt].sum() <= best + tie:
                return None
        except ValueError:
            pass
        cost[i, j] = value
    return tuple(map(int, cols))


def _subspace(projected, gram, groups, floor, threshold, tie):
    """Maximize the smallest principal cosine over complete clusters."""
    size = len(projected)
    best, runner_up, winner = -np.inf, -np.inf, None
    remaining = np.cumsum([len(g) for g in reversed(groups)])[::-1]

    def search(start, selected):
        nonlocal best, runner_up, winner
        for i in range(start, len(groups)):
            if len(selected) + remaining[i] < size or runner_up >= 1.-tie:
                return
            indices = tuple(sorted(selected + groups[i]))
            if len(indices) > size:
                continue
            root = _whitener(gram[np.ix_(indices, indices)], floor, full=True)
            if root is None:
                continue
            overlap = projected[:, indices] @ root
            u, s, vh = np.linalg.svd(overlap, full_matrices=False)
            s = _unit(s)
            # Enlarging a candidate span can only decrease its minimum
            # projection on the old space. Gram minima interlace as well.
            if s[-1] < max(threshold, best-tie):
                continue
            if len(indices) < size:
                search(i+1, indices)
            elif s[-1] > best:
                runner_up, best = best, s[-1]
                winner = indices, vh.T @ u.T, s
            else:
                runner_up = max(runner_up, s[-1])

    search(0, ())
    if winner is None or best-runner_up <= tie:
        return None
    # A strong unselected multiplet can hide a better partial match.
    # Never split it or use individual directions in its arbitrary basis.
    for group in groups:
        if len(group) > 1 and group[0] not in winner[0]:
            w = _whitener(gram[np.ix_(group, group)], floor)
            if w.shape[1] and np.linalg.norm(projected[:, group] @ w, 2) >= best-tie:
                return None
    return winner


class _ADCTracker:
    """Shared assignment and transport of AO transition frames."""

    def __init__(self, indices=(0,), *, subspace=False, threshold=.5, min_weight=1.e-3,
                 degeneracy_tol=1.e-8, ambiguity_tol=1.e-8, core_threshold=.7):
        try:
            indices = tuple(indices)
        except TypeError as exc:
            raise ValueError('provide a sequence of ADC root indices') from exc
        if (not indices or any(isinstance(i, bool) or not isinstance(i, Integral)
                               or i < 0 for i in indices) or len(set(indices)) != len(indices)):
            raise ValueError('select distinct nonnegative ADC root indices')
        if not isinstance(subspace, bool | np.bool_):
            raise ValueError('subspace must be boolean')
        for name, value in (('threshold', threshold), ('core_threshold', core_threshold),
                            ('min_weight', min_weight), ('degeneracy_tol', degeneracy_tol),
                            ('ambiguity_tol', ambiguity_tol)):
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not np.isfinite(value) or value < 0):
                raise ValueError(f'{name} must be finite and nonnegative')
        if not 0 < threshold <= 1 or not 0 < core_threshold <= 1 or min_weight == 0:
            raise ValueError('use thresholds in (0, 1] and a positive min_weight')
        self._indices = tuple(map(int, indices))
        self._reference = None
        self.subspace = bool(subspace)
        self.threshold = float(threshold)
        self.min_weight = float(min_weight)
        self.degeneracy_tol = float(degeneracy_tol)
        self.ambiguity_tol = float(ambiguity_tol)
        self.core_threshold = float(core_threshold)

    @property
    def indices(self):
        return self._indices

    def update(self, adc):
        """Track all computed candidates. Check accepted before using indices."""
        with self.trial(adc) as result:
            return result

    @contextmanager
    def trial(self, adc):
        """Commit only after acceptance and a normal exit from the context."""
        previous = self._reference
        energies, frame = self._frame(adc)
        result = self._propose(energies, frame)
        if result.accepted:
            saved = frame.aligned(result.indices, result.rotation)
        del frame
        yield result
        if result.accepted:
            if self._reference is not previous:
                raise RuntimeError('tracker changed during a pending trial')
            self._reference, self._indices = saved, result.indices

    def _propose(self, energies, frame):
        old = self._reference
        gram = frame.gram
        weights = gram.diagonal().copy()
        indices = self.indices
        floor = self.min_weight
        if old is None:
            _groups(energies, indices, self.subspace, self.degeneracy_tol)
            if self.subspace:
                block = gram[np.ix_(indices, indices)]
                weak = _whitener(block, floor, full=True) is None
            else:
                weak = np.any(weights[list(indices)] < floor)
            if weak:
                raise ValueError('insufficient independent one-body weight for initial selection')
            return Selection(indices, True, weights, rotation=np.eye(len(indices)))
        if frame.problem != old.problem:
            raise ValueError('keep atoms, charge, spin, ADC sector and CVS model fixed')

        cross = gto.intor_cross('int1e_ovlp', old.mol, frame.mol)
        raw = _gram(old.moments, frame.moments, cross)
        unit_old = raw / np.sqrt(old.gram.diagonal())[:, None]
        overlaps = np.divide(unit_old, np.sqrt(weights.clip(min=0.)),
                             out=np.zeros_like(raw), where=weights >= floor)
        choice = Selection(indices, False, weights, overlaps=_unit(overlaps))
        if frame.core:
            score = min(np.linalg.svd(a.T @ cross @ b, compute_uv=False)[-1]
                        for a, b in zip(old.core, frame.core, strict=True))
            choice = replace(choice, core_overlap=float(_unit(score)))
            if choice.core_overlap < self.core_threshold:
                return replace(choice, reason='CVS core space changed')

        groups = _groups(energies, range(len(energies)), True, self.degeneracy_tol)
        if self.subspace:
            root = _whitener(old.gram, floor, full=True)
            if root is None:
                raise ValueError('saved ADC subspace has insufficient one-body weight')
            match = _subspace(root @ raw, gram, groups, floor, self.threshold,
                              self.ambiguity_tol)
            if match is None:
                return replace(choice, reason='weak, incomplete or ambiguous subspace')
            indices, rotation, cosines = match
        else:
            scores = choice.scores
            ambiguous = set()
            for group in groups:
                if len(group) > 1:
                    # An arbitrary orthogonal mixing can spread the best
                    # direction across many roots. Bound each by projection
                    # on the entire observable block before assigning.
                    w = _whitener(gram[np.ix_(group, group)], floor)
                    norms = np.linalg.norm(unit_old[:, group] @ w, axis=1)
                    scores[:, group] = _unit(norms)[:, None]
                    ambiguous.update(group)
            indices = _isolated(scores, self.threshold, self.ambiguity_tol)
            if indices is None or ambiguous.intersection(indices):
                return replace(choice, reason='weak, degenerate or ambiguous assignment')
            rotation = np.diag(np.sign(choice.overlaps[np.arange(len(indices)), indices]))
            cosines = None
        return replace(choice, indices=indices, accepted=True, rotation=rotation,
                       principal_cosines=cosines)


class UADCTracker(_ADCTracker):
    """Follow isolated UADC(2) roots or one fixed-dimensional subspace.

    Indices start at zero. By default, assign each target to a distinct
    isolated root. With subspace=True, choose a union of complete energy
    clusters by its worst principal cosine and align the entire space.
    Degeneracy tolerance is in hartree. min_weight applies to the squared
    transition norm or pole strength, never to the EE oscillator strength.
    """
    _frame = staticmethod(_frame)
