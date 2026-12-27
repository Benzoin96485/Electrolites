"""Select one well-conditioned PAO column set across a finite stencil."""
from dataclasses import dataclass

import numpy as np

from .orbital_response import validate_reference
from .selection import Selection, SelectionError, _json, _prepare
from .setup import pivoted_cholesky


@dataclass(frozen=True)
class PivotPlan:
    """Center selection, changed domain keys and worst normalized metric eigenvalues."""

    selection: Selection
    changed: tuple
    worst_before: float
    worst_after: float


def _metric(base):
    # Same occupied projector and column normalization as setup.Orbitals.
    mf = validate_reference(base)
    s = mf.get_ovlp()
    co = mf.mo_coeff[:, mf.mo_occ > 0]
    p = np.eye(len(s)) - co @ (co.T @ s)
    norm2 = np.diag(p.T @ s @ p)
    if not np.all(np.isfinite(norm2) & (norm2 > 0.)):
        raise SelectionError('Invalid projected atomic orbital norms')
    p = p / np.sqrt(norm2)[None, :]
    return p.T @ s @ p


def _common_columns(metrics, domain, original, cut, minimum):
    """Try the original first, then same-rank Cholesky sets from this stencil."""
    if (not original or original != sorted(set(original)) or original[0] < 0
            or original[-1] >= len(domain)):
        raise SelectionError('Invalid reference PAO column indices')
    blocks = []
    indices = np.ix_(domain, domain)
    for s in metrics:
        block = s[indices]
        scale = 1. / np.sqrt(np.diag(block))
        blocks.append(block * scale[:, None] * scale[None, :])

    def score(columns):
        use = np.ix_(columns, columns)
        return min(float(np.linalg.eigvalsh(sn[use])[0]) for sn in blocks)

    before = score(original)
    if before > minimum:
        return original, before, before
    candidates = {tuple(sorted(pivoted_cholesky(sn, cut))) for sn in blocks}
    best, after = original, before
    for columns in sorted(candidates):
        if len(columns) != len(original) or columns == tuple(original):
            continue
        value = score(columns)
        if value > after:
            best, after = list(columns), value
    if not after > minimum:
        raise SelectionError(f'No common same-rank PAO candidate for domain {domain} '
                             f'above {minimum:g} (best {after:.3g})')
    return best, before, after


def common_pivots(solver, reference, *neighbors, minimum=1.e-10,
                  tracking='project', min_overlap=.98):
    """Plan common PAO pivots from fresh converged RHF drivers, without CC solves.

    Supply the center first, followed by all displaced drivers. For each
    domain keep the reference columns if their normalized PAO metric exceeds
    the requested eigenvalue floor everywhere. Otherwise choose the same-rank
    Cholesky proposal with the largest worst-case minimum eigenvalue among
    the supplied geometries. Fail if none qualifies. This finite candidate
    search gives no guarantee between samples. Other choices remain fixed.

    Re-evaluate the entire stencil, including the center, with plan.selection.
    """
    if reference is None or not neighbors:
        raise ValueError('Supply a reference and at least one displaced driver')
    if not 1.e-12 <= minimum < 1.:
        raise ValueError('PAO minimum must be in [1e-12, 1)')
    data = reference._decode()
    metrics = []
    for point in (solver, *neighbors):
        base, *_ = _prepare(point, reference, tracking, min_overlap)
        if not metrics and not np.allclose(base.mol.atom_coords(), data['xyz'], rtol=0., atol=1.e-10):
            raise SelectionError('First driver must be at the reference geometry')
        metrics.append(_metric(base))
    changes = []
    before = after = np.inf
    choices = data['choices']
    for key, old in choices.items():
        if not key.startswith('pivots/'):
            continue
        domain = tuple(map(int, key.split('/')[1].split(',')))
        if min(domain) < 0 or max(domain) >= len(metrics[0]) or len(set(domain)) != len(domain):
            raise SelectionError('Invalid PAO domain')
        pivots, lo, hi = _common_columns(metrics, domain, old, solver.opt['S_CUT'], minimum)
        if pivots != old:
            choices[key] = pivots
            changes.append(key)
        before, after = min(before, lo), min(after, hi)
    if not np.isfinite(after):
        raise SelectionError('No reference PAO domains')
    return PivotPlan(Selection(_json(data)) if changes else reference, tuple(changes), before, after)
