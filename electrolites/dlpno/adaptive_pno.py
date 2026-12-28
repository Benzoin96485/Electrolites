"""Experimental, center-only CC PNO expansion for a soft Boys rotation."""
from dataclasses import dataclass

import numpy as np
from pyscf import lo
from scipy.linalg import expm

from .reference_cpu import boys_curvature
from .selection import Selection, SelectionError, _Decisions, _json, _prepare


@dataclass(frozen=True)
class PNOPlan:
    """One fixed branch. Each increase is (occupied pair, old rank, new rank)."""

    selection: Selection
    scaled_curvature: float
    weights: tuple
    orbitals: tuple
    increases: tuple
    response_speeds: tuple = ()
    additional_pairs: tuple = ()

    @property
    def extra_rank(self):
        return sum(new - old for _, old, new in self.increases)


def _cover(weights, coverage):
    """Cover a fraction of the rotation, including ties at the boundary."""
    if coverage == 1.:
        return tuple(range(len(weights)))
    descending = np.sort(weights)[::-1]
    cumulative = np.cumsum(descending)
    boundary = descending[np.searchsorted(cumulative, coverage * cumulative[-1])]
    keep = (weights >= boundary) | np.isclose(weights, boundary, rtol=1e-8, atol=1e-14)
    return tuple(map(int, np.flatnonzero(keep)))


def _virtual_spaces(solver, ref, rotation, min_overlap):
    """Use a nonstationary occupied rotation only for a center screening pilot."""
    base, _, _, _, choices = _prepare(solver, ref, 'project', min_overlap)
    base.c_lmo = base.c_lmo @ rotation
    base._selection = _Decisions(choices, True)
    base.stop_after = 'mp2'
    if not np.isfinite(base.kernel()):
        raise FloatingPointError('Nonfinite local MP2 pilot')
    base.recompute_pnos()
    return {(int(i), int(j)): base.orb.C_pao[:, base.pao[p]] @ base.X[p]
            for p, (i, j) in enumerate(base.pl.pairs) if i <= j}


def _projector_speed(left, right, metric, step):
    """Principal-angle speed, independent of rotations within either frame."""
    residual = right - left @ (left.T @ metric @ right)
    return float(np.sqrt(np.sum(residual * (metric @ residual))) / (2 * step))


def _response(solver, ref, generator, step, min_overlap):
    minus, plus = [_virtual_spaces(solver, ref, expm(dx * generator), min_overlap)
                   for dx in (-step, step)]
    metric = solver.mf.get_ovlp()
    speeds = [(pair, _projector_speed(left, plus[pair], metric, step))
              for pair, left in minus.items()]
    if not all(np.isfinite(v) for _, v in speeds):
        raise FloatingPointError('Nonfinite projector response')
    return tuple(sorted(speeds, key=lambda item: -item[1]))


def _supplement(speeds, orbitals, fraction=.95):
    """Cover residual projector motion after crediting all incident pairs."""
    total = sum(v*v for _, v in speeds)
    if total <= 1.e-20:
        return ()
    remaining = [(p, v) for p, v in speeds if not set(p).intersection(orbitals)]
    missing = sum(v*v for _, v in remaining) - (1. - fraction)*total
    if missing <= 0.:
        return ()
    # Speeds are descending. Keep near ties together at the last pair.
    partial = np.cumsum([v*v for _, v in remaining])
    threshold = remaining[np.searchsorted(partial, missing)][1]
    return tuple(p for p, v in remaining if v >= threshold*(1. - 1.e-6))


class _Expand(_Decisions):
    """Apply the ordinary CC truncation rule only to selected pairs."""

    def __init__(self, choices, active, extra=()):
        super().__init__(choices.copy(), True)
        self.active = frozenset(active)
        self.extra = frozenset(extra)
        self.expansions = []

    def rank(self, stage, labels, proposed, occupations):
        if stage == 'pno_cc' and (self.active.intersection(labels) or labels in self.extra):
            key = 'pno_cc/%d,%d' % labels
            old = self.previous.get(key)
            if type(old) is not int or not 1 <= old <= len(occupations):
                raise SelectionError(f'Invalid reference rank for {key}')
            if proposed > old:
                self.previous[key] = int(proposed)
                self.expansions.append((tuple(map(int, labels)), old, int(proposed)))
        return super().rank(stage, labels, proposed, occupations)


def plan_cc_pnos(solver, reference, *, curvature_cutoff=.05, coverage=.95,
                 pno_cutoff=1.e-8, trace=.999, energy=.997, min_overlap=.98,
                 response_step=None):
    """Propose CC ranks at the geometry of an existing Boys selection.

    Below curvature_cutoff, use the lowest scaled Boys mode (mapped back
    to occupied rotations) to select orbitals with cumulative weight
    coverage. A pair touching any selected orbital can only grow, within
    its existing MP2 space. coverage=1 includes every retained pair on
    trigger. Optionally supply response_step in radians for two additional
    MP2 pilots. Include extra pairs until the retained set covers 95% of
    the squared projector speeds. All thresholds are experimental. There
    is no CC solve here.

    Use evaluate(solver, plan.selection, gradient=True) at the center
    and replay that selection at every displacement. The plan is discrete
    and must not be differentiated or recomputed inside a stencil.
    """
    if response_step is not None and not 0. < response_step < np.inf:
        raise ValueError('Expected a positive finite occupied rotation step')
    if reference is None or getattr(solver, 'stop_after', None) is not None:
        raise ValueError('Supply a CC driver and a center selection')
    if not (0. < coverage <= 1. and 0. <= curvature_cutoff < np.inf and
            0. <= pno_cutoff < np.inf and 0. <= trace <= 1. and 0. <= energy <= 1.):
        raise ValueError('Invalid curvature, coverage or CC truncation thresholds')
    base, _, _, _, choices = _prepare(solver, reference, 'project', min_overlap)
    data = reference._decode()
    if not np.allclose(base.mol.atom_coords(), data['xyz'], atol=1.e-10, rtol=0.):
        raise SelectionError('Plan CC ranks at the reference geometry')
    keys = {k for k in choices if k.startswith('pno_cc/')}
    if not keys:
        raise SelectionError('Selection has no CC ranks')
    c = base.c_lmo
    info, mode = boys_curvature(base.mol, c)
    curvature = info['scaled_curvature']
    if not len(mode):
        return PNOPlan(reference, curvature, (0.,)*c.shape[1], (), ())
    a = lo.Boys(base.mol, c).unpack_uniq_var(mode)
    weights = .5 * np.sum(a*a, axis=1)
    shares = tuple(map(float, weights))
    if curvature >= curvature_cutoff:
        return PNOPlan(reference, curvature, shares, (), ())

    active = _cover(weights, coverage)
    speeds, extra = (), ()
    if response_step is not None:
        speeds = _response(solver, reference, a, response_step, min_overlap)
        extra = _supplement(speeds, active)
    decisions = base._selection = _Expand(choices, active, extra)
    base.stop_after = 'mp2'
    if not np.isfinite(base.kernel()):
        raise FloatingPointError('Nonfinite local MP2 energy')
    # Reuse the solver's diagonal/core scaling, completeness criteria
    # and degeneracy checks. Leave upstream MP2 and downstream TNOs fixed.
    base.opt.update(T_CUT_PNO=pno_cutoff, T_CUT_TRACE=trace, T_CUT_ENERGY=energy)
    base.recompute_pnos()
    if not keys.issubset(decisions.used):
        raise SelectionError('CC ranks missing from the MP2 replay')
    data['choices'].update({k: decisions.used[k] for k in keys})
    return PNOPlan(Selection(_json(data)), curvature, shares, active,
                   tuple(decisions.expansions), speeds, extra)
