"""Experimental interpolation across one CC PNO rank boundary at a time."""
from dataclasses import dataclass

import numpy as np

from . import reverse as ad
from .selection import Selection, SelectionError, _Decisions, _json, _prepare, evaluate
from .setup import asnumpy


@dataclass(frozen=True)
class PNOWeight:
    """Inclusion weight and optional nuclear derivative in inverse bohr."""

    value: float
    gradient: np.ndarray | None
    margins: tuple


@dataclass(frozen=True)
class PNOInterpolation:
    """Interpolated total energy (Eh) and optional gradient (Eh/bohr)."""

    energy: float
    gradient: np.ndarray | None
    weight: PNOWeight
    low_energy: float | None
    high_energy: float | None


def _scalar(x):
    return float(asnumpy(ad.primal(x)))


def _gate(margin, width):
    if _scalar(margin) <= -width:
        return 0.
    if _scalar(margin) >= width:
        return 1.
    # Evaluate only the lower half of the polynomial to avoid overshoot.
    upper = _scalar(margin) > 0.
    x = .5 + (-margin if upper else margin) / (2. * width)
    y = x*x*x*(10. + x*(6.*x - 15.))
    return 1. - y if upper else y


def _scores(state, pair, low):
    """Criteria for retaining orbital low + 1 after the first low PNOs."""
    opt = state.opt
    p = state.pl.ij[pair]
    t, k = state.T[p], state.K[p]
    i, j = pair
    tt = 2*t - t.T
    density = tt @ t.T + tt.T @ t
    cut = opt['T_CUT_PNO']
    if i == j:
        density = .5 * density
        cut *= opt['T_CUT_PNO_DIAG_SCALE']
    if i < state.ncore_scale or j < state.ncore_scale:
        cut *= opt['T_CUT_PNO_CORE_SCALE']
    if not 0. < cut < np.inf:
        raise ValueError('Expected a positive finite scaled PNO cutoff')
    if not max(1, opt['MIN_PNOS']) <= low < len(t):
        raise SelectionError('Rank boundary outside the accessible CC PNO space')
    vals, vecs = (ad.eigh if isinstance(t, ad.Variable) else np.linalg.eigh)(density)
    spectrum = asnumpy(ad.primal(vals))[::-1]
    tol = 32*len(vals)*np.finfo(float).eps*max(abs(spectrum))
    for n in (low, low+1):
        if n < len(vals) and abs(spectrum[n-1]-spectrum[n]) <= tol:
            raise SelectionError('CC PNO interpolation splits a degenerate subspace')
    scores = [abs(vals[-low-1])/cut - 1.]
    trace, energy = opt['T_CUT_TRACE'], opt['T_CUT_ENERGY']
    if not (0. <= trace < 1. and 0. <= energy < 1.):
        raise ValueError('Trace and energy targets must be in [0, 1)')
    if trace:
        total = vals.sum()
        if _scalar(total) <= 0.:
            raise SelectionError('Undefined PNO trace fraction')
        scores.append((trace - vals[-low:].sum()/total)/(1. - trace))
    if energy:
        total = abs((k*tt).sum())
        if _scalar(total) == 0.:
            raise SelectionError('Undefined PNO energy fraction')
        u = vecs[:, -low:]
        retained = abs(((u.T @ k @ u)*(u.T @ tt @ u)).sum())
        scores.append((energy - retained/total)/(1. - energy))
    return scores, cut


def cc_pno_weight(solver, reference, pair, low, *, width, gradient=False,
                  tracking='project', min_overlap=.98):
    """Probe a conditional CC rank switch using only iterative local MP2.

    The pair is an ordered label i <= j. The two ranks are low and low+1.
    Positive margins request the higher rank. Margins are in units of the
    occupation cutoff, allowed discarded trace and allowed discarded energy,
    in that order, omitting disabled criteria. A quintic gate for each is
    combined as one minus the product of exclusion weights.
    """
    if not 0. < width < 1.:
        raise ValueError('PNO half-width must be in (0, 1)')
    if reference is None or getattr(solver, 'stop_after', None) is not None:
        raise ValueError('Supply a CC driver and a reference selection')
    if (not isinstance(pair, tuple) or len(pair) != 2 or not all(type(i) is int for i in pair)
            or not 0 <= pair[0] <= pair[1] or type(low) is not int):
        raise ValueError('Expected integer pair (i, j) with 0 <= i <= j and integer low')
    base, _, _, _, choices = _prepare(solver, reference, tracking, min_overlap, gradient=gradient)
    if choices.get('pno_cc/%d,%d' % pair) not in (low, low+1):
        raise SelectionError('Reference must contain the target pair at one of the two ranks')
    base._selection = _Decisions(choices, True)
    base.stop_after = 'mp2'
    stats = {}

    def objective(state):
        scores, cut = _scores(state, pair, low)
        stats['margins'] = tuple(map(_scalar, scores))
        if not np.all(np.isfinite(stats['margins'])):
            raise SelectionError('Nonfinite PNO margins')
        # Keep a scalar on the tape even when every gate is saturated.
        w = 0.*scores[0]
        for margin in scores:
            w = w + (1. - w)*_gate(margin, width)
        stats['weight'] = _scalar(w)
        # Occupations scale quadratically with the amplitudes. Normalize
        # the reverse seed to remove the 1/(width * sqrt(cut)) sensitivity
        # before the implicit solves, then undo this constant scaling.
        stats['scale'] = width * np.sqrt(cut)
        if not stats['scale'] > 0.:
            raise ValueError('PNO width and cutoff lead to an underflowing scale')
        return w * stats['scale']

    if gradient:
        g = base.nuc_grad_method(level='mp2')._kernel(None, mp2_observable=objective)
        g = g / stats['scale']
        if not np.isfinite(g).all():
            raise FloatingPointError('Nonfinite CC PNO weight gradient')
    else:
        if not np.isfinite(base.kernel()):
            raise FloatingPointError('Nonfinite local MP2 energy')
        objective(base)
        g = None
    return PNOWeight(stats['weight'], g, stats['margins'])


def interpolate_cc_pno(solver, reference, pair, low, *, width, gradient=False,
                       tracking='project', min_overlap=.98):
    """Blend complete fixed-rank solves for one specified CC PNO boundary.

    Freeze all other choices, including MP2 ranks and triples. Each active
    branch solves the coupled equations independently. The derivative
    includes (E_high - E_low) times the analytic weight gradient.
    """
    options = dict(gradient=gradient, tracking=tracking, min_overlap=min_overlap)
    w = cc_pno_weight(solver, reference, pair, low, width=width, **options)
    data = reference._decode()

    def branch(n):
        data['choices']['pno_cc/%d,%d' % pair] = n
        return evaluate(solver, Selection(_json(data)), **options)

    if w.value == 0.:
        a = branch(low)
        return PNOInterpolation(a.energy, a.gradient, w, a.energy, None)
    if w.value == 1.:
        b = branch(low+1)
        return PNOInterpolation(b.energy, b.gradient, w, None, b.energy)
    a, b = branch(low), branch(low+1)
    delta = b.energy - a.energy
    g = None
    if gradient:
        g = (1.-w.value)*a.gradient + w.value*b.gradient + delta*w.gradient
    return PNOInterpolation(a.energy + w.value*delta, g, w, a.energy, b.energy)
