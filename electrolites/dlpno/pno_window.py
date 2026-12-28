"""Experimental interpolation across one MP2 or CC PNO rank boundary at a time."""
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


def _distances(mol):
    xyz = mol.atom_coords()
    i, j = np.triu_indices(mol.natm, k=1)
    dr = xyz[i] - xyz[j]
    lengths = np.linalg.norm(dr, axis=1)
    if not np.all(np.isfinite(lengths) & (lengths > 0.)):
        raise ValueError('Invalid interatomic distances in gap model')
    return i, j, lengths, dr/lengths[:, None]


@dataclass(frozen=True)
class LinearizedGap:
    """Local energy gap in Eh, linear in changes of interatomic distances."""

    atoms: tuple
    value: float
    distances: np.ndarray
    slopes: np.ndarray
    residual_rms: float

    @classmethod
    def fit(cls, mol, value, gradient, *, rcond=1.e-7):
        """Project a high-minus-low gradient onto distance derivatives.

        Fit once at the anchor. Inspect residual_rms (Eh/bohr) before use.
        The dense least-squares fit is intended for small local experiments.
        """
        g = np.asarray(gradient, dtype=float)
        if (g.shape != (mol.natm, 3) or not np.isfinite(g).all()
                or not np.isfinite(value) or not 0. < rcond < 1.):
            raise ValueError('Invalid energy gap, gradient or least-squares tolerance')
        i, j, lengths, u = _distances(mol)
        jac = np.zeros((len(i), mol.natm, 3))
        jac[np.arange(len(i)), i] = u
        jac[np.arange(len(i)), j] = -u
        matrix = jac.reshape(len(i), 3*mol.natm).T
        slopes = np.linalg.lstsq(matrix, g.ravel(), rcond=rcond)[0]
        rms = np.sqrt(np.mean((matrix @ slopes - g.ravel())**2))
        return cls(tuple(mol.elements), float(value), lengths, slopes, float(rms))

    def at(self, mol):
        """Return the gap and its Cartesian gradient, in Eh and Eh/bohr."""
        if tuple(mol.elements) != self.atoms:
            raise ValueError('Gap model requires the original atom order and elements')
        i, j, lengths, u = _distances(mol)
        g = np.zeros((mol.natm, 3))
        rows = u*self.slopes[:, None]
        np.add.at(g, i, rows)
        np.add.at(g, j, -rows)
        return self.value + self.slopes @ (lengths-self.distances), g


@dataclass(frozen=True)
class PNOInterpolation:
    """Interpolated total energy (Eh) and optional gradient (Eh/bohr)."""

    energy: float
    gradient: np.ndarray | None
    weight: PNOWeight
    low_energy: float | None
    high_energy: float | None
    gap_weight: PNOWeight | None = None
    gap_gradient: np.ndarray | None = None

    def linearize_gap(self, mol, *, rcond=1.e-7):
        """Fit the two endpoint differences at this result's geometry."""
        if self.gap_gradient is None or self.low_energy is None or self.high_energy is None:
            raise ValueError('Gap fitting needs both endpoint gradients at the anchor')
        return LinearizedGap.fit(mol, self.high_energy-self.low_energy,
                                 self.gap_gradient, rcond=rcond)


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


def _inclusion(margins, width):
    # Keep a scalar on the tape even when every gate is saturated.
    w = 0.*margins[0]
    for margin in margins:
        w = w + (1. - w)*_gate(margin, width)
    return w


def _initial_pair(state, pair, tracked):
    """Build just the target semicanonical pair in the frozen refined domains."""
    from .local import LocalDLPNO
    from .ref_rhf import RefDLPNO

    if tracked:
        state.setup()
    else:
        # Use the host equations with the driver's local RI provider, also
        # for GPU energy drivers. This path honors the reference PAO pivots.
        LocalDLPNO.setup(state)
    if pair[1] >= state.n or not state._selection.previous.get('pairs/keep/%d,%d' % pair):
        raise SelectionError('Target pair missing from the refined MP2 list')
    keep = np.eye(state.n, dtype=bool)
    keep[pair] = keep[pair[::-1]] = True
    dom = state.domains(state.opt['T_CUT_MKN'], state.opt['T_CUT_DO'])
    RefDLPNO.set_pairs(state, keep, dom)
    p = state.pl.ij[pair]
    _, _, k, t = state._K_pao(p) if tracked else RefDLPNO._K_pao(state, p)
    return t, k


def _scores(state, pair, low, *, initial=None):
    """Criteria for retaining orbital low + 1 after the first low PNOs."""
    opt = state.opt
    suffix = '_MP2' if initial is not None else ''
    if initial is None:
        p = state.pl.ij[pair]
        t, k = state.T[p], state.K[p]
    else:
        t, k = initial
    i, j = pair
    tt = 2*t - t.T
    density = tt @ t.T + tt.T @ t
    cut = opt['T_CUT_PNO'+suffix]
    if i == j:
        density = .5 * density
        cut *= opt['T_CUT_PNO_DIAG_SCALE']
    if i < state.ncore_scale or j < state.ncore_scale:
        cut *= opt['T_CUT_PNO_CORE_SCALE']
    if not 0. < cut < np.inf:
        raise ValueError('Expected a positive finite scaled PNO cutoff')
    if not max(1, opt['MIN_PNOS']) <= low < len(t):
        raise SelectionError('Rank boundary outside the accessible PNO space')
    vals, vecs = (ad.eigh if isinstance(t, ad.Variable) else np.linalg.eigh)(density)
    spectrum = asnumpy(ad.primal(vals))[::-1]
    tol = 32*len(vals)*np.finfo(float).eps*max(abs(spectrum))
    # The iterative MP2 energy test uses the first low-1 PNOs, just
    # as in RefDLPNO._lmp2_pno_pair. Trace always uses the first low.
    ne = low - int(initial is not None)
    trace, energy = opt['T_CUT_TRACE'+suffix], opt['T_CUT_ENERGY'+suffix]
    boundaries = (low, low+1, ne) if energy and 0 < ne < low else (low, low+1)
    for n in boundaries:
        if n < len(vals) and abs(spectrum[n-1]-spectrum[n]) <= tol:
            raise SelectionError('PNO interpolation splits a degenerate subspace')
    scores = [abs(vals[-low-1])/cut - 1.]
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
        retained = 0.
        if ne:
            u = vecs[:, -ne:]
            retained = abs(((u.T @ k @ u)*(u.T @ tt @ u)).sum())
        scores.append((energy - retained/total)/(1. - energy))
    return scores, cut


def _weight(solver, reference, pair, low, *, stage, width, gradient, tracking, min_overlap):
    if not 0. < width < 1.:
        raise ValueError('PNO half-width must be in (0, 1)')
    if reference is None or getattr(solver, 'stop_after', None) is not None:
        raise ValueError('Supply a CC driver and a reference selection')
    if (not isinstance(pair, tuple) or len(pair) != 2 or not all(type(i) is int for i in pair)
            or not 0 <= pair[0] <= pair[1] or type(low) is not int):
        raise ValueError('Expected integer pair (i, j) with 0 <= i <= j and integer low')
    base, _, _, _, choices = _prepare(solver, reference, tracking, min_overlap, gradient=gradient)
    if choices.get(f'pno_{stage}/{pair[0]},{pair[1]}') not in (low, low+1):
        raise SelectionError('Reference must contain the target pair at one of the two ranks')
    base._selection = _Decisions(choices, True)
    base.stop_after = 'mp2'
    stats = {}

    def objective(state):
        if stage == 'mp2':
            initial = _initial_pair(state, pair, gradient)
        else:
            energy = state.kernel()
            if not np.isfinite(_scalar(energy)):
                raise FloatingPointError('Nonfinite local MP2 energy')
            initial = None
        scores, cut = _scores(state, pair, low, initial=initial)
        stats['margins'] = tuple(map(_scalar, scores))
        if not np.all(np.isfinite(stats['margins'])):
            raise SelectionError('Nonfinite PNO margins')
        w = _inclusion(scores, width)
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
            raise FloatingPointError('Nonfinite PNO weight gradient')
    else:
        objective(base)
        g = None
    return PNOWeight(stats['weight'], g, stats['margins'])


def cc_pno_weight(solver, reference, pair, low, *, width, gradient=False,
                  tracking='project', min_overlap=.98):
    """Probe a conditional CC rank switch after iterative local MP2.

    For an ordered pair i <= j, positive margins favor low+1 over low.
    Margins are in units of the occupation cutoff, allowed discarded
    trace and allowed discarded energy, omitting disabled criteria.
    """
    return _weight(solver, reference, pair, low, stage='cc', width=width, gradient=gradient,
                   tracking=tracking, min_overlap=min_overlap)


def mp2_pno_weight(solver, reference, pair, low, *, width, gradient=False,
                   tracking='project', min_overlap=.98):
    """Probe one MP2 rank switch before iterative local MP2.

    Use the semicanonical pair density and the MP2 occupation, trace and
    energy tests. The latter has the same one-orbital lag as the driver.
    See cc_pno_weight for the sign and units of the returned margins.
    """
    return _weight(solver, reference, pair, low, stage='mp2', width=width, gradient=gradient,
                   tracking=tracking, min_overlap=min_overlap)


def _interpolate(solver, reference, pair, low, *, stage, width, gradient, tracking,
                 min_overlap, cc_ranks, gap, gap_width):
    model_gradient = None
    if isinstance(gap, LinearizedGap):
        if gap_width is None:
            raise ValueError('A linearized gap requires gap_width')
        gap, model_gradient = gap.at(solver.mol)
    if gap_width is None:
        if gap != 0.:
            raise ValueError('A nonzero reference gap requires gap_width')
    elif not (0. < width <= gap_width < 1. and np.isfinite(gap)):
        raise ValueError('Expected a finite gap and 0 < width <= gap_width < 1')
    options = dict(gradient=gradient, tracking=tracking, min_overlap=min_overlap)
    w = _weight(solver, reference, pair, low, stage=stage, width=width, **options)
    data = reference._decode()
    key = 'pno_cc/%d,%d' % pair
    if stage == 'mp2':
        current = data['choices'].get(key)
        if cc_ranks is None:
            cc_ranks = (current, current)
        minimum = max(1, solver.opt['MIN_PNOS'])
        if (not isinstance(cc_ranks, tuple) or len(cc_ranks) != 2
                or any(type(n) is not int or not minimum <= n <= low+i
                       for i, n in enumerate(cc_ranks))
                or current not in cc_ranks):
            raise SelectionError('Expected two available CC ranks including the reference rank')
    broad = None
    if gap_width is not None:
        if gap_width == width:
            broad = w
        elif gradient:
            # Independent reverse seeds are needed when several margins
            # contribute. The energy-only path can reuse the same scores.
            broad = _weight(solver, reference, pair, low, stage=stage, width=gap_width, **options)
        else:
            broad = PNOWeight(_inclusion(w.margins, gap_width), None, w.margins)

    def branch(i):
        data['choices'][f'pno_{stage}/{pair[0]},{pair[1]}'] = low+i
        if cc_ranks is not None:
            data['choices'][key] = cc_ranks[i]
        return evaluate(solver, Selection(_json(data)), **options)

    a = branch(0) if w.value < 1. else None
    b = branch(1) if w.value > 0. else None
    ea = a.energy if a is not None else None
    eb = b.energy if b is not None else None
    gap_gradient = None
    if a is None or b is None:
        active = a if b is None else b
        energy, g = active.energy, active.gradient
    else:
        delta = eb-ea
        energy = ea + w.value*delta
        g = None
        if gradient:
            gap_gradient = b.gradient-a.gradient
            g = (1.-w.value)*a.gradient + w.value*b.gradient + delta*w.gradient
    # Spread the modeled part of the gap over a broader interval. This
    # term can still respond when the narrow gate has already saturated.
    if broad is not None:
        energy += gap*(broad.value-w.value)
        if gradient:
            g = g + gap*(broad.gradient-w.gradient)
            if model_gradient is not None:
                g = g + (broad.value-w.value)*model_gradient
    if not np.isfinite(energy) or (g is not None and not np.isfinite(g).all()):
        raise FloatingPointError('Nonfinite PNO interpolation result')
    return PNOInterpolation(energy, g, w, ea, eb, broad, gap_gradient)


def interpolate_cc_pno(solver, reference, pair, low, *, width, gradient=False,
                       tracking='project', min_overlap=.98, gap=0., gap_width=None):
    """Blend complete solves at CC PNO ranks low and low+1.

    Keep all other choices fixed. Optionally supply a high-minus-low
    energy gap in Eh or a LinearizedGap and a broader gap_width. The energy
    gains gap*(w_broad - w) with the full product-rule derivative.
    Use the same calibration at every displacement.
    """
    return _interpolate(solver, reference, pair, low, stage='cc', width=width,
                        gradient=gradient, tracking=tracking, min_overlap=min_overlap,
                        cc_ranks=None, gap=gap, gap_width=gap_width)


def interpolate_mp2_pno(solver, reference, pair, low, *, width, gradient=False,
                        tracking='project', min_overlap=.98, cc_ranks=None,
                        gap=0., gap_width=None):
    """Blend complete solves at MP2 PNO ranks low and low+1.

    By default the downstream CC rank stays fixed. Pass cc_ranks=(r0, r1)
    to switch that same pair's CC rank together with the MP2 rank. All
    other choices remain frozen. See interpolate_cc_pno for gap alignment.
    """
    return _interpolate(solver, reference, pair, low, stage='mp2', width=width,
                        gradient=gradient, tracking=tracking, min_overlap=min_overlap,
                        cc_ranks=cc_ranks, gap=gap, gap_width=gap_width)
