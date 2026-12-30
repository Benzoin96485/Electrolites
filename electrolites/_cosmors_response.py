"""Implicit COSMOSPACE derivatives for a fixed collection of liquid profiles."""
import numpy as np

from ._population import host
from .cosmors import (R, T0, _combinatorial, _interaction_terms, _liquid, _log_projection,
                      _positive, _solve)


def _profiles(molecules, step, xp, max_memory):
    """Merge *exact* duplicates, retaining all zero-concentration probe types."""
    budget = _positive(max_memory, 'max_memory')
    blocks, area = zip(*(m.types(step) for m in molecules))
    features = np.vstack([np.column_stack(b) for b in blocks])
    unique, inverse = np.unique(features, axis=0, return_inverse=True)
    n, k = len(molecules), len(unique)
    # Dense contact kernel, products and factorization workspace. Also bound
    # molecular RHS/outputs in mixtures with many copies of a small profile.
    mb = 8.e-6*(14*k*k+16*k*n+12*n*n)
    if mb > budget:
        raise MemoryError(f'COSMOSPACE response with {k} segment types needs about {mb:.1f} MB '
                          f'(max_memory={budget:g} MB). Use a coarser step or raise max_memory.')
    types = tuple(xp.asarray(a) for a in (*unique[:, :2].T, *unique[:, 2:].T.astype(bool)))
    weights = np.zeros((n, k))
    indices = np.repeat(np.arange(n), [len(w) for w in area])
    np.add.at(weights, (indices, inverse.ravel()), np.concatenate(area))
    return types, xp.asarray(weights)


def _distribution(types, area, x, p, temperature, xp):
    """Solve only on the positive support, then project the probes onto it."""
    amounts = xp.asarray(x) @ area
    total = amounts.sum()
    present = amounts > 0.
    mix = tuple(a[present] for a in types)
    share = amounts[present]/total
    log_g = xp.empty(len(amounts))
    log_g[present] = _solve(mix, share, p, temperature, xp)
    if len(share) < len(amounts):
        probes = tuple(a[~present] for a in types)
        log_g[~present] = -_log_projection(probes, mix, xp.log(share)+log_g[present],
                                          p, temperature, xp)
    return log_g, present, share, total


def _contacts(types, log_g, present, share, p, temperature, xp, area=None, total=None):
    """Mean contact energies and (optionally) responses of all log activities.

    W_ab = C_ab X_b, C_ab = Γ_a Γ_b exp(-G_ab / RT). The composition
    forcing needs C even for contacts *between* two absent probe types.
    The linear system itself only needs columns with X_b > 0.
    """
    k = len(log_g)
    ct = p['c_hb_t']
    factor = 1.-ct+ct*T0/temperature
    cusp = abs(factor) <= 8.*np.finfo(float).eps*max(1., abs(ct))
    hb_h = p['c_hb']*(factor+ct*T0/temperature) if factor > 0. else 0.
    hb_g = p['c_hb']*max(0., factor)
    w = xp.empty((k, len(share)))
    energy = xp.empty((k, 2))
    if area is not None:
        size = area.sum(axis=1)
        rhs = xp.empty((k, len(area)+2))
    rows = max(1, 1_000_000//k)
    for start in range(0, k, rows):
        b = slice(start, start+rows)
        mf, hb = _interaction_terms([t[b] for t in types], types, p, xp)
        free = p['a_eff']*(mf+hb_g*hb)
        logs = log_g[b, None]+log_g[None, :]-free/(R*temperature)
        if area is not None:
            if float(xp.max(logs)) > np.log(np.finfo(float).max):
                raise FloatingPointError('segment composition response exceeds floating-point range')
            # dX_b/d(n_j/n) = (A_jb - A_j X_b) / total and sum_b W_ab = 1.
            rhs[b, 2:] = (size-xp.exp(logs) @ area.T)/total
        if cusp and p['c_hb'] and bool(xp.any(hb[:, present] != 0.)):
            raise ValueError('temperature derivative is undefined at the hydrogen-bond cutoff')
        prob = xp.exp(logs[:, present]+xp.log(share))
        w[b] = prob
        energy[b, 0] = p['a_eff']*xp.sum(prob*mf[:, present], axis=1)
        energy[b, 1] = p['a_eff']*hb_h*xp.sum(prob*hb[:, present], axis=1)
    if float(xp.max(abs(w.sum(axis=1)-1.))) > 1.e-9:
        raise RuntimeError('inconsistent COSMOSPACE contact probabilities')
    if area is None:
        return energy
    rhs[:, :2] = energy
    lhs = w[present]+xp.eye(len(share))
    if xp is np:
        active = xp.linalg.solve(lhs, rhs[present])
    else:
        from cupyx import errstate
        with errstate(linalg='raise'):
            active = xp.linalg.solve(lhs, rhs[present])
    # The missing rows have identity diagonal and no other absent columns.
    derivative = rhs-w @ active
    error = xp.max(abs(derivative[present]-active), axis=0)
    if not bool(xp.all(error <= 1.e-9*(1.+xp.max(abs(rhs), axis=0)))):
        raise RuntimeError('inconsistent COSMOSPACE response equations')
    derivative[present] = active
    return energy, derivative


def _pure(types, area, p, temperature, xp):
    """The pure component's partial molar and mean contact energies coincide."""
    keep = area > 0.
    t = tuple(a[keep] for a in types)
    a = area[keep]
    share = a/a.sum()
    g = _solve(t, share, p, temperature, xp)
    h = _contacts(t, g, xp.ones(len(g), dtype=bool), share, p, temperature, xp)
    return xp.concatenate([(a @ g).reshape(1), .5*(a @ h)])/p['a_eff']


def _properties(x, t, log_gamma, jac, partial, excess):
    out = dict(ln_gamma=log_gamma, dln_gamma_dn=jac, dln_gamma_dT=-partial/(R*t*t),
               partial_h=partial)
    if excess:
        g, h = R*t*float(x @ log_gamma), float(x @ partial)
        out.update(g_excess=g, h_excess=h, s_excess=(h-g)/t)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise FloatingPointError('nonfinite COSMOSPACE response')
    return out


def response(molecules, x, temperature, reference, step, combinatorial, backend, max_memory):
    """Evaluate a single composition including exact infinite dilution."""
    x, t, p, xp = _liquid(molecules, x, temperature, reference, backend)
    types, area = _profiles(molecules, step, xp, max_memory)
    log_g, present, share, total = _distribution(types, area, x, p, t, xp)
    energy, deriv = _contacts(types, log_g, present, share, p, t, xp, area, total)
    reduced = area/p['a_eff']
    lng = reduced @ log_g
    h = reduced @ deriv[:, :2]
    contact = .5*(reduced @ energy)
    if reference == 'pure':
        pure = xp.stack([_pure(types, a, p, t, xp) for a in area])
        lng -= pure[:, 0]
        h -= pure[:, 1:]
        contact -= pure[:, 1:]
    lng, jac = host(lng), host(reduced @ deriv[:, 2:])
    partial, contact = host(h), host(contact)
    if combinatorial:
        comb, j_comb = _combinatorial(molecules, x, p, response=True)
        lng += comb
        jac += j_comb
    out = _properties(x, t, lng, jac, partial.sum(axis=1), reference == 'pure')
    out.update(partial_h_misfit=partial[:, 0], partial_h_hb=partial[:, 1],
               contact_h_misfit=contact[:, 0], contact_h_hb=contact[:, 1],
               contact_h=contact.sum(axis=1))
    return out
