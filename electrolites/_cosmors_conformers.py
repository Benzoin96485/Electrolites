"""Neutral conformers in a liquid with a common conductor energy convention."""
from numbers import Integral

import numpy as np
from scipy.special import logsumexp

from ._cosmors_response import _properties, response
from ._population import host, real_array
from .cosmors import KJ, R, Segments, _liquid


def _groups(conformers):
    try:
        groups = tuple(tuple(g) for g in conformers)
    except TypeError as exc:
        raise ValueError('provide one sequence of conformers per component') from exc
    if not groups or any(not g or not all(isinstance(m, Segments) for m in g) for g in groups):
        raise ValueError('expected nonempty groups of Segments')
    for g in groups:
        if any(not np.array_equal(np.sort(m.z), np.sort(g[0].z)) for m in g[1:]):
            raise ValueError('conformers within a component must have identical elemental composition')
        for m in g:
            # Account for nine-decimal corrected charges in ORCA files.
            if abs(m.charge.sum()) > 1.e-7+(len(m.charge)+1)*5.1e-10:
                raise ValueError('conformer equilibria require neutral surfaces')
    return groups


def _nested(groups, values, name):
    if len(values) != len(groups):
        raise ValueError(f'one set of {name} per component is required')
    arrays = [real_array(np, host(v), name) for v in values]
    if any(a.shape != (len(g),) for a, g in zip(arrays, groups)):
        raise ValueError(f'assign {name} to each conformer')
    return arrays


def _offsets(groups, energies, degeneracies):
    if energies is None:
        offsets = []
        for g in groups:
            if len(g) == 1:
                offsets.append(np.zeros(1))
                continue
            if any(m.e_conductor is None for m in g):
                raise ValueError('supply relative energies in kJ/mol or total e_conductor in hartree')
            e = np.array([m.e_conductor for m in g])
            offsets.append((e-e.min())*KJ)
    else:
        offsets = [e-e.min() for e in _nested(groups, energies, 'energies')]
    if degeneracies is None:
        degeneracies = [np.ones(len(g)) for g in groups]
    weights = _nested(groups, degeneracies, 'degeneracies')
    if any(np.any(w <= 0.) for w in weights):
        raise ValueError('conformer degeneracies must be positive')
    return offsets, weights


def _stability(pmap, y, jac):
    """Hessian of the homogeneous liquid projected onto internal conversions.

    Scale by sqrt(y) to make the ideal entropy the identity. For each active
    species project out its conserved amount (the corresponding sqrt(p)).
    Absent components have no influence on curvature.
    """
    root = np.sqrt(pmap)
    t = np.sqrt(y)[:, None]*(np.eye(len(y))-root @ root.T)
    hess = np.eye(len(y))+t.T @ jac @ t
    eig = np.linalg.eigvalsh(.5*(hess+hess.T))[0]
    if not eig > 1.e-8:
        raise RuntimeError('unstable or singular conformer equilibrium')
    return float(eig)


def _stationary(groups, x, t, offsets, weights, settings, max_cycle):
    """Newton iteration in dimensionless conductor-reference chemical potentials."""
    m = tuple(a for g in groups for a in g)
    sizes = [len(g) for g in groups]
    owner = np.repeat(np.arange(len(x)), sizes)
    ind = np.arange(len(m))
    parts = np.cumsum(sizes)[:-1]
    energies = np.concatenate(offsets)
    ideal = np.log(np.concatenate(weights))-energies/(R*t)
    if not np.all(np.isfinite(ideal)):
        raise ValueError('invalid reduced energies for the requested temperature')

    def evaluate(v):
        q = np.array([-logsumexp(b) for b in np.split(ideal-v, parts)])
        p = np.exp(ideal-v+q[owner])
        y = p*x[owner]
        state = response(m, y, t, 'conductor', **settings)
        residual = v-state['ln_gamma']
        return np.max(abs(residual)), residual, p, y, state

    v = np.zeros(len(m))
    trial = evaluate(v)
    for cycle in range(1, max_cycle+1):
        norm, residual, p, y, state = trial
        jac = state['dln_gamma_dn']
        pmap = np.zeros((len(m), len(x)))
        pmap[ind, owner] = p
        covariance = np.diag(p)-pmap @ pmap.T
        # dy = P dx - Y dv. Y is block-diagonal, with each block x_i
        # times the covariance of the normalized conformer populations.
        lhs = np.eye(len(m))+jac @ (x[owner, None]*covariance)
        if len(m) == len(x):
            # No internal degrees of freedom. The first evaluation is exact.
            norm = 0.
            break
        if norm < 2.e-11:
            break
        if cycle == max_cycle:
            raise RuntimeError('conformer equilibrium did not converge')
        dv = np.linalg.solve(lhs, residual)
        for step in 2.**-np.arange(12):
            candidate = v-step*dv
            trial = evaluate(candidate)
            if trial[0] < norm*(1.-1.e-4*step):
                v = candidate
                break
        else:
            raise RuntimeError('conformer Newton iteration failed to reduce the residual')

    curvature = _stability(pmap, y, jac)
    q = np.array([-logsumexp(b) for b in np.split(ideal-state['ln_gamma'], parts)])
    # Temperature forcing is multiplied by -RT^2. The relative conductor
    # energies are held fixed. Solve for all temperature and amount sources
    # together, including the adjustment of each equilibrium population.
    sources = np.column_stack((state['partial_h_misfit'], state['partial_h_hb'],
                               energies, jac @ pmap))
    deriv = np.linalg.solve(lhs, sources)
    if not np.isfinite(deriv).all() or not np.allclose(lhs @ deriv, sources, atol=1.e-9, rtol=1.e-9):
        raise RuntimeError('inconsistent conformer response')
    h = pmap.T @ deriv[:, :3]
    dp_dt = covariance @ deriv[:, :3].sum(axis=1)/(R*t*t)
    dp_dn = -covariance @ deriv[:, 3:]
    return dict(q=q, h=h, jac=pmap.T @ deriv[:, 3:], p=tuple(np.split(p, parts)),
                dT=tuple(np.split(dp_dt, parts)), dn=tuple(np.split(dp_dn, parts)),
                residual=float(norm), iterations=cycle, curvature=curvature)


def equilibrium(conformers, x, temperature, energies, degeneracies, step, combinatorial,
                backend, max_memory, max_cycle):
    if not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1:
        raise ValueError('max_cycle must be a positive integer')
    groups = _groups(conformers)
    x, t, _, _ = _liquid([g[0] for g in groups], x, temperature, 'pure', backend)
    offsets, weights = _offsets(groups, energies, degeneracies)
    settings = dict(step=step, combinatorial=combinatorial, backend=backend, max_memory=max_memory)
    mixed = _stationary(groups, x, t, offsets, weights, settings, max_cycle)
    pure = [_stationary([g], np.ones(1), t, [e], [w], settings, max_cycle)
            for g, e, w in zip(groups, offsets, weights)]
    lng = mixed['q']-np.array([s['q'][0] for s in pure])
    h = mixed['h']-np.vstack([s['h'] for s in pure])
    out = _properties(x, t, lng, mixed['jac'], h.sum(axis=1), True)
    all_states = [mixed, *pure]
    out.update(partial_h_misfit=h[:, 0], partial_h_hb=h[:, 1], partial_h_conformer=h[:, 2],
               populations=mixed['p'], pure_populations=tuple(s['p'][0] for s in pure),
               dpopulations_dT=mixed['dT'], dpopulations_dn=mixed['dn'],
               dpure_populations_dT=tuple(s['dT'][0] for s in pure),
               iterations=tuple(s['iterations'] for s in all_states),
               residual=max(s['residual'] for s in all_states),
               min_curvature=min(s['curvature'] for s in all_states))
    return out
