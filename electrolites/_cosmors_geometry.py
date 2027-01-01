"""Adjoints for neutral 24a liquid activities on regular descriptor branches."""
import numpy as np
from scipy.spatial.distance import cdist

from . import cosmors as rs
from ._cosmors_response import _distribution
from ._population import host


def _average_pullback(m, darea, ds, dsur, block):
    """Differentiate two normalized smoothing kernels and the raw charge density.

    The width depends on the *source* area. Distances move at both ends.
    All rows of the adjoints are propagated together, including in dilution.
    """
    xyz, area = m.coords, m.area
    b, raw = area/np.pi, m.charge/area
    coords = np.zeros(ds.shape+(3,))
    density = np.zeros_like(ds)
    for start in range(0, len(b), block):
        ix = slice(start, start+block)
        r2 = cdist(xyz[ix], xyz, 'sqeuclidean')
        for radius, avg, d in ((m.parameters['r_av'], m.sigma, ds),
                               (m.parameters['r_corr'], m.surroundings, dsur)):
            u = b+radius**2
            w = b*radius**2/u*np.exp(-r2/u)
            w /= w.sum(axis=1)[:, None]
            if not np.allclose(w @ raw, avg[ix], rtol=1.e-12, atol=1.e-14):
                raise ValueError('stale screening descriptors, rebuild Segments')
            density += d[:, ix] @ w
            log = w*(raw-avg[ix, None])
            darea += d[:, ix] @ (log*(1./area+(r2/u-1.)/(np.pi*u)))
            # d ln w_ij/d x_i = -2 (x_i-x_j) / u_j.
            slope = -2.*log/u
            for k in range(3):
                edge = slope*(xyz[ix, k, None]-xyz[:, k])
                coords[:, ix, k] += d[:, ix]*edge.sum(axis=1)
                coords[:, :, k] -= d[:, ix] @ edge
    charge = density/area
    darea -= charge*raw
    return dict(coords=coords, area=darea, charge=charge, volume=np.zeros(len(ds)),
                e_diel=np.zeros(len(ds)))


def _hb_factor(p, t):
    return p['c_hb']*max(0., 1.-p['c_hb_t']+p['c_hb_t']*rs.T0/t)


def _hydrogen_margins(molecules, x, p, t, reference, tol):
    """Distance to a moving threshold in a contributing contact, in e/Å².

    Every probe sees the liquid. A component also sees its own pure
    reference. Two different absent components have no mutual contact.
    """
    if not _hb_factor(p, t):
        return [np.inf]*len(x)
    gaps = []
    for m in molecules:
        z = m.z[m.atom]
        gaps.append((-m.sigma[z == 1]-p['sigma_hb'],
                     m.sigma[np.isin(z, rs._ACCEPTORS)]-p['sigma_hb']))
    active = np.array([[np.any(v > 0.) for v in gap] for gap in gaps])
    all_roles = active.any(axis=0)
    liquid = active[x > 0.].any(axis=0)
    result = []
    for j, gap in enumerate(gaps):
        other = all_roles if x[j] else liquid
        if reference == 'pure':
            other = other | active[j]
        margin = min((abs(v).min() for v, enabled in zip(gap, other[::-1])
                      if enabled and len(v)), default=np.inf)
        if margin <= tol:
            raise ValueError('segment at an active hydrogen-bond threshold')
        result.append(float(margin))
    return result


def _profiles(molecules, step, tol, budget, xp):
    """Record each segment's four vertices or retain all individual segments.

    Never merge identical continuous descriptors. Their first variations
    need not be identical. On a grid equal vertices really are fixed types.
    """
    tags, cells, weights, margins = [], [], [], []
    if step is not None:
        step = rs._positive(step, 'step')
    for m in molecules:
        z = m.z[m.atom]
        kind = (z == 1).astype(int)+2*np.isin(z, rs._ACCEPTORS)
        if step is None:
            tag = np.column_stack((m.sigma, m.sigma_orthogonal, kind))
            tags.append(tag)
            weights.append(m.area)
            cells.append(None)
            margins.append(dict(bin=np.inf))
        else:
            _, low, part, gap = m._cells(step)
            if gap.min() <= tol:
                raise ValueError('descriptor on a bin boundary. Use step=None for the '
                                 'continuous model or evaluate away from the boundary.')
            cells.append(part)
            margins.append(dict(bin=float(gap.min()), hydrogen_bond=np.inf))
            for i, j in np.ndindex(2, 2):
                tags.append(np.column_stack((low[0]+i, low[1]+j, kind)))
                weights.append(m.area*(part[0] if i else 1.-part[0])
                               * (part[1] if j else 1.-part[1]))
    all_tags = np.concatenate(tags)
    if step is None:
        s, o, kind = all_tags.T
        back = np.arange(len(s))
    else:
        unique, back = np.unique(all_tags, axis=0, return_inverse=True)
        back = back.ravel()
        s, o, kind = step*unique[:, 0], step*unique[:, 1], unique[:, 2]
        if molecules[0].parameters['grid'] == 'surroundings':
            o -= rs.ORTHOGONAL*s
    k, n = len(s), len(molecules)
    sizes = np.array([len(m.area) for m in molecules])
    # Dense contact solve plus component derivatives on raw segments.
    mb = 8.e-6*(16*k*k+20*k*n+48*n*sizes.sum()+12*n*n)
    if mb > budget:
        raise MemoryError(f'geometry response with {k} segment types needs about {mb:.1f} MB '
                          f'(max_memory={budget:g} MB). Use a coarser step or raise max_memory.')
    entries = sizes if step is None else 4*sizes
    area = np.zeros((n, k))
    np.add.at(area, (np.repeat(np.arange(n), entries), back), np.concatenate(weights))
    index = np.split(back, np.cumsum(entries)[:-1])
    types = tuple(xp.asarray(a) for a in (s, o, kind == 1, kind == 2))
    return types, xp.asarray(area), index, cells, margins, step


def _contacts(types, present, share, log_g, p, t, xp):
    """Row-stochastic probabilities from every type to the actual support."""
    active = tuple(v[present] for v in types)
    w = xp.empty((len(log_g), len(share)))
    log = xp.log(share)+log_g[present]
    step = max(1, 1_000_000//len(share))
    for i in range(0, len(w), step):
        ix = slice(i, i+step)
        pair = rs._interaction([v[ix] for v in types], active, p, t, xp)
        w[ix] = xp.exp(log_g[ix, None]+log-pair/(rs.R*t))
    if not float(xp.max(abs(w.sum(axis=1)-1.))) < 1.e-9:
        raise RuntimeError('inconsistent COSMOSPACE contact probabilities')
    return w


def _adjoint(w, present, coefficient, xp):
    """Solve (I+W)^T y = coefficient for each output. Retain every probe."""
    y = coefficient.copy()
    lhs = w[present].T+xp.eye(w.shape[1])
    rhs = y[:, present]-y[:, ~present] @ w[~present]
    if xp is np:
        active = np.linalg.solve(lhs, rhs.T)
    else:
        from cupyx import errstate
        with errstate(linalg='raise'):
            active = xp.linalg.solve(lhs, rhs.T)
    y[:, present] = active.T
    check = (y-coefficient)[:, present]+y @ w
    err = float(xp.max(abs(check)))
    if not err <= 1.e-9*(1.+float(xp.max(abs(coefficient)))):
        raise RuntimeError('inconsistent COSMOSPACE adjoint')
    return y, err


def _descriptors(types, w, y, present, p, t, xp):
    """Contact-energy derivative on unbinned segments, including both ends."""
    lim, f, alpha = p['sigma_hb'], p['f_corr'], p['alpha']
    beta = p['a_eff']/(rs.R*t)
    hb = _hb_factor(p, t)
    s, o, donor, accept = types
    b, u, don, acc = [v[present] for v in types]
    ds, do = xp.zeros_like(y), xp.zeros_like(y)
    bs, bo = xp.zeros_like(y[:, present]), xp.zeros_like(y[:, present])
    step = max(1, 1_000_000//len(b))
    for i in range(0, len(s), step):
        ix = slice(i, i+step)
        a = s[ix, None]
        dx = .5*alpha*(2.*(a+b)+f*(o[ix, None]+u))
        g = w[ix]*(.5*alpha*f*(a+b))
        do[:, ix] += y[:, ix]*g.sum(axis=1)
        bo += y[:, ix] @ g
        row, col = dx.copy(), dx
        if hb:
            da = donor[ix, None] & acc
            ad = accept[ix, None] & don
            row += hb*(da*(a < -lim)*xp.maximum(0., b-lim)
                       +ad*(a > lim)*xp.minimum(0., b+lim))
            col += hb*(da*(b > lim)*xp.minimum(0., a+lim)
                       +ad*(b < -lim)*xp.maximum(0., a-lim))
        ds[:, ix] += y[:, ix]*(w[ix]*row).sum(axis=1)
        bs += y[:, ix] @ (w[ix]*col)
    ds[:, present] += bs
    do[:, present] += bo
    return beta*ds, beta*do


def _populations(types, area, x, p, t, reference, continuous, xp):
    """Differentiate both the direct area integral and the normalized profile."""
    log_g, present, share, total = _distribution(types, area, x, p, t, xp)
    if not bool(xp.all(share > 0)):
        raise FloatingPointError('COSMOSPACE populations below floating point range')
    a = p['a_eff']
    w = _contacts(types, present, share, log_g, p, t, xp)
    y, err = _adjoint(w, present, area/a, xp)
    direct = xp.broadcast_to(log_g/a, area.shape).copy()
    indirect = xp.broadcast_to(y.sum(axis=1)[:, None]/total, area.shape).copy()
    indirect[:, present] -= (y @ w)/(share*total)
    ds = do = None
    if continuous:
        ds, do = _descriptors(types, w, y, present, p, t, xp)
    if reference == 'pure':
        for j, row in enumerate(area):
            keep = row > 0.
            local = tuple(v[keep] for v in types)
            amounts = row[keep]
            part = amounts/amounts.sum()
            g = rs._solve(local, part, p, t, xp)
            direct[j, keep] -= g/a
            # For a pure liquid detailed balance gives y = A/(2 a_eff).
            # Hence y.(1 - W/X) vanishes; the energy derivative remains.
            if continuous:
                support = xp.ones(len(g), dtype=bool)
                pure = _contacts(local, support, part, g, p, t, xp)
                s, o = _descriptors(local, pure, amounts[None, :]/(2.*a),
                                    support, p, t, xp)
                ds[j, keep] -= s[0]
                do[j, keep] -= o[0]
    residual = host((direct*area).sum(axis=1))
    if not bool(xp.all(xp.isfinite(indirect))):
        raise FloatingPointError('COSMOSPACE population derivative out of range')
    return residual, err, host(direct), host(indirect), (host(ds), host(do)) if continuous else None


def _interpolation(m, part, step, dw):
    """Pull back four vertex areas through a bilinear cell."""
    darea, ds, do = np.zeros((3, len(dw), len(m.area)))
    corners = dw.reshape(len(dw), 4, len(m.area))
    for i, j in np.ndindex(2, 2):
        wij = corners[:, 2*i+j]
        u, v = part[0] if i else 1.-part[0], part[1] if j else 1.-part[1]
        darea += wij*(u*v)
        ds += wij*((2*i-1)*v*m.area/step)
        do += wij*((2*j-1)*u*m.area/step)
    if m.parameters['grid'] == 'orthogonal':
        ds -= rs.ORTHOGONAL*do
    return darea, ds, do


def _combinatorial(molecules, x, p):
    """Jacobian in the independent total areas and geometric volumes."""
    area, volume = np.array([(m.area.sum(), m.volume) for m in molecules]).T
    phi = volume/(x @ volume)
    ratio = phi*(x @ area)/area
    c = .5*p['z']/p['a_std']
    h = c*area*(1.-ratio)
    eye = np.eye(len(x))
    dv = (1.-phi-h)[:, None]*(eye/volume-x/(x @ volume))
    da = h[:, None]*(eye/area-x/(x @ area))-np.diag(c*(np.log(ratio)+1.-ratio))
    return da, dv


def _block(m, budget):
    return max(1, int(min(1.e6, .15*budget*1.e6/64.)//len(m.area)))


def activities(molecules, x, temperature, reference, step, backend, max_memory, branch_tol):
    x, t, p, xp = rs._liquid(molecules, x, temperature, reference, backend)
    budget = rs._positive(max_memory, 'max_memory')
    tol = rs._finite(branch_tol, 'branch_tol')
    if tol < 0.:
        raise ValueError('branch_tol must be nonnegative')
    types, area, index, cells, margins, step = _profiles(molecules, step, tol, budget, xp)
    if step is None:
        for margin, hb in zip(margins, _hydrogen_margins(molecules, x, p, t, reference, tol)):
            margin['hydrogen_bond'] = hb
    res, err, direct, indirect, descriptors = _populations(types, area, x, p, t, reference,
                                                         step is None, xp)
    comb = rs._combinatorial(molecules, x, p)
    da, dv = _combinatorial(molecules, x, p)
    dr, dc = [], []
    for j, (m, idx, part) in enumerate(zip(molecules, index, cells)):
        dw = x[j]*indirect[:, idx]
        dw[j] += direct[j, idx]
        if step is None:
            darea = dw
            do = descriptors[1][:, idx]
            ds = descriptors[0][:, idx]-rs.ORTHOGONAL*do
        else:
            darea, ds, do = _interpolation(m, part, step, dw)
        d = _average_pullback(m, darea, ds, do, _block(m, budget))
        dr.append(d)
        c = {k: np.zeros_like(v) for k, v in d.items()}
        c['area'][:] = da[:, j, None]
        c['volume'][:] = dv[:, j]
        dc.append(c)
    return dict(residual=res, combinatorial=comb, margins=tuple(margins),
                adjoint_residual=err, term_derivatives=dict(residual=tuple(dr),
                                                           combinatorial=tuple(dc)))


def solvation(solute, solvent, molar_volume, step, backend, max_memory, branch_tol):
    tau, volume = rs._gsolv_inputs(solute, solvent, molar_volume)
    rt = rs.R*rs.T0
    state = activities((solute, solvent), [0., 1.], rs.T0, 'conductor', step,
                       backend, max_memory, branch_tol)
    terms = state.pop('term_derivatives')
    out = rs._gsolv_terms(solute, tau, volume, state.pop('residual'), state.pop('combinatorial'))
    gradients = {}
    for name in ('residual', 'combinatorial'):
        gradients[name] = tuple({k: rt*v[0] for k, v in d.items()} for d in terms[name])
    for name in ('dielectric', 'surface', 'volume', 'ring', 'offset'):
        gradients[name] = tuple({k: np.zeros_like(v) for k, v in d.items()}
                                for d in gradients['residual'])
    gradients['dielectric'][0]['e_diel'] = rs.KJ
    gradients['surface'][0]['area'][:] = -np.asarray(tau)[solute.atom]
    water = sorted(solvent.z) == [1, 1, 8] and solvent.parameters['water_volume'] is not None
    if molar_volume is None and not water:
        s, a = solvent.sigma, solvent.area
        # The QSPR uses unbinned moments, independently of the activity grid.
        da = .6977-.3161e4*s**2+.03244e8*s**4
        ds = a*(-2.*.3161e4*s+4.*.03244e8*s**3)
        d = _average_pullback(solvent, da[None], ds[None], np.zeros((1, len(s))),
                              _block(solvent, max_memory))
        gradients['volume'][1].update({k: rt/volume*v[0] for k, v in d.items()})
    return dict(out, **state, term_derivatives=gradients)
