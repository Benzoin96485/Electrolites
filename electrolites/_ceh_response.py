"""Second-order CEH-v2 response in the central generalized eigenbasis."""
import numpy as np

from . import ceh
from ._draco_radii import _outer, _pair_gradient, _sum_hessian


def _radial(model, k, weight=1.):
    r = model.r
    unit = model.d/r[..., None]
    slope = model._slope(k)*weight
    curvature = -2*(k/model.rc)**2*(r-model.rc)*slope
    return _pair_gradient(unit, slope).sum(1), _sum_hessian(unit, r, slope, curvature)


def _scalar_response(model):
    """Cartesian derivatives of shell levels and atom potentials."""
    m = model
    cn1, cn2 = _radial(m, 3.15)
    en1, en2 = _radial(m, 2.65, m.den)
    levels1 = m.kcn[:, None]*cn1[m.atom]+m.ken[:, None]*en1[m.atom]
    levels2 = m.kcn[:, None, None]*cn2[m.atom]+m.ken[:, None, None]*en2[m.atom]
    q1 = m.formal[:, None]*en1
    q2 = m.formal[:, None, None]*en2
    unit = m.d/m.r[..., None]
    slope = -m.kernel**2
    kernel1 = _pair_gradient(unit, slope)
    kernel2q = _sum_hessian(unit, m.r, slope, 2*m.kernel**3, m.q0)
    potential = m.kernel+np.diag(2*m.third*m.q0)
    v1 = potential@q1+np.einsum('ijx,j->ix', kernel1, m.q0)
    cross = np.einsum('ijx,jy->ixy', kernel1, q1)
    v2 = (np.einsum('ij,jxy->ixy', potential, q2)+kernel2q+cross+cross.swapaxes(1, 2)
          +2*m.third[:, None, None]*_outer(q1, q1))
    return levels1.T, levels2.transpose(1, 2, 0), v1[m.atom].T, v2[m.atom].transpose(1, 2, 0)


def _gram2(v, dv, d2v):
    """Second derivative of v @ v.T, with leading Cartesian axes."""
    cross = dv[:, None]@dv[None].swapaxes(-1, -2)
    pure = d2v@v.T
    return pure+pure.swapaxes(-1, -2)+cross+cross.swapaxes(0, 1)


def _operator_hessian(size, n, coeff, r):
    sigma, pi, delta = coeff
    dn = (np.eye(3)-np.outer(n, n))/r
    d2n = -(dn[:, :, None]*n+dn[:, None, :]*n[None, :, None]+dn[None]*n[:, None, None])/r
    out = np.zeros((3, 3, size, size))
    if size >= 4:
        out[:, :, 1:4, 1:4] = (sigma-pi)*_gram2(n[:, None], dn[..., None], d2n[..., None])
    if size == 9:
        b = ceh._D@n
        db = np.einsum('aij,xj->xai', ceh._D, dn)
        d2b = np.einsum('aij,xyj->xyai', ceh._D, d2n)
        a = b@n
        da = 2*dn@b.T
        d2a = 2*(d2n@b.T+np.einsum('xai,yi->xya', db, dn))
        aa = _gram2(a[:, None], da[..., None], d2a[..., None])
        bb = _gram2(b, db, d2b)
        out[:, :, 4:, 4:] = 1.5*(sigma-delta)*aa+2*(pi-delta)*(bb-aa)
    return out


def _overlaps(model):
    """Pairwise derivatives relative to the first AO centre only."""
    m = model
    s1, t1 = m._overlap_gradient()
    s2 = m.mol.intor('int1e_ipipovlp', comp=9).reshape(3, 3, *m.s.shape)
    t2 = np.zeros_like(s2)
    for i, j, pair, n, op in m.pairs:
        row, col = m.slices[i], m.slices[j]
        op1 = ceh._operator_gradient(len(op), n, pair, m.r[i, j])
        op2 = _operator_hessian(len(op), n, pair, m.r[i, j])
        cross = op1[:, None]@s1[None, :, row, col]
        block = op@s2[:, :, row, col]+op2@m.s[row, col]+cross+cross.swapaxes(0, 1)
        t2[:, :, row, col] = block
        t2[:, :, col, row] = block.swapaxes(-1, -2)
    return s1, t1, s2, t2


def _mean(x):
    return .5*(x[..., :, None]+x[..., None, :])


def _pencil(model):
    """Yield derivatives of (C.T S C)^-1 (C.T H C), one Hessian row at a time."""
    m = model
    ncoord = 3*m.mol.natm
    e1, e2, v1, v2 = _scalar_response(m)
    ds, dt, d2s, d2t = _overlaps(m)
    incidence = np.eye(m.mol.natm)[:, m.atom]
    signs = incidence[:, :, None]-incidence[:, None, :]
    s1 = (signs[:, None]*ds).reshape(ncoord, *m.s.shape)
    t1 = (signs[:, None]*dt).reshape(s1.shape)
    e0, v0 = _mean(m.levels), _mean(m.v[m.atom])
    h1 = m.k*(_mean(e1)*m.scaled+e0*t1)-_mean(v1)*m.s-v0*s1
    metric = m.c.T@s1@m.c
    first = m.c.T@h1@m.c-metric*m.e
    yield first
    # Retain only one Cartesian row of the AO and MO second derivatives.
    for k in range(ncoord):
        atom, axis = divmod(k, 3)
        change = signs[:, None]*signs[atom]
        s2 = (change*d2s[axis]).reshape(s1.shape)
        t2 = (change*d2t[axis]).reshape(s1.shape)
        h2 = m.k*(_mean(e2[k])*m.scaled+_mean(e1[k])*t1+_mean(e1)*t1[k]+e0*t2)
        h2 -= _mean(v2[k])*m.s+_mean(v1[k])*s1+_mean(v1)*s1[k]+v0*s2
        yield (m.c.T@h2@m.c-(m.c.T@s2@m.c)*m.e
               -metric[k]@first-metric@first[k])


def _second_divided(e, f, first):
    """Second divided differences of one Fermi function, including triple roots."""
    # Separate the most distant two energies. If all three coalesce,
    # use f''/2 at their common limit, symmetrized over the nodes.
    d2 = f*(1-f)*(1-2*f)/ceh._KT**2
    value = (d2[:, None, None]+d2[None, :, None]+d2[None, None, :])/6
    distance = np.full_like(value, ceh._KT*1.e-5)
    gap = e[:, None]-e
    for axis in range(3):
        # For endpoints i,j and middle k, (f[i,k]-f[k,j])/(ei-ej).
        num = np.moveaxis(first[:, :, None]-first[None, :, :], 1, axis)
        span = np.expand_dims(gap, axis)
        np.divide(num, span, where=abs(span) > distance, out=value)
        np.maximum(distance, abs(span), out=distance)
    return value


def derivatives(model):
    """Atom charges and responses at fixed alpha and beta populations."""
    c = model.c
    inv = c.T@model.s
    starts = [s.start for s in model.slices]

    def project(response):
        population = np.einsum('ij,xji->xi', c, response@inv)
        return -np.add.reduceat(population, starts, axis=-1).T

    rows = _pencil(model)
    first = next(rows)
    a = np.arange(len(model.e))
    spins = []
    q1 = np.zeros((len(starts), len(first)))
    for f in model.f:
        df = -f*(1-f)/ceh._KT
        coeff = df/df.sum() if df.sum() else np.zeros_like(df)
        u = first.copy()
        u[:, a, a] -= (first[:, a, a]@coeff)[:, None]
        divided = ceh._loewner(model.e, f, df)
        q1 += project(divided*u)
        spins.append((coeff, u, divided, _second_divided(model.e, f, divided)))
    q2 = np.zeros((*q1.shape, len(first)))
    for k, second in enumerate(rows):
        for coeff, u, divided, divided2 in spins:
            term = divided*second
            term += np.einsum('ipj,ip,xpj->xij', divided2, u[k], u, optimize=True)
            term += np.einsum('ipj,xip,pj->xij', divided2, u, u[k], optimize=True)
            # Subtract the chemical-potential second derivative.
            term[:, a, a] -= term.trace(axis1=1, axis2=2)[:, None]*coeff
            q2[:, k] += project(term)
    return model.q, q1, q2
