"""Forward differentiation of a static SvdW-DROP or CFC-DROP surface.

The reference point and multiplier are the converged solutions from
drop.project. We implicitly differentiate the bordered projection system
twice, on a fixed set of regular branches. No displacements or iterations
are differentiated. Jets are scalar fields over a block of projections.
"""
import numpy as np
from pyscf.dft import gen_grid
from scipy.special import erf

from . import drop
from ._pressure_hessian import SurfaceBlock, _near_cutoff
from .pressure import _step


class _Jet:
    """Value, Cartesian gradient and Hessian of one scalar at each point."""

    __array_priority__ = 1000

    def __init__(self, value, d, h):
        self.v, self.d, self.h = value, d, h

    def __getitem__(self, rows):
        return _Jet(self.v[rows], self.d[rows], self.h[rows])

    def __neg__(self):
        return _Jet(-self.v, -self.d, -self.h)

    def __add__(self, other):
        if isinstance(other, _Jet):
            return _Jet(self.v+other.v, self.d+other.d, self.h+other.h)
        return _Jet(self.v+other, self.d, self.h)

    __radd__ = __add__

    def __sub__(self, other):
        return self+(-other)

    def __rsub__(self, other):
        return (-self)+other

    def __mul__(self, other):
        if not isinstance(other, _Jet):
            t = np.asarray(other)
            return _Jet(self.v*t, self.d*t[..., None], self.h*t[..., None, None])
        cross = self.d[:, :, None]*other.d[:, None, :]
        h = self.h*other.v[:, None, None]+other.h*self.v[:, None, None]
        d = self.d*other.v[:, None]+other.d*self.v[:, None]
        return _Jet(self.v*other.v, d, h+cross+cross.swapaxes(1, 2))

    __rmul__ = __mul__

    def chain(self, value, slope, curvature):
        h = self.h*slope[:, None, None]
        h += curvature[:, None, None]*self.d[:, :, None]*self.d[:, None, :]
        return _Jet(value, self.d*slope[:, None], h)

    def __pow__(self, p):
        return self.chain(self.v**p, p*self.v**(p-1), p*(p-1)*self.v**(p-2))

    def exp(self):
        z = np.exp(self.v)
        return self.chain(z, z, z)

    def log(self):
        return self.chain(np.log(self.v), 1./self.v, -1./self.v**2)


def _coordinate(x, owner, axis, m):
    d = np.zeros((len(x), m))
    d[np.arange(len(x)), 3*owner+axis] = 1.
    return _Jet(x, d, np.zeros((len(x), m, m)))


def _dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def _relative(x, centers, atom):
    m = 3*len(centers)
    return [r-_coordinate(np.full(len(r.v), centers[atom, k]), atom, k, m)
            for k, r in enumerate(x)]


def _cfc_level(level, r, shape):
    """CFC spatial derivatives as nuclear jets, including the pair curvature."""
    a1, a2 = level.a1, level.a2
    xyz = np.stack([q.v for q in r], axis=1)
    shift = level._scale(np.linalg.norm(xyz[:, None]-level.centers, axis=2)/level.radii)

    def atom(k):
        d = _relative(r, level.centers, k)
        r2 = _dot(d, d)
        if np.min(r2.v) < 1.e-16:
            raise ValueError('CFC projection on a nucleus')
        inv = r2**-.5
        unit = [v*inv for v in d]
        scale = 1./level.radii[k]
        g = [v*scale for v in unit]
        h = [[inv*scale*((i == j)-unit[i]*unit[j]) for j in range(i+1)]
             for i in range(3)] if shape else None
        return d, scale*r2**.5, g, h

    pd, grad = 0., [0.]*3
    hess = [[0.]*3 for _ in range(3)]
    for b, radius in enumerate(level.radii):
        db, sb, gb, hb = atom(b)
        u = (a1*(sb-1.)-shift).exp()
        pd += u
        for i in range(3):
            grad[i] += a1*u*gb[i]
            if shape:
                for j in range(i+1):
                    hess[i][j] += a1*u*(hb[i][j]+a1*gb[i]*gb[j])
        for a in range(b):
            # Keep only two atoms' nuclear jets live at a time.
            da, sa, ga, ha = atom(a)
            inv = 1./(radius*level.radii[a])
            t = 1.-_dot(da, db)*inv
            dt = [-(x+y)*inv for x, y in zip(da, db)]
            dz = [a2*(x+y) for x, y in zip(ga, gb)]
            e = (a2*(sa+sb-2.)+np.log(level.c)-shift).exp()
            poly, p1 = t**4, 4.*t**3
            if shape:
                p2 = 12.*t**2
            pd += e*poly
            for i in range(3):
                grad[i] += e*(p1*dt[i]+poly*dz[i])
                if shape:
                    for j in range(i+1):
                        d2t = -2.*inv*(i == j)
                        d2z = a2*(ha[i][j]+hb[i][j])
                        hess[i][j] += e*(p2*dt[i]*dt[j]+poly*(d2z+dz[i]*dz[j])
                                         +p1*(d2t+dt[i]*dz[j]+dt[j]*dz[i]))

    scale = -(pd**-1)
    g = [v*scale for v in grad]
    if not shape:
        return -pd.log()-shift, g
    for i in range(3):
        for j in range(i+1):
            hess[i][j] = hess[j][i] = scale*hess[i][j]+g[i]*g[j]
    return g, hess


def _level(level, r, shape=False):
    """S, grad S and optionally grad² S as jets (through fourth spatial order)."""
    if type(level) is drop.CFC:
        return _cfc_level(level, r, shape)
    # The common exponential scale is arbitrary. Hold it constant in all
    # derivatives, including the spatial gradient and curvature.
    low = level._radial(np.stack([v.v for v in r], axis=1))[3]
    beta = level.k/3.*drop.POWERS
    sums = [0.]*4
    grad = [[0.]*3 for _ in range(4)]
    hess = [[[0.]*3 for _ in range(3)] for _ in range(4)]
    for atom, rad in enumerate(level.radii):
        diff = _relative(r, level.centers, atom)
        r2 = _dot(diff, diff)
        if np.min(r2.v) < 1.e-16:
            raise ValueError('DROP projection on a nucleus')
        dist = r2**.5
        inv = dist**-1
        unit = [v*inv for v in diff]
        for m, b in enumerate(beta):
            u = ((rad+low-dist)*b).exp()
            sums[m] += u
            for i in range(3):
                grad[m][i] -= b*u*unit[i]
                if shape:
                    for j in range(i+1):
                        hess[m][i][j] += b*u*((b+inv)*unit[i]*unit[j]-(i == j)*inv)
    a, b, c, d = sums
    s1, s2, s3 = level.s1, level.s2, level.s3
    value = s1*d+.5*s2*(b*b-d)+(s3/6.)*(a**3-3.*a*c+2.*d)
    # First and second derivatives of the polynomial before taking -log/k.
    coeff = (.5*s3*(a*a-c), s2*b, -.5*s3*a, s1-.5*s2+s3/3.)
    scale = (-1./level.k)*value**-1
    s = low-(1./level.k)*value.log()
    g = [scale*_dot(coeff, [p[i] for p in grad]) for i in range(3)]
    if not shape:
        return s, g
    h = [[None]*3 for _ in range(3)]
    ga, gb, gc = grad[:3]
    for i in range(3):
        for j in range(i+1):
            term = _dot(coeff, [p[i][j] for p in hess])
            term += s3*a*ga[i]*ga[j]+s2*gb[i]*gb[j]-.5*s3*(ga[i]*gc[j]+gc[i]*ga[j])
            h[i][j] = h[j][i] = scale*term+level.k*g[i]*g[j]
    return g, h


def _project(level, xyz, multiplier, a, field=_level):
    """Implicit-function theorem applied twice to (r - a + lambda grad S, S)."""
    m = a[0].d.shape[1]
    count = len(multiplier)
    s, g, h = level.jet(xyz)
    k = np.zeros((count, 4, 4))
    k[:, :3, :3] = np.eye(3)+multiplier[:, None, None]*h
    k[:, :3, 3] = k[:, 3, :3] = g
    residual = xyz-np.stack([v.v for v in a], axis=1)+multiplier[:, None]*g
    if (np.max(abs(residual)) > 1.e-8 or np.max(abs(s)) > 1.e-8
            or np.max(np.linalg.cond(k)) > 1.e8):
        raise ValueError('singular or unconverged DROP projection')
    v = [_Jet(x, np.zeros((count, m)), np.zeros((count, m, m)))
         for x in (*xyz.T, multiplier)]
    for order in (1, 2):
        s, g = field(level, v[:3])
        equations = [x-y+v[3]*z for x, y, z in zip(v[:3], a, g)]+[s]
        rhs = np.stack([q.d if order == 1 else q.h for q in equations], axis=1)
        response = np.linalg.solve(k, -rhs.reshape(count, 4, -1)).reshape(rhs.shape)
        for i in range(4):
            if order == 1:
                v[i].d = response[:, i]
            else:
                v[i].h = response[:, i]
    return v[:3]


def _geometry(level, a, r, unit, scheme, field=_level, *, curvature=False):
    """Normal, signed distance, area Jacobian and projection gates."""
    g, h = field(level, r, shape=True)
    norm2 = _dot(g, g)
    if np.min(norm2.v) < 1.e-14:
        raise ValueError('critical point on the DROP level set')
    size = norm2**.5
    inv = size**-1
    normal = [x*inv for x in g]
    hn = [_dot(row, normal) for row in h]
    trace = sum(h[i][i] for i in range(3))
    minor = .5*(trace*trace-sum(_dot(row, row) for row in h))
    nhn = _dot(normal, hn)
    tr = (trace-nhn)*inv
    det = (_dot(hn, hn)-trace*nhn+minor)*inv*inv
    p = _dot([x-y for x, y in zip(a, r)], normal)
    cos = _dot(normal, unit.T)
    jac = 1.+p*tr+p*p*det
    if np.min(jac.v) < 1.e-7 or np.min(abs(cos.v)) < 1.e-8:
        raise ValueError('singular or grazing DROP projection')
    discr = .25*tr*tr-det
    # The smallest curvature is not differentiable at a repeated principal
    # curvature. The gate is still smooth if it is locally constant there.
    abs_p = np.sign(p.v)*p
    margin = 1.+.5*p*tr
    exact = margin.v-abs_p.v*np.sqrt(np.maximum(discr.v, 0.))
    if np.min(exact) < 1.e-6:
        raise ValueError('DROP branch at a focal event')
    lo, hi = scheme['focal']
    ambiguous = (discr.v <= 1.e-12) | (abs_p.v < 1.e-10)
    if np.any(ambiguous & (exact > lo) & (exact < hi)):
        raise ValueError('ambiguous curvature in an active DROP gate')
    safe = discr+np.where(ambiguous, 1.-discr.v, 0.)
    margin = margin-abs_p*safe**.5
    margin.v = exact
    gate = 1.
    for name, x in zip(('critical', 'focal', 'horizon', 'reach'), (size, margin, cos, abs_p)):
        if name in scheme:
            gate *= x.chain(*drop.smoothstep(x.v, *scheme[name], second=True))
    terms = normal, .5*p*p, np.sign(cos.v)*cos*jac**-1, gate
    return terms+(.5*tr,) if curvature else terms


def _composite(x, gates, i):
    """Exact piecewise-polynomial integration of the MOIST2 share through order two."""
    n = len(x)
    shifts = [x[i]-t for t in x]
    values = np.stack([s.v for s in shifts], axis=1)
    knots = np.clip(np.hstack((-values, 1.-values)), 0., 1.)
    knots.sort(axis=1)
    nodes, weights = np.polynomial.legendre.leggauss((5*n+1)//2+1)
    out = 0.
    # Knots freeze in the integration rule. The integrand and its first two
    # derivatives are continuous, so moving-boundary terms cancel exactly.
    for k in range(knots.shape[1]-1):
        width = knots[:, k+1]-knots[:, k]
        if not width.any():
            continue
        for t, weight in zip(nodes, weights):
            u = knots[:, k]+width*(.5+.5*t)
            product = (15.*weight*width*u**2*(1.-u)**2)*gates[i]
            for j, shift in enumerate(shifts):
                if i != j:
                    y = shift+u
                    product *= 1.-gates[j]*y.chain(*_step(y.v, 0., 1.))
            out += product
    return out


def _shares(phi, gate, n, scheme):
    if n == 1:
        return gate
    gates = [gate[i::n] for i in range(n)]
    if 'tau' in scheme:
        # The minimum is merely an offset cancelling in the ratio. Closed
        # gates still participate in the denominator of the DROP softmax.
        low = phi.v.reshape(-1, n).min(axis=1)
        exp = [((low-phi[i::n])*(1./scheme['tau'])).exp() for i in range(n)]
        norm = sum(exp)**-1
        values = [g*w*norm for g, w in zip(gates, exp)]
    else:
        x = [(phi[i::n]*(2./scheme['window']**2)+.25)**.5 for i in range(n)]
        values = [_composite(x, gates, i) for i in range(n)]

    def join(arrays):
        return np.stack(arrays, axis=1).reshape(-1, *arrays[0].shape[1:])

    return _Jet(*(join(list(t)) for t in zip(*[(x.v, x.d, x.h) for x in values])))


def _anchors(level, ng, pruning=None):
    """Recover unprojected areas and inspect the discrete anchor mask."""
    unit = gen_grid.MakeAngularGrid(ng)
    if np.min(unit[:, 3]) <= 0.:
        raise NotImplementedError('DROP pressure Hessians require positive Lebedev weights')
    weights = 4.*np.pi*(level.radii[:, None]**2*unit[:, 3]).ravel()
    widths = drop.XI[ng]/np.sqrt(weights)
    owner = np.repeat(np.arange(len(level.centers)), ng)
    x = level.centers[owner]+np.tile(unit[:, :3], (len(level.centers), 1))*level.radii[owner, None]
    area = weights.copy()
    for i, (c, rad) in enumerate(zip(level.centers, level.radii)):
        d = np.linalg.norm(x-c, axis=1)
        factor = 1.-.5*(erf(widths*(rad-d))+erf(widths*(rad+d)))
        area *= np.where(owner == i, 1., np.maximum(factor, 0.))
    cutoff = drop.CUTOFF if pruning is None else pruning.threshold(level.radii[owner])
    _near_cutoff(area, cutoff)
    return weights, widths, np.flatnonzero(area > cutoff)


def _pruned_gate(jac, gate, state, rows, weights):
    """Prune projected angular weights before branch sharing and iSwiG."""
    pruning = state['pruning']
    if not pruning.level:
        return gate
    radius = state['branches']['radius'][rows]
    x = jac*gate*(weights/radius**2)
    return gate*x.chain(*pruning.switch(x.v))


def _switch(level, a, owner, xi):
    switch = 1.
    for i, rad in enumerate(level.radii):
        delta = _relative(a, level.centers, i)
        r2 = _dot(delta, delta)
        if np.min(r2.v) < 1.e-16:
            raise ValueError('DROP anchor on a nucleus')
        d = r2**.5
        u, v = xi*(rad-d.v), xi*(rad+d.v)
        f = 1.-.5*(erf(u)+erf(v))
        e, t = np.exp(-u*u), np.exp(-v*v)
        df = xi*(e-t)/np.sqrt(np.pi)
        ddf = 2.*xi**2*(u*e+v*t)/np.sqrt(np.pi)
        same = owner == i
        f[same], df[same], ddf[same] = 1., 0., 0.
        switch *= d.chain(f, df, ddf)
    return switch


def _block(surface, idx, global_ids, weights, widths):
    st, level = surface._state, surface._level
    scheme, br = st['scheme'], st['branches']
    count = idx.shape[1]
    rows = idx.ravel()
    anchors = br['anchor'][rows]
    owner, xyz = br['owner'][rows], br['r'][rows]
    if count > 1:
        for i in range(count):
            for j in range(i):
                if np.min(np.linalg.norm(xyz[i::count]-xyz[j::count], axis=1)) < 2.e-5:
                    raise ValueError('coalescing DROP branches')
    a = [_coordinate(x, owner, k, 3*len(level.centers)) for k, x in enumerate(br['a'][rows].T)]
    r = _project(level, xyz, br['lam'][rows], a)
    normal, phi, jac, gate = _geometry(level, a, r, br['u'][rows], scheme)
    gate = _pruned_gate(jac, gate, st, rows, weights[anchors])
    fraction = _shares(phi, gate, count, scheme)
    switch = _switch(level, a, owner, widths[anchors])
    area = weights[anchors]*jac*switch*fraction
    cutoff = st['pruning'].threshold(br['radius'][rows])
    _near_cutoff(area.v, cutoff)
    keep = st['kept'][rows]
    ids = global_ids[rows[keep]]
    if (not np.array_equal(keep, area.v > cutoff)
            or not np.allclose(area.v[keep], surface['area'][ids], rtol=2.e-9, atol=2.e-12)):
        raise ValueError('DROP branch table is inconsistent with the surface')
    if 'window' in scheme and count > 1 and np.any((~keep) & (gate.v > 0.)):
        raise ValueError('a pruned DROP branch affects another composited weight')

    def stack(values, key):
        return np.stack([getattr(v, key)[keep] for v in values], axis=1)

    return SurfaceBlock(ids, stack(r, 'd'), area.d[keep], area.h[keep],
                        stack(normal, 'd'), stack(r, 'h'), stack(normal, 'h'))


def blocks(surface, max_memory):
    """Keep full anchor families together, including all stationary competitors."""
    level, st = surface._level, surface._state
    if type(level) not in (drop.SvdW, drop.CFC):
        raise NotImplementedError('only static SvdW-DROP and CFC-DROP projections have second derivatives')
    surface._check_pruning()
    weights, widths, active = _anchors(level, surface['ng'], st['pruning'])
    br = st['branches']
    if not np.array_equal(np.unique(br['anchor']), active):
        raise ValueError('missing stationary DROP projection, cannot select a regular branch')
    ids = np.cumsum(st['kept'])-1
    m = 3*len(level.radii)
    words = 220*(1+m+m*m)
    size = int(min(256.e6, max_memory*2.e5)/(8*words))
    for idx, _, _ in st['shares']:
        step = size//idx.shape[1]
        if step < 1:
            raise MemoryError('max_memory too small for one DROP Hessian branch family')
        for start in range(0, len(idx), step):
            b = _block(surface, idx[start:start+step], ids, weights, widths)
            if b.points.size:
                if not all(np.isfinite(v).all() for v in b):
                    raise ValueError('nonfinite DROP surface derivatives')
                yield b
