"""SvdW-DROP and CFC-DROP: smooth molecular cavities from projected Lebedev points.

The Lebedev points of the atomic spheres (anchors) are projected onto the
nearest points of a smooth van der Waals level set S(r) = 0. Areas follow from
the Jacobian of the projection. ``build`` returns positions, normals, areas,
switching factors, Gaussian exponents and curvatures; ``Surface.pullback``
turns derivatives with respect to these into nuclear derivatives.
Equations: ``docs/M3_MOIST.md``.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np
from pyscf.data import radii as tables
from pyscf.data.elements import charge as nuclear_charge
from pyscf.dft import gen_grid
from pyscf.solvent.grad.pcm import get_dF_dA
from pyscf.solvent.pcm import XI, gen_surface, modified_Bondi
from scipy.spatial import cKDTree
from scipy.special import erf, erfc

from ._cfc import CFC, options as _cfc_options
from .moist_radii import RadiiSet

#: numbers per array in one block of points times atoms
BLOCK = 2_000_000
#: exponents m of the power sums P_m = sum_I u_I^m, u_I = exp(-k d_I/3)
POWERS = np.array([1., 1.5, 2., 3.])
#: Anchors with several or ill-conditioned projections: off and on edges of the gates
#: (gradient norm, focal margin, horizon and, in bohr, projection distance), and the
#: branch weights, either a softmax of half the squared distance (``tau``, bohr^2) or a
#: compositing of the distances within a ``window`` (bohr).
#: 'DROP' uses the published softmax width and 'ORCA7' the one inferred from ORCA 7.
#: Both use gates inferred from printed surfaces. 'MOIST2' follows MOIST 2.0 docs.
SCHEMES = {
    'DROP': {'critical': (.25, .6), 'focal': (.2, .6), 'tau': .05},
    'ORCA7': {'critical': (.25, .6), 'focal': (.2, .6), 'tau': .005},
    'MOIST2': {'critical': (.1, .6), 'focal': (.2, .6), 'horizon': (0., .15),
               'reach': (5.67, 3.78), 'window': .35}}
#: branches with a smaller softmax weight are not searched for
FAINT = 1e-12
#: points with a smaller area (bohr^2) are dropped
CUTOFF = 5e-12


@dataclass(frozen=True)
class _Pruning:
    """Angular cutoffs in MOIST 1.x, or the legacy area cutoff when unset."""

    level: int | None
    cutoff: float

    def threshold(self, radii):
        return CUTOFF if self.level is None else self.cutoff*radii**2

    def switch(self, x):
        """MOIST 1.x weight bump and its first two angular derivatives.

        Its exponent and prefactor (2 and 1) differ from the projection
        gates. Evaluate only the nonsaturated part of the sigmoid.
        """
        width = 99.*self.cutoff
        t = (np.asarray(x)-self.cutoff)/width
        p = np.asarray(t >= .5, dtype=float)
        dp, d2p = np.zeros_like(p), np.zeros_like(p)
        # Beyond these bounds exp(-abs(u^-2-v^-2)) underflows in double precision.
        active = (t > .03) & (t < .97)
        u, v = t[active], 1.-t[active]
        a = u**-2-v**-2
        z = np.exp(-abs(a))
        q = np.where(a > 0., z, 1.)/(1.+z)
        slope = 2.*(u**-3+v**-3)/width
        curve = 6.*(v**-4-u**-4)/width**2
        p[active] = q
        dp[active] = z/(1.+z)**2*slope
        d2p[active] = z/(1.+z)**2*((1.-2.*q)*slope**2+curve)
        return p, dp, d2p


def _pruning(wleb_prune, drop_tolerance, scheme, cavity='DROP'):
    if wleb_prune is None:
        if drop_tolerance is not None:
            raise ValueError('drop_tolerance requires explicit wleb_prune=0')
        return _Pruning(None, CUTOFF)
    if (isinstance(wleb_prune, (bool, np.bool_))
            or not isinstance(wleb_prune, (int, np.integer)) or wleb_prune not in range(6)):
        raise ValueError('wleb_prune must be an integer from 0 to 5')
    if cavity.upper() not in ('DROP', 'CFC-DROP', 'ISODENSITY') or scheme != 'ORCA7':
        raise ValueError('wleb_prune requires the ORCA7 scheme on DROP, CFC-DROP or ISODENSITY')
    if wleb_prune:
        if drop_tolerance is not None:
            raise ValueError('drop_tolerance only sets the cutoff for wleb_prune=0')
        return _Pruning(int(wleb_prune), 10.**(2*int(wleb_prune)-14))
    tol = 1.e-10 if drop_tolerance is None else float(drop_tolerance)
    if not 0. < .05*tol < np.inf:
        raise ValueError('drop_tolerance must be positive and finite')
    return _Pruning(0, .05*tol)


def smoothstep(x, off, on, *, second=False, third=False, fourth=False):
    """C-infinity step and derivatives, optionally up to fourth order."""
    t = (np.asarray(x, dtype=float)-off)/(on-off)
    f = np.asarray(t >= 1., dtype=float)
    df = np.zeros_like(f)
    i = (t > 0.) & (t < 1.)
    a, b = t[i], 1.-t[i]
    s = 1./(1.+np.exp(np.clip(1.6*(a**-.8-b**-.8), -700., 700.)))
    f[i] = s
    slope = 1.28*(a**-1.8+b**-1.8)/(on-off)
    df[i] = s*(1.-s)*slope
    if second or third or fourth:
        ddf = np.zeros_like(f)
        curvature = 1.28*1.8*(b**-2.8-a**-2.8)/(on-off)**2
        ddf[i] = s*(1.-s)*((1.-2.*s)*slope**2+curvature)
        if third or fourth:
            d3 = np.zeros_like(f)
            jerk = 1.28*1.8*2.8*(a**-3.8+b**-3.8)/(on-off)**3
            d3[i] = s*(1.-s)*((1.-6.*s*(1.-s))*slope**3
                              +3.*(1.-2.*s)*slope*curvature+jerk)
            if fourth:
                d4 = np.zeros_like(f)
                snap = 1.28*1.8*2.8*3.8*(b**-4.8-a**-4.8)/(on-off)**4
                w = s*(1.-s)
                d4[i] = w*((1.-2.*s)*(1.-12.*w)*slope**4
                           +6.*(1.-6.*w)*slope**2*curvature
                           +(1.-2.*s)*(3.*curvature**2+4.*slope*jerk)+snap)
                return f, df, ddf, d3, d4
            return f, df, ddf, d3
        return f, df, ddf
    return f, df


class SvdW:
    """S = -ln[s1 sum u^3 + s2 sum_{I<J} (u_I u_J)^(3/2) + s3 sum_{I<J<K} u_I u_J u_K]/k."""

    def __init__(self, centers, radii, k=5.5, s1=1., s2=0., s3=3.):
        if not (np.isfinite([k, s1, s2, s3]).all() and k > 0. and s1 > 0. and min(s2, s3) >= 0.):
            raise ValueError('the blend needs finite k > 0, s1 > 0, s2 >= 0 and s3 >= 0')
        self.centers = np.asarray(centers, dtype=float)
        self.radii = np.asarray(radii, dtype=float)
        self.k, self.s1, self.s2, self.s3 = float(k), float(s1), float(s2), float(s3)
        n = len(self.radii)
        # The surface lies at most this far outside of the spheres.
        self.bulge = max(0., np.log(self.s1*n+self.s2*n*(n-1)/2.
                                    +self.s3*n*(n-1)*(n-2)/6.)/self.k)
        self.depth = self.bulge

    def _radial(self, r):
        """Unit vectors, distances, u^m and the smallest signed distance."""
        d = r[:, None]-self.centers
        rho = np.maximum(np.linalg.norm(d, axis=2), 1e-10)
        gap = rho-self.radii
        low = gap.min(axis=1)
        # A constant factor per point in u only shifts S.
        h = np.exp(-self.k/3.*POWERS[:, None, None]*(gap-low[:, None]))
        return d/rho[..., None], rho, h, low

    def _log(self, p, order):
        """L = -ln(F)/k and its derivatives with respect to the power sums."""
        a, b, c = p[0], p[1], p[2]
        s1, s2, s3 = self.s1, self.s2, self.s3
        f = s1*p[3]+s2*(b*b-p[3])/2.+s3*(a**3-3.*a*c+2.*p[3])/6.
        out = [-np.log(f)/self.k]
        if order:
            zero = np.zeros_like(a)
            f1 = np.array([s3*(a*a-c)/2., s2*b, -s3*a/2., zero+s1-s2/2.+s3/3.])/f
            out.append(-f1/self.k)
            f2 = np.zeros((4, 4, len(a)))
            f2[0, 0], f2[1, 1] = s3*a/f, s2/f
            f2[0, 2] = f2[2, 0] = -s3/2./f
            pair = f1[:, None]*f1
            out.append(-(f2-pair)/self.k)
        if order > 1:
            f3 = np.zeros((4, 4, 4, len(a)))
            f3[0, 0, 0] = s3/f
            mix = f2[:, :, None]*f1
            f3 -= mix+mix.transpose(0, 2, 1, 3)+mix.transpose(2, 1, 0, 3)
            out.append(-(f3+2.*pair[:, :, None]*f1)/self.k)
        return out

    def _blocks(self, n, words):
        step = max(1, BLOCK//(words*len(self.radii)))
        return [slice(i, min(i+step, n)) for i in range(0, n, step)]

    def value(self, r):
        out = np.empty(len(r))
        for s in self._blocks(len(r), 4):
            _, _, h, low = self._radial(r[s])
            out[s] = low+self._log(h.sum(axis=2), 0)[0]
        return out

    def _fields(self, r):
        """Radial data, gradients and Hessians of the power sums."""
        e, rho, h, low = self._radial(r)
        beta = self.k/3.*POWERS[:, None, None]
        p1 = np.einsum('mgi,gix->mgx', -beta*h, e)
        iso = (-beta*h/rho).sum(axis=2)
        p2 = np.einsum('mgi,gix,giy->mgxy', h*(beta*beta+beta/rho), e, e, optimize=True)
        p2 += iso[..., None, None]*np.eye(3)
        return e, rho, h, low, beta, p1, p2

    def jet(self, r):
        """Value, gradient and Hessian at the points r."""
        n = len(r)
        s, g, hess = np.empty(n), np.empty((n, 3)), np.empty((n, 3, 3))
        for b in self._blocks(n, 40):
            _, _, h, low, _, p1, p2 = self._fields(r[b])
            f, f1, f2 = self._log(h.sum(axis=2), 1)
            s[b] = low+f
            g[b] = np.einsum('mg,mgx->gx', f1, p1)
            hess[b] = (np.einsum('mg,mgxy->gxy', f1, p2)
                       +np.einsum('mng,mgx,ngy->gxy', f2, p1, p1, optimize=True))
        return s, g, hess

    def contract(self, r, s0, g0, h0):
        """Derivative of s0 S + g0.grad S + h0:grad grad S for moving atoms.

        Returns (atoms, 3) summed over the points, per point the derivative
        for moving the point, and the derivatives with respect to the radii,
        all at fixed s0, g0 and h0.
        """
        atoms = np.zeros_like(self.centers)
        radii = np.zeros_like(self.radii)
        point = np.empty_like(r)
        for b in self._blocks(len(r), 60):
            e, rho, h, _, beta, p1, p2 = self._fields(r[b])
            _, f1, f2, f3 = self._log(h.sum(axis=2), 2)
            sb, gb, hb = s0[b], g0[b], h0[b]
            hp = np.einsum('gxy,mgy->mgx', hb, p1)
            q0 = f1*sb
            q0 += np.einsum('mng,ng->mg', f2, np.einsum('gx,ngx->ng', gb, p1)
                            +np.einsum('gxy,ngxy->ng', hb, p2))
            q0 += np.einsum('mnpg,npg->mg', f3, np.einsum('ngx,pgx->npg', hp, p1))
            q1 = f1[..., None]*gb+2.*np.einsum('mng,ngx->mgx', f2, hp)
            # Radial derivatives of each term.
            h1 = -beta*h
            a = h*(beta*beta+beta/rho)
            a1 = -h*(beta**3+beta*beta/rho+beta/rho**2)
            be = np.einsum('gxy,giy->gix', hb, e)
            bb = np.einsum('gix,gix->gi', be, e)
            trace = np.einsum('gxx->g', hb)[:, None]
            qe = np.einsum('mgx,gix->mgi', q1, e, optimize=True)
            along = np.einsum('mg,mgi->gi', q0, h1)+np.einsum('mgi,mgi->gi', qe, a)
            f = f1[..., None]
            # u_I depends on R_I only by exp(k R_I/3).
            scaled = q0[..., None]*h+qe*h1+f*(a*bb+h1/rho*trace)
            radii += (beta*scaled).sum(axis=(0, 1))
            along += (f*(a/rho*trace+a1*bb-2.*a*bb/rho)).sum(axis=0)
            out = along[..., None]*e
            out += np.einsum('mgx,mgi->gix', q1, h1/rho)
            out += (2.*f*a/rho).sum(axis=0)[..., None]*be
            atoms -= out.sum(axis=0)
            point[b] = out.sum(axis=1)
        return atoms, point, radii


def _project(level, anchors, start, tol, cycles=60):
    """Newton solution of r-a+lambda grad S = 0, S = 0. Returns r, lambda, converged."""
    r = start.copy()
    lam = np.zeros(len(r))
    done = np.zeros(len(r), dtype=bool)
    live = np.arange(len(r))
    first = True
    for _ in range(cycles):
        if not len(live):
            break
        s, g, h = level.jet(r[live])
        if first:
            lam = np.einsum('gx,gx->g', anchors-r, g)/np.maximum((g*g).sum(axis=1), 1e-12)
            first = False
        kkt = np.zeros((len(live), 4, 4))
        kkt[:, :3, :3] = np.eye(3)+lam[live, None, None]*h
        kkt[:, :3, 3] = kkt[:, 3, :3] = g
        rhs = np.empty((len(live), 4))
        rhs[:, :3] = anchors[live]-r[live]-lam[live, None]*g
        rhs[:, 3] = -s
        ok = (g*g).sum(axis=1) > 1e-12
        ok &= abs(np.linalg.det(kkt)) > 1e-14
        live, kkt, rhs = live[ok], kkt[ok], rhs[ok]
        step = np.linalg.solve(kkt, rhs[..., None])[..., 0]
        size = np.linalg.norm(step[:, :3], axis=1)
        step *= np.minimum(1., .7/np.maximum(size, 1e-300))[:, None]
        r[live] += step[:, :3]
        lam[live] += step[:, 3]
        finished = (size < tol) & (abs(step[:, 3]) < 100.*tol)
        done[live[finished]] = True
        live = live[~finished]
    return r, lam, done


def _lattice(level, spacing):
    """Points close to the surface, about one per crossed lattice edge."""
    lo = (level.centers-level.radii[:, None]).min(axis=0)-level.bulge-2.*spacing
    hi = (level.centers+level.radii[:, None]).max(axis=0)+level.bulge+2.*spacing
    mid = level.centers.mean(axis=0)
    if type(level) is CFC:
        # Arbitrarily shallow CFC exponents may place the outer sheet far
        # from the spheres. Check the mesh allocation before constructing it.
        from pyscf import lib
        counts = np.ceil((hi-mid)/spacing)-np.floor((lo-mid)/spacing)+1.
        if 6*8*np.prod(counts) > lib.param.MAX_MEMORY*1.e6:
            raise MemoryError('CFC seed lattice exceeds the PySCF memory budget')
    # The lattice is tied to the centroid, so that it moves with the molecule.
    axes = [m+spacing*(np.arange(np.floor((a-m)/spacing), np.ceil((b-m)/spacing)+1)+.137)
            for a, b, m in zip(lo, hi, mid)]
    shape = tuple(map(len, axes))
    x = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    gap = np.full(len(x), np.inf)
    for c, rad in zip(level.centers, level.radii):
        gap = np.minimum(gap, np.linalg.norm(x-c, axis=1)-rad)
    near = (gap < level.bulge+1.5*spacing) & (gap > -level.depth-1.5*spacing)
    s = gap
    s[near] = level.value(x[near])
    s, x = s.reshape(shape), x.reshape(shape+(3,))
    out = []
    for axis in range(3):
        a, b = (np.take(s, range(i, shape[axis]-1+i), axis) for i in (0, 1))
        xa, xb = (np.take(x, range(i, shape[axis]-1+i), axis) for i in (0, 1))
        cross = (a < 0.) != (b < 0.)
        t = (a[cross]/(a[cross]-b[cross]))[:, None]
        out.append(xa[cross]*(1.-t)+xb[cross]*t)
    x = np.vstack(out)
    for _ in range(3):
        v, g, h = level.jet(x)
        size = np.maximum((g*g).sum(axis=1), 1e-3)
        x = x-np.clip(v/size, -spacing, spacing)[:, None]*g
    ok = abs(v) < .1*spacing
    return x[ok], g[ok], h[ok]


def _shape(g, h):
    """Normal, gradient norm, sum and product of the principal curvatures."""
    size = np.linalg.norm(g, axis=1)
    n = g/size[:, None]
    hn = np.einsum('gxy,gy->gx', h, n)
    h2n = np.einsum('gxy,gy->gx', h, hn)
    trace = np.einsum('gxx->g', h)
    minor = .5*(trace**2-np.einsum('gxy,gxy->g', h, h))
    nhn = np.einsum('gx,gx->g', n, hn)
    adj = h2n-trace[:, None]*hn+minor[:, None]*n
    return n, size, (trace-nhn)/size, np.einsum('gx,gx->g', n, adj)/size**2, hn, adj


def _share(x, g):
    """Branch weights of anchors with the same number of branches.

    x, g : scaled distances and gates (anchors, branches). Returns the weights
    and their derivatives dw_i/dx_j and dw_i/dg_j.
    """
    m, n = x.shape
    w, dx, dg = np.empty((m, n)), np.zeros((m, n, n)), np.zeros((m, n, n))
    nodes, weights = np.polynomial.legendre.leggauss((5*n+1)//2+1)
    nodes, weights = .5*(nodes+1.), .5*weights
    for i in range(n):
        shift = x[:, i, None]-x
        knots = np.sort(np.clip(np.hstack((-shift, 1.-shift)), 0., 1.), axis=1)
        knots = np.hstack((np.zeros((m, 1)), knots, np.ones((m, 1))))
        width = np.diff(knots, axis=1)
        u = (knots[:, :-1, None]+width[..., None]*nodes).reshape(m, -1)
        weight = (width[..., None]*weights).reshape(m, -1)*30.*u**2*(1.-u)**2
        t = np.clip(shift[:, None]+u[..., None], 0., 1.)
        f = t**3*(10.-15.*t+6.*t*t)
        f1 = 30.*t*t*(1.-t)**2
        factor = 1.-g[:, None]*f
        factor[..., i] = 1.
        w[:, i] = g[:, i]*(weight*factor.prod(axis=2)).sum(axis=1)
        dg[:, i, i] = (weight*factor.prod(axis=2)).sum(axis=1)
        for j in range(n):
            if j == i:
                continue
            rest = weight*np.delete(factor, j, axis=2).prod(axis=2)*g[:, i, None]
            dg[:, i, j] = -(rest*f[..., j]).sum(axis=1)
            slope = -(rest*g[:, j, None]*f1[..., j]).sum(axis=1)
            dx[:, i, i] += slope
            dx[:, i, j] = -slope
    return w, dx, dg


def _families(row):
    """Group sorted stationary points by the number of branches per anchor."""
    first = np.flatnonzero(np.r_[True, row[1:] != row[:-1]]) if len(row) else np.zeros(0, int)
    number = np.diff(np.r_[first, len(row)])
    for n in np.unique(number):
        yield first[number == n][:, None]+np.arange(n)


def _select_branches(row, phi, tau, cutoff):
    """Screen siblings on the initial softmax. Recompute shares after selection."""
    keep = np.ones(len(row), dtype=bool)
    margin = np.inf
    for idx in _families(row):
        if idx.shape[1] == 1:
            continue
        x = phi[idx]
        soft = np.exp((x.min(axis=1, keepdims=True)-x)/tau)
        soft /= soft.sum(axis=1, keepdims=True)
        margin = min(margin, float(abs(soft-cutoff).min()/cutoff))
        mask = soft > cutoff
        mask[np.arange(len(mask)), soft.argmax(axis=1)] = True
        keep[idx] = mask
    return keep, margin


def _softmax(phi, g, tau):
    """Gates times the softmax of -phi/tau; arguments and result as in ``_share``."""
    soft = np.exp((phi.min(axis=1, keepdims=True)-phi)/tau)
    soft /= soft.sum(axis=1, keepdims=True)
    eye = np.eye(phi.shape[1])
    return (g*soft, (g*soft)[:, :, None]*(soft[:, None]-eye)/tau, soft[:, :, None]*eye)


def _named_radii(mol, table, method, scale, probe):
    if not isinstance(table, RadiiSet):
        return None
    if scale != 1.2 or probe:
        raise ValueError('a RadiiSet replaces vdw_scale and r_probe')
    values = table.resolve(mol)
    if method == 'SWIG':
        by_element = dict(zip(mol.elements, values))
        if any(by_element[e] != x for e, x in zip(mol.elements, values)):
            raise ValueError('SWIG requires one radius per element, use ISWIG for atom overrides')
    return values


def _iswig_cutoffs(cut_f, cut_a, *, method='ISWIG', radii=None, table=None):
    """Select the explicit MOIST policy independently of PySCF and DRACO."""
    if cut_f is None and cut_a is None:
        if method.upper() == 'ISWIG' and isinstance(table, RadiiSet):
            return 1.e-10, 0.
        return None, None
    if method.upper() != 'ISWIG' or radii is not None:
        raise ValueError('cut_f and cut_a require fixed-radius ISWIG')
    values = (1.e-10 if cut_f is None else cut_f, 0. if cut_a is None else cut_a)
    for x in values:
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) or not np.isfinite(x):
            raise ValueError('cut_f and cut_a must be finite real numbers')
    f, a = map(float, values)
    if not 0. < f < 1. or a < 0.:
        raise ValueError('ISWIG requires 0 < cut_f < 1 and cut_a >= 0')
    return f, a


def _switch(xi, radii, rho, own, *, stable=False):
    """Logarithmic derivatives of the iSwiG factors of points and spheres.

    Returns those with respect to the radius, the distance and the exponent.
    """
    m, p = xi*(radii-rho), xi*(radii+rho)
    fac = .5*(erfc(m)+erfc(p)) if stable else 1.-.5*(erf(m)+erf(p))
    fac = np.where(own | (fac <= 0.), np.inf, fac)*np.sqrt(np.pi)
    a, b = np.exp(-m*m), np.exp(-p*p)
    return -xi*(a+b)/fac, xi*(a-b)/fac, -((radii-rho)*a+(radii+rho)*b)/fac


class Spheres(dict):
    """The switched spheres of PySCF's PCM, with the methods of ``Surface``."""

    def volume(self):
        """Volume (bohr^3) from the divergence theorem about the nuclear centroid."""
        r = self['grid_coords']-self['atom_coords'].mean(axis=0)
        return float(np.einsum('g,gx,gx->', self['area'], r, self['norm_vec']))/3.

    def volume_gradient(self):
        terms = self.volume_terms()
        out = self.pullback(**terms)
        return out-terms['coords'].sum(axis=0)/len(out)

    def volume_terms(self):
        """Derivatives of the volume for positions, normals and areas, for ``pullback``."""
        r = self['grid_coords']-self['atom_coords'].mean(axis=0)
        return {'coords': self['area'][:, None]*self['norm_vec']/3.,
                'normals': self['area'][:, None]*r/3.,
                'area': np.einsum('gx,gx->g', r, self['norm_vec'])/3.}

    def pullback(self, coords=None, normals=None, area=None, switch=None, exponent=None,
                 curvature=None):
        """Nuclear gradient (atoms, 3); arguments as in ``Surface.pullback``.

        Points move with their sphere; normals, exponents and curvatures are constant.
        """
        return self.adjoint(coords, normals, area, switch, exponent, curvature, False)[0]

    def adjoint(self, coords=None, normals=None, area=None, switch=None, exponent=None,
                curvature=None, radii=True):
        """Derivatives for the atoms (atoms, 3) and, if asked for, for the radii (atoms,)."""
        out = np.zeros_like(self['atom_coords'])
        if self.get('cutoff_margin', np.inf) <= 1.e-6:
            raise ValueError('ISWIG surface point selection is at a hard cutoff')
        if coords is not None:
            for a, (i, j) in enumerate(self['gslice_by_atom']):
                out[a] += coords[i:j].sum(axis=0)
        if 'cut_f' in self and (area is not None or switch is not None):
            # A retained pair can be much smaller than machine epsilon.
            # Contract log derivatives formed with erfc, without dividing
            # by a difference of erf values rounded to one.
            weight = np.zeros_like(self['area'])
            if area is not None:
                weight += area*self['area']
            if switch is not None:
                weight += switch*self['switch_fun']
            for a, (i, j) in enumerate(self['gslice_by_atom']):
                d = self['grid_coords'][i:j, None]-self['atom_coords']
                rho = np.linalg.norm(d, axis=2)
                _, slope, _ = _switch(self['charge_exp'][i:j, None], self['R_J'], rho,
                                      np.arange(len(out)) == a, stable=True)
                slope = np.divide(slope, rho, out=np.zeros_like(rho), where=rho > 0.)
                w = np.einsum('g,ga,gax->ax', weight[i:j], slope, d)
                out -= w
                out[a] += w.sum(axis=0)
        elif area is not None or switch is not None:
            f1, a1 = get_dF_dA(self, self['method'])
            if area is not None:
                out += np.einsum('g,gax->ax', area, a1)
            if switch is not None:
                out += np.einsum('g,gax->ax', switch, f1)
        return out, self._radii(coords, area, switch, exponent, curvature) if radii else None

    def _radii(self, coords, area, switch, exponent, curvature):
        """Derivatives for the radii of iSwiG spheres."""
        if self['method'] != 'ISWIG':
            raise NotImplementedError('radius derivatives need the DROP or ISWIG surface')
        rad, centers = self['R_J'], self['atom_coords']
        zero = np.zeros(len(self['area']))
        coords, area, switch, exponent, curvature = (
            zero if v is None else np.asarray(v) for v in (coords, area, switch, exponent, curvature))
        out = np.zeros(len(rad))
        weight = area*self['area']+switch*self['switch_fun']
        xi = self['charge_exp']
        for a, (i, j) in enumerate(self['gslice_by_atom']):
            u, x = self['norm_vec'][i:j], xi[i:j, None]
            d = self['grid_coords'][i:j, None]-centers
            rho = np.linalg.norm(d, axis=2)
            log, slope, width = _switch(x, rad, rho, np.arange(len(rad)) == a,
                                        stable='cut_f' in self)
            w = weight[i:j, None]
            out += (w*log).sum(axis=0)
            # The own radius moves the point and changes the Gaussian width.
            along = np.divide(np.einsum('gx,gax->ga', u, d), rho,
                              out=np.zeros_like(rho), where=rho > 0.)
            out[a] += (w*(slope*along-width*x/rad[a])).sum()
            out[a] += (2.*area[i:j]*self['area'][i:j]-exponent[i:j]*xi[i:j]
                       -curvature[i:j]/rad[a]).sum()/rad[a]
            if coords.ndim == 2:
                out[a] += (coords[i:j]*u).sum()
        return out


class Surface(Spheres):
    """Surface in the format of PySCF's PCM, with nuclear derivatives.

    ``area`` = ``geometric_area`` * ``switch_fun``; ``charge_exp`` belongs to
    ``geometric_area``. The gates and branch weights scale ``geometric_area``
    in the published scheme and ``switch_fun`` in that of MOIST 2.0. ``R_vdw`` is the inverse mean curvature, which PCM
    uses in the diagonal of the double-layer matrix. ``anchor`` numbers the
    Lebedev points, so equal numbers mark the branches of one anchor.
    """

    @property
    def pruning_info(self):
        """Counts and relative distances to hard cutoffs, including rejected points."""
        return self._state['pruning_info'].copy()

    def _check_pruning(self):
        """Reject discrete choices at the requested angular cutoffs."""
        info = self._state['pruning_info']
        if info['level'] is not None and min(info['anchor_margin'], info['branch_margin'],
                                             info['projection_margin']) <= 1.e-6:
            raise ValueError('DROP surface point selection is at a hard cutoff')

    def adjoint(self, coords=None, normals=None, area=None, switch=None, exponent=None,
                curvature=None, radii=True):
        """Derivatives of a function of the surface for the atoms (atoms, 3) and radii (atoms,).

        The arguments are its derivatives with respect to positions, normals,
        areas, switching factors, Gaussian exponents and mean curvatures.
        """
        out, rad1, weights = self._weights(coords, normals, area, switch, exponent, curvature)
        for w in weights:
            atoms, _, moved = self._level.contract(*w)
            out += atoms
            rad1 += moved
        return out, rad1 if radii else None

    def response(self, **derivatives):
        """Derivative for the density matrix of an isodensity surface; arguments as above."""
        return sum(self._level.fock(*w) for w in self._weights(**derivatives)[2])

    def _weights(self, coords=None, normals=None, area=None, switch=None, exponent=None,
                 curvature=None):
        """Derivatives at a fixed level set for atoms and radii, and those for the level set
        as a list of points with weights of S, its gradient and its Hessian."""
        st, level = self._state, self._level
        self._check_pruning()
        n = len(self['area'])
        zero = np.zeros(n)
        r1 = np.zeros((n, 3)) if coords is None else np.array(coords, dtype=float)
        n1 = np.zeros((n, 3)) if normals is None else np.array(normals, dtype=float)
        a1 = zero if area is None else np.asarray(area)
        f1 = zero if switch is None else np.asarray(switch)
        x1 = zero if exponent is None else np.asarray(exponent)
        t1 = zero.copy() if curvature is None else .5*np.asarray(curvature)
        w, f = self['geometric_area'], self['switch_fun']
        w1 = a1*f-.5*x1*self['charge_exp']/w
        f1 = f1+a1*w
        soft = 'tau' in st['scheme']
        owner = st['owner']
        out = np.zeros_like(level.centers)
        rad1 = np.zeros_like(level.radii)
        # The Gaussian width of an anchor is inverse to the radius, its area quadratic.
        own_rad = level.radii[owner]
        np.add.at(rad1, owner, 2.*w1*w/own_rad)

        # Anchor switching: erf products over the other spheres.
        anchor1 = np.zeros((n, 3))
        for b in level._blocks(n, 8):
            d = st['a'][b, None]-level.centers
            rho = np.linalg.norm(d, axis=2)
            xi = st['xi0'][b, None]
            own = np.arange(len(level.radii)) == owner[b, None]
            log, slope, width = _switch(xi, level.radii, rho, own)
            weight = (f1[b]*f[b])[:, None]
            rad1 += (weight*log).sum(axis=0)
            np.add.at(rad1, owner[b], -(weight*width*xi).sum(axis=1)/own_rad[b])
            v = (weight*slope/rho)[..., None]*d
            out -= v.sum(axis=0)
            anchor1[b] += v.sum(axis=1)

        # Branch weights to gates and half squared distances of all branches.
        br, kept = st['branches'], st['kept']
        gate1, phi1, weight1 = (np.zeros(len(kept)) for _ in range(3))
        weight1[kept] = w1*st['bare'] if soft else f1*st['fa']
        for idx, dx, dg in st['shares']:
            gate1[idx] += np.einsum('ai,aij->aj', weight1[idx], dg)
            phi1[idx] += np.einsum('ai,aij->aj', weight1[idx], dx)
        gate1, phi1 = gate1[kept], phi1*br['slope']
        # The distances are stationary for moving surface points.
        weights = []
        i = np.flatnonzero(phi1)
        if len(i):
            weights.append((br['r'][i], phi1[i]*br['lam'][i], np.zeros((len(i), 3)),
                            np.zeros((len(i), 3, 3))))
            shift = phi1[i, None]*(br['a'][i]-br['r'][i])
            np.add.at(out, br['owner'][i], shift)
            np.add.at(rad1, br['owner'][i], np.einsum('gx,gx->g', shift, br['u'][i]))
        p, size, tr, det, jac = (st[k] for k in ('p', 'size', 'tr', 'det', 'jac'))
        gates, slopes = st['gates'], st['slopes']
        g1 = [gate1*slopes[i]*np.prod(np.delete(gates, i, axis=0), axis=0) for i in range(4)]
        size1 = g1[0].copy()
        q = st['q']
        safe = np.where(q > 1e-9, q, np.inf)
        p1 = g1[1]*(.5*tr-np.sign(p)*q)+g1[3]*np.sign(p)
        t1 += g1[1]*(.5*p-.25*abs(p)*tr/safe)
        det1 = g1[1]*.5*abs(p)/safe
        angular = w1*w*st.get('area_slope', 1.)
        cos1 = g1[2]+angular/st['cos']
        jac1 = -angular/jac
        p1 += jac1*(tr+2.*p*det)
        t1 += jac1*p
        det1 += jac1*p*p

        # Shape scalars to normal, gradient and Hessian of S.
        nrm, h, hn, adj = (st[k] for k in ('n', 'h', 'hn', 'adj'))
        n1 += cos1[:, None]*st['u']
        diff = st['a']-self['grid_coords']
        n1 += p1[:, None]*diff
        anchor1 += p1[:, None]*nrm
        r1 -= p1[:, None]*nrm
        t1, det1 = t1/size, det1/size**2
        n1 += 2.*det1[:, None]*adj-2.*t1[:, None]*hn
        size1 -= t1*tr+2.*det1*det*size
        eye = np.eye(3)
        nn = nrm[:, :, None]*nrm[:, None]
        nhn = nrm[:, :, None]*hn[:, None]
        trace = np.einsum('gxx->g', h)
        h1 = t1[:, None, None]*(eye-nn)
        h1 += det1[:, None, None]*(
            nhn+nhn.transpose(0, 2, 1)-trace[:, None, None]*nn
            +(trace-np.einsum('gx,gx->g', nrm, hn))[:, None, None]*eye-h)
        g1 = (n1-np.einsum('gx,gx->g', n1, nrm)[:, None]*nrm)/size[:, None]
        g1 += size1[:, None]*nrm

        # Motion of the projected point: adjoint of the projection equations.
        rhs = np.zeros((n, 4))
        rhs[:, :3] = r1+level.contract(self['grid_coords'], zero, g1, h1)[1]
        y = np.linalg.solve(st['kkt'], rhs[..., None])[..., 0]
        weights.append((self['grid_coords'], -y[:, 3], g1-st['lam'][:, None]*y[:, :3], h1))
        anchor1 += y[:, :3]
        np.add.at(out, owner, anchor1)
        np.add.at(rad1, owner, np.einsum('gx,gx->g', anchor1, st['u']))
        return out, rad1, weights


def _anchors(level, sphere, *, width_table='jcp2005', switch_cutoff=None, audit=False,
             pruning=None, info=None, cut_f=None, cut_a=None):
    """Lebedev points of all spheres with their switching factors."""
    natm, ng = len(level.radii), len(sphere)
    owner = np.repeat(np.arange(natm), ng)
    u = np.tile(sphere[:, :3], (natm, 1))
    rad = level.radii[owner]
    a = level.centers[owner]+rad[:, None]*u
    w0 = 4.*np.pi*np.tile(sphere[:, 3], natm)*rad**2
    if width_table == 'jcp2005' and switch_cutoff is None:
        coefficient = XI[ng]
    else:
        from ._cpcm_widths import scale
        coefficient = scale(width_table, ng, switch_cutoff)
    xi = coefficient/np.sqrt(w0)
    f = np.empty(len(a))
    for b in level._blocks(len(a), 4):
        rho = np.linalg.norm(a[b, None]-level.centers, axis=2)
        x = xi[b, None]
        u1, u2 = x*(level.radii-rho), x*(level.radii+rho)
        fac = .5*(erfc(u1)+erfc(u2)) if cut_f is not None else 1.-.5*(erf(u1)+erf(u2))
        fac[owner[b, None] == np.arange(natm)] = 1.
        f[b] = np.maximum(fac, 0.).prod(axis=1)
    cutoff = CUTOFF if pruning is None else pruning.threshold(rad)
    if cut_f is not None:
        value, threshold = (f*w0, cut_a) if cut_a > 0. else (f, cut_f)
        keep = value > threshold
        info.update(cut_f=cut_f, cut_a=cut_a,
                    cutoff_margin=float(np.min(np.abs(value-threshold))/threshold))
    else:
        keep = f*w0 > cutoff if switch_cutoff is None else f >= switch_cutoff
    index = np.flatnonzero(keep)
    if cut_f is None and (audit or info is not None):
        # Include rejected anchors when assessing proximity to a hard cutoff.
        value, threshold = (f*w0, cutoff) if switch_cutoff is None else (f, switch_cutoff)
        margin = float((np.abs(value-threshold)/threshold).min())
        if audit:
            return index, margin
        info.update(anchors=len(keep), retained_anchors=len(index), anchor_margin=margin)
    return index, owner[keep], u[keep], a[keep], w0[keep], xi[keep], f[keep]


def _evaluate(level, a, u, r, lam, scheme):
    """Local geometry, gate and scaled distance of projected points."""
    _, g, h = level.jet(r)
    n, size, tr, det, hn, adj = _shape(g, h)
    p = np.einsum('gx,gx->g', a-r, n)
    jac = 1.+p*tr+p*p*det
    q = np.sqrt(np.maximum(.25*tr*tr-det, 0.))
    cos = np.einsum('gx,gx->g', n, u)
    args = (size, 1.+.5*p*tr-abs(p)*q, cos, abs(p))
    gates, slopes = (np.array(z) for z in zip(*(
        smoothstep(x, *scheme[k]) if k in scheme else (np.ones_like(x), np.zeros_like(x))
        for x, k in zip(args, ('critical', 'focal', 'horizon', 'reach')))))
    # The argument of the branch weights and its slope with half the squared distance.
    if 'tau' in scheme:
        x, slope = .5*p*p, np.ones_like(p)
    else:
        x = np.sqrt(p*p/scheme['window']**2+.25)
        slope = 1./(scheme['window']**2*x)
    return {'g': g, 'h': h, 'n': n, 'size': size, 'tr': tr, 'det': det, 'hn': hn, 'adj': adj,
            'p': p, 'jac': jac, 'q': q, 'cos': cos, 'gates': gates, 'slopes': slopes,
            'gate': gates.prod(axis=0), 'margin': args[1], 'lam': lam, 'x': x, 'slope': slope}


def build(centers, radii, points=302, *, blend=(5.5, 1., 0., 3.), spacing=.4, tol=1e-11,
          scheme='DROP', wleb_prune=None, drop_tolerance=None):
    """Build the SvdW-DROP surface of spheres (bohr).

    points : Lebedev points per sphere.
    blend : k (1/bohr) and the one-, two- and three-body weights.
    spacing : lattice (bohr) that supplies starting points for further
        projections of an anchor in concave regions.
    scheme : treatment of anchors with several projections, a key of ``SCHEMES``.
    wleb_prune : explicit ORCA7 angular filtering level 0 to 5, or None
        for the original area mask. Zero disables the smooth switch.
    drop_tolerance : numerical tolerance controlling the level-0 angular
        cutoff (default 1e-10). The projection solver uses tol separately.
    """
    centers, radii = checked(centers, radii)
    return project(SvdW(centers, radii, *blend), points, spacing=spacing, tol=tol,
                   scheme=scheme, wleb_prune=wleb_prune, drop_tolerance=drop_tolerance)


def checked(centers, radii):
    """Centers and radii as valid arrays."""
    centers = np.asarray(centers, dtype=float).reshape(-1, 3)
    radii = np.asarray(radii, dtype=float)
    if radii.shape != (len(centers),) or not (np.isfinite(radii).all() and (radii > 0.).all()):
        raise ValueError('one positive radius per centre is needed')
    if not np.isfinite(centers).all():
        raise ValueError('finite coordinates are needed')
    return centers, radii


def project(level, points=302, *, spacing=.4, tol=1e-11, scheme='DROP',
            wleb_prune=None, drop_tolerance=None):
    """Surface S = 0 of a level set such as ``SvdW``; arguments as in ``build``."""
    if scheme not in SCHEMES:
        raise ValueError(f'the scheme must be one of {", ".join(SCHEMES)}')
    if points not in XI:
        raise ValueError('no Gaussian exponent for this number of Lebedev points')
    if not .05 <= spacing <= 1.:
        raise ValueError('the lattice spacing must be between 0.05 and 1 bohr')
    pruning = _pruning(wleb_prune, drop_tolerance, scheme)
    scheme, centers, radii = SCHEMES[scheme], level.centers, level.radii
    info = dict(level=pruning.level, cutoff=pruning.cutoff)
    index, owner, u, a, w0, xi0, fa = _anchors(
        level, gen_grid.MakeAngularGrid(points), pruning=pruning, info=info)
    if not len(a):
        raise RuntimeError('the cavity has no surface anchors')

    r, lam, ok = _project(level, a, a, tol)
    row = np.flatnonzero(ok)
    r, lam = r[ok], lam[ok]
    if len(centers) > 1:
        # Further branches: solve from lattice points that are nearly stationary.
        x, g, h = _lattice(level, spacing)
        tree = cKDTree(x)
        if 'tau' in scheme:
            reach = np.sqrt(tree.query(a)[0]**2-2.*scheme['tau']*np.log(FAINT))
        else:
            local = _evaluate(level, a[row], u[row], r, lam, scheme)
            reach = np.full(len(a), scheme['reach'][0])
            full, window = local['gate'] == 1., scheme['window']
            near = np.sqrt((np.sqrt(local['p'][full]**2+.25*window**2)+window)**2-.25*window**2)
            reach[row[full]] = np.minimum(near, reach[row[full]])
        n, size, tr, det, _, _ = _shape(g, h)
        hits = tree.query_ball_point(a, reach+spacing)
        count = np.array([len(i) for i in hits])
        rows = np.repeat(np.arange(len(a)), count)
        seeds = np.concatenate([np.asarray(i, dtype=int) for i in hits])
        for part in np.array_split(np.arange(len(rows)), len(rows)//BLOCK+1):
            i, j = rows[part], seeds[part]
            d = a[i]-x[j]
            p = np.einsum('gx,gx->g', d, n[j])
            d -= p[:, None]*n[j]
            # Predicted tangential step (1+pW)^-1 d, W the shape operator.
            jac = 1.+p*tr[j]+p*p*det[j]
            wd = np.einsum('gxy,gy->gx', h[j], d)/size[j, None]
            wd -= np.einsum('gx,gx->g', wd, n[j])[:, None]*n[j]
            step = ((1.+p*tr[j])[:, None]*d-p[:, None]*wd)/np.where(jac > .01, jac, np.inf)[:, None]
            good = ((np.linalg.norm(step, axis=1) < 1.5*spacing) & (jac > .01)
                    & (1.+.5*p*tr[j] > 0.))
            if 'horizon' in scheme:
                good &= np.einsum('gx,gx->g', n[j], u[i]) > -.3
            i, start = i[good], x[j[good]]+step[good]
            rn, ln, okn = _project(level, a[i], start, tol)
            row = np.concatenate((row, i[okn]))
            r, lam = np.vstack((r, rn[okn])), np.concatenate((lam, ln[okn]))
        # Merge equal solutions of one anchor.
        order = np.lexsort((np.linalg.norm(r-a[row], axis=1), row))
        row, r, lam = row[order], r[order], lam[order]
        keep = np.ones(len(row), dtype=bool)
        for lag in range(1, np.bincount(row).max() if len(row) else 1):
            same = row[lag:] == row[:-lag]
            if not same.any():
                break
            close = np.linalg.norm(r[lag:]-r[:-lag], axis=1) < 1e-5
            keep[lag:] &= ~(same & close & keep[:-lag])
        row, r, lam = row[keep], r[keep], lam[keep]

    geo = _evaluate(level, a[row], u[row], r, lam, scheme)
    # Constrained minima; in the compositing, a closed gate removes the branch.
    keep = (geo['margin'] > 0.) & (geo['jac'] > 0.)
    closed = np.empty(0, dtype=int)
    if 'window' in scheme:
        # A closed MOIST2 gate removes the solution before compositing.
        # Distinguish that smooth removal from a failed projection.
        closed = np.unique(index[row[keep & (geo['gate'] == 0.)]])
        keep &= geo['gate'] > 0.
    # MOIST 1.x tests the bare softmax probabilities and renormalizes only
    # the selected siblings. Closed gates can still affect the denominator.
    info.update(branch_margin=np.inf, removed_siblings=0)
    if pruning.level is not None:
        selected, margin = _select_branches(row[keep], geo['x'][keep], scheme['tau'],
                                            pruning.cutoff)
        info.update(branch_margin=margin, removed_siblings=int((~selected).sum()))
        keep[keep] = selected
    row, r = row[keep], r[keep]
    geo = {k: v[..., keep] if k in ('gates', 'slopes') else v[keep] for k, v in geo.items()}
    bare = w0[row]*abs(geo['cos'])/geo['jac']
    rad = radii[owner[row]]
    if pruning.level:
        # MOIST 1.x switches the projected angular weight including the
        # geometric gate, before either softmax sharing or iSwiG screening.
        x = bare*geo['gate']/rad**2
        p, dp, _ = pruning.switch(x)
        geo['gate'] *= p
        geo['slopes'] *= p+x*dp
        # Log slope for the projection Jacobian. Angular weights exclude R^2.
        geo['area_slope'] = np.divide(p+x*dp, p, out=np.zeros_like(p), where=p > 0.)
    weight = np.zeros(len(row))
    shares = []
    for idx in _families(row):
        args = geo['x'][idx], geo['gate'][idx]
        weight[idx], dx, dg = _softmax(*args, scheme['tau']) if 'tau' in scheme else _share(*args)
        shares.append((idx, dx, dg))
    area0, switch = (bare*weight, fa[row]) if 'tau' in scheme else (bare, fa[row]*weight)
    threshold = pruning.threshold(rad)
    keep = area0*switch > threshold
    if not keep.any():
        raise RuntimeError('the cavity has no surface points')

    info.update(branches=len(keep), points=int(keep.sum()),
                projection_margin=float((abs(area0*switch-threshold)/threshold).min()))
    branches = {'r': r, 'lam': geo['lam'], 'a': a[row], 'u': u[row], 'owner': owner[row],
                'slope': geo['slope'], 'anchor': index[row], 'area': area0*switch,
                'radius': rad}
    row, r, bare, area0, switch = (v[keep] for v in (row, r, bare, area0, switch))
    state = {k: v[..., keep] if k in ('gates', 'slopes') else v[keep] for k, v in geo.items()}
    kkt = np.zeros((len(row), 4, 4))
    kkt[:, :3, :3] = np.eye(3)+state['lam'][:, None, None]*state['h']
    kkt[:, :3, 3] = kkt[:, 3, :3] = state['g']
    state.update(kkt=kkt, owner=owner[row], a=a[row], u=u[row], w0=w0[row], xi0=xi0[row],
                 fa=fa[row], shares=shares, branches=branches, kept=keep, bare=bare,
                 scheme=scheme, closed_anchors=closed, pruning=pruning, pruning_info=info)
    mean = .5*state['tr']
    curved = np.where(abs(mean) > 1e-12, mean, 1e-12)
    ends = np.searchsorted(state['owner'], np.arange(len(centers)+1))
    surface = Surface(
        ng=points, gslice_by_atom=[[i, j] for i, j in zip(ends[:-1], ends[1:])],
        grid_coords=r, norm_vec=state['n'], area=area0*switch, geometric_area=area0,
        switch_fun=switch, charge_exp=XI[points]/np.sqrt(area0), mean_curvature=mean,
        R_vdw=1./curved, weights=area0*curved**2, anchor=index[row], atom_coords=centers,
        R_J=radii)
    surface._state, surface._level = state, level
    return surface


def spheres(centers, radii, points=302, *, width_table='jcp2005', switch_cutoff=None,
            cut_f=None, cut_a=None):
    """iSwiG spheres with optional MOIST screening of the complete product.

    A positive cut_a (bohr²) takes priority over the dimensionless cut_f.
    Pass cut_a=0 for the MOIST default cut_f of 1.e-10. Omitting both
    retains the original area screening for spheres with explicit radii.
    """
    centers, radii = checked(centers, radii)
    cut_f, cut_a = _iswig_cutoffs(cut_f, cut_a)
    info = {}
    if cut_f is not None and (width_table != 'jcp2005' or switch_cutoff is not None):
        raise ValueError('MOIST cutoffs are incompatible with DRACO width and switch controls')
    index, owner, u, a, w0, xi, f = _anchors(
        SvdW(centers, radii), gen_grid.MakeAngularGrid(points),
        width_table=width_table, switch_cutoff=switch_cutoff, cut_f=cut_f, cut_a=cut_a,
        info=info if cut_f is not None else None)
    if cut_f is not None:
        info['raw_index'] = index
    if not len(owner):
        raise ValueError('switch cutoff removed the entire surface')
    ends = np.searchsorted(owner, np.arange(len(centers)+1))
    rad = radii[owner]
    return Spheres(
        ng=points, gslice_by_atom=[[i, j] for i, j in zip(ends[:-1], ends[1:])], grid_coords=a,
        norm_vec=u, area=w0*f, geometric_area=w0, switch_fun=f, charge_exp=xi, R_vdw=rad,
        weights=w0/rad**2, mean_curvature=1./rad, atom_coords=centers, R_J=radii,
        method='ISWIG', **info)


def for_molecule(mol, points=302, *, method='DROP', table=None, scale=1.2, probe=0., blend=None,
                 radii=None, scheme=None, dm=None, rho0=None, xp=np,
                 width_table='jcp2005', switch_cutoff=None, wleb_prune=None, drop_tolerance=None,
                 cut_f=None, cut_a=None, cfc=None):
    """Build DROP, CFC-DROP, ISODENSITY, ISWIG or SWIG.

    table : radii in bohr by nuclear charge, or a moist_radii.RadiiSet
    for MOIST parameters and fixed atom overrides. A RadiiSet on iSwiG
    selects MOIST screening. The default is ``scale`` times the modified
    Bondi radii of PySCF plus ``probe`` (Angstrom).
    radii : one radius per atom (bohr) instead, for DROP, CFC-DROP and ISWIG.
    cfc : optional mapping of a1, a2, c or a triple for CFC-DROP. This
        surface defaults to scheme='ORCA7' and wleb_prune=2.
    cut_f, cut_a : explicit MOIST iSwiG screening, as in ``spheres``.
    scheme : as in ``build``, 'DROP' by default.
    dm, rho0, xp : for ISODENSITY, the total AO density, the density of the surface in
        atomic units (default 0.001) and the array module for the orbitals.
    """
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('molecular systems only')
    if any(mol.atom_symbol(i).upper().startswith(('GHOST', 'X-')) for i in range(mol.natm)):
        raise NotImplementedError('ghost atoms have no cavity radius')
    if table is None:
        table = scale*modified_Bondi+probe/tables.BOHR
    method, cfc, scheme, wleb_prune = _cfc_options(method, cfc, blend, scheme, wleb_prune)
    _pruning(wleb_prune, drop_tolerance, scheme, method)
    fixed = _named_radii(mol, table, method, scale, probe)
    if fixed is not None and radii is not None:
        raise ValueError('choose fixed or geometry-dependent radii')
    cut_f, cut_a = _iswig_cutoffs(cut_f, cut_a, method=method, radii=radii, table=table)

    def atom_radii():
        if fixed is not None:
            return fixed
        return [table[nuclear_charge(e)] for e in mol.elements]

    if (width_table != 'jcp2005' or switch_cutoff is not None) and (
            method != 'ISWIG' or radii is None):
        raise ValueError('explicit widths and cutoffs require ISWIG and per-atom radii')
    if method in ('DROP', 'CFC-DROP'):
        rad = atom_radii() if radii is None else radii
        if method == 'CFC-DROP':
            return project(CFC(mol.atom_coords(), rad, *cfc), points, scheme=scheme,
                           wleb_prune=wleb_prune, drop_tolerance=drop_tolerance)
        return build(mol.atom_coords(), rad, points, scheme=scheme or 'DROP',
                     wleb_prune=wleb_prune, drop_tolerance=drop_tolerance,
                     **({'blend': blend} if blend else {}))
    if method == 'ISODENSITY':
        from . import isodensity
        if dm is None or blend is not None or radii is not None:
            raise ValueError('an isodensity surface needs a density matrix and takes neither a '
                             'blend nor geometry-dependent radii')
        return isodensity.build(mol, dm, atom_radii(), points,
                                rho0=isodensity.DENSITY if rho0 is None else rho0,
                                scheme=scheme or 'DROP', xp=xp,
                                wleb_prune=wleb_prune, drop_tolerance=drop_tolerance)
    if method not in ('ISWIG', 'SWIG'):
        raise ValueError("the surface must be 'DROP', 'CFC-DROP', 'ISODENSITY', 'ISWIG' or 'SWIG'")
    if blend is not None:
        raise ValueError('only the DROP surface has a blend')
    if scheme is not None:
        raise ValueError('only the DROP surface has a branching scheme')
    if radii is not None:
        if method != 'ISWIG':
            raise NotImplementedError('radii per atom need the DROP or ISWIG surface')
        return spheres(mol.atom_coords(), radii, points, width_table=width_table,
                       switch_cutoff=switch_cutoff)
    if cut_f is not None:
        return spheres(mol.atom_coords(), atom_radii(), points, cut_f=cut_f, cut_a=cut_a)
    if fixed is not None:  # PySCF SwiG accepts one value per element.
        table = {nuclear_charge(e): x for e, x in zip(mol.elements, fixed)}
    out = Spheres(gen_surface(mol, ng=points, rad=table, surface_discretization_method=method))
    out.update(method=method, mean_curvature=1./out['R_vdw'],
               geometric_area=out['weights']*out['R_vdw']**2)
    return out
