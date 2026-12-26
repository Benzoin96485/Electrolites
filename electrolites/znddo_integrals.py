"""Two-centre Slater-product Coulomb integrals for ZNDDO and their gradients.

Integrate one product against the exact electrostatic potential of the
other. Harmonic projection removes the azimuthal integral. Differentiation
acts on the first product before the quadrature and tensor rotation.
"""
from functools import lru_cache
from math import factorial, sqrt

import numpy as np
from scipy.special import gammainc, gammaincc, lpmv, roots_laguerre, roots_legendre

from ._ndo_integrals import _QUAD, one_center


def onsite(atom):
    """Complete one-site ERIs in chemist order."""
    gamma, multi = one_center(atom)
    value = np.zeros((atom.nbf,)*4) if multi is None else multi.copy()
    idx = np.arange(atom.nbf)
    value[idx[:, None], idx[:, None], idx, idx] += gamma
    return value


def _polar(rank, m, cosine):
    """Real harmonic polar factor with mean square one."""
    norm = sqrt((2*rank+1)*factorial(rank-m)/factorial(rank+m))
    return norm*(-1)**m*lpmv(m, rank, cosine)


@lru_cache(maxsize=3)
def _projection(nshell):
    # Project all AO angular products onto real harmonics up to rank 4.
    # The maximum polynomial degree on the sphere is 8.
    z, w = roots_legendre(5)
    phi = np.arange(12)*(np.pi/6)
    z, phi = np.repeat(z, 12), np.tile(phi, 5)
    r = np.sqrt(1-z*z)
    u = np.column_stack((r*np.cos(phi), r*np.sin(phi), z))
    n = nshell**2
    basis = np.column_stack((np.ones_like(z), sqrt(3)*u,
                             sqrt(7.5)*np.einsum('gi,kij,gj->gk', u, _QUAD, u)))[:, :n]
    products = np.einsum('gi,gj,g->gij', basis, basis, np.repeat(w/24, 12))
    angular = np.repeat(np.arange(nshell), 2*np.arange(nshell)+1)
    channels = [(i, j, rank) for i in range(nshell) for j in range(i+1)
                for rank in range(i-j, i+j+1, 2)]
    modes = []
    for m in range(2*nshell-1):
        blocks = []
        for trig in ((np.cos, np.sin) if m else (np.cos,)):
            transform = np.zeros((n*n, len(channels)))
            azimuth = trig(m*phi)*(sqrt(2) if m else 1.)
            for k, (i, j, rank) in enumerate(channels):
                if rank < m:
                    continue
                y = _polar(rank, m, z)*azimuth
                coeff = np.einsum('g,gij->ij', y, products)
                pick = np.outer(angular == i, angular == j)
                coeff[~(pick | pick.T)] = 0.
                coeff[abs(coeff) < 1e-14] = 0.
                transform[:, k] = coeff.ravel()
            blocks.append(transform)
        modes.append(blocks)
    return np.array(channels), modes


@lru_cache(maxsize=256)
def _radial_products(left, right):
    """Radial product times r² has the form sum c * r**p * exp(-a*r)."""
    p = left[0]+right[0]
    terms = {}
    for a, ca in zip(left[1::2], left[2::2]):
        for b, cb in zip(right[1::2], right[2::2]):
            c = ca*cb*(2*a)**(left[0]+.5)*(2*b)**(right[0]+.5)
            c /= sqrt(factorial(2*left[0])*factorial(2*right[0]))
            terms[a+b] = terms.get(a+b, 0.) + c
    return p, tuple(terms.items())


def _potential(pair, rank, r):
    """Radial part of the rank-L Slater potential with 1/(2L+1)."""
    p, terms = pair
    upper, lower = p+rank, p-rank-1
    result = np.zeros_like(r)
    for b, c in terms:
        inside = factorial(upper)*gammainc(upper+1, b*r)/b**(upper+1)
        outside = factorial(lower)*gammaincc(lower+1, b*r)/b**(lower+1)
        result += c*(inside/r**(rank+1)+outside*r**rank)
    return result/(2*rank+1)


@lru_cache(maxsize=128)
def _mesh(nx, ny):
    x, wx = roots_laguerre(nx)
    y, wy = roots_legendre(ny)
    return x[:, None], (y+1)*.5, (wx*np.exp(x))[:, None]*wy*.5


def _exponents(shells):
    return [2*z for shell in shells for z in shell[1::2]]


def _grid(sa, sb, r, order):
    # x=(rA+rB-R)/2, y=(rA-rB+R)/2. The volume element remaining
    # after averaging phi is rA*rB/R dx dy. Scale x by the geometric
    # mean of the slowest and fastest exponential rate in the integrand.
    ea, eb = _exponents(sa), _exponents(sb)
    alpha = sqrt(min(ea)*(max(ea)+max(eb)))
    ymax = min(r, 70/min(ea))
    ny = max(order, int(4*sqrt(ymax*max(ea+eb)))+1)
    x, y, w = _mesh(order, ny)
    x, y = x/alpha, y*ymax
    ra, rb = x+y, x+(r-y)
    za = y-x+2*x*y/r
    ca, cb = np.clip(za/ra, -1., 1.), np.clip((za-r)/rb, -1., 1.)
    w = w*(ymax/alpha)*ra*rb/r
    return tuple(a.ravel() for a in (ra, rb, ca, cb, w))


def _density_channels(shells, channels, r, w):
    density, deriv = [], []
    for i, j, rank in channels:
        p, terms = _radial_products(shells[i], shells[j])
        f, df = np.zeros_like(r), np.zeros_like(r)
        for a, c in terms:
            contribution = w*c*r**(p-2)*np.exp(-a*r)
            f += contribution
            df += contribution*((p-2-rank)/r-a)
        density.append(f)
        deriv.append(df)
    return np.array(density), np.array(deriv)


def _bond(sa, sb, r, order):
    """Local two-centre ERI matrix and its analytic R derivative.

    Integrate d/dz of the first charge distribution times the potential
    of the second. Translational invariance gives this form directly.
    """
    ra, rb, ca, cb, w = _grid(sa, sb, r, order)
    ia, ma = _projection(len(sa))
    ib, mb = _projection(len(sb))
    f, df = _density_channels(sa, ia, ra, w)
    v = np.array([_potential(_radial_products(sb[i], sb[j]), int(rank), rb)
                  for i, j, rank in ib])
    val = np.zeros((len(sa)**4, len(sb)**4))
    slope = np.zeros_like(val)
    for m, (pa, pb) in enumerate(zip(ma, mb)):
        # (1-u²) P'_L = (L+m) P_{L-1} - L u P_L. The second term
        # is already included in df via the factor p-2-L.
        ha, dha = np.zeros_like(f), np.zeros_like(f)
        for i, rank in enumerate(ia[:, 2]):
            if rank >= m:
                ha[i] = _polar(rank, m, ca)
            if rank > m:
                c = sqrt((rank**2-m**2)*(2*rank+1)/(2*rank-1))
                dha[i] = c*_polar(rank-1, m, ca)/ra
        hb = np.zeros_like(v)
        for i, rank in enumerate(ib[:, 2]):
            if rank >= m:
                hb[i] = _polar(rank, m, cb)
        potential = (v*hb).T
        radial = (f*ha) @ potential
        change = (df*ha*ca + f*dha) @ potential
        for a, b in zip(pa, pb):
            val += a @ radial @ b.T
            slope += a @ change @ b.T
    return val, slope


@lru_cache(maxsize=512)
def _local(sa, sb, r):
    order = 48 if max(len(sa), len(sb)) == 3 else 32
    return _bond(sa, sb, r, order)


def _rotation(n, frame):
    d = np.eye(n)
    if n >= 4:
        d[1:4, 1:4] = frame
    if n == 9:
        d[4:, 4:] = np.einsum('aij,bij->ab', _QUAD, frame @ _QUAD @ frame.T)
    return np.kron(d, d)


def _generator(n, omega):
    d = np.zeros((n, n))
    if n >= 4:
        d[1:4, 1:4] = omega
    if n == 9:
        d[4:, 4:] = np.einsum('aij,bij->ab', _QUAD, omega @ _QUAD + _QUAD @ omega.T)
    return np.kron(d, np.eye(n))+np.kron(np.eye(n), d)


def interaction(a, b, vector, *, derivative=False):
    """Return (AA|BB) or its derivative with respect to R_B - R_A."""
    r = np.linalg.norm(vector)
    if not np.isfinite(r) or r < 1e-8:
        raise ValueError('ZNDDO: nonfinite or coincident nuclei')
    z = vector/r
    x = np.cross(np.eye(3)[abs(z).argmin()], z)
    x /= np.linalg.norm(x)
    frame = np.array([x, np.cross(z, x), z])
    qa, qb = _rotation(a.nbf, frame), _rotation(b.nbf, frame)
    local, change = _local(a.shells, b.shells, r)
    val = qa.T @ local @ qb
    shape = (a.nbf, a.nbf, b.nbf, b.nbf)
    if not derivative:
        return val.reshape(shape)
    slope = qa.T @ change @ qb
    result = z[:, None, None]*slope
    for i, e in enumerate(np.eye(3)):
        omega = (np.outer(e, z)-np.outer(z, e))/r
        result[i] += (_generator(a.nbf, omega) @ val
                      + val @ _generator(b.nbf, omega).T)
    return result.reshape((3,)+shape)
