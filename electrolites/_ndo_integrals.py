"""Two-centre gamma, Slater resonance, angular response and intra-atomic ERIs."""
from functools import lru_cache
from math import comb, exp, factorial, sqrt

import numpy as np
from scipy.special import eval_legendre

from ._ndo_slater import _moments, sto_overlap

# Orthonormal real d tensors in the order xy, yz, z², xz, x²-y².
_QUAD = np.array([
    [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
    np.diag([-1, -1, 2])/sqrt(3),
    [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
    np.diag([1, -1, 0])])/sqrt(2)
_PAIRS = ((0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2))


@lru_cache(maxsize=64)
def _density(shell):
    """Contracted spherical charge as a sum of normalized Slater densities."""
    n, *terms = shell
    exps, coeff = terms[::2], terms[1::2]
    result = []
    for i, a in enumerate(exps):
        for j, b in enumerate(exps[:i+1]):
            weight = coeff[i]*coeff[j]*(2*sqrt(a*b)/(a+b))**(2*n+1)
            result.append((a+b, weight*(2 if i != j else 1)))
    # Keep the contraction as parameterized. Renormalizing rounded d
    # coefficients would change F0(dd) by the square of the norm.
    return tuple(result)


@lru_cache(maxsize=128)
def _same_center(sa, sb):
    p, q = 2*sa[0], 2*sb[0]
    value = 0.
    for a, ca in _density(sa):
        for b, cb in _density(sb):
            correction = sum((1-j/q)*b**j/factorial(j)*factorial(p+j-1)/(a+b)**(p+j)
                             for j in range(q))
            value += ca*cb*(a/p - correction*a**(p+1)/factorial(p))
    return value


@lru_cache(maxsize=64)
def _radial_poly(p, j):
    # Expansion of (xi + eta)^(p-1) (xi - eta)^j including the Jacobian.
    coef = np.zeros((p+j, p+j))
    for i in range(p):
        for k in range(j+1):
            coef[p+j-1-i-k, i+k] += (-1)**k*comb(p-1, i)*comb(j, k)
    return coef


def _coulomb(p, q, a, b, r):
    """Potential of A at B minus the finite-size correction of B.

    p and q are twice the respective principal quantum numbers. a and b
    are exponents of the charge densities. Return gamma and d gamma/dR.
    """
    x = a*r
    if min(x, b*r) > 100.:
        return 1/r, -1/r**2
    tail = d_tail = 0.
    for j in range(p):
        term = (1-j/p)*x**j/factorial(j)
        tail += term
        d_tail += term*(j-x)
    value = (1-exp(-x)*tail)/r
    deriv = (-value-exp(-x)*d_tail/r)/r
    u, v = .5*(a+b)*r, .5*(a-b)*r
    xi, eta, damping = _moments(u, v, p+q+1)
    norm = a**(p+1)*.5*damping/factorial(p)
    for j in range(q):
        n = p+j
        scale = norm*(1-j/q)*b**j/factorial(j)*(.5*r)**n
        poly = _radial_poly(p, j)
        x0 = xi[:n] @ poly
        integral = x0 @ eta[:n]
        d = n*integral - u*(xi[1:n+1] @ poly @ eta[:n]) - v*(x0 @ eta[1:n+1])
        value -= scale*integral
        deriv -= scale*d/r
    return value, deriv


@lru_cache(maxsize=4096)
def slater_gamma(sa, sb, r):
    if len(sa) == len(sb) == 3:
        # For two uncontracted STOs the inter-site potential uses unit
        # charges. The one-site repulsion and the resonance still carry
        # the coefficients. See the H2 coefficient scan in M6_NDO.
        return _coulomb(2*sa[0], 2*sb[0], 2*sa[1], 2*sb[1], r)
    val = grad = 0.
    for a, ca in _density(sa):
        for b, cb in _density(sb):
            v, g = _coulomb(2*sa[0], 2*sb[0], a, b, r)
            val += ca*cb*v
            grad += ca*cb*g
    return val, grad


def _expand(matrix, a, b):
    return matrix[np.ix_(a.angular, b.angular)]


@lru_cache(maxsize=128)
def _onsite(atom):
    n = len(atom.shells)
    direct = np.empty((n, n))
    for t, (i, j) in enumerate(_PAIRS[:n*(n+1)//2]):
        val = atom.direct[t] if atom.direct else _same_center(atom.shells[i], atom.shells[j])
        direct[i, j] = direct[j, i] = val
    return direct


def gamma(a, b, r, fg=1.2):
    """Interatomic monopole coupling for every AO pair and radial derivative."""
    if a.direct and b.direct:
        # Mataga–Nishimoto interpolation from spectroscopic on-site F0.
        left, right = _onsite(a).diagonal(), _onsite(b).diagonal()
        g = 1/(r/fg + 2/(left[:, None] + right))
        dg = -g*g/fg
    else:
        pairs = [[slater_gamma(sa, sb, r) for sb in b.shells] for sa in a.shells]
        g, dg = np.moveaxis(np.array(pairs), -1, 0)
    return _expand(g, a, b), _expand(dg, a, b)


@lru_cache(maxsize=3)
def _angular_coefficients(n):
    """Exact angular factors for s/p/d Slater-Condon integrals.

    Integrate the addition theorem P_k(u.v) against real spherical
    harmonic products. The highest degree in each direction is eight.
    """
    z, w = np.polynomial.legendre.leggauss(5)
    phi = np.arange(12)*np.pi/6
    r = np.sqrt(1-z**2)
    u = np.column_stack((np.outer(r, np.cos(phi)).ravel(), np.outer(r, np.sin(phi)).ravel(),
                         np.repeat(z, len(phi))))
    y = np.column_stack((np.ones(len(u)), sqrt(3)*u,
                         sqrt(7.5)*np.einsum('gx,dxy,gy->gd', u, _QUAD, u)))[:, :n*n]
    products = np.einsum('gp,gq,g->pqg', y, y, np.repeat(w/24, len(phi))).reshape(-1, len(u))
    gram = u @ u.T
    angular = np.repeat(np.arange(n), np.arange(1, 2*n, 2))
    values = []
    for rank, i, j, exchange in ((1, 0, 1, True), (2, 1, 1, False), (2, 0, 2, True),
                                 (2, 1, 2, False), (1, 1, 2, True), (3, 1, 2, True),
                                 (2, 2, 2, False), (4, 2, 2, False)):
        if j >= n:
            break
        p = angular == i
        q = angular == j
        if exchange:
            pair = (np.outer(p, q) | np.outer(q, p)).ravel()
            mask = np.outer(pair, pair)
        else:
            pp, qq = np.outer(p, p).ravel(), np.outer(q, q).ravel()
            mask = np.outer(pp, qq) | np.outer(qq, pp)
        t = products @ eval_legendre(rank, gram) @ products.T
        t[~mask | (abs(t) < 1.e-14)] = 0.
        values.append(t.reshape((n*n,)*4))
    return np.array(values)


@lru_cache(maxsize=128)
def one_center(atom):
    """Return the monopole matrix and additional local direct/exchange ERIs."""
    v = None
    if atom.multipoles:
        v = np.einsum('k,kpqrs->pqrs', atom.multipoles, _angular_coefficients(len(atom.shells)))
        v.setflags(write=False)
    g = _expand(_onsite(atom), atom, atom)
    g.setflags(write=False)
    return g, v


def _projections(v, d, use_d):
    """Global projections of local sigma and pi, and their directional changes.

    No transverse axis is chosen. Entire degenerate pi and delta subspaces
    rotate together, which also covers a bond along a Cartesian axis.
    """
    one = np.ones((1, 1))
    sigma = [(one, np.zeros_like(one)), (v[:, None], d[:, None])]
    p = np.eye(3)-np.outer(v, v)
    dp = -np.outer(d, v)-np.outer(v, d)
    pi = [None, (p, dp)]
    if use_d:
        t = _QUAD @ v
        dt = _QUAD @ d
        sigma.append(((sqrt(1.5)*(t @ v))[:, None], (sqrt(6)*(t @ d))[:, None]))
        pi.append((sqrt(2)*t @ p, sqrt(2)*(dt @ p + t @ dp)))
    return sigma, pi


def _projectors(sigma, pi, i, j):
    """Slater-Koster angular factors at one direction."""
    left, dl = sigma[i]
    right, dr = sigma[j]
    s, ds = left @ right.T, dl @ right.T + left @ dr.T
    yield s, ds
    if i and j:
        left, dl = pi[i]
        right, dr = pi[j]
        p, dp = left @ right.T, dl @ right.T + left @ dr.T
        yield p, dp
        if i == j == 2:
            yield np.eye(5)-s-p, -ds-dp


@lru_cache(maxsize=8192)
def _radial(sa, sb, la, lb, m, r):
    value = slope = 0.
    for a, ca in zip(sa[1::2], sa[2::2]):
        for b, cb in zip(sb[1::2], sb[2::2]):
            x, y = sto_overlap(sa[0], sb[0], a, b, la, lb, m, r)
            value += ca*cb*x
            slope += ca*cb*y
    return value, slope


def resonance(a, b, vector, pp_scale=(1., 1.), *, derivative=True, unscaled=False,
              factors=None):
    """Off-diagonal H_AB and dH_AB/d(R_B - R_A) in s, px, py, pz, d order.

    unscaled=True returns the Slater overlap itself without beta or
    interaction factors. SCF uses an orthogonal metric in this model.
    """
    r = np.linalg.norm(vector)
    if r <= 0 or not np.isfinite(r):
        raise ValueError('expected a finite positive interatomic separation')
    v = vector/r
    directions = (np.eye(3)-np.outer(v, v))/r
    use_d = len(a.shells) == 3 or len(b.shells) == 3
    rotations = [_projections(v, d, use_d) for d in (directions if derivative else directions[:1])]
    h = np.zeros((a.nbf, b.nbf))
    dh = np.zeros((3, a.nbf, b.nbf)) if derivative else None
    for i, sa in enumerate(a.shells):
        for j, sb in enumerate(b.shells):
            ij = slice(i*i, (i+1)**2), slice(j*j, (j+1)**2)
            coeff = 1. if unscaled else -.5*(a.beta[i]+b.beta[j])
            parts = [_projectors(s, p, i, j) for s, p in rotations]
            for m, terms in enumerate(zip(*parts)):
                scale = coeff
                if not unscaled:
                    default = pp_scale[m] if i == j == 1 else 1.
                    scale *= default if not factors else factors.get((min(i, j), max(i, j), m), default)
                x, dx = _radial(sa, sb, i, j, m, r)
                h[ij] += scale*x*terms[0][0]
                if derivative:
                    for axis, (proj, change) in enumerate(terms):
                        dh[axis][ij] += scale*(dx*v[axis]*proj + x*change)
    return h, dh
