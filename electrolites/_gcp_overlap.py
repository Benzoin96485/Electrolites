"""Normalized Slater overlaps for the molecular 3c counterpoise correction.

Kruse & Grimme, JCP 136, 154101 (2012), Eqs. (7)-(10) and section III.
Numerical averages of the valence exponents follow the authors' standalone
gCP 2.3.2 (setzet). See docs/M6_COMPOSITE_3C.md for the two conventions.
"""
from functools import lru_cache
from math import factorial, sqrt

import numpy as np

# H, He use the s exponent. The main groups average s and p. For Sc-Zn
# keep the sum of all three exponents until division by three.
_REFERENCE = np.r_[
    0., 1.2, 1.6469, .59195, .96795, 1.33375, 1.66575, 1.98730, 2.14380,
    2.48330, 2.81165, .74115, 1.03720, 1.34015, 1.59585, 1.83075, 1.95415,
    2.18965, 2.41485, .81380, 1.07205,
    np.array([4.7039, 4.9959, 5.1326, 5.3363, 5.7610, 6.1116, 6.2674,
              6.3143, 6.5270, 5.0703])/3,
    1.78740, 2.01910, 2.21825, 2.31140, 2.50875, 2.69580,
]
# s-dftd3 up to 1.7.0 counts d twice instead of p and d, and uses only
# s for Ga-Kr. These numbers only divide out that library's overlap.
_LEGACY = np.r_[
    _REFERENCE[:21],
    np.array([6.1552, 6.6294, 6.9188, 7.3354, 7.9177, 8.4539, 8.7696,
              8.9566, 9.3705, 5.8732])/3,
    2.06750, 2.27020, 2.45460, 2.56800, 2.75230, 2.92990,
]
_ETA = {'HF-3c': 1.1526, 'PBEh-3c': 1.32492, 'B3LYP-3c': 1.2371, 'HSE-3c': 1.40858}


def equivalent(z):
    """Homologue used for the overlap, including the lanthanide fallback."""
    if z < 37:
        return z
    if z < 55:
        return z - 18
    if z < 58:
        return z - 36
    if z < 72:
        return 21
    return z - 50


def _n(z):
    return 1 if z <= 2 else 2 if z <= 10 else 3


@lru_cache(maxsize=1)
def _quad():
    t, wt = np.polynomial.laguerre.laggauss(4)
    u, wu = np.polynomial.legendre.leggauss(48)
    return t[:, None], (1 + u)/2, wt[:, None]*wu


def overlap(r, n, m, a, b):
    """Return S and d log S / dR of two normalized ns Slater functions.

    Prolate coordinates t=(a+b)(r1+r2-R)/2, u=(r1-r2)/R give
    r1=t/(a+b)+R(1+u)/2, r2=t/(a+b)+R(1-u)/2. After extracting exp(-t)
    the integrand is a polynomial in t of degree n+m <= 6. Four radial
    points integrate it exactly. Differentiate at fixed t,u.
    """
    t, v, w = _quad()
    r = np.asarray(r, dtype=float)[..., None, None]
    x = t/(a+b) + r*v
    y = t/(a+b) + r*(1-v)
    decay = a*v + b*(1-v)
    f = w * np.exp(-r*decay) * x**n * y**m
    total = f.sum(axis=(-2, -1))
    slope = (f * (n*v/x + m*(1-v)/y - decay)).sum(axis=(-2, -1))
    norm = sqrt((2*a)**(2*n+1)*(2*b)**(2*m+1) / (factorial(2*n)*factorial(2*m)))
    return total*norm/(2*(a+b)), slope/total


def library_exponent(z, ratio):
    """Identify the linked library's convention from a He pair at 3 and 5 bohr.

    Remove the distance prefactor of Eq. (7). The unknown missing-energy
    and virtual-orbital factors cancel. A fixed library needs no correction.
    """
    r = np.array([3., 5.])
    eta = _ETA['HF-3c']
    for convention in (_REFERENCE, _LEGACY):
        s, _ = overlap(r, 3, 1, eta*convention[z], eta*_REFERENCE[2])
        model = sqrt(s[0]/s[1]) * np.exp(-1.1549*(5**1.1763-3**1.1763))
        if abs(ratio/model - 1) < 2e-6:
            return convention[z]
    raise RuntimeError(f'unrecognized s-dftd3 gCP overlap for effective atomic number {z}')


def _equal_log_derivative(r, n, m, a, b, s):
    """Derivative from equal decay constants but the original normalization."""
    p = (a+b)/2
    eq, grad = overlap(r, n, m, p, p)
    return (a/p)**(n+.5)*(b/p)**(m+.5) * eq*grad/s


def legacy_slope(dlog):
    """Classify a Si-C derivative at three bohr without relying on a version tag."""
    a, b = _ETA['HF-3c']*_REFERENCE[[14, 6]]
    s, exact = overlap(3., 3, 2, a, b)
    # d log(E)/dR = -alpha beta R**(beta-1) - (d log S/dR)/2.
    ds = -2*(dlog + 1.1549*1.1763*3**.1763)
    if abs(ds-exact) < 1e-6:
        return False
    if abs(ds-_equal_log_derivative(3., 3, 2, a, b, s)) < 1e-6:
        return True
    raise RuntimeError('unrecognized s-dftd3 gCP overlap derivative')


def scale(method, zi, zj, ai, aj, r, equal_slope=False):
    """Energy and slope factors for the Slater overlap and radial exponential.

    HSE-3c in Brandenburg et al. Table S1 shares the PBEh-3c atomic
    factors and short-distance damping. Use the latter library level as
    the baseline and replace both radial terms. See M6_HSE_3C.md.
    """
    n, m, eta = _n(zi), _n(zj), _ETA[method]
    source = _ETA['PBEh-3c'] if method == 'HSE-3c' else eta
    s0, d0 = overlap(r, n, m, source*ai, source*aj)
    s1, d1 = overlap(r, n, m, eta*_REFERENCE[zi], eta*_REFERENCE[zj])
    if equal_slope:
        d0 = _equal_log_derivative(r, n, m, source*ai, source*aj, s0)
    factor = np.sqrt(s0/s1)
    dlog = (d0-d1)/2
    if method == 'HSE-3c':
        prev = .27649*r**1.956
        target = .29083*r**1.95260
        factor *= np.exp(prev-target)
        dlog += (1.956*prev-1.95260*target)/r
    return factor, factor*dlog
