"""Two-center Slater overlaps in the local diatomic frame.

Both atoms use the same positive axis A -> B. The angular functions are
normalized real spherical harmonics, with p_sigma positive along the axis.
All radii are in bohr and exponents in inverse bohr.
"""
from functools import lru_cache
from math import exp, factorial, sqrt

import numpy as np
from numpy.polynomial import Legendre, Polynomial
from scipy.signal import convolve2d


def _moments(a, b, n):
    """Integrals of powers of xi in [1,infinity) and eta in [-1,1].

    Factor exp(-a + |b|) out of the product, eliminating both overflow
    and the large cancellation in the eta recurrence around b=0.
    """
    x = np.empty(n)
    x[0] = 1/a
    for k in range(1, n):
        x[k] = (1+k*x[k-1])/a
    t = abs(b)
    y = np.zeros(n)
    if t < 12:
        k = np.arange(n)
        c = 2*exp(-t)
        for j in range(96):
            y[j % 2::2] += c/(k[j % 2::2]+j+1)
            c *= -b/(j+1)
            if abs(c) < 1e-18 and j > 0:
                break
    else:
        lo, hi = exp(b-t), exp(-b-t)
        y[0] = (lo-hi)/b
        for k in range(1, n):
            y[k] = (k*y[k-1]+(-1)**k*lo-hi)/b
    return x, y, exp(t-a)


def _center(n, ang, m, sign):
    # Local polar coordinate cos(theta) = (xi*eta +/- 1)/(xi +/- eta).
    # Remove (sin theta)^m until the two centers are combined. One power
    # of xi +/- eta per center comes from the volume Jacobian.
    poly = np.zeros((n-m+1, n-m+1))
    legendre = Legendre.basis(ang).deriv(m).convert(kind=Polynomial)
    for k, value in enumerate(legendre.coef):
        if not value:
            continue
        term = np.array([[value]])
        for _ in range(k):
            term = convolve2d(term, [[sign, 0], [0, 1]])
        for _ in range(n-m-k):
            term = convolve2d(term, [[0, sign], [1, 0]])
        poly += term
    norm = (2*ang+1)*factorial(ang-m)/(factorial(ang+m)*factorial(2*n))
    return sqrt(norm)*poly


@lru_cache(maxsize=512)
def _polynomial(na, nb, la, lb, m):
    # Integrating phi cancels the extra factor of two in the real-harmonic
    # normalization when m > 0. The transverse numerator is
    # ((xi^2 - 1) (1 - eta^2))^m.
    poly = .5*convolve2d(_center(na, la, m, 1), _center(nb, lb, m, -1))
    for _ in range(m):
        poly = convolve2d(poly, [[-1, 0, 1], [0, 0, 0], [1, 0, -1]])
    return poly


def sto_overlap(na, nb, za, zb, la, lb, pi, r):
    """Return (overlap, d overlap / d r) for normalized primitive STOs.

    pi is the common absolute magnetic quantum number 0, 1, 2 or 3 for
    sigma, pi, delta or phi. False/True can be used for s,p shells.
    Each principal quantum number n must exceed its angular momentum.
    """
    if not (0 <= pi <= min(la, lb) and la < na and lb < nb and
            0 <= la <= 3 and 0 <= lb <= 3 and
            all(isinstance(i, (int, np.integer)) for i in (na, nb, la, lb, pi))):
        raise ValueError('STO: need n > l and 0 <= m <= l <= 3 on both centers')
    if not all(0 < x < np.inf for x in (za, zb, r)):
        raise ValueError('STO: expected finite positive exponents and distance')
    power = na+nb+1
    a, b = .5*(za+zb)*r, .5*(za-zb)*r
    x, y, damping = _moments(a, b, power+1)
    scale = (2*za)**(na+.5)*(2*zb)**(nb+.5)*(.5*r)**power*damping
    poly = _polynomial(na, nb, la, lb, pi)
    value = x[:-1] @ poly @ y[:-1]
    deriv = power*value - a*(x[1:] @ poly @ y[:-1]) - b*(x[:-1] @ poly @ y[1:])
    return scale*value, scale*deriv/r


def overlap_sp(na, nb, za, zb, r):
    """Return 4x4 S and dS/dr in s, sigma, pi_1, pi_2 ordering.

    Both za and zb contain (zeta_s, zeta_p). Use a zero exponent to
    omit a shell, leaving the corresponding rows or columns zero.
    """
    if len(za) != 2 or len(zb) != 2:
        raise ValueError('STO: expected two (s, p) exponent pairs')
    s = np.zeros((4, 4))
    ds = np.zeros_like(s)
    for i, ea in enumerate(za):
        for j, eb in enumerate(zb):
            if ea and eb:
                s[i, j], ds[i, j] = sto_overlap(na, nb, ea, eb, i, j, False, r)
                if i and j:
                    x, dx = sto_overlap(na, nb, ea, eb, i, j, True, r)
                    s[2, 2] = s[3, 3] = x
                    ds[2, 2] = ds[3, 3] = dx
    return s, ds
