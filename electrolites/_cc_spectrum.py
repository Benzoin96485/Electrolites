"""Symmetry and frequency integration for real, time-even dipole operators."""
from numbers import Real, Integral

import numpy as np


def _frequencies(freq):
    z = np.atleast_1d(np.asarray(freq))
    if z.ndim != 1 or not len(z) or z.dtype.kind not in 'ifuc' or not np.isfinite(z).all():
        raise ValueError('expected a frequency or a one-dimensional list of finite frequencies')
    return list(map(complex, z))


def response(freq, solve, **details):
    """Compute distinct shifts in one quadrant and restore the input order."""
    freqs = _frequencies(freq)
    out, cache = [], {}
    for z in freqs:
        w = complex(abs(z.real), abs(z.imag))
        if w not in cache:
            cache[w] = solve(w)
        a = cache[w][0]
        out.append(a.conj() if (z.real < 0) != (z.imag < 0) else a)
    alpha = np.array(out)
    if not any(w.real and w.imag for w in freqs):
        alpha = alpha.real
    single = np.ndim(freq) == 0
    if single:
        alpha = alpha[0]
    return dict(alpha=alpha, isotropic=alpha.trace(axis1=-1, axis2=-2)/3,
                residual=max(r for _, r in cache.values()),
                frequency=freq if single else np.array(freq), **details)


def c6(a, b=None, *, npoints=16, scale=.4):
    """Isotropic Casimir-Polder integral for two electric response objects, in atomic units."""
    if isinstance(npoints, bool) or not isinstance(npoints, Integral) or npoints < 2:
        raise ValueError('npoints must be at least two')
    if not isinstance(scale, Real) or isinstance(scale, bool) or not 0 < scale < np.inf:
        raise ValueError('scale must be positive and finite')
    x, w = np.polynomial.legendre.leggauss(npoints)
    freq = 1j*scale*(1+x)/(1-x)
    u = a.polarizability(freq)['isotropic']
    v = u if b is None or b is a else b.polarizability(freq)['isotropic']
    return float(3/np.pi*np.dot(2*scale*w/(1-x)**2, u*v))
