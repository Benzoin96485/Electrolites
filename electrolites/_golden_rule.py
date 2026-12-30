"""Thermal vibrational sums with coordinate or derivative insertions."""
import numpy as np
from scipy.optimize import brentq

from . import _vibronic as vib

_PANEL_LIMIT = 65536
_FAILURE = f'nonradiative quadrature failed to converge within {16*_PANEL_LIMIT} points'


def _estimate(integral, old, magnitude, xp):
    """Apply the same relative criterion and cancellation floor to both backends."""
    change = abs(integral-old)
    floor = 1.e-13*magnitude
    if bool(xp.all((change <= 1.e-9*abs(integral)+floor) & (integral >= -floor))):
        return xp.maximum(integral, 0.), xp.maximum(floor, change)
    return None


def _shift(freq, k, gap, sigma, q):
    """Translate a Gaussian Fourier contour through its real saddle.

    A real-axis integral can lose the entire Franck-Condon tail to
    cancellation. The parallel-mode integrand is entire. Cap the shift
    to keep the excitation and de-excitation factors representable.
    """
    s = .5*k**2*freq/(1-q)

    def slope(h):
        return sigma**2*h-gap + s @ (np.exp(h*freq)-q*np.exp(-h*freq))

    cap = 60./freq.max()
    if slope(-cap) >= 0:
        return -cap
    if slope(cap) <= 0:
        return cap
    return brentq(slope, -cap, cap)


def _parallel(t, freq, q, k, constant, linear, momentum, exponent):
    z = np.exp(1j*np.outer(t, freq))
    w = q/z
    vacuum = np.exp(exponent + (z+w-1-q) @ (.5*k**2/(1-q)))
    if linear is None:
        return vacuum[:, None]*abs(constant)**2
    if momentum:
        mean = (z+w-1-q)*(.5*k/(1-q))
    else:
        mean = (1+(z-w)/(1-q))*(.5*k)
    cov = .5*(z+w)/(1-q)
    # The bra conjugates the electronic coefficients, not the time phase.
    product = (constant+mean @ linear)*(constant.conj()+mean @ linear.conj())
    return vacuum[:, None]*(product+cov @ abs(linear)**2)


def _mixed(t, final, initial, q, overlap, constant, linear, momentum, exponent):
    a2, cross, d2, a, b, log_c2 = overlap
    matrix = np.block([[a2, cross], [cross.T, d2]])
    bias = np.r_[a, b]
    z = np.exp(1j*np.outer(t, np.r_[final, -initial]))
    z[:, len(final):] *= q
    vacuum, mean, minus = vib.gaussian(z, matrix, bias, log_c2+np.log1p(-q).sum())
    vacuum *= np.exp(exponent)
    if linear is None:
        return vacuum[:, None]*abs(constant)**2
    # Acting on the final-state bra gives (u + d/du)/sqrt(2) for x,
    # (u - d/du)/sqrt(2) for d/dx after integration by parts.
    sign = -1. if momentum else 1.
    offset = constant + sign*(a @ linear)/np.sqrt(2.)
    coeff = np.vstack((np.eye(len(a))+sign*a2, sign*cross.T)) @ linear/np.sqrt(2.)
    plus = np.linalg.inv(np.eye(len(bias)) + z[:, :, None]*matrix)
    cov = .5*(minus+plus)*z[:, None, :]
    connected = np.einsum('tia,ia->ta', cov @ coeff, coeff.conj())
    product = (offset+mean @ coeff)*(offset.conj()+mean @ coeff.conj())
    return vacuum[:, None]*(product+connected)


def integrate(modes, gap, kt, gamma, sigma, constant, linear=None, *, momentum=False, backend='cpu'):
    """Return one broadened |matrix element|² sum per column and error estimates."""
    final, initial, k, overlap = modes
    q = np.exp(-initial/kt) if kt else np.zeros_like(initial)
    if np.any(q == 1.):
        raise ValueError('temperature too high for the supplied frequencies')
    stop = 84/(gamma + np.hypot(gamma, np.sqrt(84.)*sigma))
    span = abs(gap)+(3+.5*k @ k)*max(final.max(), initial.max())+gamma+sigma
    panels = np.maximum(4., np.ceil(stop*span/16))
    if not np.all(panels <= _PANEL_LIMIT):
        raise RuntimeError(_FAILURE)
    translate = overlap is None and not gamma
    if backend == 'gpu':
        from . import _golden_rule_gpu as gpu
        gaps = np.broadcast_to(gap, (len(constant),))
        shifts = np.zeros_like(gaps, dtype=float)
        if translate:
            unique, index = np.unique(gaps, return_inverse=True)
            shifts = np.array([_shift(final, k, x, sigma, q) for x in unique])[index]
        return gpu.integrate(modes, gaps, q, gamma, sigma, constant, linear, momentum, shifts,
                             stop, np.broadcast_to(panels, gaps.shape))
    shift = _shift(final, k, gap, sigma, q) if translate else 0.
    panels = int(panels)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    n = len(k)
    block = max(1, 262144//n if overlap is None else 65536//(n*n))
    old = None
    while panels <= _PANEL_LIMIT:
        width = stop/panels
        t = (width*(np.arange(panels)[:, None]+.5*(1+nodes))).ravel()-1j*shift
        exponent = -(gamma+1j*gap)*t-.5*(sigma*t)**2
        integrand = np.empty((len(t), len(constant)))
        for start in range(0, len(t), block):
            sl = slice(start, start+block)
            args = constant, linear, momentum, exponent[sl]
            if overlap is None:
                corr = _parallel(t[sl], final, q, k, *args)
            else:
                corr = _mixed(t[sl], final, initial, q, overlap, *args)
            integrand[sl] = corr.real
        values = integrand*(width/(2*np.pi)*np.tile(weights, panels))[:, None]
        integral = values.sum(axis=0)
        if old is not None:
            estimate = _estimate(integral, old, abs(values).sum(axis=0), np)
            if estimate is not None:
                return (*estimate, len(t))
        old = integral
        panels *= 2
    raise RuntimeError(_FAILURE)
