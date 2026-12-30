"""Integrate normalized Voigt profiles over arbitrary intervals.

The point profiles are shared with the other spectral modules. Here the
convolution is integrated over the bin before Gaussian quadrature, with
a contour displacement for poles close to the real axis. The formulas
and independent controls are in M3_ROTOR_PROFILE.md.
"""
import numpy as np

_SQRT_PI = np.sqrt(np.pi)
_SQRT_TWO = np.sqrt(2.)


def _gaussian(xp, a, b, width):
    """Integral of exp(-x**2)/sqrt(pi) with an accurate narrow-bin limit."""
    if xp is np:
        from scipy.special import erf, erfc
    else:
        from cupyx.scipy.special import erf, erfc
    # Reflect negative tails to avoid subtracting two values near one.
    l, r = xp.where(b <= 0., -b, a), xp.where(b <= 0., -a, b)
    p = .5*xp.where(l < 0., erf(r)-erf(l), erfc(l)-erfc(r))
    mid = .5*(a+b)
    small = width*(1.+abs(mid)) < 1.e-3
    m = xp.where(small, mid, 0.)
    d = xp.where(small, width, 0.)
    series = d/_SQRT_PI*xp.exp(-m*m)*(1.+(2.*m*m-1.)*d*d/12.)
    return xp.where(small, series, p)


def _lorentzian(xp, left, right, width, gamma):
    """Stable arctangent difference, including wide bins across the pole."""
    scale = xp.maximum(xp.maximum(abs(left), abs(right)), gamma)
    g = gamma/scale
    return xp.arctan2((width/scale)*g, g*g+(left/scale)*(right/scale))/np.pi


def _rule(xp):
    # The same real and displaced trapezoidal contours used for the
    # Faddeeva function in _golden_rule_gpu, integrated over the bin here.
    t = np.arange(-64., 65.)/8.
    w = np.exp(-t*t)/(8.*_SQRT_PI)
    return tuple(map(xp.asarray, (t, w, np.e*w*np.cos(2.*t)/np.pi,
                                 np.e*w*np.sin(2.*t)/np.pi)))


def _voigt(xp, left, right, width, sigma, gamma, rule):
    """One positive pair of widths and an array of intervals."""
    nodes, w, cosine, sine = rule
    scale = _SQRT_TWO*sigma
    if gamma >= scale:
        shift = scale*nodes
        p = _lorentzian(xp, left[:, None]-shift, right[:, None]-shift,
                         width[:, None], gamma)
        return xp.sum(p*w, axis=1)
    # Subtract the Gaussian *before* moving the convolution contour.
    # The correction retains a factor gamma/sigma even in distant wings.
    normal = _gaussian(xp, left/scale, right/scale, width/scale)
    # Scale each endpoint before forming products. In very cold gases
    # even modest wavenumber intervals may be many Doppler widths wide.
    u, v = xp.maximum(abs(left), scale), xp.maximum(abs(right), scale)
    a, b = (scale/u)[:, None], (scale/v)[:, None]
    ah, bh = ((scale+gamma)/u)[:, None], ((scale+gamma)/v)[:, None]
    x, y = (left/u)[:, None]-a*nodes, (right/v)[:, None]-b*nodes
    p, q, r = x*y-a*bh, x*b+ah*y, x*bh+a*y
    # (p+i*r)/(p+i*q) is close to 1 for narrow bins or narrow
    # Lorentzians. Use q-r = g*d explicitly in both parts of log.
    delta = ((gamma/xp.minimum(u, v))*(width/xp.maximum(u, v)))[:, None]
    phase = xp.arctan2(delta*p, p*p+q*r)
    logmod = .5*xp.log1p(-delta*(q+r)/(p*p+q*q))
    return normal+xp.sum(cosine*phase-sine*logmod, axis=1)


def probabilities(xp, left, right, widths, sigma, gamma, rule):
    """Area in each pair of edges relative to the centre of a single line."""
    if not sigma:
        if not gamma:
            # Distributional limit of any centred, symmetric narrow profile.
            return .5*(xp.sign(right)-xp.sign(left))
        return _lorentzian(xp, left, right, widths, gamma)
    if not gamma:
        scale = _SQRT_TWO*sigma
        return _gaussian(xp, left/scale, right/scale, widths/scale)
    return _voigt(xp, left, right, widths, sigma, gamma, rule)
