"""Closed-form partials of the full-range complex translation in ct_mcpdft.

Arguments are rho, sigma = |grad rho|^2 and R = 4 Pi/rho^2. In particular
the density partial here holds R fixed. For the on-top derivative use
dR = 4 dPi/rho^2 - 2 R drho/rho. The array backend is NumPy or CuPy.
"""
import numpy as np

from electrolites._population import array_module
from electrolites.ct_mcpdft import _FZ20, _g_pw92, _g_vwn

_BETA = .06672455060314922
_GAMMA = (1. - np.log(2.)) / np.pi**2
_KAPPA = .804


def _vwn(rs, a, x0, b, c):
    """VWN and its derivative with respect to r_s."""
    x = array_module(rs).sqrt(rs)
    d = a * (c / rs - x0 * b / (x * (x - x0))) / (rs + b*x + c)
    return _g_vwn(rs, a, x0, b, c), d


def _pw(rs, a, a1, b1, b2, b3, b4):
    """Modified PW92 parameters as in PBE."""
    x = array_module(rs).sqrt(rs)
    q = 2*a*x * (b1 + x*(b2 + x*(b3 + x*b4)))
    dq = a * (b1/x + 2*b2 + 3*b3*x + 4*b4*rs)
    e = _g_pw92(rs, a, a1, b1, b2, b3, b4)
    return e, a1 * e / (1 + a1*rs) + 2*a*(1 + a1*rs) * dq / (q*(q+1))


def _uniform(rs, z2, f, df, pbe):
    """Return the correlation per electron and its r_s and R derivatives."""
    if pbe:
        e, de = _pw(rs, .0310907, .21370, 7.5957, 3.5876, 1.6382, .49294)
        p, dp = _pw(rs, .01554535, .20548, 14.1189, 6.1977, 3.3662, .62517)
        a, da = _pw(rs, .0168869, .11125, 10.357, 3.6231, .88026, .49671)
        a, da = -a, -da
    else:
        e, de = _vwn(rs, .0310907, -.10498, 3.72744, 12.9352)
        p, dp = _vwn(rs, .01554535, -.325, 7.06042, 18.0578)
        a, da = _vwn(rs, -1/(6*np.pi**2), -.0047584, 1.13107, 13.0045)
    z4 = z2*z2
    term = a * (1 - z4) / _FZ20 + (p - e) * z4
    drs = de + f * (da * (1 - z4) / _FZ20 + (dp - de) * z4)
    dr = df * term - 2*z2*f * (p - e - a / _FZ20)
    return e + f*term, drs, dr


def _pbe_c(n, sigma, kf, phi, dphi, eps, eps_n, eps_r):
    """PBE correlation and derivatives. eps_n is n times the partial.

    Form the enhancement through ell = exp(-eps/g)-1, t = beta*t_red^2/gamma
    and F = t*ell*(ell+t)/(ell^2+ell*t+t^2). This avoids the pole at eps=0
    from evaluating the conventional coefficient A = beta/gamma/ell.
    """
    xp = array_module(n)
    g = _GAMMA * phi**3
    w = _BETA * np.pi / (16 * _GAMMA * phi**2 * kf * n**2)
    t = w * sigma
    arg = -eps/g
    # At this point exp(-arg) is below 1e-130. Work in the t/ell -> 0
    # limit without forming an infinite ell or its powers.
    ell = xp.expm1(xp.minimum(arg, 300.))
    scale = xp.maximum(abs(ell), t)
    scale = xp.where(scale > 0., scale, 1.)
    x, y = ell/scale, t/scale
    den = x*x + x*y + y*y
    den = xp.where(den > 0., den, 1.)
    f = t * x * (x+y) / den
    dl = y**3 * (2*x+y) / den**2
    dt = x**3 * (x+2*y) / den**2
    # For ell<0 the expression 1+F = exp(arg) - ell^3/den_unscaled
    # avoids cancellation in a strongly imaginary spin region.
    ex = xp.exp(xp.minimum(arg, 300.))
    pos = ell >= 0.
    plus = xp.where(pos, 1. + f, ex - ell*x*x/den)
    log = xp.where(pos, xp.log1p(xp.where(pos, f, 0.)), xp.log(plus))
    dl *= ex / plus
    dt *= g / plus
    val = eps + g*log
    vn = val + (1 - dl)*eps_n - (7/3)*t*dt
    vs = n*w*dt
    vr = n * ((1 - dl)*eps_r + (3*g*(log-arg*dl) - 2*t*dt) * dphi/phi)
    return n*val, vn, vs, vr


def partials(n, sigma, ratio, functional):
    """Return (e, de/dn, de/dsigma, de/dR) for exchange and correlation.

    At R=0 the PBE spin scaling has an infinite one-sided derivative.
    This routine returns zero for the R partial of correlation *at that
    point only*. The spatial and CI derivative of a vanishing on-top
    probability is zero, including the derivative of its 2/3 power.
    No nonzero small ratio is regularized.
    """
    xp = array_module(n)
    pbe = functional == 'PBE'
    if not pbe and functional != 'LDA':
        raise ValueError('expected LDA or PBE')
    z2 = 1. - ratio
    z = xp.sqrt(z2.astype(complex))
    # Principal cube roots. Use y+ y- = R to avoid 1-z cancellation.
    a = (1.+z)**(1/3)
    b = (ratio/(1.+z))**(1/3)
    p, q = a*a, b*b
    # (a-b)/(2 zeta), regular including zeta=0 by the cubic identity.
    dc = 1. / (p + a*b + q)
    mean = .5 * (p*p + q*q).real
    dr = -(2/3) * dc.real
    rs = (3. / (4*np.pi*n))**(1/3)
    ax = -.75 * (3/np.pi)**(1/3) * n**(4/3)
    norm = 2**(1/3)-1.
    eps, eps_rs, eps_r = _uniform(rs, z2, (mean-1.)/norm, dr/norm, pbe)
    eps_n = -rs/3 * eps_rs
    if not pbe:
        return ((ax*mean, (4/3)*ax*mean/n, None, ax*dr),
                (n*eps, eps+eps_n, None, n*eps_r))

    kf = (3*np.pi**2 * n)**(1/3)
    b0 = _BETA * np.pi**2 / (12*_KAPPA * kf**2 * n**2)
    x = b0 * sigma
    # X(y) = y^(4/3) (1 + kappa*x/(y^(2/3)+x)). For its R
    # derivative use the divided difference of X' at y+ and y-.
    u = x / (p+x)
    v = x / xp.where((ratio == 0.) & (x == 0.), 1., q+x)
    dt = -v * (a+b) * dc / (p+x)
    diff = dc*v*(1+v) + a*dt*(1+u+v)
    fx = mean + .5*_KAPPA*(p*p*u + q*q*v).real
    fr = dr - (_KAPPA/3) * diff.real
    fs = .5*_KAPPA*(p*(1-u)**2 + q*(1-v)**2).real
    ex = ax*fx, ax/n*((4/3)*fx - (8/3)*x*fs), ax*b0*fs, ax*fr
    phi = .5*(p+q).real
    dphi = dc.real / (3*xp.where(ratio > 0., ratio, 1.)**(1/3))
    ec = _pbe_c(n, sigma, kf, phi, dphi, eps, eps_n, eps_r)
    return ex, (*ec[:3], xp.where(ratio > 0., ec[3], 0.))
