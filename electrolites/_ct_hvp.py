"""Analytic Hessian-vector products of the full-range complex translation.

The differentiated variables are density, |grad density|^2 and the
unordered on-top pair density. The caller supplies their change due to
a CI density displacement. All algebra is local to each quadrature point.
"""
from dataclasses import dataclass

import numpy as np

from ._ct_partials import _BETA, _GAMMA, _KAPPA
from ._population import array_module
from .ct_mcpdft import _lda_c


@dataclass(slots=True)
class _Jet:
    """Value, directional variation, gradient and its variation."""
    x: object
    dx: object
    p: object
    dp: object

    __array_priority__ = 1000

    def __add__(self, b):
        if isinstance(b, _Jet):
            return _Jet(self.x+b.x, self.dx+b.dx, self.p+b.p, self.dp+b.dp)
        return _Jet(self.x+b, self.dx, self.p, self.dp)

    __radd__ = __add__

    def __sub__(self, b):
        return self + (-b)

    def __rsub__(self, b):
        return (-self) + b

    def __neg__(self):
        return _Jet(-self.x, -self.dx, -self.p, -self.dp)

    def __mul__(self, b):
        if isinstance(b, _Jet):
            return _Jet(self.x*b.x, self.dx*b.x + self.x*b.dx, self.p*b.x + self.x*b.p,
                        self.dp*b.x + self.p*b.dx + self.dx*b.p + self.x*b.dp)
        return _Jet(self.x*b, self.dx*b, self.p*b, self.dp*b)

    __rmul__ = __mul__

    def unary(self, value, first, second):
        return _Jet(value, first*self.dx, first*self.p, first*self.dp+(second*self.dx)*self.p)

    def __pow__(self, exponent):
        if exponent == 2:
            return self*self
        if exponent == 3:
            return self*self*self
        value = self.x**exponent
        first = exponent*value/self.x
        return self.unary(value, first, (exponent-1)*first/self.x)

    def __truediv__(self, b):
        return self * (b**-1 if isinstance(b, _Jet) else 1./b)

    def __rtruediv__(self, b):
        return (self**-1)*b

    def sqrt(self):
        return self**.5

    def log1p(self):
        first = 1./(1.+self.x)
        return self.unary(array_module(self.x).log1p(self.x), first, -first**2)

    def log(self):
        first = 1./self.x
        return self.unary(array_module(self.x).log(self.x), first, -first**2)

    def arctan(self):
        first = 1./(1.+self.x**2)
        return self.unary(array_module(self.x).arctan(self.x), first, -2*self.x*first**2)

    def where(self, mask, other):
        xp = array_module(self.x)
        if not isinstance(other, _Jet):
            other = _Jet(other, 0., 0., 0.)
        return _Jet(xp.where(mask, self.x, other.x), xp.where(mask, self.dx, other.dx),
                    xp.where(mask, self.p, other.p), xp.where(mask, self.dp, other.dp))


def _powers(r, polar):
    """Real symmetric powers and stable first and second R derivatives."""
    if polar:
        # The fully spin-polarized block has no beta electrons. Pi and
        # all its variations vanish identically, including for GGA.
        return 2**(1/3), 2**(-1/3)
    xp = array_module(r.x)
    z = xp.sqrt((1.-r.x).astype(complex))
    p = (1.+z)**(2/3)
    q = (r.x/(1.+z))**(2/3)
    phi = .5*(p+q).real
    mean = .5*(p*p+q*q).real
    tau = r.x**(1/3)
    d = 1./(2*phi+tau)
    dm = -(2/3)*d
    dp = d/(3*tau)
    # d'/d follows from d = 1/(p+q+tau). No division by zeta.
    ratio = -d*(2*dp + 1./(3*tau**2))
    return (r.unary(mean, dm, dm*ratio),
            r.unary(phi, dp, dp*(ratio - 1./(3*r.x))))


def _correlation(n, sigma, kf, phi, eps):
    """Stable PBE logarithm, including negative ell for complex spins."""
    xp = array_module(n.x)
    g = _GAMMA*phi**3
    t = _BETA*np.pi*sigma / (16*_GAMMA*phi**2*kf*n**2)
    arg = -eps/g
    # As in the first partials, use the asymptote exp(-arg) < 1e-130.
    u = arg.where(arg.x < 300., 300.)
    e = xp.exp(u.x)
    ell = u.unary(xp.expm1(u.x), e, e)
    scale = xp.maximum(abs(ell.x), t.x)
    if bool((scale == 0.).any()):
        raise ValueError('indeterminate PBE correlation kernel at zero gradient and correlation')
    # Common scaling cancels from the homogeneous quotient, including
    # its derivatives. Treat the scale as a fixed numerical constant.
    x, y = ell/scale, t/scale
    den = x*x+x*y+y*y
    pos = ell.x >= 0.
    f = t*x*(x+y)/den
    other = u.unary(e, e, e) - ell*x*x/den
    log = f.where(pos, 0.).log1p() + other.where(~pos, 1.).log()
    return n*(eps+g*log)


def kernel(values, variations, xc, sx=1., sc=1., *, polar=False):
    """Energy, variation, (rho,sigma,Pi) potential and potential variation."""
    if xc not in ('LDA', 'PBE'):
        raise ValueError('expected LDA or PBE')
    xp = array_module(values[0])
    if polar:
        if bool(((values[2] != 0.) | (variations[2] != 0.)).any()):
            raise ValueError('nonzero on-top pair density in a fully polarized block')
    elif bool((values[2] <= 0.).any()):
        raise ValueError('the CI-ct kernel requires positive on-top density at sampled points')
    basis = xp.eye(3)
    n, sigma, pi = [_Jet(x, dx, basis[i, :, None], 0.) for i, (x, dx)
                    in enumerate(zip(values, variations))]
    r = 0. if polar else 4*pi/n**2
    mean, phi = _powers(r, polar)
    rs = (3./(4*np.pi*n))**(1/3)
    ax = -.75*(3/np.pi)**(1/3)*n**(4/3)
    f = (mean-1.)/(2**(1/3)-1.)
    eps = _lda_c(rs, 1.-r, f, 'VWN5' if xc == 'LDA' else 'PW92mod', ops=_Jet)
    if xc == 'LDA':
        ex, ec = ax*mean, n*eps
    else:
        kf = (3*np.pi**2*n)**(1/3)
        x = (_BETA*np.pi**2/(12*_KAPPA))*sigma/(kf*n)**2
        if polar:
            h = mean/(2*phi+x)
        else:
            # p+q=2 phi, pq=R^(2/3), (p^2+q^2)/2=mean for the
            # two (1+-zeta)^(2/3) powers. Sum the rational functions
            # first to remove the apparent singularity at R=1.
            product = r**(2/3)
            h = (product*phi + x*mean)/(product + 2*phi*x + x*x)
            # At tiny R and sigma this quotient differentiates a ratio
            # of two small quantities. Use separate real spin channels
            # there, with 1-zeta evaluated as R/(1+zeta).
            mask = r.x < .5
            small = r.where(mask, .25)
            yp = 1. + (1.-small)**.5
            p, q = yp**(2/3), (small/yp)**(2/3)
            direct = .5*(p*p/(p+x) + q*q/(q+x))
            h = direct.where(mask, h)
        ex = ax*(mean+_KAPPA*x*h)
        ec = _correlation(n, sigma, kf, phi, eps)
    result = sx*ex+sc*ec
    if not bool(xp.isfinite(result.dp).all()):
        raise ValueError('nonfinite CI-ct on-top Hessian response')
    return result.x, result.dx, result.p, result.dp
