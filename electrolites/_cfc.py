"""COSMO Fine Cavity level set for DROP.

The atom and pair terms are those of MOIST v1.2.1-alpha. The exponential
scale is common to the whole sum and cancels from its logarithmic
derivatives. Pair work is quadratic, but only one row of pairs is kept.
"""
from collections.abc import Mapping
from numbers import Real

import numpy as np


_DEFAULTS = dict(a1=-15., a2=-9., c=5.)


def options(method, params, blend, scheme, prune):
    """Canonicalize CFC settings once, also for scanners and pressure copies."""
    method = method.upper()
    if method not in ('CFC', 'CFC-DROP'):
        if params is not None:
            raise ValueError('cfc parameters require a CFC-DROP surface')
        return method, None, scheme, prune
    if blend is not None:
        raise ValueError('the SvdW blend is unavailable on CFC-DROP')
    if scheme is None:
        scheme = 'ORCA7'
    if prune is None and scheme == 'ORCA7':
        prune = 2
    return 'CFC-DROP', _parameters({} if params is None else params), scheme, prune


def _parameters(params):
    if isinstance(params, Mapping):
        if set(params)-_DEFAULTS.keys():
            raise ValueError('CFC parameters are a1, a2 and c')
        params = tuple(params.get(k, v) for k, v in _DEFAULTS.items())
    if (not isinstance(params, (list, tuple)) or len(params) != 3
            or any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x)
                   for x in params) or params[0] >= 0. or params[1] >= 0. or params[2] <= 0.):
        raise ValueError('CFC needs finite parameters a1 < 0, a2 < 0 and c > 0')
    return tuple(map(float, params))


def _outer(a, b):
    return a[..., :, None]*b[..., None, :]


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _trace(a, b):
    return np.einsum('...ij,...ij->...', a, b)


def _symmetric(a, x):
    return np.einsum('...ij,...j->...i', a+a.swapaxes(-1, -2), x)


def _chain(x, value, first, second):
    """Spatial value, gradient and Hessian of a scalar composition."""
    _, g, h = x
    return (value, first[..., None]*g,
            first[..., None, None]*h+second[..., None, None]*_outer(g, g))


def _product(x, y):
    f, g, h = x
    a, b, c = y
    cross = _outer(g, b)
    return (f*a, f[..., None]*b+a[..., None]*g,
            f[..., None, None]*c+a[..., None, None]*h+cross+cross.swapaxes(-1, -2))


def _reverse_chain(x, weights, first, second, third):
    """Transpose of the spatial chain rule, including Hessian weights."""
    _, g, h = x
    a, b, c = weights
    return (a*first+second*(_dot(b, g)+_trace(c, h))+third*_trace(c, _outer(g, g)),
            first[..., None]*b+second[..., None]*_symmetric(c, g),
            first[..., None, None]*c)


def _reverse_product(x, weights):
    """Derivative with respect to the other factor of a product."""
    f, g, h = x
    a, b, c = weights
    return (a*f+_dot(b, g)+_trace(c, h), f[..., None]*b+_symmetric(c, g),
            f[..., None, None]*c)


class CFC:
    """S = -log(PD), negative inside the molecule. Coordinates in bohr."""

    def __init__(self, centers, radii, a1=-15., a2=-9., c=5.):
        from .drop import checked
        self.centers, self.radii = checked(centers, radii)
        self.a1, self.a2, self.c = _parameters((a1, a2, c))
        if not len(self.radii):
            raise ValueError('CFC needs at least one atom')
        self.depth, self.bulge = 0., self._bulge()

    def _bulge(self):
        """Exterior bound for the seed lattice, including the pair polynomial.

        1 + s_i s_j <= sqrt((1+s_i²)(1+s_j²)). Beyond max(1, -4/a2)
        the resulting single-center factors decrease monotonically.
        """
        n = len(self.radii)
        if n == 1:
            return 0.
        low = max(0., -4./self.a2-1.)
        high = low+1.
        log_pairs = np.log(self.c)+np.log(n*(n-1)/2.)

        def bound(x):
            pair = log_pairs+4.*np.logaddexp(0., 2.*np.log1p(x))+2.*self.a2*x
            return np.logaddexp(np.log(n)+self.a1*x, pair)

        while np.isfinite(high) and bound(high) > 0.:
            high *= 2.
        if not np.isfinite(high):
            raise ValueError('CFC exterior bound exceeds the representable range')
        for _ in range(32):
            mid = .5*(low+high)
            if bound(mid) > 0.:
                low = mid
            else:
                high = mid
        return high*self.radii.max()

    def _blocks(self, n, words):
        from .drop import BLOCK
        step = max(1, BLOCK//(words*len(self.radii)))
        return (slice(i, min(i+step, n)) for i in range(0, n, step))

    def _scale(self, s):
        """Largest atomic or pair exponential argument per point."""
        shift = self.a1*(s.min(axis=1)-1.)
        if s.shape[1] > 1:
            pair = np.partition(s, 1, axis=1)[:, :2].sum(axis=1)
            shift = np.maximum(shift, self.a2*(pair-2.)+np.log(self.c))
        return shift

    def value(self, r):
        out = np.empty(len(r))
        for b in self._blocks(len(r), 10):
            u = (r[b, None]-self.centers)/self.radii[:, None]
            s = np.linalg.norm(u, axis=2)
            shift = self._scale(s)[:, None]
            pd = np.exp(self.a1*(s-1.)-shift).sum(axis=1)
            for j in range(1, len(self.radii)):
                t = 1.-_dot(u[:, :j], u[:, j:j+1])
                x = self.a2*(s[:, :j]+s[:, j:j+1]-2.)+np.log(self.c)-shift
                pd += (t**4*np.exp(x)).sum(axis=1)
            out[b] = -shift[:, 0]-np.log(pd)
        return out

    def _pairs(self, j, d, radial, shift):
        """Pair exponential E and T^4 with their spatial derivatives."""
        inv = 1./(self.radii[:j]*self.radii[j])
        t = (1.-_dot(d[:, :j], d[:, j:j+1])*inv,
             -(d[:, :j]+d[:, j:j+1])*inv[:, None],
             -2.*inv[:, None, None]*np.eye(3))
        x = t[0]
        power = _chain(t, x**4, 4.*x**3, 12.*x**2)
        z = tuple(p[:, :j]+p[:, j:j+1] for p in radial)
        e = np.exp(self.a2*(z[0]-2.)+np.log(self.c)-shift)
        exp = _chain(z, e, self.a2*e, self.a2**2*e)
        return t, power, z, exp

    def _density(self, r):
        d = r[:, None]-self.centers
        rho = np.linalg.norm(d, axis=2)
        if np.any(rho < 1.e-12):
            raise ValueError('CFC derivatives are singular at an atomic center')
        unit = d/rho[..., None]
        proj = np.eye(3)-_outer(unit, unit)
        s = rho/self.radii
        radial = s, unit/self.radii[:, None], proj/(rho*self.radii)[..., None, None]
        shift = self._scale(s)[:, None]
        atom = np.exp(self.a1*(s-1.)-shift)
        pd = [v.sum(axis=1) for v in _chain(radial, atom, self.a1*atom, self.a1**2*atom)]
        for j in range(1, len(self.radii)):
            _, power, _, exp = self._pairs(j, d, radial, shift)
            for total, add in zip(pd, _product(power, exp)):
                total += add.sum(axis=1)
        if np.any(pd[0] <= 0.) or not np.isfinite(pd[0]).all():
            raise ValueError('CFC pseudo-density outside the representable range')
        return pd, shift, atom, radial, d, rho, unit, proj

    def jet(self, r):
        """Value, spatial gradient and Hessian at r."""
        s = np.empty(len(r))
        g, h = np.empty((len(r), 3)), np.empty((len(r), 3, 3))
        for b in self._blocks(len(r), 96):
            pd, shift, *_ = self._density(r[b])
            inv = 1./pd[0]
            s[b], g[b], h[b] = _chain(pd, -np.log(pd[0])-shift[:, 0], -inv, inv**2)
        return s, g, h

    def contract(self, r, s0, g0, h0):
        """Pull back scalar, gradient and Hessian weights to centers, r and radii."""
        point = np.empty((len(r), 3))
        atoms, radii = np.zeros_like(self.centers), np.zeros_like(self.radii)
        for b in self._blocks(len(r), 160):
            pd, shift, atom, radial, d, rho, unit, proj = self._density(r[b])
            inv = 1./pd[0]
            weights = _reverse_chain(pd, (s0[b], g0[b], h0[b]), -inv, inv**2, -2.*inv**3)
            weights = tuple(v[:, None] for v in weights)
            dr = np.zeros_like(d)
            rad = _reverse_chain(radial, weights, self.a1*atom,
                                 self.a1**2*atom, self.a1**3*atom)
            for j in range(1, len(self.radii)):
                t, power, z, exp = self._pairs(j, d, radial, shift)
                # Both distances enter the exponential with the same sign.
                e = exp[0]
                pair = _reverse_chain(z, _reverse_product(power, weights),
                                      self.a2*e, self.a2**2*e, self.a2**3*e)
                for total, term in zip(rad, pair):
                    total[:, :j] += term
                    total[:, j] += term.sum(axis=1)
                # T = 1 - d_i.d_j/(R_i R_j). Its spatial Hessian is constant
                # in the two displacements but still depends on both radii.
                x = t[0]
                a, v, h = _reverse_chain(t, _reverse_product(exp, weights),
                                         4.*x**3, 12.*x**2, 24.*x)
                scale = (self.radii[:j]*self.radii[j])[:, None]
                dr[:, :j] -= (a[..., None]*d[:, j:j+1]+v)/scale
                dr[:, j] -= ((a[..., None]*d[:, :j]+v)/scale).sum(axis=1)
                w = (a*(x-1.)+_dot(v, t[1])+_trace(h, t[2])).sum(axis=0)
                radii[:j] -= w/self.radii[:j]
                radii[j] -= w.sum()/self.radii[j]

            # s = |d|/R. The transverse projector acts on the directional
            # derivative of the unit vector and on both slots of u u^T.
            a, v, h = rad
            w = v-_symmetric(h, unit)/rho[..., None]
            along = a-_dot(unit, w)/rho-_trace(h, proj)/rho**2
            dr += (along[..., None]*unit+w/rho[..., None])/self.radii[:, None]
            radii -= (a*radial[0]+_dot(v, radial[1])+_trace(h, radial[2])).sum(axis=0)/self.radii
            atoms -= dr.sum(axis=0)
            point[b] = dr.sum(axis=1)
        return atoms, point, radii
