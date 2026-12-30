"""Analytic variations of single and double layers on an isodensity cavity.

No grid-by-grid-by-perturbation derivatives are stored. The only pair
tables retained during a charge solve are the first derivatives with
respect to the local coordinates of a pair. The complete second-order
pair contribution is contracted with the central adjoint during assembly.
"""
import numpy as np
from scipy.special import erfcx

from . import moist


def _radial(t, x, kappa):
    """Gaussian interaction K(t,e), t=r², e=1/x², through K_ttt and K_tee."""
    # d_e K = (laplacian K)/4 = (kappa²/4) K - x³ exp(-x² t)/sqrt(pi).
    r = np.sqrt(np.maximum(t, 1.e-60))
    k, kr, krr = moist._kernel(np, r, x, kappa)[:3]
    c = .25*kappa**2
    a = x*x
    source = x**3*np.exp(-a*t)/np.sqrt(np.pi)
    kt = .5*kr/r
    ktt = (.25*krr-.5*kt)/(r*r)
    kttt = (c*kt+a*source-2.5*ktt)/(r*r)
    # Near coincident points, use the regular solution in powers of t.
    # (j+1)(j+3/2) k_{j+1} = c k_j - source_j.
    near = r*(x+kappa) < .1
    if np.any(near):
        y, s = x[near], t[near]
        coeff = 2.*y/np.sqrt(np.pi)-kappa*erfcx(.5*kappa/y)
        g = y**3/np.sqrt(np.pi)
        kt[near] = ktt[near] = kttt[near] = 0.
        for j in range(1, 9):
            coeff = (c*coeff-g)/(j*(j+.5))
            kt[near] += j*coeff*s**(j-1)
            if j > 1:
                ktt[near] += j*(j-1)*coeff*s**(j-2)
            if j > 2:
                kttt[near] += j*(j-1)*(j-2)*coeff*s**(j-3)
            g *= -y*y/j
    ke = c*k-source
    kte = c*kt+a*source
    ktte = c*ktt-a*a*source
    kee = c*ke+a*(1.5-a*t)*source
    ktee = c*kte+a*a*(a*t-2.5)*source
    return kt, ktt, kttt, ke, kte, ktte, kee, ktee


def pair(d, xi, xj, normal, ws, wd, kappa=0.):
    """Variations of K and D=-2 K_t d.n, with d=R_i-R_j.

    Return both Jacobians and the Hessian weighted by ws and wd, all in
    (d, xi_i, xi_j, n_j). An infinite xi_j describes a point nucleus.
    """
    t = np.einsum('gi,gi->g', d, d)
    along = np.einsum('gi,gi->g', d, normal)
    x = (xi**-2+xj**-2)**-.5
    kt, ktt, kttt, ke, kte, ktte, kee, ktee = _radial(t, x, kappa)
    # Use only t, e and d.n for the nonlinear scalar operations.
    transform = np.zeros((len(d), 3, 8))
    transform[:, 0, :3] = 2.*d
    transform[:, 1, 3] = -2.*xi**-3
    transform[:, 1, 4] = -2.*xj**-3
    transform[:, 2, :3], transform[:, 2, 5:] = normal, d
    first = np.zeros((len(d), 2, 3))
    first[:, 0, 0], first[:, 0, 1] = kt, ke
    first[:, 1] = -2.*np.column_stack((ktt*along, kte*along, kt))
    wt = -2.*wd*along
    h = np.zeros((len(d), 3, 3))
    h[:, 0, 0] = ws*ktt+wt*kttt
    h[:, 1, 1] = ws*kee+wt*ktee
    h[:, 0, 1] = h[:, 1, 0] = ws*kte+wt*ktte
    h[:, 0, 2] = h[:, 2, 0] = -2.*wd*ktt
    h[:, 1, 2] = h[:, 2, 1] = -2.*wd*kte
    h = transform.transpose(0, 2, 1) @ h @ transform
    idx = np.arange(3)
    h[:, idx, idx] += 2.*(ws*kt+wt*ktt)[:, None]
    he = ws*ke+wt*kte
    h[:, 3, 3] += 6.*he*xi**-4
    h[:, 4, 4] += 6.*he*xj**-4
    h[:, idx, idx+5] -= 2.*(wd*kt)[:, None]
    h[:, idx+5, idx] -= 2.*(wd*kt)[:, None]
    return first @ transform, h


class _Layer:
    """Product of dS or dD (or their transposes) with a fixed vector."""

    def __init__(self, left, right, diagonal, width):
        self.left, self.right = left, right
        self.self_term = diagonal
        n = len(left)
        self.local = np.zeros((n, n, width))

    def __call__(self, v, trans=False):
        a = self.local
        n, m = self.left.shape[::2]
        if trans:
            a = a.transpose(1, 0, 2)
        # First collect terms multiplying the motion of the output point.
        # For the other point, multiply its own Jacobian by v before the
        # grid-pair reduction. The three d components carry opposite signs.
        if trans:
            x, y = self.right, self.left
        else:
            x, y = self.left, self.right
        own = np.einsum('ijk,j->ik', a, v)
        if trans:
            own = np.hstack((-own[:, :3], own[:, 4:]))
        else:
            own = own[:, :4]
        out = np.einsum('gi,gij->gj', own, x[:, :own.shape[1]])
        out += self.self_term*v[:, None]
        peer = np.zeros((n, a.shape[2], m))
        if trans:
            peer[:, :4] = y
        else:
            peer[:, :3] = -y[:, :3]
            peer[:, 4:] = y[:, 3:a.shape[2]-1]
        peer *= v[:, None, None]
        out += a.reshape(n, -1) @ peer.reshape(-1, m)
        return out


def _factors(terms, n):
    if not terms:
        return np.zeros((n, 1)), np.zeros((1, n))
    a, b = zip(*terms)
    return np.stack(a, axis=1), np.stack(b)


class Layers:
    """Contract layer curvature, expose first variations of S, D and W=D A."""

    def __init__(self, surface, jac, terms, double, max_memory, kappa=None):
        self.area, self.da = surface['area'], jac['area']
        suffix = ('S', 'W') if kappa is None else ('Y', 'Wk')
        single = terms.get(suffix[0], [])
        raw = terms.get('D', []) if kappa is None else []
        kappa = kappa or 0.
        weighted = terms.get(suffix[1], [])
        full = raw+[(a, self.area*b) for a, b in weighted]
        n, m = self.da.shape
        self.hessian = np.zeros((m, m))
        self.double = double
        self.sl, self.sr = _factors(single, n)
        self.dl, self.dr = _factors(full, n)
        xi, f = surface['charge_exp'], surface['switch_fun']
        curve = surface['mean_curvature']
        dx, df, dc = jac['exponent'], jac['switch'], jac['curvature']
        c = np.sqrt(2./np.pi)
        # Self S = c xi/F (+ a Yukawa correction); self D = -c xi H/2.
        ws = np.einsum('ij,ji->i', self.sl, self.sr)
        wd = np.einsum('ij,ji->i', self.dl, self.dr)
        left = np.concatenate((jac['coords'], dx[:, None]), axis=1)
        right = np.concatenate((left, jac['normals']), axis=1)
        s1 = c*(dx/f[:, None]-df*(xi/f**2)[:, None])
        if kappa:
            arg = kappa/(np.sqrt(2.)*xi)
            val = erfcx(arg)
            slope = 2.*arg*val-2./np.sqrt(np.pi)
            y2 = -kappa*arg/xi**2*((2.+2.*arg**2)*slope+2.*arg*val)
            s1 += (kappa*arg/xi*slope)[:, None]*dx
            self.hessian += dx.T @ ((ws*y2)[:, None]*dx)
        self.S = _Layer(left, right, s1, 5)
        if double is not None:
            d1 = -.5*c*(xi[:, None]*dc+curve[:, None]*dx)
            self.D = _Layer(left, right, d1, 8)
        mixed = dx.T @ ((-ws*c/f**2)[:, None]*df-(.5*c*wd)[:, None]*dc)
        self.hessian += mixed+mixed.T+df.T @ ((2.*ws*c*xi/f**3)[:, None]*df)
        self._pairs(surface, left, right, max_memory, kappa)
        # d²(D A) includes both products of dD and dA.
        for a, b in weighted:
            mixed = self.D(a, True).T @ (b[:, None]*self.da)
            self.hessian += mixed+mixed.T

    def W(self, v, trans=False):
        if trans:
            return self.area[:, None]*self.D(v, True)+(self.double.T @ v)[:, None]*self.da
        return self.D(self.area*v)+self.double @ (v[:, None]*self.da)

    def _pairs(self, s, left, right, max_memory, kappa):
        # The i and j sides have respectively 4 and 7 coordinates. Accumulate
        # the same-side blocks first. The cross block is only local to a slab.
        xyz, xi, normal = s['grid_coords'], s['charge_exp'], s['norm_vec']
        n, m = self.da.shape
        hh = np.zeros((n, 7, 7))
        cross = np.zeros((m, m))
        step = int(min(16384, max_memory*2.e5/(320*8)))//n
        if step < 1:
            raise MemoryError('max_memory too small for one isodensity layer row')
        for start in range(0, n, step):
            b = slice(start, min(n, start+step))
            count = b.stop-start
            i, j = np.repeat(np.arange(start, b.stop), n), np.tile(np.arange(n), count)
            ws, wd = (self.sl[b] @ self.sr).ravel(), (self.dl[b] @ self.dr).ravel()
            diag = i == j
            ws[diag] = wd[diag] = 0.
            first, h = pair(xyz[i]-xyz[j], xi[i], xi[j], normal[j], ws, wd, kappa)
            first[diag] = 0.
            self.S.local[b] = first[:, 0, :5].reshape(count, n, 5)
            if self.double is not None:
                self.D.local[b] = first[:, 1].reshape(count, n, 8)
            h = h.reshape(count, n, 8, 8)
            hh[b, :4, :4] += h[:, :, :4, :4].sum(axis=1)
            block = h.sum(axis=0)
            block[:, :3] *= -1.
            block[:, :, :3] *= -1.
            cols = [0, 1, 2, 4, 5, 6, 7]
            hh += block[:, cols][:, :, cols]
            ab = h[:, :, :4, :].transpose(0, 2, 1, 3)[:, :, :, cols]
            ab[:, :, :, :3] *= -1.
            cross += left[b].reshape(-1, m).T @ (ab.reshape(4*count, -1) @ right.reshape(-1, m))
        self.hessian += cross+cross.T+right.reshape(-1, m).T @ (hh @ right).reshape(-1, m)
