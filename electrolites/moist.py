"""Continuum solvation on the SvdW-DROP cavity: the models that ORCA 7 calls MOIST.

``attach(mf, 'IEF-PCM', eps=78.36)`` returns an SCF object with the solvent in
its energy, Fock matrix and nuclear gradient. Models: C-PCM, COSMO, IEF-PCM,
SS(V)PE, DPCM, LPB (ionic solution), NLE (nonlocal) and SLIC (nonlinear).
``gsolv`` computes a solvation free energy from a gas-phase and a solution run.
Equations: ``docs/M3_MOIST.md``.
"""
from collections.abc import Mapping
from copy import copy

import numpy as np
from pyscf import df, lib, scf
from pyscf.data import nist
from pyscf.dft import gen_grid
from pyscf.solvent import _attach_solvent, pcm
from scipy import constants, linalg, special

from . import drop, moist_lpb, moist_nle, moist_slic, nonelectrostatic
from ._population import host
from .pressure import _first, _missing, gaussian_shells

METHODS = {'C-PCM': 'C-PCM', 'CPCM': 'C-PCM', 'COSMO': 'COSMO', 'IEF-PCM': 'IEF-PCM',
           'IEFPCM': 'IEF-PCM', 'SS(V)PE': 'SS(V)PE', 'SSVPE': 'SS(V)PE', 'DPCM': 'DPCM',
           'DPCM-ORIGINAL': 'DPCM-ORIGINAL', 'DPCMORIGINAL': 'DPCM-ORIGINAL',
           'DPCM_ORIGINAL': 'DPCM-ORIGINAL',
           'LPB': 'LPB', 'NLE': 'NLE', 'NONLOCAL': 'NLE', 'SLIC': 'SLIC'}
#: SLIC parameters for water (ORCA 7.0 manual, Table 2.101, field in atomic units)
SLIC_WATER = {'alpha': .5, 'beta': -17.1, 'gamma': -.5}
TWO_PI = 2.*np.pi


def debye_kappa(eps, ionic_strength, temperature=298.15):
    """Inverse Debye length (1/bohr) for an ionic strength in mol/L."""
    if not (np.isfinite([eps, ionic_strength, temperature]).all()
            and eps >= 1. and ionic_strength >= 0. and temperature > 0.):
        raise ValueError('eps >= 1, a non-negative ionic strength and T > 0 are needed')
    k2 = 2e3*constants.N_A*constants.e**2*ionic_strength/(
        eps*constants.epsilon_0*constants.k*temperature)
    return float(np.sqrt(k2)*nist.BOHR_SI)


# ---- surface operators ------------------------------------------------------
def _special(xp):
    if xp is np:
        return special
    import cupyx.scipy.special
    return cupyx.scipy.special


def _kernel(xp, r, x, kappa, *, screening=False):
    """Interaction k(r) of two Gaussian charges with combined exponent x**2.

    1/r for kappa = 0, else exp(-kappa r)/r. Returns k, k', k'', dk/dx, dk'/dx.
    With screening=True return dk/dkappa and dk'/dkappa instead.
    """
    sp = _special(xp)
    if screening and not kappa:
        return -xp.ones_like(r), xp.zeros_like(r)
    gauss = 2./np.sqrt(np.pi)*xp.exp(-(x*r)**2)
    if not kappa:
        k = sp.erf(x*r)/r
        k1 = (x*gauss-k)/r
        k, k1, k2 = _close(xp, r, x, 0., (k, k1, -2.*x*x*(x*gauss)-2.*k1/r))
        return k, k1, k2, gauss, -2.*x*x*r*gauss
    a = .5*kappa/x
    # Two equal forms: exp(a^2) overflows in the first, erfcx(y < 0) in the second.
    y = a-x*r
    t1 = .5*xp.where(y > 0., xp.exp(-(x*r)**2)*sp.erfcx(xp.maximum(y, 0.)),
                     xp.exp(xp.minimum(a*a-kappa*r, 0.))*sp.erfc(y))
    t2 = .5*xp.exp(-(x*r)**2)*sp.erfcx(a+x*r)
    k = (t1-t2)/r
    k1 = (x*gauss-kappa*(t1+t2)-k)/r
    k, k1, k2 = _close(xp, r, x, kappa, (k, k1, kappa**2*k-2.*x*x*(x*gauss)-2.*k1/r))
    if screening:
        # Derivatives of k and k' with respect to the inverse Debye length.
        c = .5*kappa/x**2
        return c*k-(t1+t2), c*k1+kappa*r*k
    c = .5*kappa**2/x**3
    return k, k1, k2, gauss-c*k, -2.*x*x*r*gauss-c*k1


def _close(xp, r, x, kappa, values):
    """Replace k, k', k'' of nearly coincident points by the power series in r.

    The coefficients follow from (laplacian-kappa^2) k = -4 pi rho of the Gaussian rho.
    """
    near = r*(x+kappa) < 1e-2
    if not near.any():
        return values
    r, x = r[near], x[near]
    a = 2.*x/np.sqrt(np.pi)-(kappa*_special(xp).erfcx(.5*kappa/x) if kappa else 0.)
    k, k1, k2 = a, 0.*r, 0.*r
    source = -4.*x**3/np.sqrt(np.pi)
    for n in range(1, 5):
        a = (source+kappa**2*a)/(2*n*(2*n+1))
        k = k+a*r**(2*n)
        k1 = k1+2*n*a*r**(2*n-1)
        k2 = k2+2*n*(2*n-1)*a*r**(2*n-2)
        source = -source*x*x/n
    for v, new in zip(values, (k, k1, k2)):
        v[near] = new
    return values


def _self_yukawa(xp, xi, kappa):
    """Yukawa minus Coulomb self interaction of a Gaussian, and its derivative."""
    a = kappa/(np.sqrt(2.)*xi)
    e = _special(xp).erfcx(a)
    return -kappa*e, kappa*a/xi*(2.*a*e-2./np.sqrt(np.pi))


def _pairs(xp, s, rows):
    """Distance vectors, distances, exponents and the diagonal of a block of rows."""
    x = xp.asarray(s['grid_coords'])
    xi = xp.asarray(s['charge_exp'])
    d = x[rows, None]-x
    r = xp.sqrt((d*d).sum(axis=2))
    i = xp.arange(rows.start, rows.stop)
    diagonal = (i-rows.start, i)
    r[diagonal] = 1.
    # Points of two spheres can coincide on a symmetry axis.
    r = xp.maximum(r, 1e-30)
    return d, r, xi[rows, None]*xi/xp.hypot(xi[rows, None], xi), diagonal


def _rows(n, *, matrix_free=False):
    step = max(1, 2_000_000//n)
    if matrix_free:
        step = min(step, 128, max(1, n//2))
    return [slice(i, min(i+step, n)) for i in range(0, n, step)]


def _operator_rows(xp, surface, rows, kappa=0.):
    """A block of regularized single- and double-layer rows."""
    v, r, x, diagonal = _pairs(xp, surface, rows)
    s, k1, *_ = _kernel(xp, r, x, kappa)
    d = -k1*xp.einsum('ijx,jx->ij', v, xp.asarray(surface['norm_vec']))/r
    xi, f, curve = (xp.asarray(surface[k][rows]) for k in (
        'charge_exp', 'switch_fun', 'mean_curvature'))
    self_term = np.sqrt(2./np.pi)*xi
    s[diagonal] = self_term/f
    d[diagonal] = -.5*self_term*curve
    if kappa:
        s[diagonal] += _self_yukawa(xp, xi, kappa)[0]
    return s, d


def operators(xp, surface, kappa=0.):
    """Single-layer matrix S and double-layer matrix D of Gaussian charges."""
    n = len(surface['charge_exp'])
    s, d = xp.empty((n, n)), xp.empty((n, n))
    for b in _rows(n):
        s[b], d[b] = _operator_rows(xp, surface, b, kappa)
    return s, d


def _operator_adjoint(xp, surface, single, double, kappa=0., *, matrix_free=False):
    """Derivatives of sum l.S.r + sum l.D.r with respect to the surface.

    single, double : lists of vector pairs (l, r).
    """
    xi, f, normal, curve = (xp.asarray(surface[k]) for k in (
        'charge_exp', 'switch_fun', 'norm_vec', 'mean_curvature'))
    n = len(xi)
    coords, normals, exponent = xp.zeros((n, 3)), xp.zeros((n, 3)), xp.zeros(n)

    def stack(pairs):
        if not pairs:
            return xp.zeros((1, n)), xp.zeros((1, n))
        return tuple(xp.stack([p[i] for p in pairs]) for i in (0, 1))

    sl, sr = stack(single)
    dl, dr = stack(double)
    for b in _rows(n, matrix_free=matrix_free):
        v, r, x, i = _pairs(xp, surface, b)
        _, k1, k2, kx, k1x = _kernel(xp, r, x, kappa)
        ws, wd = sl[:, b].T @ sr, dl[:, b].T @ dr
        ws[i] = 0.
        wd[i] = 0.
        e = v/r[..., None]
        c = xp.einsum('ijx,jx->ij', e, normal)
        radial = ws*k1-wd*k2*c+wd*k1*c/r
        force = radial[..., None]*e-(wd*k1/r)[..., None]*normal
        coords[b] += force.sum(axis=1)
        coords -= force.sum(axis=0)
        normals -= xp.einsum('ij,ijx->jx', wd*k1, e)
        w = (ws*kx-wd*k1x*c)*x**3
        exponent[b] += w.sum(axis=1)/xi[b]**3
        exponent += w.sum(axis=0)/xi**3
    c = np.sqrt(2./np.pi)
    ws, wd = (sl*sr).sum(axis=0), (dl*dr).sum(axis=0)
    exponent += ws*c/f-.5*wd*c*curve
    if kappa:
        exponent += ws*_self_yukawa(xp, xi, kappa)[1]
    return {'coords': coords, 'normals': normals, 'exponent': exponent,
            'switch': -ws*c*xi/f**2, 'curvature': -.5*wd*c*xi}


def _screening_derivative(xp, surface, single, double, kappa, *, matrix_free=False):
    """Contract one adjoint pair per screened layer in surface row blocks."""
    left, trace = single
    dual, chi = double
    if kappa == 0.:
        # d(exp(-kr)/r)/dk = -1, including all normalized Gaussian self terms.
        return -float(left.sum()*trace.sum())
    normal = surface['norm_vec']
    target = surface['area']*chi
    value = 0.
    for b in _rows(len(trace), matrix_free=matrix_free):
        d, r, x, diagonal = _pairs(xp, surface, b)
        # Use the coincident Gaussian limit on the diagonal. The switching
        # and mean-curvature self terms are independent of kappa.
        r[diagonal] = 1.e-30
        dy, dr = _kernel(xp, r, x, kappa, screening=True)
        dw = -dr*xp.einsum('ijx,jx->ij', d, normal)/r
        value = value+left[b] @ (dy @ trace)+dual[b] @ (dw @ target)
    return float(value)


def _lu(xp, a):
    if xp is np:
        f = linalg.lu_factor(a, check_finite=False)
        return lambda b, trans=0: linalg.lu_solve(f, b, trans, check_finite=False)
    from cupyx.scipy.linalg import lu_factor, lu_solve
    f = lu_factor(a, check_finite=False)
    return lambda b, trans=0: lu_solve(f, b, trans, check_finite=False)


# ---- models: charges q and energy derivatives, E = v.q/2 ----------------------
class _Conductor:
    """S q = -f v."""
    normal = False

    def __init__(self, xp, surface, f):
        self.xp, self.f = xp, f
        self.s, _ = operators(xp, surface)
        self.solve = _lu(xp, self.s)

    def charges(self, v, vn=None):
        return -self.f*self.solve(v)

    def matrix(self):
        return self.charges(self.xp.eye(len(self.s)))

    def adjoint(self, v, vn=None):
        """Pairs (l, r) with dE = sum l.dO.r for each operator O at a fixed potential."""
        q = self.charges(v)
        return {'S': [(.5*q/self.f, q)] if self.f else []}


class _Dielectric:
    """IEF-PCM, (S - c W S) q = -f v + c W v with W = D A, c = f/(2 pi); or SS(V)PE."""
    normal = False

    def __init__(self, xp, surface, f, symmetric):
        self.xp, self.f, self.c, self.symmetric = xp, f, f/TWO_PI, symmetric
        self.s, d = operators(xp, surface)
        self.w = d*xp.asarray(surface['area'])
        ws = self.w @ self.s
        self.solve = _lu(xp, self.s-self.c*(.5*(ws+ws.T) if symmetric else ws))

    def charges(self, v, vn=None):
        return self.solve(self.c*(self.w @ v)-self.f*v)

    def matrix(self):
        return self.charges(self.xp.eye(len(self.s)))

    def adjoint(self, v, vn=None):
        c, w, s = self.c, self.w, self.s
        q, y = self.charges(v), self.solve(.5*v, 1)
        if self.symmetric:
            return {'S': [(.5*c*(w.T @ y)-y, q), (.5*c*y, w.T @ q)],
                    'W': [(c*y, v+.5*(s @ q)), (.5*c*q, s @ y)]}
        return {'S': [(c*(w.T @ y)-y, q)], 'W': [(c*y, v+s @ q)]}


class _Layers:
    """Exterior potential with a Yukawa part: LPB (c = 0) and the nonlocal model.

    t = z + (2 pi + W^T) q with S z = (W - 2 pi) v is A dphi/dn on the inner
    side; chi = v + S q - c psi with S t = (W - 2 pi) psi; and
    (2 pi - W_k) chi + g Y t = 0 with the Yukawa layers Y and W_k.
    """
    normal = False

    def __init__(self, xp, surface, kappa, c, g):
        self.xp, self.kappa, self.c, self.g = xp, kappa, c, g
        area = xp.asarray(surface['area'])
        eye = TWO_PI*xp.eye(len(area))
        self.s, d = operators(xp, surface)
        self.w = d*area
        self.y, dk = operators(xp, surface, kappa)
        self.outer = eye-dk*area
        self.solve_s = _lu(xp, self.s)
        inner, rhs = self._traces(eye)
        left = self.s
        if c:
            self.solve_w = _lu(xp, self.w-eye)
            left = left-c*self.solve_w(rhs)
        self.solve = _lu(xp, self.outer @ left+g*(self.y @ inner))

    def _traces(self, eye):
        inner = eye+self.w.T
        return inner, self.s @ inner if self.c else None

    def _z(self, v):
        return self.solve_s(self.w @ v-TWO_PI*v)

    def charges(self, v, vn=None):
        return -self.solve((1.-self.c)*(self.outer @ v)+self.g*(self.y @ self._z(v)))

    def matrix(self):
        return self.charges(self.xp.eye(len(self.s)))

    def adjoint(self, v, vn=None):
        q, z, y = self.charges(v), self._z(v), self.solve(.5*v, 1)
        t = z+TWO_PI*q+self.w.T @ q
        chi = v+self.s @ q
        yk = self.outer.T @ y
        yt = self.g*(self.y @ y)
        out = {'S': [(-yk, q)], 'W': []}
        if self.c:
            psi = self.solve_w(self.s @ t)
            chi = chi-self.c*psi
            yp = self.c*self.solve_w(yk, 1)
            yt = yt-self.s @ yp
            out['S'].append((yp, t))
            out['W'].append((-yp, psi))
        yz = self.solve_s(yt)
        out['S'].append((yz, z))
        out['W'] += [(-q, yt), (-yz, v)]
        out['Wk'], out['Y'] = [(y, chi)], [(-self.g*y, t)]
        return out


class _MixedLayers(_Layers):
    """NLE with the solute field only on the Yukawa minus Laplace layer.

    Eliminate the inner normal trace and auxiliary potential from
    the three-field system, retaining the discrete Laplace equations.
    In the source, Y z becomes (W - 2 pi) v + (Y - S) A vn. This uses
    the exterior Green identity only on S. Both channels enter the Fock.
    """
    normal = True

    def __init__(self, xp, surface, kappa, c, g):
        super().__init__(xp, surface, kappa, c, g)
        self.area = xp.asarray(surface['area'])

    def _traces(self, eye):
        # The continuum identity S (2 pi + W^T) = (2 pi + W) S need
        # not hold on a finite grid of regularized surface charges.
        rhs = (eye+self.w) @ self.s
        return self.solve_s(rhs), rhs

    def charges(self, v, vn):
        b = self.w @ v-TWO_PI*v+(self.y-self.s) @ (self.area*vn)
        return -self.solve((1.-self.c)*(self.outer @ v)+self.g*b)

    def weights(self, v, vn, q):
        """Derivatives of v.q/2 with respect to v and its normal derivative."""
        y = self.solve(.5*v, 1)
        a = (1.-self.c)*(self.outer.T @ y)+self.g*(self.w.T @ y-TWO_PI*y)
        return .5*q-a, -self.g*self.area*((self.y-self.s) @ y)

    def response(self, v, vn, v1, vn1):
        return self.weights(v1, vn1, self.charges(v1, vn1))

    def adjoint(self, v, vn):
        q, y = self.charges(v, vn), self.solve(.5*v, 1)
        u, h = self.s @ q, self.area*vn
        b = self.w @ u+TWO_PI*u
        t, psi = self.solve_s(b), self.solve_w(b)
        chi = (1.-self.c)*v+u-self.c*psi
        yk, gy = self.outer.T @ y, self.g*y
        yp = self.c*self.solve_w(yk, 1)
        yt = self.solve_s(self.y @ gy, 1)
        yu = yk-self.w.T @ (yp-yt)-TWO_PI*(yp-yt)
        return {'S': [(-yu, q), (yt, t), (gy, h)],
                'W': [(yp-yt, u), (-yp, psi), (-gy, v)],
                'Wk': [(y, chi)], 'Y': [(-gy, t+h)],
                'area': -vn*((self.y-self.s) @ gy)}


class _Normal:
    """Models where q depends on the normal field alone."""

    def weights(self, v, vn, q):
        return .5*q, self.dipoles(v, vn, q)


class _Field(_Normal):
    """DPCM, (2 pi - f W^T) q = f A v_n."""
    normal = True

    def __init__(self, xp, surface, f):
        self.xp, self.f = xp, f
        self.area = xp.asarray(surface['area'])
        self.w = operators(xp, surface)[1]*self.area
        self.solve = _lu(xp, TWO_PI*xp.eye(len(self.area))-f*self.w.T)

    def charges(self, v, vn):
        return self.solve(self.f*self.area*vn)

    def dipoles(self, v, vn, q=None):
        """Derivative of the energy with respect to v_n."""
        return self.f*self.area*self.solve(.5*v, 1)

    def response(self, v, vn, v1, vn1):
        """First-order derivatives of the energy with respect to v and v_n."""
        return .5*self.charges(v1, vn1), self.dipoles(v1, vn1)

    def adjoint(self, v, vn):
        q, y = self.charges(v, vn), self.solve(.5*v, 1)
        return {'W': [(self.f*q, y)], 'area': self.f*y*vn}


class _OriginalField(_Field):
    """DPCM-ORIGINAL solves (2 pi/(f A) - D^T) q = v_n directly."""

    def __init__(self, xp, surface, f):
        self.xp, self.f = xp, f
        self.area = xp.asarray(surface['area'])
        d = operators(xp, surface)[1]
        self.w = d*self.area
        if f:
            self.unscaled = _lu(xp, xp.diag(TWO_PI/(f*self.area))-d.T)

    def solve(self, b, trans=0):
        """Apply the inverse in area-scaled coordinates for shared derivative code."""
        if not self.f:
            return b/TWO_PI
        scale = self.f*(self.area if b.ndim == 1 else self.area[:, None])
        return self.unscaled(b, 1)/scale if trans else self.unscaled(b/scale)

    def charges(self, v, vn):
        return self.unscaled(vn) if self.f else self.xp.zeros_like(vn)

    def dipoles(self, v, vn, q=None):
        return self.unscaled(.5*v, 1) if self.f else self.xp.zeros_like(v)


class _Interface(_Normal):
    """SLIC: 4 pi q (1 - F h(E)) + F A E = 0, E = -(v_n + D^T q + 2 pi q/A)."""
    normal = True

    def __init__(self, xp, surface, f, alpha, beta, gamma, mu):
        self.xp, self.f = xp, f
        self.shape = alpha, beta, gamma, mu
        self.area = xp.asarray(surface['area'])
        self.t = operators(xp, surface)[1].T+xp.diag(TWO_PI/self.area)
        self.q = None

    def _factor(self, jac):
        return _lu(self.xp, jac)

    def _jacobian(self, diag, mult):
        return self.xp.diag(diag)-mult[:, None]*self.t

    def _state(self, q, vn):
        """Field, switching function and residual at one charge vector."""
        a, b, g, mu = self.shape
        e = -(vn+self.t @ q)
        t = self.xp.tanh(b*e-g)
        h = a*t+mu
        residual = 2.*TWO_PI*q*(1.-self.f*h)+self.f*e*self.area
        return e, t, h, residual

    def _linear(self, q, vn, state=None):
        """Field, h', h'', and derivatives of the residual, and the residual."""
        e, t, h, residual = self._state(q, vn) if state is None else state
        a, b, _, _ = self.shape
        h1 = a*b*(1.-t*t)
        c = self.f*self.area-2.*TWO_PI*q*self.f*h1
        jac = self._jacobian(2.*TWO_PI*(1.-self.f*h), c)
        return e, h1, -2.*b*t*h1, c, jac, residual

    def charges(self, v, vn):
        return moist_slic._solve(self, vn)

    def dipoles(self, v, vn, q=None):
        q = self.charges(v, vn) if q is None else q
        _, _, _, c, jac, residual = self._linear(q, vn)
        adjoint = self._factor(jac)(.5*v, 1)
        self.residual_energy = -float(adjoint @ residual)
        return c*adjoint

    def response(self, v, vn, v1, vn1):
        q = self.charges(v, vn)
        _, h1, h2, c, jac, _ = self._linear(q, vn)
        solve = self._factor(jac)
        y, q1 = solve(v, 1), solve(c*vn1)
        e1 = -(vn1+self.t @ q1)
        c1 = -2.*TWO_PI*self.f*(q1*h1+q*h2*e1)
        jy = -2.*TWO_PI*self.f*h1*e1*y-self.t.T @ (c1*y)
        return .5*q1, .5*(c1*y+c*solve(v1-jy, 1))

    def adjoint(self, v, vn):
        q = self.charges(v, vn)
        e, _, _, c, jac, _ = self._linear(q, vn)
        y = .5*self._factor(jac)(v, 1)
        return {'D': [(q, y*c)], 'area': -y*(TWO_PI*c*q/self.area**2+self.f*e)}


# ---- solvent object -----------------------------------------------------------
class _Continuum:
    """Solvent object for the solvent interface of PySCF and GPU4PySCF."""
    _new = {'refractive_index', 'ionic_strength', 'temperature', 'newton_tol', 'newton_maxiter',
            'blend', 'cfc', 'point_potential', 'esp', 'ri_auxbasis', 'kappa', 'eps_inf', 'correlation_length', 'slic',
            'phi_static', 'model', 'radii', 'scheme', 'isovalue', 'nonelectrostatic', 'cds',
            'wleb_prune', 'drop_tolerance', 'cut_f', 'cut_a', 'width_table', 'switch_cutoff',
            'nle_source', 'solver', 'storage',
            'solver_tol', 'solver_maxiter', 'solver_restart', 'solver_block_size', 'solver_info'}

    def _set(self, method='C-PCM', eps=78.3553, cavity='DROP', lebedev_order=29,
             vdw_scale=1.2, r_probe=0., radii_table=None, blend=None, point_potential=False,
             kappa=None, eps_inf=None, correlation_length=None, slic=None, phi_static=0.,
             radii=None, scheme=None, isovalue=None, nonelectrostatic=None,
             width_table='jcp2005', switch_cutoff=None, nle_source=None, solver='dense',
             storage='dense', solver_tol=1.e-11, solver_maxiter=1000, solver_restart=100,
             solver_block_size=64, wleb_prune=None, drop_tolerance=None,
             esp=None, ri_auxbasis=None, cut_f=None, cut_a=None, cfc=None,
             newton_tol=None, newton_maxiter=None, ionic_strength=None, temperature=None,
             refractive_index=None):
        from . import _moist_krylov
        self.solver, self.storage = _moist_krylov.validate(
            solver, storage, solver_tol, solver_restart, solver_maxiter, solver_block_size)
        self.solver_tol, self.solver_maxiter = solver_tol, solver_maxiter
        self.solver_restart, self.solver_block_size = solver_restart, solver_block_size
        if method.upper() not in METHODS:
            raise ValueError(f'unknown continuum model {method}')
        self.method = method = METHODS[method.upper()]
        self.eps = eps = float(eps)
        if not eps >= 1.:
            raise ValueError('the dielectric constant must be at least 1')
        if np.isinf(eps) and method in ('LPB', 'NLE', 'SLIC'):
            raise ValueError(f'{method} needs a finite dielectric constant')
        kappa, self.ionic_strength, self.temperature = moist_lpb._settings(
            method, eps, kappa, ionic_strength, temperature)
        eps_inf, self.refractive_index, correlation_length = moist_nle._settings(
            method, eps, eps_inf, refractive_index, correlation_length)
        if nle_source is not None and (method != 'NLE' or nle_source not in ('potential', 'mixed')):
            raise ValueError("nle_source='potential' or 'mixed' belongs to NLE")
        self.nle_source = 'potential' if nle_source is None and method == 'NLE' else nle_source
        self.newton_tol, self.newton_maxiter = moist_slic._settings(
            method, newton_tol, newton_maxiter)
        if slic is not None and not isinstance(slic, Mapping):
            raise ValueError('slic must be a mapping of the interface parameters')
        self._slic_mu_given = slic is not None and 'mu' in slic
        if (slic is None) == (method == 'SLIC'):
            raise ValueError("slic = {'alpha', 'beta', 'gamma'[, 'mu']} belongs to SLIC and "
                             'is required there')
        if slic is not None:
            slic = {k: float(x) for k, x in slic.items()}
            if not {'alpha', 'beta', 'gamma'} <= set(slic) <= {'alpha', 'beta', 'gamma', 'mu'}:
                raise ValueError('SLIC takes alpha, beta, gamma and optionally mu')
            if not np.isfinite([*slic.values(), float(phi_static)]).all():
                raise ValueError('SLIC parameters and static potential must be finite')
            slic.setdefault('mu', slic['alpha']*np.tanh(slic['gamma']))
            if not 2.*(eps-1.)/(eps+1.)*(slic['mu']+abs(slic['alpha'])) < 1.:
                raise ValueError('SLIC needs 2 f (mu + |alpha|) < 1, f = (eps-1)/(eps+1)')
        elif phi_static:
            raise ValueError('phi_static belongs to SLIC')
        if gen_grid.LEBEDEV_ORDER.get(lebedev_order) not in pcm.XI:
            raise ValueError('no Gaussian exponent for this Lebedev order')
        cavity, self.cfc, scheme, wleb_prune = drop._cfc_options(
            cavity, cfc, blend, scheme, wleb_prune)
        if cavity not in ('DROP', 'CFC-DROP', 'ISODENSITY', 'ISWIG', 'SWIG'):
            raise ValueError("the cavity must be 'DROP', 'CFC-DROP', 'ISODENSITY', 'ISWIG' or 'SWIG'")
        if esp not in (None, 'ri'):
            raise ValueError("esp accepts 'ri' or None. Use point_potential for exact integrals")
        if esp == 'ri':
            if (method not in ('C-PCM', 'COSMO', 'IEF-PCM', 'SS(V)PE', 'LPB')
                    or cavity.upper() == 'ISODENSITY' or radii is not None):
                raise NotImplementedError('ESP ri needs a fixed-radius C-PCM, COSMO, IEF-PCM, '
                                          'SS(V)PE or LPB surface')
            if ri_auxbasis is None:
                raise ValueError('ESP ri requires the RI-J auxiliary basis')
            point_potential = True
        elif ri_auxbasis is not None:
            raise ValueError("ri_auxbasis belongs to esp='ri'")
        self.esp, self.ri_auxbasis = esp, ri_auxbasis
        self.follows_density = cavity.upper() == 'ISODENSITY'
        if not self.follows_density and isovalue is not None:
            raise ValueError('isovalue belongs to the ISODENSITY cavity')
        self.surface_discretization_method = cavity.upper()
        self.lebedev_order, self.vdw_scale, self.r_probe = lebedev_order, vdw_scale, r_probe
        self.radii_table, self.blend, self.point_potential = radii_table, blend, point_potential
        if radii is not None:
            if radii_table is not None or vdw_scale != 1.2 or r_probe:
                raise ValueError('radii replaces radii_table, vdw_scale and r_probe')
            if cavity.upper() not in ('DROP', 'ISWIG'):
                raise ValueError('radii needs the DROP or ISWIG cavity')
        if width_table != 'jcp2005' or switch_cutoff is not None:
            if cavity.upper() != 'ISWIG' or radii is None:
                raise ValueError('explicit widths and cutoffs require ISWIG and per-atom radii')
            from ._cpcm_widths import scale
            scale(width_table, gen_grid.LEBEDEV_ORDER[lebedev_order], switch_cutoff)
        drop._named_radii(self.mol, radii_table, cavity, vdw_scale, r_probe)
        self.cut_f, self.cut_a = drop._iswig_cutoffs(
            cut_f, cut_a, method=cavity, radii=radii, table=radii_table)
        drop._pruning(wleb_prune, drop_tolerance, scheme, cavity)
        self.wleb_prune, self.drop_tolerance = wleb_prune, drop_tolerance
        self.width_table, self.switch_cutoff = width_table, switch_cutoff
        self.radii, self.scheme, self.isovalue = radii, scheme, isovalue
        if isinstance(nonelectrostatic, str):
            nonelectrostatic = {'solvent': nonelectrostatic}
        self.nonelectrostatic = nonelectrostatic
        self.kappa, self.eps_inf, self.correlation_length = kappa, eps_inf, correlation_length
        self.slic, self.phi_static = slic, float(phi_static)
        # The solvent follows every density change, for example in Newton steps.
        self.equilibrium_solvation = True

    def settings(self):
        """Keyword arguments that reproduce this solvent."""
        options = dict(cavity=self.surface_discretization_method, **{k: getattr(self, k) for k in (
            'method', 'eps', 'lebedev_order', 'vdw_scale', 'r_probe', 'radii_table', 'blend', 'cfc',
            'point_potential', 'esp', 'ri_auxbasis', 'kappa', 'eps_inf', 'correlation_length', 'slic', 'phi_static',
            'radii', 'scheme', 'isovalue', 'nonelectrostatic', 'width_table', 'switch_cutoff',
            'wleb_prune', 'drop_tolerance', 'cut_f', 'cut_a', 'nle_source', 'solver', 'storage',
            'solver_tol', 'solver_maxiter',
            'solver_restart', 'solver_block_size', 'newton_tol', 'newton_maxiter',
            'ionic_strength', 'temperature', 'refractive_index')})
        if self.refractive_index is not None:
            options['eps_inf'] = None
        if self.ionic_strength is not None:
            # Retain the input variables so epsilon and temperature changes
            # recompute the screening length rather than freeze its old value.
            options['kappa'] = None
        if self.slic is not None:
            options['slic'] = self.slic.copy()
            if not self._slic_mu_given:
                del options['slic']['mu']
        return options

    def reset(self, mol=None):
        super().reset(mol)
        self._intermediates = {}
        self.solver_info = self._ri_fit = None
        self.model = self._stored = self._matrix = self._fields = self._density = self.cds = None
        return self

    def _follow(self, dm):
        """Rebuild an isodensity cavity for a density matrix."""
        if self.follows_density:
            self._density = self._total(dm)
            self.build()

    def _terms(self, gradient=False):
        """Cavitation and dispersion energies; they depend on the geometry alone."""
        if self.nonelectrostatic is None:
            return {'energy': 0., 'gradient': 0.}
        if self.cds is None or gradient and 'gradient' not in self.cds:
            if callable(self.nonelectrostatic):
                self.cds = self.nonelectrostatic(self.mol, gradient=gradient)
            else:
                self.cds = nonelectrostatic.solvation(self.mol, gradient=gradient,
                                                      **self.nonelectrostatic)
        return self.cds

    def _make_model(self, xp, s):
        def construct(cls, *args, **options):
            if self.solver == 'dense':
                return cls(xp, s, *args, **options)
            from . import _moist_krylov
            return _moist_krylov.build(self, xp, s, cls, *args, **options)

        eps = self.eps
        conductor = 1. if np.isinf(eps) else (eps-1.)/eps
        dielectric = 1. if np.isinf(eps) else (eps-1.)/(eps+1.)
        if self.method == 'C-PCM':
            return construct(_Conductor, conductor)
        if self.method == 'COSMO':
            return construct(_Conductor, 1. if np.isinf(eps) else (eps-1.)/(eps+.5))
        if self.method == 'DPCM-ORIGINAL':
            return construct(_OriginalField, dielectric)
        if self.method == 'DPCM':
            return construct(_Field, dielectric)
        if self.method == 'SLIC':
            obj = construct(_Interface, conductor, **self.slic)
            obj.newton_tol, obj.newton_maxiter = self.newton_tol, self.newton_maxiter
            obj.newton_info = self.solver_info['newton'] = dict(solves=0, iterations=0)
            return obj
        if self.method == 'LPB':
            return construct(_Layers, self.kappa, 0., 1./eps)
        if self.method == 'NLE':
            kappa = np.sqrt(eps/self.eps_inf)/self.correlation_length
            layers = _MixedLayers if self.nle_source == 'mixed' else _Layers
            return construct(layers, kappa, 1./eps, 1./self.eps_inf-1./eps)
        return construct(_Dielectric, dielectric, self.method == 'SS(V)PE')

    def _make_surface(self, ng, radii):
        """Construct the host cavity before assembling solvent operators."""
        return drop.for_molecule(
            self.mol, ng, method=self.surface_discretization_method, table=self.radii_table,
            scale=self.vdw_scale, probe=self.r_probe, blend=self.blend, radii=radii,
            scheme=self.scheme, dm=self._density, rho0=self.isovalue, xp=self._xp,
            width_table=self.width_table, switch_cutoff=self.switch_cutoff,
            wleb_prune=self.wleb_prune, drop_tolerance=self.drop_tolerance,
            cut_f=self.cut_f, cut_a=self.cut_a, cfc=self.cfc)

    def build(self, ng=None):
        if self.frozen:
            raise NotImplementedError('a frozen solvent is not supported')
        if self.follows_density and self._density is None:
            raise RuntimeError('an isodensity cavity needs a density matrix: call kernel(dm)')
        xp = self._xp
        radii, self._radii_pull = (None, None) if self.radii is None else self.radii(self.mol)
        n = gen_grid.LEBEDEV_ORDER[self.lebedev_order] if ng is None else ng
        s = self._host = self._make_surface(n, radii)
        self.surface = s if xp is np else {
            k: xp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in s.items()}
        self.solver_info = dict(solver=self.solver, storage=self.storage, solves=0, transpose_solves=0,
                                iterations=0, max_iterations=0, restarts=0, matvecs=0,
                                max_relative_residual=0.)
        self.model = self._make_model(xp, s)
        self._stored = self._matrix = self._fields = None
        if not self.model.normal and self.solver == 'iterative':
            from ._moist_krylov import Symmetric
            self._matrix = Symmetric(self.model, len(s['area']))
        elif not self.model.normal:
            m = self.model.matrix()
            # The energy v.M.v/2 contains the symmetric part only.
            self._matrix = .5*(m+m.T)
        self._exponent = np.full(len(s['area']), 1e16) if self.point_potential \
            else s['charge_exp']**2
        self._ri_fit = None
        if self.esp == 'ri':
            from ._moist_ri import Fit
            self._ri_fit = Fit(self)
        v, g = self._nuclear()
        self.v_grids_n = xp.asarray(v)
        self._vn_nuclear = xp.asarray(np.einsum('gx,gx->g', g, s['norm_vec']))
        self._intermediates = {}
        return self

    # ---- solute potential ---------------------------------------------------
    def _fresh(self, mf):
        """Independent solvent at the current solute geometry for response."""
        return type(self)(mf.mol, **self.settings())

    def _core_charges(self):
        """Effective nuclear charges consistent with the electronic AO density."""
        return self.mol.atom_charges().astype(float)

    def _nuclear(self, charge=None, dipole=None):
        """Potential of the nuclei and its gradient at the points.

        With charges and dipole vectors on the points: derivatives of their
        energy for the atoms, the points and the Gaussian exponents.
        """
        x, z = self.mol.atom_coords(), self._core_charges()
        d = self._host['grid_coords'][:, None]-x
        r = np.linalg.norm(d, axis=2)
        xi = np.repeat(np.sqrt(self._exponent)[:, None], len(x), axis=1)
        k, k1, k2, kx, k1x = _kernel(np, r, xi, 0.)
        e = d/r[..., None]
        if charge is None:
            return k @ z, np.einsum('ga,gax,a->gx', k1, e, z)
        along = np.einsum('gax,gx->ga', e, dipole)
        f = ((charge[:, None]*k1+along*(k2-k1/r))*z)[..., None]*e
        f += (k1/r*z)[..., None]*dipole[:, None]
        width = (charge[:, None]*kx+along*k1x) @ z
        return -f.sum(axis=0), f.sum(axis=1), 0.*width if self.point_potential else width

    def _three_center(self, block, name='int3c2e', aosym='s2ij'):
        """Integrals with the Gaussians, and with their gradients with respect to the points."""
        s, p = gaussian_shells(self._host['grid_coords'][block], self._exponent[block])
        name = self.mol._add_suffix(name)
        g = df.incore.aux_e2(self.mol, s, intor=name, aosym=aosym)
        if not self.model.normal:
            return g, None
        f = df.incore.aux_e2(self.mol, p, intor=name, aosym=aosym)
        return g, -f.reshape(f.shape[:-1]+(-1, 3))

    def _blocks(self, words):
        step = max(8, int(min(1e9, self.max_memory*2e5)/(8*words)))
        n = len(self._exponent)
        return [slice(i, min(i+step, n)) for i in range(0, n, step)]

    def _integrals(self):
        """Yield (block, potential, normal derivative) in packed AO pairs."""
        if self._stored is not None:
            yield from self._stored
            return
        npair = self.mol.nao*(self.mol.nao+1)//2
        normal = self.model.normal
        room = .4e6*max(0., self.max_memory-lib.current_memory()[0])
        keep = [] if 8.*npair*(1+normal)*len(self._exponent) < room else None
        for block in self._blocks(npair*(4 if normal else 1)):
            g, f = self._three_center(block)
            if normal:
                f = np.einsum('...gx,gx->...g', f, self._host['norm_vec'][block])
            if keep is not None:
                keep.append((block, g, f))
            yield block, g, f
        self._stored = keep

    def _potential(self, dms):
        """Electronic potential and normal derivative of densities (n, nao, nao)."""
        xp = self._xp
        if self._ri_fit is not None:
            return self._ri_fit.potential(dms), None
        if xp is not np and not self.model.normal:
            return self._gpu_potential(dms), None
        dms = host(dms)
        i, j = np.tril_indices(self.mol.nao)
        tri = dms[:, i, j]+dms[:, j, i]
        tri[:, i == j] *= .5
        v, vn = np.empty((2, len(dms), len(self._exponent)))
        for block, g, f in self._integrals():
            v[:, block] = -tri @ g
            if f is not None:
                vn[:, block] = -tri @ f
        return xp.asarray(v), xp.asarray(vn) if self.model.normal else None

    def _fock(self, q, m=None):
        """AO matrices of charges and normal dipoles (n, points)."""
        xp = self._xp
        if self._ri_fit is not None:
            return self._ri_fit.fock(q)
        if xp is not np and m is None:
            return self._gpu_fock(q)
        q = host(q)
        m = None if m is None else host(m)
        tri = np.zeros((len(q), self.mol.nao*(self.mol.nao+1)//2))
        for block, g, f in self._integrals():
            tri -= q[:, block] @ g.T
            if m is not None:
                tri -= m[:, block] @ f.T
        return xp.asarray(lib.unpack_tril(tri).reshape(len(q), self.mol.nao, self.mol.nao))

    # ---- interface ------------------------------------------------------------
    def _total(self, dm):
        dm = self._xp.asarray(dm)
        if dm.dtype.kind == 'c':
            raise NotImplementedError('real densities only')
        shape = (self.mol.nao, self.mol.nao)
        if dm.shape not in (shape, (1, *shape), (2, *shape)):
            raise ValueError('expected an AO density matrix or alpha and beta blocks')
        return dm if dm.ndim == 2 else dm.sum(axis=0)

    def _solute(self, dm):
        """Total solute potential and its normal derivative at the points."""
        if self.model is None:
            self.build()
        v, vn = self._potential(self._total(dm)[None])
        return v[0]+self.v_grids_n, None if vn is None else vn[0]+self._vn_nuclear

    def _get_vind(self, dms):
        if hasattr(self, '_ri_state'):
            return self._ri_state.evaluate(self, dms)
        v, vn = self._fields = self._solute(dms)
        if vn is None:
            q, m = self._matrix @ v, None
            e = .5*float(v @ q)
        else:
            full = self.model.charges(v, vn)
            q, mu = self.model.weights(v, vn, full)
            m = mu[None]
            e = .5*float(v @ full)+self.phi_static*self.mol.charge
            if self.method == 'SLIC' and self.solver == 'iterative':
                e += self.model.residual_energy
        self._intermediates.update(q_sym=q, v_grids=v)
        return e, self._fock(q[None], m)[0]

    def kernel(self, dm):
        """Polarization energy and its derivative with respect to the density."""
        self._follow(dm)
        self.e, self.v = self._get_vind(dm)
        self.e += self._terms()['energy']
        if self.follows_density:
            # The surface moves with the density.
            self.v = self.v+self._host.response(**self._surface_derivatives(self._density)[1])
        return self.e, self.v

    def charges(self, dm):
        """Apparent surface charges for an AO density."""
        self._follow(dm)
        return host(self.model.charges(*self._solute(dm))) if self.model else \
            self.build().charges(dm)

    def _B_dot_x(self, dms):
        """First-order solvent potential; SLIC refers to the last density of ``kernel``."""
        if self.follows_density:
            raise NotImplementedError('for an isodensity cavity use isodensity_hessian.fixed_derivatives')
        if self._fields is None:
            raise RuntimeError('evaluate the solvent at the reference density first')
        nao = self.mol.nao
        v, vn = self._potential(self._xp.asarray(dms).reshape(-1, nao, nao))
        if vn is None:
            return self._fock((self._matrix @ v.T).T).reshape(dms.shape)
        q, m = zip(*(self.model.response(*self._fields, a, b) for a, b in zip(v, vn)))
        return self._fock(self._xp.stack(q), self._xp.stack(m)).reshape(dms.shape)

    def grad(self, dm):
        """Explicit nuclear gradient (hartree/bohr) at a fixed AO density."""
        self._follow(dm)
        return self._gradient_at_surface(dm)

    def _gradient_at_surface(self, dm):
        """Use the contour already built at this exact density."""
        atoms, surface = self._surface_derivatives(self._total(dm))
        moved, radii = self._host.adjoint(radii=self.radii is not None, **surface)
        if radii is not None:
            moved = moved+self._radii_pull(radii)
        return atoms+moved+self._terms(True)['gradient']

    def _surface_derivatives(self, dm):
        """Nuclear derivatives at a fixed surface, and those for the surface."""
        v, vn = self._solute(dm)
        xp, model, s = self._xp, self.model, self._host
        # Surface operators at a fixed solute potential.
        terms = model.adjoint(v, vn)
        area = xp.asarray(s['area'])
        area1 = xp.zeros_like(area)+terms.get('area', 0.)

        def layer(pairs, w):
            """From W = D A to D and A."""
            nonlocal area1
            for a, b in pairs:
                area1 = area1+(w.T @ a)/area*b
            return [(a, area*b) for a, b in pairs]
        double = terms.get('D', [])+(layer(terms['W'], model.w) if 'W' in terms else [])
        free = self.storage == 'matrix_free'
        parts = [_operator_adjoint(xp, s, terms.get('S', []), double, matrix_free=free)]
        if 'Y' in terms:
            wk = model.wk if hasattr(model, 'wk') else TWO_PI*xp.eye(len(area))-model.outer
            double = layer(terms['Wk'], wk)
            parts.append(_operator_adjoint(xp, s, terms['Y'], double, model.kappa, matrix_free=free))
        out = {k: host(sum(p[k] for p in parts)) for k in parts[0]}
        # Solute potential and its normal derivative at fixed operators.
        if vn is None:
            q, m = host(self._matrix @ v), np.zeros(len(area))
        else:
            q = model.charges(v, vn)
            q, m = map(host, model.weights(v, vn, q))
        dipole = m[:, None]*s['norm_vec']
        nuclear = self._nuclear(q, dipole)
        electronic = self._electronic(dm, q, dipole)
        out['coords'] += nuclear[1]+electronic[1]
        out['exponent'] += nuclear[2]+electronic[2]
        if vn is not None:
            out['normals'] += m[:, None]*(self._nuclear()[1]+electronic[3])
        return nuclear[0]+electronic[0], dict(out, area=host(area1))

    def _electronic(self, dm, q, dipole):
        """Energy derivatives of charges and dipoles in the electronic potential for
        atoms, points and exponents, and the gradient of the potential at the points."""
        if self._ri_fit is not None:
            return self._ri_fit.gradient(dm, q, self.max_memory)
        dm = host(dm)
        dm = .5*(dm+dm.T)
        nao, normal, n = self.mol.nao, self.model.normal, len(q)
        ao, point, width, field = np.zeros((3, nao)), np.zeros((n, 3)), np.zeros(n), None
        if self._xp is not np and not normal:
            ao, point = self._gpu_forces(dm, q)
        else:
            field = np.zeros((n, 3))
            for block in self._blocks((12 if normal else 3)*nao*nao):
                g, f = self._three_center(block, 'int3c2e_ip1', 's1')
                t = np.einsum('xijg,ij->xig', g, dm)
                # Moving a point is minus moving all functions.
                field[block] = -2.*t.sum(axis=1).T
                t *= q[block]
                if normal:
                    t += np.einsum('xijgy,ij,gy->xig', f, dm, dipole[block], optimize=True)
                ao += 2.*t.sum(axis=2)
                point[block] = -2.*t.sum(axis=1).T
        if not self.point_potential:
            # The exponent derivative of the potential of a Gaussian is an overlap.
            for block in self._blocks((4 if normal else 1)*nao*nao):
                g, f = self._three_center(block, 'int3c1e', 's1')
                w = np.einsum('ijg,ij->g', g, dm)*q[block]
                if normal:
                    w += np.einsum('ijgy,ij,gy->g', f, dm, dipole[block], optimize=True)
                width[block] = -2./np.sqrt(np.pi)*(np.pi/self._exponent[block])**1.5*w
        atoms = np.array([ao[:, i:j].sum(axis=1) for i, j in self.mol.aoslice_by_atom()[:, 2:]])
        return atoms, point, width, field

    def hess(self, dm):
        """Solvent-only nuclear Hessian at fixed AO density, in Eh/bohr².

        Returns a host array ordered (atom, atom, xyz, xyz). Includes
        native cavity terms. Use mf.Hessian().kernel() for the relaxed
        total Hessian, including any pressure attached to the SCF.
        """
        if self.radii is not None:
            raise NotImplementedError(
                'fixed-density hess(dm) excludes per-atom radii. For a total DRACO '
                'Hessian use draco_hessian.analyze(mf) with a supported reference')
        if self.follows_density:
            from .isodensity_hessian import fixed_derivatives
        else:
            from .moist_hessian import fixed_derivatives
        return fixed_derivatives(dm, solvent=self, max_memory=self.max_memory)['hessian']


class Continuum(_Continuum, pcm.PCM):
    """Continuum model of a PySCF molecule; for the arguments see ``attach``."""
    _keys = pcm.PCM._keys | _Continuum._new
    _xp = np

    def __init__(self, mol, method='C-PCM', eps=78.3553, **settings):
        pcm.PCM.__init__(self, mol)
        self._set(method, eps, **settings)
        self.reset()

    def to_gpu(self):
        return _gpu_class()(self.mol, **self.settings())


_CACHE = {}


def _gpu_class():
    if 'class' in _CACHE:
        return _CACHE['class']
    import cupy
    from gpu4pyscf.gto import int3c1e, int3c1e_ip
    from gpu4pyscf.solvent import pcm as gpu_pcm

    class GPUContinuum(_Continuum, gpu_pcm.PCM):
        """The same with matrices on the GPU, and integrals too if v_n is not needed."""
        _keys = gpu_pcm.PCM._keys | _Continuum._new
        _xp = cupy

        def __init__(self, mol, method='C-PCM', eps=78.3553, **settings):
            gpu_pcm.PCM.__init__(self, mol)
            self._set(method, eps, **settings)
            self.reset()

        def build(self, ng=None):
            super().build(ng)
            if self.esp == 'ri':
                return self
            self.intopt = int3c1e.VHFOpt(self.mol)
            self.intopt.build(1e-14)
            return self

        def _grid(self):
            return self.surface['grid_coords'], cupy.asarray(self._exponent)

        def _gpu_potential(self, dms):
            x, w = self._grid()
            v = int3c1e.int1e_grids(self.mol, x, dm=dms, charge_exponents=w, intopt=self.intopt)
            return -v.reshape(len(dms), -1)

        def _gpu_fock(self, q):
            x, w = self._grid()
            v = int3c1e.int1e_grids(self.mol, x, charges=q, charge_exponents=w,
                                    intopt=self.intopt)
            return -v.reshape(len(q), self.mol.nao, self.mol.nao)

        def _gpu_forces(self, dm, q):
            x, w = self._grid()
            opt = int3c1e.VHFOpt(self.mol)
            opt.build(1e-14, aosym=False)
            args = dict(dm=cupy.asarray(dm), charges=cupy.asarray(q), direct_scf_tol=1e-14,
                        charge_exponents=w, intopt=opt)
            ao = int3c1e_ip.int1e_grids_ip1(self.mol, x, **args)
            point = int3c1e_ip.int1e_grids_ip2(self.mol, x, **args)
            return 2.*host(ao), host(point).T

        def to_cpu(self):
            return Continuum(self.mol, **self.settings())

    GPUContinuum.__name__ = GPUContinuum.__qualname__ = 'Continuum'
    _CACHE['class'] = GPUContinuum
    return GPUContinuum


def _separate_geometry(source, target):
    # reset(mol) mutates these helpers in place. A shared fit or grid
    # would evaluate the gas Hessian at the solution's coordinates.
    if source is not target:
        for key in ('with_solvent', 'with_pressure', 'with_df', 'grids', 'nlcgrids',
                    'cphf_grids', '_numint'):
            helper = getattr(source, key, None)
            if helper is not None and getattr(target, key, None) is helper:
                setattr(target, key, copy(helper))
    return target


def _mixin(base):
    """SCF mixin on top of the solvent mixin of PySCF or GPU4PySCF."""
    if base in _CACHE:
        return _CACHE[base]
    where = 'on this cavity'

    class SCFWithContinuum(base):
        def as_scanner(self):
            # PySCF scanners shallow-copy the SCF attributes. Resetting a
            # shared solvent would move the parent's surface and CDS too.
            return _separate_geometry(self, super().as_scanner())

        def undo_solvent(self):
            name = self.with_solvent.__class__.__name__
            obj = lib.view(self, lib.drop_class(self.__class__, SCFWithContinuum, name))
            del obj.with_solvent
            return obj

        def gen_response(self, mo_coeff=None, mo_occ=None, singlet=None, *args, **kwargs):
            mo_occ = self.mo_occ if mo_occ is None else mo_occ
            mo_coeff = self.mo_coeff if mo_coeff is None else mo_coeff
            spin = getattr(mo_occ, 'ndim', 2) == 2 or isinstance(self, scf.rohf.ROHF)
            first = (mo_coeff, mo_occ) if spin else (mo_coeff, mo_occ, singlet)
            vind = self.undo_solvent().gen_response(*first, *args, **kwargs)
            solvent = self.with_solvent
            if solvent.follows_density:
                raise NotImplementedError('use the dedicated isodensity Hessian or electric response driver')

            def with_solvent(dm1):
                v = vind(dm1)
                if not solvent.equilibrium_solvation or (not spin and singlet is False):
                    return v
                return v+solvent._B_dot_x(dm1[0]+dm1[1] if spin else dm1)
            return with_solvent

        # Backend-specific solvent mixins supply one conversion direction.
        if hasattr(base, 'to_cpu'):
            def Gradients(self):
                if getattr(self, 'only_dfj', False):
                    from ._moist_ri import gpu_gradient
                    return gpu_gradient(self)
                return super().Gradients()

            def to_cpu(self):
                return attach(self.undo_solvent().to_cpu(), **self.with_solvent.settings())
        else:
            def to_gpu(self):
                return attach(self.undo_solvent().to_gpu(), **self.with_solvent.settings())

        density_fit = _first('density_fit')
        PCM = _first('PCM')
        SMD = _first('SMD')
        x2c = x2c1e = sfx2c1e = _first('sfx2c1e')

        def Hessian(self):
            """Equilibrium Hessian for fixed radii, isodensity or native DRACO conductors."""
            if self.with_solvent.follows_density:
                from .isodensity_hessian import Hessian
            elif self.with_solvent.nle_source == 'mixed':
                from .nle_hessian import Hessian
            elif self.with_solvent.radii is not None:
                from .draco_hessian import Hessian
            else:
                from .moist_hessian import Hessian
            return Hessian(self)

        TDA = TDHF = TDDFT = CasidaTDDFT = _missing('linear-response TDDFT', where)
        MP2 = CISD = CCSD = CASCI = CASSCF = _missing('a correlated method', where)
    _CACHE[base] = SCFWithContinuum
    return SCFWithContinuum


def attach(mf, method='C-PCM', eps=78.3553, **settings):
    """Add a continuum model to a molecular RHF, UHF, ROHF, RKS, UKS or ROKS object.

    method : 'C-PCM', 'COSMO', 'IEF-PCM', 'SS(V)PE', 'DPCM', 'DPCM-ORIGINAL',
             'LPB', 'NLE', 'SLIC'.
    eps : static dielectric constant.
    kappa : LPB inverse Debye length (1/bohr). An explicit value takes
        precedence over ionic_strength and temperature, including kappa=0.
    ionic_strength, temperature : LPB ionic strength (mol/L) and solvent
        temperature (K, default 298.15). Without kappa, ionic_strength is
        required. See ``debye_kappa`` and ``moist_lpb.parameter_derivatives``.
    eps_inf, correlation_length : NLE, optical dielectric constant and length (bohr).
    refractive_index : for NLE the optical dielectric constant defaults to
        the square of this index. An explicit eps_inf takes precedence.
        See ``moist_nle.parameter_derivatives`` for material derivatives.
    nle_source : NLE, 'potential' (default) reconstructs the normal trace
        from the potential. 'mixed' uses the supplied normal derivative
        on the difference of Yukawa and Laplace single layers and solves
        the discrete three-field equations for the reaction traces.
    slic, phi_static : SLIC, dictionary of alpha, beta, gamma[, mu] with the field
        in atomic units, for example ``SLIC_WATER``, and static potential (hartree/e).
    newton_tol, newton_maxiter : SLIC relative charge-density residual
        and maximum Newton steps (1e-10 and 50). The nonlinear solve has
        its own statistics in ``solver_info['newton']``.
    cavity : 'DROP' (default), 'CFC-DROP', 'ISODENSITY', 'ISWIG' or 'SWIG'.
    cfc : optional mapping of a1, a2, c or a triple for CFC-DROP. Defaults
        to (-15, -9, 5), with scheme='ORCA7' and wleb_prune=2.
        The isodensity surface follows the density in every SCF cycle.
    isovalue : its density in atomic units, 0.001 by default.
    nonelectrostatic : solvent name or arguments of ``nonelectrostatic.solvation``, for
        cavitation and dispersion energies. A callable (mol, gradient=False)
        can supply geometry-only terms such as SMD CDS. It returns a dict
        with energy (Eh) and, on request, gradient (Eh/bohr, atoms by 3).
        These terms enter the solvent energy and are cleared on reset.
    blend : k (1/bohr) and the one-, two-, three-body weights of the SvdW surface.
    esp : 'ri' for a variational Coulomb fit of the full density at point
        sites. First apply density_fit(auxbasis=..., only_dfj=True). Its
        auxiliary basis supplies ri_auxbasis. See moist_ri for the separate
        incremental protocol and its reported gradient.
    wleb_prune : explicit ORCA7 angular pruning level 0 to 5 on DROP, CFC-DROP or ISODENSITY.
        None keeps the original area screening. See drop.build.
    drop_tolerance : ORCA7 level-0 numerical cutoff parameter (default 1.e-10).
    cut_f, cut_a : opt into MOIST screening on fixed-radius ISWIG. Positive
        cut_a (bohr²) takes priority over cut_f. Pass cut_a=0 for MOIST
        defaults. Omit both for the PySCF selection rule.
    scheme : DROP anchors with several projections: 'DROP' (default), 'ORCA7' or 'MOIST2',
        see ``drop.SCHEMES``.
    lebedev_order (29, 302 points), vdw_scale (1.2), r_probe (Angstrom),
    radii_table : a table (bohr, by nuclear charge) as in PySCF's PCM,
        or a moist_radii.RadiiSet with fixed per-atom overrides. A RadiiSet
        also selects MOIST's iSwiG screening when no cutoff was specified.
    radii : geometry-dependent radii instead of the table,
        a function of the molecule that returns the radii of the atoms (bohr) and a
        function from dE/dR to the nuclear gradient.
    width_table, switch_cutoff : per-atom ISWIG surfaces can use jcp2005
        (default) or jpcb2005 widths and a fixed minimum switching factor
        instead of a threshold on area.
    point_potential : couple point instead of Gaussian charges to the solute.
    solver : 'dense' (default) for LU, or 'iterative' for restarted GMRES.
    storage : 'dense' or 'matrix_free'. The latter recomputes boundary
        rows during GMRES and requires solver='iterative'. Analytic
        Hessians still need explicit derivative tables.
    solver_tol, solver_maxiter : true relative residual (1e-11) and maximum
        number of iterations (1000) for each linear right hand side.
    solver_restart, solver_block_size : restart length (100) and maximum
        surface points per local Jacobi block (64).

    Apply density fitting before this call, and a pressure model after it.
    """
    if hasattr(mf, 'with_solvent'):
        raise ValueError('a solvent model is already attached')
    if hasattr(mf, 'with_pressure'):
        raise ValueError('attach the solvent before the pressure model')
    gpu = any(c.__module__.startswith('gpu4pyscf.') for c in type(mf).__mro__)
    if gpu:
        from gpu4pyscf.scf import hf
        from gpu4pyscf.solvent import _attach_solvent as solvation
        kind = hf.SCF
    else:
        solvation, kind = _attach_solvent, scf.hf.SCF
    names = [c.__name__ for c in type(mf).__mro__]
    if not isinstance(mf, kind) or 'HF1e' in names:
        raise ValueError('an iterative SCF object is required')
    if hasattr(mf, 'cell') or any(k in c for c in names for k in ('GHF', 'GKS', 'DHF')):
        raise NotImplementedError('molecular restricted and unrestricted references only')
    if settings.get('esp') == 'ri':
        from ._moist_ri import _basis
        _basis(mf, settings)
    if gpu and getattr(mf, 'only_dfj', False):
        from . import patch
        patch('fastdfj')
    model = (_gpu_class() if gpu else Continuum)(mf.mol, method, eps, **settings)
    mixin = _mixin(solvation.SCFWithSolvent)
    return lib.set_class(mixin(mf, model), (mixin, mf.__class__),
                         'Continuum'+mf.__class__.__name__)


def gsolv(mf, method='C-PCM', eps=78.3553, *, optimize=False, thermal=False, **settings):
    """Solvation free energy E(solution)-E(gas) from a gas-phase and a solution run.

    mf : gas-phase SCF object. method, eps and settings: as in ``attach``. With
    optimize=True the geometry is relaxed in both phases with geomeTRIC.
    Returns a dictionary (hartree): the energies, the model energy with its
    nonelectrostatic part, the polarization of the solute, the relaxation of
    its geometry, and both SCF objects. dgsolv always denotes the electronic
    difference. Set thermal=True with optimize=True to compute both Hessians
    and add dgsolv_T in the same ideal-gas standard state. A dictionary of
    moist_thermo.kernel options also enables this calculation, for example
    thermal={'temperature': [250., 298.15], 'quasi_rrho': False}. The top-level
    thermal and dgsolv_T correspond to the first (T, P) state. See
    thermochemistry['states'] for the full grid and all corrections.
    """
    if thermal is not False:
        if thermal is True:
            thermal = {}
        if not isinstance(thermal, dict):
            raise ValueError('thermal must be a boolean or a dictionary of thermochemistry options')
        if not optimize:
            raise ValueError('thermal GSOLV requires optimize=True')
        from . import moist_thermo
        moist_thermo._mass(mf.mol, thermal.get('mass'))
        moist_thermo._options(**{k: v for k, v in thermal.items() if k != 'mass'})

    def run(m, dm0=None):
        m.kernel(dm0)
        if not m.converged:
            raise RuntimeError('SCF not converged')
        return m

    def relax(m):
        from pyscf.geomopt.geometric_solver import kernel
        method = m
        if thermal is not False and hasattr(m, 'xc'):
            method = m.nuc_grad_method().as_scanner()
            method.grid_response = True
        done, mol = kernel(method)
        if not done:
            raise RuntimeError('geometry not converged')
        return run(m.reset(mol))

    def clone(m):
        return _separate_geometry(m, m.copy())

    solution = attach(clone(mf), method, eps, **settings)
    gas = run(clone(mf))
    if optimize:
        gas = relax(gas)
        solution.reset(gas.mol)
    run(solution, gas.make_rdm1())
    relaxation = 0.
    if optimize:
        solution = relax(solution)
        # The gas-phase energy at the geometry in solution.
        moved = run(clone(gas).reset(solution.mol), solution.make_rdm1())
        relaxation = float(moved.e_tot-gas.e_tot)
    model = float(solution.scf_summary['e_solvent'])
    total = float(solution.e_tot-gas.e_tot)
    out = dict(e_gas=float(gas.e_tot), e_solution=float(solution.e_tot), dgsolv=total,
               model=model, nonelectrostatic=solution.with_solvent._terms()['energy'],
               polarization=total-model-relaxation, relaxation=relaxation,
               dgsolv_kcal=total*nist.HARTREE2J*constants.N_A/4184., gas=gas, solution=solution)
    if thermal is not False:
        report = moist_thermo.kernel(gas, solution, **thermal)
        out['thermochemistry'] = report
        for key in ('temperature', 'pressure', 'thermal', 'g_gas', 'g_solution',
                    'dgsolv_T', 'dgsolv_T_kcal'):
            out[key] = report[key]
    return out
