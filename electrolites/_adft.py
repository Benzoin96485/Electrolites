"""Variational two-density X-alpha fitting in Gaussian bases.

The rightmost index of the AAB integrals is whitened by the B overlap.
In that metric b can be eliminated exactly before solving for a.  See
docs/M6_ADFT.md for conventions, parameter provenance and derivatives.
"""
from dataclasses import dataclass
from numbers import Integral
import re

import numpy as np
from scipy import linalg
from pyscf import df, gto, lib
from pyscf.data import elements

from ._population import array_module, host
from .rpa import _Fit, _by_atom


CX = -(6 / np.pi) ** (1 / 3)

# XAlpha values in the SCF settings of atomic groups with ADFT(HF/CC),
# ORCA 7.0.0, atomic number order. Restrict to the documented ranges.
_ALPHA = {
    'hf': (.778440, .773830, .772207, .768691, .761455, .753428,
           .745898, .741050, .735879, .730957, .730327, .729233,
           .728115, .726841, .725537, .724351, .723073, .721829,
           .720894, .719836, .718130, .716816, .715369, .712837,
           .712720, .710430, .709191, .707932, .706871, .706780,
           .706865, .706780, .706609, .706404, .706133, .705842),
    'cc': (.777000, .804000, .790500, .794500, .785000, .775000,
           .765700, .762500, .758000, .753200, .754775, .746240,
           .744400, .742530, .740720, .739670, .738500, .737250,
           .729700, .729100, .731900, .728100, .726800, .725100,
           .723200, .722950, .722350, .721270, .720500, .719930),
}


def _number(x):
    if not isinstance(x, (str, Integral)):
        raise ValueError('ADFT: expected an element symbol or atomic number')
    if isinstance(x, str):
        x = elements.ELEMENTS_PROTON.get(x.upper(), 0)
    if not 1 <= x < len(elements.ELEMENTS):
        raise ValueError('ADFT: unknown element in alpha')
    return x


def alphas(mol, alpha):
    """Per-atom Slater exchange parameters. Missing explicit entries use 2/3."""
    z = [_number(mol.atom_pure_symbol(i)) for i in range(mol.natm)]
    if isinstance(alpha, str):
        key = alpha.lower()
        if key == 'xalpha':
            alpha = 2 / 3
        else:
            if key not in _ALPHA or max(z) > len(_ALPHA[key]):
                raise ValueError('ADFT: supported alpha presets are xalpha, HF (H-Kr), CC (H-Zn)')
            alpha = [_ALPHA[key][i - 1] for i in z]
            return np.array(alpha)
    if isinstance(alpha, dict):
        data = {_number(k): float(v) for k, v in alpha.items()}
        if len(data) != len(alpha):
            raise ValueError('ADFT: duplicate alpha parameter')
        alpha = [data.get(i, 2 / 3) for i in z]
    elif np.isscalar(alpha):
        alpha = [float(alpha)] * len(z)
    else:
        raise ValueError('ADFT: alpha must be a scalar, a dictionary or a preset')
    a = np.array(alpha)
    if not (np.isfinite(a) & (a > 0)).all():
        raise ValueError('ADFT: alpha must be finite and positive')
    return a


def x_basis_from_output(text):
    """Read NewAuxXGTO blocks in ORCA PrintBasis text into a PySCF basis.

    Supply this as ``x_basis``. Only primitive exponents and angular momenta
    are needed for the two uncontracted exchange fits.
    """
    basis = {}
    for sym, body in re.findall(r'(?m)^\s*NewAuxXGTO\s+(\w+)\s*\n(.*?)^\s*end;',
                                text, flags=re.S):
        shells = []
        lines = iter(x.split() for x in body.splitlines() if x.strip())
        for ang, count in lines:
            lval = 'SPDFGHIK'.index(ang)
            for n in range(1, int(count) + 1):
                row = next(lines, [])
                if len(row) < 3 or int(row[0]) != n:
                    raise ValueError('ADFT: malformed NewAuxXGTO shell')
                exponent = float(row[1].replace('D', 'E'))
                if not 0 < exponent < np.inf:
                    raise ValueError('ADFT: invalid NewAuxXGTO exponent')
                shells.append([lval, [exponent, 1.]])
        if not shells or sym in basis:
            raise ValueError('ADFT: empty or repeated NewAuxXGTO block')
        basis[sym] = shells
    if not basis:
        raise ValueError('ADFT: no NewAuxXGTO blocks found')
    return basis


def _auxmol(mol, basis):
    aux = df.addons.make_auxmol(mol, basis)
    if np.any(np.diff(aux.aoslice_by_atom()[:, 2:], axis=1) == 0):
        raise ValueError('ADFT: missing auxiliary basis on one or more atoms')
    return aux


def _auxiliaries(mol, auxbasis, x_basis, lmax_j, lmax_x):
    if any(not isinstance(n, Integral) or n < 0 for n in (lmax_j, lmax_x)):
        raise ValueError('ADFT: lmax_j and lmax_x must be nonnegative integers')
    jb = _auxmol(mol, auxbasis)._basis
    xb = jb if x_basis is None else _auxmol(mol, x_basis)._basis
    jmol = _auxmol(mol, {k: [s for s in v if s[0] <= lmax_j] for k, v in jb.items()})

    def scaled(factor):
        data = {}
        for k, v in xb.items():
            data[k] = [[ang, [e if ang else factor * e, 1.]]
                       for ang, (e, _) in gto.uncontract(v) if ang <= lmax_x]
            if not any(shell[0] == 0 for shell in data[k]):
                raise ValueError('ADFT: need s functions in the exchange basis')
        return _auxmol(mol, data)
    return jmol, scaled(1 / 3), scaled(2 / 3)


@dataclass(frozen=True)
class SpinFit:
    """One spin's stationary solution, with b in the original B basis."""
    a: np.ndarray
    b: np.ndarray
    energy: float
    iterations: int
    residual: float
    _h: np.ndarray
    _chol: np.ndarray | None

    def response(self, dq):
        """Delta a = M^-1 delta q, with optional leading batch axes."""
        if self._chol is None:
            if np.any(dq):
                raise ValueError('ADFT: singular response for changes to an empty spin')
            return np.zeros_like(dq)
        rhs = dq.reshape(-1, self.a.size)
        return linalg.cho_solve((self._chol, True), rhs.T).T.reshape(dq.shape)


def _step(m, g):
    """Newton direction, with positive modified curvature away from a minimum."""
    try:
        chol = np.linalg.cholesky(m)
    except np.linalg.LinAlgError:
        e, v = np.linalg.eigh(m)
        return -v @ ((v.T @ g) / np.maximum(abs(e), 1e-10 * abs(e).max()))
    return linalg.cho_solve((chol, True), -g)


def _line_search(z, w, curvature, slope):
    """Minimize the *exact* quartic along the descent ray.

    The whitened density b(t) is u + 2 t z + t^2 w. Compare changes rather
    than total energies to retain accuracy in the last Newton iterations.
    """
    c4 = w @ w
    c3 = 3 * (w @ z)
    roots = np.roots([c4, c3, curvature, slope])
    steps = roots.real[(roots.imag == 0) & (roots.real > 0)]
    if not steps.size:
        raise RuntimeError('ADFT: could not find a descent step for exchange')
    delta = steps * (slope + steps * (.5 * curvature + steps * (c3 / 3 + steps * c4 / 4)))
    return steps[delta.argmin()]


class Fit:
    """In-core three-center integrals and exchange fit for one geometry."""

    def __init__(self, mol, auxbasis, x_basis, alpha, lmax_j, lmax_x, max_memory, backend):
        self.mol = mol
        self.alpha = alphas(mol, alpha)
        self.jmol, self.amol, self.bmol = _auxiliaries(
            mol, auxbasis, x_basis, lmax_j, lmax_x)
        n, j, a, b = (m.nao for m in (mol, self.jmol, self.amol, self.bmol))
        peak = 8e-6 * (n*n*(3*j+2*a) + 3*a*a*b + 8*(a*a+b*b+j*j))
        if peak > max_memory:
            raise MemoryError(f'ADFT: in-core fit needs about {peak:.0f} MB. '
                              'Reduce auxiliary basis or raise max_memory.')
        self.jfit = _Fit(mol, self.jmol)
        self.j3 = lib.unpack_tril(np.ascontiguousarray(self.jfit.eri.T)).reshape(j, n*n)
        scale = np.repeat((1.5 * self.alpha)**(3/8),
                          np.diff(mol.aoslice_by_atom()[:, 2:], axis=1).ravel())
        self.scale = np.outer(scale, scale)
        ov = df.incore.aux_e2(mol, self.amol, intor='int3c1e')
        self.o = (ov * self.scale[:, :, None]).reshape(n*n, a).T.copy()
        self.low = np.linalg.cholesky(self.bmol.intor('int1e_ovlp', hermi=1))
        t = df.incore.aux_e2(self.amol, self.bmol, intor='int3c1e')
        t = linalg.solve_triangular(self.low, t.reshape(a*a, b).T, lower=True)
        self.w = np.ascontiguousarray(t.T.reshape(a, a, b))
        self.s = np.repeat(self.amol._bas[:, gto.ANG_OF] == 0, np.diff(self.amol.ao_loc))
        self.diag = np.einsum('iik,iik->i', self.w, self.w)
        if backend == 'gpu':
            import cupy as cp
            # Keep the cubic tensor resident. SCF, small Newton solves,
            # integral generation and nuclear derivatives remain on CPU.
            self.w = cp.asarray(self.w)

    def contract_a(self, a):
        """First-index contraction of W for one vector or a batch."""
        xp = array_module(self.w)
        n, _, m = self.w.shape
        out = xp.asarray(a) @ self.w.reshape(n, -1)
        return host(out).reshape(*a.shape[:-1], n, m)

    def _contract_b(self, u):
        xp = array_module(self.w)
        n, _, m = self.w.shape
        return host(self.w.reshape(n*n, m) @ xp.asarray(u)).reshape(n, n)

    def j(self, dm):
        pair = dm.reshape(-1, self.mol.nao**2)
        fitted = self.jfit.fit(pair @ self.j3.T)[1]
        return (fitted @ self.j3).reshape(dm.shape)

    def q(self, dm):
        return dm.reshape(*dm.shape[:-2], -1) @ self.o.T

    def vx(self, a):
        return (CX * (a @ self.o)).reshape(*a.shape[:-1], self.mol.nao, self.mol.nao)

    def _b(self, u):
        return linalg.solve_triangular(self.low, u, lower=True, trans='T')

    def solve(self, q, tol, maxiter, guess=None):
        if not np.any(q):
            h = np.zeros(self.w.shape[1:])
            return SpinFit(q.copy(), np.zeros(h.shape[1]), 0., 0, 0., h, None)
        # Overall scale follows from homogeneity of Phi(a) along a fixed ray.
        a = np.zeros_like(q) if guess is None else guess.copy()
        if a @ q <= 0:
            a = np.cbrt(np.maximum(q, 0.) / self.diag) * self.s
        if a @ q <= 0:
            raise ValueError('ADFT: exchange fit needs a physical spin density')
        u = a @ self.contract_a(a)
        a *= np.cbrt((a @ q) / (u @ u))
        for it in range(maxiter + 1):
            h = self.contract_a(a)
            u = a @ h
            g = h @ u - q
            m = self._contract_b(u) + 2 * h @ h.T
            residual = float(abs(g).max())
            if residual <= tol:
                # A singular or indefinite electronic Hessian cannot be used
                # as if it were a stationary minimum in response calculations.
                chol = np.linalg.cholesky(m)
                energy = CX * (a @ q - .25 * u @ u)
                return SpinFit(a, self._b(u), float(energy), it, residual, h, chol)
            if it < maxiter:
                da = _step(m, g)
                z = da @ h
                t = da @ self.contract_a(da)
                a += _line_search(z, t, da @ m @ da, da @ g) * da
        raise RuntimeError(f'ADFT: exchange fit failed in {maxiter} steps '
                           f'(residual {residual:.3g}, target {tol:.3g})')

    def j_gradient(self, total, delta=None):
        """Derivative of E_J(total), or of its variation along delta."""
        rho = self.jfit.fit(self.j3 @ total.ravel())[1]
        if delta is None:
            d3 = total[:, :, None] * rho
            gt = .5 * np.outer(rho, rho)
        else:
            drho = self.jfit.fit(self.j3 @ delta.ravel())[1]
            d3 = delta[:, :, None] * rho + total[:, :, None] * drho
            gt = np.outer(rho, drho)
        return self.jfit.grad(d3, gt)

    def x_gradient(self, densities, fits, delta=None):
        """Skeleton gradient for a spin block or the spin sum.

        With delta, return the variation of that gradient with respect to
        the AO density. This term is needed also for fully relaxed dRPA.
        """
        ao_terms, a_terms = [], []
        bb = np.zeros((self.bmol.nao, self.bmol.nao))
        for i, (density, fit) in enumerate(zip(densities, fits)):
            a, b = fit.a, fit.b
            if delta is None:
                ao_terms.append((self.scale * density, a))
                a_terms.append((np.outer(a, a), b))
                bb += np.outer(b, b)
            else:
                p = delta[i]
                da = fit.response(self.q(p))
                db = self._b(2 * da @ fit._h)
                ao_terms.extend(((self.scale * p, a), (self.scale * density, da)))
                ab = np.outer(da, a)
                a_terms.extend(((ab + ab.T, b), (np.outer(a, a), db)))
                bb += np.outer(db, b) + np.outer(b, db)
        return self._x_skeleton(ao_terms, a_terms, bb)

    def x_kernel_gradient(self, densities, fits, transitions):
        """Nuclear and density derivatives of sum_s T_s K_x[P_s] T_s.

        All inputs refer to one spin and are held fixed in the AO basis.
        Dots below are along the density perturbation P_s + t T_s.
        The same second-order fit response enters the two derivatives.
        """
        ao_terms, a_terms, d2a = [], [], []
        bb = np.zeros((self.bmol.nao, self.bmol.nao))
        for p, f, t in zip(densities, fits, transitions):
            a, b, h = f.a, f.b, f._h
            da = f.response(self.q(t))
            dh = self.contract_a(da)
            u1 = 2 * (da @ h)
            db = self._b(u1)
            # M a'' = -2 H' u' - 2 H (H'^T a'), u = H^T a.
            dda = -2 * f.response(dh @ u1 + h @ (da @ dh))
            ddb = 2 * self._b(dda @ h + da @ dh)
            d2a.append(dda)
            ao_terms.extend(((self.scale * p, dda), (2 * self.scale * t, da)))
            aa = np.outer(dda, a)
            ab = np.outer(da, a)
            a_terms.extend(((aa + aa.T + 2 * np.outer(da, da), b),
                            (2 * (ab + ab.T), db), (np.outer(a, a), ddb)))
            bb += np.outer(ddb, b) + np.outer(b, ddb) + 2 * np.outer(db, db)
        return self._x_skeleton(ao_terms, a_terms, bb), self.vx(np.array(d2a))

    def _x_skeleton(self, ao_terms, a_terms, bb):
        f = np.einsum('xij,ij->xi', self.bmol.intor('int1e_ipovlp'), bb)
        return CX * (_overlap3_grad(self.mol, self.amol, ao_terms)
                     - .5 * _overlap3_grad(self.amol, self.bmol, a_terms)
                     - .5 * _by_atom(self.bmol, f))


def _overlap3_grad(first, last, terms):
    """Derivative of sum_ijk D_ij c_k <i j k>, D symmetric.

    The third-center contribution follows from translational invariance.
    Generate its density in slices to avoid a further cubic array.
    """
    ia = np.zeros((3, first.nao))
    ik = np.zeros((3, last.nao))
    mol = first + last
    n = first.nbas
    for lo, hi in lib.prange(0, last.nbas, 8):
        p, q = last.ao_loc[lo], last.ao_loc[hi]
        den = sum(d[:, :, None] * c[p:q] for d, c in terms)
        ip = mol.intor('int3c1e_ip1', shls_slice=(0, n, 0, n, n+lo, n+hi))
        ia -= 2 * np.einsum('xijk,ijk->xi', ip, den)
        ik[:, p:q] += 2 * np.einsum('xijk,ijk->xk', ip, den)
    return _by_atom(first, ia) + _by_atom(last, ik)
