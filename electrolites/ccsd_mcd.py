"""Damped CCSD orbital MCD, including analytic complex-frequency derivatives.

The optical legs have frequencies -z and z. The magnetic leg is static.
The field derivative is taken at fixed orbitals. See docs/M6_CCSD_MCD.md.
"""
from typing import NamedTuple

import numpy as np

from . import _cc_mcd as common
from . import cc_polarizability as lr
from . import ccsd_quadratic as qr
from ._population import host

__all__ = ['mcd']


def _active_zeeman(mycc, c, point):
    """Return K in the same active ordering as the electric amplitudes."""
    xp, n = c.xp, sum(c.t1.shape)
    ao = xp.asarray(common._orbital(mycc.mol, point))
    mask = mycc.get_frozen_mask()
    if isinstance(c, lr._Restricted):
        mo = xp.asarray(mycc.mo_coeff)[:, xp.asarray(mask)]
        return mo.T @ ao @ mo
    mo = [xp.asarray(m)[:, xp.asarray(keep)] for m, keep in zip(mycc.mo_coeff, mask)]
    nv = [m.shape[1]-o for m, o in zip(mo, mycc.nocc)]
    spin = lr._orbital_spin(mycc.nocc, nv)
    k = xp.zeros((3, n, n))
    for s in (0, 1):
        idx = xp.asarray(np.flatnonzero(spin == s))
        k[:, idx[:, None], idx] = mo[s].T @ ao @ mo[s]
    return k


class _Leg(NamedTuple):
    z: complex
    sign: int
    ops: list
    directions: list
    slopes: list | None


def _alpha(c, minus, plus):
    """Recover physical alpha from already solved optical directions."""
    a = c.xp.empty((3, 3), dtype=complex)
    for i, (v, x) in enumerate(zip(minus.ops, minus.directions)):
        for j, (w, y) in enumerate(zip(plus.ops, plus.directions)):
            a[i, j] = (qr._multiplier(c, v, x, y) + qr._reference(c, w, x[0])
                       + qr._dual(c, qr._dipole_jac(c, w, x[0])))
    return -.5*host(a+a.T)


class _Response:
    """Eliminate each first Lambda variation by a mixed second right solve."""

    def __init__(self, c, electric, sources, magnetic, settings, damped, slopes):
        self.c, self.settings = c, settings
        self.q = qr._nonlinear(c, damped)
        self.electric, self.sources, self.slopes = electric, sources, slopes
        self.err = np.zeros((2, 2))  # [slope, second order]
        self.defect = 0.
        rhs = [lr._source(c, c.operator(v)) for v in magnetic]
        self.static = self._leg(magnetic, rhs, 0j, 0)
        self.magnetic_residual = self.err[0, 0]

    def _solve(self, rhs, z, second=False, slope=False):
        sol, err, defect = qr._solve(self.c, rhs, z, self.settings)
        key = int(slope), int(second)
        self.err[key] = max(self.err[key], err)
        self.defect = max(self.defect, defect)
        if self.defect > 1.e-4:
            raise ValueError(f'the Lambda amplitudes do not match this CCSD state ({self.defect:.1e})')
        return sol

    def _leg(self, ops, source, z, sign):
        q = self.q

        def direction(x):
            return qr._direction(q, tuple(p.astype(q.t1.dtype, copy=False) for p in x))

        v = [q.operator(op.astype(q.t1.dtype, copy=False)) for op in ops]
        x = self._solve(source, z)
        dx = None
        if sign and self.slopes:
            derivative = self._solve([(-sign*a, -sign*b) for a, b in x], z, slope=True)
            dx = [direction(t) for t in derivative]
        return _Leg(z, sign, v, [direction(t) for t in x], dx)

    def _part(self, a, b, d):
        """One cyclic term with outer leg a and inner pair b,d."""
        q = self.q
        # Derivatives of the G and F^a terms, followed by the derivative of
        # (eta^a + F x_a) u_bd. Only amplitudes depend on frequency.
        p = q.xp.zeros((2 if self.slopes else 1, 3, 3, 3), dtype=q.t1.dtype)
        rhs, drhs = [], []

        def add(pair, vy, vt, y, t):
            # The derivative of a one-body direction is (0, x').
            differentiated = vy is None or vt is None
            source, h, weights = qr._pair(q, vy, vt, y, t)
            for i, (v, x) in enumerate(zip(a.ops, a.directions)):
                pair[int(differentiated), i] += (
                    qr._dipole_second(q, v, y[0], t[0])+qr._third(q, h, weights, x[0]))
                if not differentiated and a.slopes:
                    pair[1, i] += qr._third(q, h, weights, a.slopes[i][0])
            return source

        for j, y in enumerate(b.directions):
            for k, t in enumerate(d.directions):
                pair = p[:, :, j, k]
                rhs.append(add(pair, b.ops[j], d.ops[k], y, t))
                if self.slopes:
                    terms = []
                    if b.slopes:
                        terms.append(add(pair, None, d.ops[k], b.slopes[j], t))
                    if d.slopes:
                        terms.append(add(pair, b.ops[j], None, y, d.slopes[k]))
                    drhs.append(lr._sum(*terms))

        sol = self._solve(rhs, -a.z, second=True)
        del rhs
        if self.slopes:
            # (J + z_a) u' = -R' - z_a' u. Even when z=0 the last
            # term matters for the two signed optical endpoints.
            if a.sign:
                for k, u in enumerate(sol):
                    drhs[k] = tuple(r+a.sign*x for r, x in zip(drhs[k], u))
            deriv = self._solve(drhs, -a.z, second=True, slope=True)
            del drhs
        for index, u in enumerate(sol):
            j, k = divmod(index, 3)
            full = qr._direction(q, u)
            if self.slopes:
                change = qr._direction(q, deriv[index])
            for i, (v, dx) in enumerate(zip(a.ops, a.directions)):
                p[0, i, j, k] += qr._multiplier(q, v, dx, full)
                if self.slopes:
                    p[1, i, j, k] += qr._multiplier(q, v, dx, change)
                    if a.slopes:
                        p[1, i, j, k] += qr._multiplier(q, None, a.slopes[i], full)
        return p

    def point(self, z):
        a = self._leg(self.electric, self.sources, -z, -1)
        b = self._leg(self.electric, self.sources, z, 1)
        d = self.static
        alpha = _alpha(self.q, a, b)
        if not z and not self.slopes:
            return alpha.real, np.zeros((3,)*3, complex), None
        g = self._part(a, b, d)
        g += self._part(b, d, a).transpose(0, 3, 1, 2)
        g += self._part(d, a, b).transpose(0, 2, 3, 1)
        chi = common._magnetic_tensor(host(g[0])) if z else np.zeros((3,)*3, complex)
        slope = common._magnetic_tensor(host(g[1])) if self.slopes else None
        if not z.real:
            alpha, chi = alpha.real, chi.real+0j
            if self.slopes:
                slope = 1j*slope.imag
        return alpha, chi, slope


def mcd(mycc, freq, *, origin='charge', allow_unrestricted=False, derivatives=False,
        tol=1.e-8, max_cycle=80, max_space=120, max_memory=None):
    """Orbital CCSD electric-electric-magnetic response at fixed HF orbitals.

    Supply a converged real CCSD calculation and one or more frequencies
    z=omega+i*gamma (gamma >= 0) in Hartree. The magnetic origin is 'charge',
    'mass' or a vector in bohr. UCCSD including ROHF-derived references needs
    allow_unrestricted=True and describes one fixed M_S sector. No SOC,
    thermal C term, GIAOs or orbital relaxation are included.

    dalpha_dB[i,j,k] is the derivative of physical alpha_ij(z) under +B.L/2.
    raw_mcd is minus its real Levi-Civita contraction. theta_mcd is -omega
    times raw_mcd. Set derivatives=True for d2alpha_dB_dz and dtheta_domega
    at fixed width. Results are in atomic units. See docs/M6_CCSD_MCD.md.
    """
    values = common._validate(freq, derivatives, allow_unrestricted)
    mf, restricted = lr._check(mycc)
    if not restricted and not allow_unrestricted:
        raise ValueError('set allow_unrestricted=True for fixed-M_S orbital response only')
    point = common._origin(mf.mol, origin)
    damped = any(z.imag for z in values)
    c, ops, source, settings, amp = qr._prepare(
        mycc, tol, max_cycle, max_space, max_memory, damped, derivatives)
    k = _active_zeeman(mycc, c, point)
    engine = _Response(c, ops, source, k, settings, damped, derivatives)
    out = common._collect('CCSD', freq, values, point, not restricted, derivatives, engine.point)
    out.update(backend='cpu' if c.xp is np else 'gpu', max_space=settings[2],
               amplitude_residual=amp, lambda_error=engine.defect,
               residual=float(engine.err.max()), first_residual=float(engine.err[0, 0]),
               second_residual=float(engine.err[0, 1]), derivative_residual=float(engine.err[1].max()),
               magnetic_residual=float(engine.magnetic_residual))
    return out
