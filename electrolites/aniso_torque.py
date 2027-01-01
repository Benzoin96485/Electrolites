"""Directional moments, torque and angular free-energy derivatives.

The angle rotates the external field about a fixed sample axis by the
right-hand rule. Units are K, T, radians, mu_B and J/mol throughout.
See docs/M3_ANISO_TORQUE.md.
"""
from dataclasses import dataclass

import numpy as np

from .aniso import MOLAR, MUB_CM, _real_grid
from .aniso_data import _grid

J_MOL = 10*MOLAR  # One Bohr magneton times one tesla, per mole.


def _unit(v):
    n = _real_grid(v)
    if n.shape[-1:] != (3,) or np.any(np.max(abs(n), axis=-1) == 0):
        raise ValueError('expected nonzero Cartesian directions on the last axis')
    n /= np.max(abs(n), axis=-1, keepdims=True)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


@dataclass(frozen=True)
class Directional:
    """Magnetization and angular derivatives at the input directions."""
    temperature: np.ndarray
    field_t: np.ndarray
    direction: np.ndarray
    moment_mu_b: np.ndarray
    free_energy_j_mol: np.ndarray
    differential_mu_b_t: np.ndarray

    @property
    def vector_t(self):
        return self.field_t[..., None]*self.direction

    @property
    def contributions_mu_b(self):
        """Cartesian contributions to the projection along the supplied direction."""
        return self.direction*self.moment_mu_b

    @property
    def longitudinal_mu_b(self):
        return _dot(self.moment_mu_b, self.direction)

    @property
    def transverse_mu_b(self):
        return self.moment_mu_b-self.longitudinal_mu_b[..., None]*self.direction

    @property
    def torque_j_mol(self):
        """M x B in N m/mol."""
        return J_MOL*np.cross(self.moment_mu_b, self.vector_t)

    @property
    def curvature_tensor_j_mol(self):
        """Magnetotropic susceptibility tensor, J/mol per radian squared."""
        b, m = self.vector_t, self.moment_mu_b
        bm = b[..., :, None]*m[..., None, :]
        rigid = _dot(b, m)[..., None, None]*np.eye(3) - .5*(bm + bm.swapaxes(-2, -1))
        # Row i holds e_i x B, the velocity of B under a rotation about e_i.
        v = np.cross(np.eye(3), b[..., None, :])
        relax = v @ self.differential_mu_b_t @ v.swapaxes(-2, -1)
        return J_MOL*(rigid - .5*(relax + relax.swapaxes(-2, -1)))

    def about(self, axis):
        """Return dF/dtheta and d²F/dtheta² for rotation about axis."""
        a = _unit(axis)
        return (_dot(a, self.torque_j_mol),
                np.einsum('...i,...ij,...j->...', a, self.curvature_tensor_j_mol, a))


def vectors(model, temperature, field, direction, *, zj=0.):
    """Full static response at signed scalar fields with normalized directions.

    The temperature, field and leading direction dimensions broadcast.
    Uses the same equilibrium mean field and ensembles as model.response.
    """
    t, b = _grid(temperature, field)
    n = _unit(direction)
    shape = np.broadcast_shapes(t.shape, n.shape[:-1])
    t, b = np.broadcast_to(t, shape), np.broadcast_to(b, shape)
    n = np.broadcast_to(n, shape+(3,))
    m, f = np.empty_like(n), np.empty(shape)
    chi = np.empty(shape+(3, 3))
    for index in np.ndindex(shape):
        r = model.response(t[index], b[index]*n[index], zj=zj)
        m[index] = r.moment_mu_b
        f[index] = r.free_energy_cm*(J_MOL/MUB_CM)
        chi[index] = r.susceptibility_cm3_mol/MOLAR
    return Directional(t, b, n, m, f, chi)


def rotation(model, temperature, field, angles, *, axis, start, zj=0.):
    """Rotate the field from start about axis by angles in radians.

    The start need not lie in the plane normal to axis. All leading
    dimensions broadcast. Use result.about(axis) for the signed derivatives.
    """
    a, n = _unit(axis), _unit(start)
    theta = _real_grid(angles)[..., None]
    fixed = _dot(a, n)[..., None]*a
    dirs = fixed + np.cos(theta)*(n-fixed) + np.sin(theta)*np.cross(a, n)
    return vectors(model, temperature, field, dirs, zj=zj)


@dataclass(frozen=True)
class AngularAnalysis:
    """Full-turn samples, real torque series and extrema along a single scan."""
    angles: np.ndarray
    scan: Directional
    torque_cos_j_mol: np.ndarray
    torque_sin_j_mol: np.ndarray
    easy_angles: np.ndarray
    hard_angles: np.ndarray
    flat: bool


def angular_analysis(model, temperature, field, *, axis, start, points=72, zj=0.,
                     flat_tol_j_mol=1.e-10):
    """Analyze one rotation at fixed field and temperature.

    Real Fourier arrays start at harmonic zero. Easy and hard angles in
    [0, 2*pi) minimize and maximize F along this rotation. A flat trace
    has no distinguished angles. Increase points to check convergence.
    """
    from scipy.optimize import brentq

    t, b = _grid(temperature, field)
    a, n = _unit(axis), _unit(start)
    tol = _real_grid(flat_tol_j_mol)
    if (t.ndim or a.ndim != 1 or n.ndim != 1 or tol.ndim or tol < 0
            or not isinstance(points, (int, np.integer)) or points < 4):
        raise ValueError('give one rotation, a nonnegative tolerance and at least four points')

    def evaluate(angle):
        return rotation(model, t, b, angle, axis=a, start=n, zj=zj)

    angles = 2*np.pi*np.arange(points)/points
    scan = evaluate(angles)
    tau = scan.torque_j_mol @ a
    coeff = 2*np.fft.rfft(tau)/points
    coeff[0] /= 2
    if points % 2 == 0:
        coeff[-1] /= 2
    easy, hard = np.empty(0), np.empty(0)
    flat = bool(np.ptp(scan.free_energy_j_mol) <= tol)
    if not flat:
        roots = []

        def derivative(angle, lower, upper, left, right):
            if angle == lower:
                return left
            if angle == upper:
                return right
            return float(evaluate(angle).torque_j_mol @ a)

        for j in range(points):
            left, right = tau[j], tau[(j+1) % points]
            if left == 0.:
                roots.append(angles[j])
            elif np.sign(left) != np.sign(right) and right != 0.:
                upper = 2*np.pi*(j+1)/points
                # The last interval wraps exactly to the first sample.
                root = brentq(derivative, angles[j], upper, xtol=1.e-12,
                              args=(angles[j], upper, left, right))
                roots.append(0. if root >= 2*np.pi-1.e-12 else root)
        if not roots:
            raise ValueError('unresolved extrema, increase the number of points')
        roots = np.unique(roots)
        free = evaluate(roots).free_energy_j_mol
        easy = roots[free <= free.min()+tol]
        hard = roots[free >= free.max()-tol]
    return AngularAnalysis(angles, scan, coeff.real, -coeff.imag, easy, hard, flat)
