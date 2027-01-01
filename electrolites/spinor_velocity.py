"""Electric response to the Dirac current or a projected commutator.

The velocity subtraction uses resolvent identities in the real orbital
tangent space. It retains static and odd-in-frequency terms separately.
"""
from dataclasses import dataclass

import numpy as np

from . import spinor_response as sr, x2c_coulomb as fixed, x2c_spinor as sp
from ._population import array_module
from ._sf_dhf import blocks
from ._spinor_axis import transverse

__all__ = ['kernel', 'Result']


@dataclass(frozen=True)
class Result:
    """Dipole and current susceptibilities on the SCF backend.

    The first Cartesian axis labels the observed operator. The last
    labels the source. A frequency grid prepends one axis, except for
    the static terms and velocity_slope, the coefficient of i*z.
    The current is the electron velocity without the negative charge.
    rkb_density, if requested, is driven by a positive current operator.
    """
    frequency: object
    damping: float
    negative: bool
    current: str
    origin: np.ndarray
    dipole_dipole: object
    dipole_current: object
    current_dipole: object
    velocity: object
    velocity_static: object
    mixed_static: object
    velocity_slope: object
    modified_velocity: object
    length_velocity: object
    velocity_length: object
    rkb_density: object
    static_residual: object
    static_nullity: object
    residual: object
    nullity: object
    dimension: int
    stationarity: float
    symmetry_error: float
    spin_axis: object
    static_min_abs_eigenvalue: object

    @property
    def isotropic(self):
        """Trace of the regular velocity polarizability divided by three."""
        if self.modified_velocity is None:
            raise ValueError('enable regularize for the modified velocity polarizability')
        return self.modified_velocity.trace(axis1=-2, axis2=-1)/3.


def _dirac(sys):
    """c alpha_i in an orthogonal RKB frame, also for Cartesian AOs."""
    xp = sys.xp
    # <a | p_j | b> = i <d_j a | b>. The small basis contains sigma.p
    # and no additional 1/(2c) factor in this metric.
    grad = xp.asarray(sys.mol.intor('int1e_ipovlp', comp=3))
    sigma = -1j*sys.q[1:]
    pauli = sigma[:, None] @ sigma
    ls = (1j*sys.c*xp.einsum('ijab,jpq->iapbq', pauli, grad)).reshape(3, sys.m, sys.m)
    zero = xp.zeros_like(ls)
    return sys.ao.T @ blocks(zero, ls, zero) @ sys.ao


def _j(q):
    """J(x,y)=(y,-x) for interleaved tangent coordinates."""
    a = array_module(q).empty_like(q)
    a[::2], a[1::2] = q[1::2], -q[::2]
    return a


def _generator(r, constraint):
    # Choose T with C^T T=0 and JT=R modulo the columns of C.
    t = -_j(r)
    if constraint is None:
        return t
    xp = array_module(r)
    jc = _j(constraint)
    a = constraint.T @ jc
    if float(xp.abs(a[0, 1])) < 1.e-10:
        raise ArithmeticError('singular constrained commutator on the spin tangent space')
    return t-jc@xp.linalg.solve(a, constraint.T@t)


def _static(h, r, v, generator, constraint, diagnostics):
    # H T = V, B = J T. The commutator construction supplies T even
    # when the canonical representative differs by a null vector.
    if generator is not None:
        t, residual, nullity = generator, 0., None
    else:
        t, residual, nullity = sr._solve(h, 0.j, v, constraint, diagnostics)
    b = _j(t)
    return b, 2.*v.T@t, 2.*r.T@t, 2.*t.T@b, residual, nullity


def kernel(state, frequency=0., *, damping=0., negative=True, origin=None, current='dirac',
           regularize=True, density=False, fixed_axis=False, max_memory=None):
    """Compute raw, mixed and regular velocity responses in atomic units.

    The default operator is c alpha. current='commutator' uses the
    derivative of the dipole along the projected TDHF equations.
    regularize=False skips the static inversion and returns only the
    four raw tensors. Use it for a damped calculation if the static
    current drives a zero mode. No pole is shifted implicitly.
    fixed_axis=True fixes the integrated Pauli spin direction to first
    order, including during the static solve. The smallest absolute static
    eigenvalue then refers to the bordered system.
    """
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    sys = state._system
    sys._check()
    if not isinstance(current, str) or current not in ('dirac', 'commutator'):
        raise ValueError("current must be 'dirac' or 'commutator'")
    fixed_axis = fixed._boolean(fixed_axis, 'fixed_axis')
    negative = fixed._boolean(negative, 'negative')
    regularize = fixed._boolean(regularize, 'regularize')
    density = fixed._boolean(density, 'density')
    origin = sys.origin.copy() if origin is None else fixed._vector(origin, 'origin')
    freq, damping = sr._frequencies(frequency, damping)
    xp, m = sys.xp, sys.m
    out = sr._storage(sys, 3, freq, density)+16*(64*m*m+72*freq.size)
    rot, stat, h, symmetry, op = sr._prepare(state, negative, origin, max_memory, out)
    r = sr._source(rot, op)
    constraint, axis = transverse(rot, fixed_axis)
    diagnostics = {}
    gen = _generator(r, constraint) if current == 'commutator' else None
    v = sr._source(rot, _dirac(sys)) if gen is None else h @ gen
    rhs = [r, v]
    k0 = c0 = slope = error = rank_loss = None
    if regularize:
        b, k0, c0, slope, error, rank_loss = _static(h, r, v, gen, constraint, diagnostics)
        rhs.append(b)
    q = xp.concatenate(rhs, axis=1)
    y = xp.empty((freq.size, 7 if regularize else 4, 3, 3), dtype=xp.complex128)
    dm = xp.zeros((freq.size, 3, 2*m, 2*m), dtype=xp.complex128) if density else None
    residual, nullity = np.empty(freq.size), np.empty(freq.size, dtype=int)
    for i, w in enumerate(freq.ravel()):
        x, residual[i], nullity[i] = sr._solve(h, complex(w, damping), q, constraint)
        a = 2.*q.T @ x
        y[i, :4] = xp.stack((a[:3, :3], a[:3, 3:6], a[3:6, :3], a[3:6, 3:6]))
        if regularize:
            y[i, 4:] = xp.stack((a[6:, 6:], a[:3, 6:], a[6:, :3]))
        if density and len(h):
            dm[i] = sys.ao @ sr._density(rot, -x[:, 3:6]) @ sys.ao.T
    if not freq.ndim:
        freq = float(freq)
        residual, nullity = float(residual[0]), int(nullity[0])
        y = y[0]
        if density:
            dm = dm[0]
    else:
        y = y.swapaxes(0, 1)
    modified, rv, vr = y[4:] if regularize else (None, None, None)
    return Result(freq, damping, negative, current, origin, *y[:4], k0, c0, slope,
                  modified, rv, vr, dm, error, rank_loss, residual, nullity, len(h), stat, symmetry,
                  axis, diagnostics.get('min_abs_eigenvalue'))
