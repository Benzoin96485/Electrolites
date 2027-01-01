"""Length-gauge electric response of a four-component Dirac-Coulomb determinant.

Cartesian electric dipoles act on both large and small components. The real
orbital Jacobian already contains both excitation and de-excitation channels.
Complexifying these coordinates keeps their two amplitudes independent.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from . import _spinor_eri as eri, _spinor_newton as newton
from . import x2c_coulomb as fixed, x2c_spinor as sp
from ._population import array_module, host
from ._spinor_axis import transverse
from ._sf_dhf import adjoint, blocks

__all__ = ['kernel', 'Result']


@dataclass(frozen=True)
class Result:
    """Polarizability and optional electron density in the reference AO frame.

    Scalar frequency gives alpha[a,b] = d mu_a/d F_b and (if requested)
    rkb_density[b,p,q] = d D_pq/d F_b on the SCF backend. An energy grid
    prepends a leading axis to these arrays and to residual and nullity.
    The residual is the maximum absolute error of the response equations
    and nullity counts dark zero modes removed in the undamped solve.
    """
    frequency: object
    damping: float
    negative: bool
    alpha: object
    rkb_density: object
    residual: object
    nullity: object
    dimension: int
    stationarity: float
    symmetry_error: float
    spin_axis: object = None


def _frequencies(frequency, damping):
    a = host(frequency)
    if (a.dtype.kind not in 'fiu' or a.ndim > 1 or not a.size
            or not np.isfinite(a).all()):
        raise ValueError('frequency must be a finite real scalar or a nonempty vector')
    if (isinstance(damping, bool) or not isinstance(damping, Real)
            or not np.isfinite(damping) or damping < 0.):
        raise ValueError('damping must be finite and nonnegative')
    return a.astype(float), float(damping)


def _electric(system, origin):
    """Matrices r_a in the orthogonal RKB frame."""
    m, xp = system.mol, system.xp
    with m.with_common_orig(origin):
        ll = sp._spin_free(xp, xp.asarray(m.intor_symmetric('int1e_r')))
        raw = m.intor('int1e_sprsp').reshape(3, 4, system.n, system.n)
    ss = eri.matrix(system.q, xp.asarray(raw[:, [3, 0, 1, 2]]))
    r = blocks(ll, xp.zeros_like(ll), ss)
    return system.ao.T @ r @ system.ao


def _rotations(system, d, negative):
    rot = newton.Rotations(system, d, system.h+system.potential(d))
    if rot.negative != system.m:
        raise ArithmeticError('unexpected negative branch in the RKB complement')
    stationarity = float(system.xp.linalg.norm(rot.g))
    if not stationarity < 1.e-6:
        raise ValueError('converge the spinor reference before computing response')
    if not negative:
        i = rot.negative
        rot.v = rot.v[:, i:]
        rot.delta, rot.scale, rot.g = rot.delta[i:], rot.scale[i:], rot.g[i:]
        rot.negative = 0
    return rot, stationarity


def _source(rot, operators):
    xp = rot.xp
    vo = adjoint(rot.v) @ operators @ rot.o
    return xp.ascontiguousarray(vo).view(xp.float64).reshape(len(vo), -1).T


def _shift(h, z):
    """H - i z J for exp(-i z t) and J(x,y)=(y,-x), interleaved."""
    if not z:
        return h
    xp = array_module(h)
    a = h.astype(xp.complex128)
    i = xp.arange(0, len(h), 2)
    a[i, i+1] -= 1j*z
    a[i+1, i] += 1j*z
    return a


def _solve(h, z, rhs, constraint=None, diagnostics=None):
    xp = array_module(h)
    if not len(h):
        return xp.zeros_like(rhs), 0., 0
    a = _shift(h, z)
    if constraint is not None:
        # The Lagrange multipliers are algebraic and have no -izJ block.
        n, k = constraint.shape
        bordered = xp.zeros((n+k, n+k), dtype=a.dtype)
        bordered[:n, :n] = a
        bordered[:n, n:] = constraint
        bordered[n:, :n] = constraint.T
        a = bordered
        rhs = xp.concatenate((rhs, xp.zeros((k, rhs.shape[1]), dtype=rhs.dtype)))
    nullity = 0
    if z.imag:
        x = xp.linalg.solve(a, rhs.astype(xp.complex128))
    else:
        # Both static and real-frequency equations are Hermitian. Discard
        # genuine gauge freedoms (e.g. Kramers rotations) only for dark RHS.
        e, v = xp.linalg.eigh(a)
        if diagnostics is not None:
            diagnostics['min_abs_eigenvalue'] = float(xp.min(xp.abs(e)))
        null = xp.abs(e) < 1.e-10
        nullity = int(xp.count_nonzero(null))
        b = adjoint(v) @ rhs
        if nullity:
            if diagnostics is not None:
                diagnostics['nullspace'] = v[:, null]
            if float(xp.max(abs(b[null]))) > 1.e-9:
                raise ArithmeticError('driven undamped pole, specify positive damping')
            b[null] = 0.
            e[null] = 1.
        x = v @ (b/e[:, None])
    defect = rhs-a@x
    # A large current or near-resonant regularization source must not
    # relax the residual check on the other simultaneous perturbations.
    errors = xp.max(xp.abs(defect), axis=0)
    scale = xp.maximum(1., xp.max(xp.abs(rhs), axis=0))
    if not z.imag and float(xp.max(errors/scale)) > 1.e-12:
        # An O(c^2) negative branch can limit the absolute accuracy of
        # small eigenvalues near a valence excitation. Refine against the
        # original system, retaining the same undriven nullspace.
        delta = adjoint(v) @ defect
        if nullity:
            delta[null] = 0.
        refined = x + v @ (delta/e[:, None])
        after = xp.max(xp.abs(rhs-a@refined), axis=0)
        better = after < errors
        x = xp.where(better, refined, x)
        errors = xp.where(better, after, errors)
    if not float(xp.max(errors/scale)) < 1.e-8:
        raise ArithmeticError(f'spinor response residual {float(xp.max(errors)):.3g} at {z}')
    return x[:len(h)], float(xp.max(errors)), nullity


def _channels(rot, w):
    """X_ia and Y_ia as [source, virtual, occupied] arrays."""
    x = w[0::2].T.reshape(-1, *rot.g.shape)
    y = w[1::2].T.reshape(x.shape)
    return x+1j*y, x-1j*y


def _density(rot, w):
    # x and y can each be complex. Do not conjugate either when forming Y.
    x, y = _channels(rot, w)
    return rot.v @ x @ adjoint(rot.o) + rot.o @ y.swapaxes(1, 2) @ adjoint(rot.v)


def _jacobian(state, negative, max_memory, output):
    """Converged rotations, dense workspace check and real orbital Hessian."""
    sys = state._system
    xp, k, m = sys.xp, sys.nelec, sys.m
    budget = sys.max_memory if max_memory is None else fixed._positive(max_memory, 'max_memory')
    dim = 2*((1+negative)*m-k)*k
    reserve = output+16*(3*dim**2+48*dim+96*m*m)
    d, block = newton._setup(state, budget, reserve=reserve, dimension=dim, task='response')
    rot, stationarity = _rotations(sys, d, negative)
    if dim:
        h, symmetry = rot.hessian(block)
    else:
        h, symmetry = xp.empty((0, 0)), 0.
    return rot, stationarity, h, symmetry


def _prepare(state, negative, origin, max_memory, output):
    """Share the Jacobian, electric operators and workspace checks."""
    sys = state._system
    origin = sys.origin if origin is None else fixed._vector(origin, 'origin')
    return (*_jacobian(state, negative, max_memory, output), _electric(sys, origin))


def kernel(state, frequency=0., *, damping=0., negative=True, origin=None, density=False,
           fixed_axis=False, max_memory=None):
    """Solve fully coupled Dirac-Coulomb TDHF on a converged x2c_spinor.Result.

    frequency is one real angular frequency or a 1-D grid in a.u., damping
    is a nonnegative broadening (Eh). Use exp(-i(omega+i*damping)t).
    At frequency=0 a positive damping samples the imaginary axis.
    negative=False freezes the negative-energy subspace. The default
    includes that sector and at zero frequency differentiates the full
    stationary SCF equations. Nuclear coordinates and basis are fixed.
    fixed_axis=True constrains both transverse integrated spin derivatives.
    max_memory in MB includes the resident spinor integral workspace.
    """
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    freq, damping = _frequencies(frequency, damping)
    negative = fixed._boolean(negative, 'negative')
    density = fixed._boolean(density, 'density')
    fixed_axis = fixed._boolean(fixed_axis, 'fixed_axis')
    sys = state._system
    output = _storage(sys, 3, freq, density)
    rot, stationarity, h, symmetry, r = _prepare(state, negative, origin, max_memory, output)
    return _evaluate(rot, h, stationarity, symmetry, r, freq, damping, negative, density,
                     fixed_axis)


def _storage(sys, count, freq, density):
    return freq.size*(16*(count**2+4*count*sys.m**2*density)+32)


def _evaluate(rot, h, stationarity, symmetry, r, freq, damping, negative, density,
              fixed_axis=False):
    """Joint response to an ordered set of Hermitian one-electron operators."""
    sys = rot.system
    xp, m = sys.xp, sys.m
    count, dim = len(r), len(h)
    constraint, axis = transverse(rot, fixed_axis)
    q = _source(rot, r)
    alpha = xp.empty((freq.size, count, count), dtype=xp.complex128)
    dm = xp.zeros((freq.size, count, 2*m, 2*m), dtype=xp.complex128) if density else None
    residual, nullity = np.empty(freq.size), np.empty(freq.size, dtype=int)
    for i, omega in enumerate(freq.ravel()):
        w, residual[i], nullity[i] = _solve(h, complex(omega, damping), -q, constraint)
        alpha[i] = -2.*(q.T @ w)
        if density and dim:
            dm[i] = sys.ao @ _density(rot, w) @ sys.ao.T
    if not freq.ndim:
        freq, alpha, residual, nullity = float(freq), alpha[0], float(residual[0]), int(nullity[0])
        if density:
            dm = dm[0]
    return Result(freq, damping, negative, alpha, dm, residual, nullity, dim, stationarity, symmetry,
                  axis)
