"""Frequency-dependent charge transport from mixed RKB nuclear and electric response."""
from dataclasses import dataclass, replace

import numpy as np

from . import _spinor_raman as deriv
from . import displacement_motion as motion
from . import eda_displacement as cd
from . import spinor_displacement as sd
from . import spinor_hessian as sh
from . import spinor_multipole as sm
from . import spinor_quadratic as quad
from . import spinor_response as sr
from ._efg_hfc_grad import _directions as _span
from ._population import host
from ._sf_dhf import adjoint

__all__ = ['density', 'kernel', 'Response', 'Result']


@dataclass(frozen=True)
class Result:
    """Complex profiles of the induced electron density and its nuclear motion."""

    frequency: complex
    total: motion.Motion
    large: motion.Motion
    small: motion.Motion
    polarization: np.ndarray | None
    defect: np.ndarray

    @property
    def alpha_derivative(self):
        """Derivative of the polarizability in the observing frame."""
        return self.total.dipole


@dataclass(frozen=True)
class Response:
    """Electric density and mixed derivatives in unscaled AO coordinates.

    rkb_density has axes (field, AO, AO). Its derivative prepends the
    nuclear direction. The two matrices remain on the SCF device.
    """

    state: object
    frequency: complex
    directions: np.ndarray
    rkb_density: object
    derivative: object
    alpha: np.ndarray
    alpha_derivative: np.ndarray
    residual: float
    idempotency_error: float
    nullity: int

    def project(self, distances, *, polarization=None, bond=None, fractional=False,
                axis=None, origin=None, axis_derivative=None, origin_derivative=None,
                block_size=1024):
        """Project one complex response on additional frames without new TDHF solves."""
        return _planes(self, distances, polarization, bond, fractional, axis, origin,
                       axis_derivative, origin_derivative, block_size)


def _explicit(state, axes, raw, memory, reserve, *, include_field=True):
    """Nuclear derivatives of r and G(P_field) at fixed raw density coefficients."""
    sys = state._system
    xp = sys.xp
    electric = deriv.electric(sys) if include_field else None
    g = xp.zeros((len(axes), *raw.shape), dtype=xp.complex128)
    r = xp.zeros_like(g) if include_field else None
    # The integral code accepts Hermitian matrices. The two parts are
    # continued complex-linearly for a damped, non-Hermitian transition.
    d = xp.concatenate([.5*(raw+adjoint(raw)), -.5j*(raw-adjoint(raw))])
    for atom in range(sys.mol.natm):
        if not axes[:, atom].any():
            continue
        w = xp.asarray(axes[:, atom])
        if include_field:
            r += xp.tensordot(w, electric(atom), axes=1)
        jk = deriv.potential(sys, d, atom, memory, state.workspace_mb*1.e6+reserve)
        g += xp.tensordot(w, (jk[:3]+1j*jk[3:]).swapaxes(0, 1), axes=1)
    return r, g


def density(state, directions=None, *, frequency=0., damping=0., max_memory=None):
    """Differentiate all components of a complex electric TDHF density.

    Use one real frequency and a nonnegative broadening, both in Eh.
    The nuclear leg is static. The full positive and negative orbital
    spaces respond, including any fixed laboratory bias in the state.
    Directions have shape (natm, 3) or (count, natm, 3). Omit for every
    atom-major Cartesian direction. Nuclear coordinates are in bohr.
    """
    sm._origin(state, None)
    sys = state._system
    xp, ao = sys.xp, sys.ao
    freq, gamma = sr._frequencies(frequency, damping)
    if freq.ndim:
        raise ValueError('expected one frequency')
    z = complex(float(freq), gamma)
    v = motion._modes(state.mol, directions)
    axes, weights = _span(v, state.mol.natm)
    count = len(axes)+len(v)
    memory, reserve = sh._workspace(state, count, max_memory)
    reserve += 16*(2048+96*count)*sys.m**2
    prepared = sr._prepare(state, True, None, memory, reserve)
    rot, _, h, _, r = prepared
    diagnostics = {}
    w0, error, optical_null = sr._solve(h, z, -sr._source(rot, r), diagnostics=diagnostics)
    y = sr._density(rot, w0)
    fy = r+quad._potential(sys, y)
    null = optical_null
    raw = ao @ y @ ao.T
    alpha = -xp.einsum('aij,bji->ab', r, y)
    derivative = xp.zeros((len(axes), *raw.shape), dtype=xp.complex128)
    moment = xp.zeros((len(axes), 3, 3), dtype=xp.complex128)
    defect = 0.
    if len(axes):
        nr = sh._response(state, None, axes, memory, prepared=prepared)
        error = max(error, nr.residual)
        null = max(null, nr.nullity)
        defect = nr.idempotency_error
        inverse = xp.linalg.inv(ao)
        p = rot.o @ adjoint(rot.o)
        f = sys.h+sys.potential(p)
        dr, dg = _explicit(state, axes, raw, memory, reserve)
        if optical_null:
            # W is the minimum-norm solution of H W = -q. A dark nullspace
            # N (e.g. Kramers rotations) also moves. Differentiating N† W = 0
            # adds N N† H' H⁺ W to the minimum-norm differentiated solve.
            modes = diagnostics['nullspace']
            u, err, _ = sr._solve(h, z, w0)
            error = max(error, err)
            aux = sr._density(rot, u)
            fu = quad._potential(sys, aux)
            _, gauge_g = _explicit(state, axes, ao @ aux @ ao.T, memory, reserve,
                                   include_field=False)
        # Factor the shifted Hessian once for all mixed sources, even
        # for the full Cartesian derivative. Store the particular solution
        # in the output buffer until the tangent correction is available.
        sources = xp.empty((len(h), len(axes), 3), dtype=xp.complex128)
        for i in range(len(axes)):
            # Work in an orthonormal basis transported by A=-S'/2.
            # Remove that transport from P_X and add it to F_X.
            a = -.5*(ao.T @ nr.metric[i] @ ao)
            x = inverse @ nr.rkb_density[i] @ inverse.T - (a @ p+p @ a)
            fx = ao.T @ nr.fock[i] @ ao + a @ f+f @ a
            connection = a @ y+y @ a
            extra = ao.T @ (dr[i]+dg[i]) @ ao
            extra += a @ fy+fy @ a+quad._potential(sys, connection)
            diag, rhs, consistency = quad._mixed(rot, x[None], fx[None], y, fy,
                                                  explicit=extra[None])
            sources[:, i] = rhs
            derivative[i] = diag+connection
            defect = max(defect, consistency)
            if optical_null:
                b = a @ aux+aux @ a
                g = ao.T @ gauge_g[i] @ ao + a @ fu+fu @ a+quad._potential(sys, b)
                _, rhs_aux, _ = quad._mixed(rot, x[None], fx[None], aux, fu, explicit=g[None])
                derivative[i] -= sr._density(rot, modes @ (adjoint(modes) @ rhs_aux))

        w, err, n = sr._solve(h, z, sources.reshape(len(h), -1))
        error, null = max(error, err), max(null, n)
        for i in range(len(axes)):
            mixed = derivative[i]+sr._density(rot, w[:, 3*i:3*i+3])
            derivative[i] = ao @ mixed @ ao.T
            moment[i] = (-xp.einsum('aij,bji->ab', r, mixed)
                         -xp.einsum('aij,bji->ab', dr[i], raw))
    if not np.isfinite([error, defect]).all() or defect > 1.e-7:
        raise ArithmeticError('inconsistent mixed RKB density response')

    def expand(value):
        if not len(axes):
            return xp.zeros((len(v), *value.shape[1:]), dtype=value.dtype)
        return xp.tensordot(xp.asarray(weights), value, axes=1)

    return Response(state, z, v, raw, expand(derivative), host(alpha), host(expand(moment)),
                    error, defect, null)


def _field_vector(value):
    if value is None:
        return None
    e = host(value)
    if (e.shape != (3,) or e.dtype.kind not in 'iufc' or not np.isfinite(e).all()
            or not np.any(e)):
        raise ValueError('polarization must be a finite nonzero vector')
    return e.astype(complex)


def _planes(res, distances, polarization, bond, fractional, axis, origin,
            axis_derivative, origin_derivative, block_size):
    state = res.state
    base = sm._origin(state, origin)
    if bond is None:
        origin = base
    mol, sys = state.mol, state._system
    xp, n, m = sys.xp, sys.n, sys.m
    v = res.directions
    frame = motion._frame(mol, v, bond, origin, axis, origin_derivative, axis_derivative, fractional)
    _, normal, _, dn, _ = frame
    vector = _field_vector(polarization)
    d, dd = res.rkb_density, res.derivative
    target = normal @ res.alpha_derivative + dn @ res.alpha
    if vector is not None:
        e = xp.asarray(vector)
        d = xp.tensordot(e, d, axes=1)[None]
        dd = xp.tensordot(dd, e, axes=([1], [0]))[:, None]
        target = target @ vector
    aux, spin = sm._momentum(sys, mol)

    def large(a):
        return a[..., :n, :n]+a[..., n:m, n:m]

    def small(a):
        return sum((u @ a[..., m:, m:]) @ u.conj().T for u in spin)

    def symmetric(a):
        # The AOs are real. Keep the imaginary transpose-symmetric part.
        return .5*(a+a.swapaxes(-1, -2))

    def project(basis, component):
        lines = []
        for i in range(len(d)):
            a = symmetric(component(d[i]))
            b = symmetric(component(dd[:, i]))
            x = motion._motion(basis, a.real, b.real, distances, v, frame, block_size,
                               residual=res.residual)
            y = motion._motion(basis, a.imag, b.imag, distances, v, frame, block_size)
            lines.append((sd._join(x.reference, y.reference, 1j),
                          sd._join(x.derivative, y.derivative, 1j)))

        def stack(idx):
            first = lines[0][idx]
            if vector is not None:
                return first
            values = [np.stack([getattr(line[idx], k) for line in lines], axis=idx)
                      for k in ('charge', 'density', 'electrons', 'first_moment')]
            return cd.Profile(first.distances, first.axis, first.origin, *values)

        rate = stack(1)
        return replace(x, reference=stack(0), derivative=rate, dipole=-rate.first_moment)

    a = project(mol, large)
    b = project(aux, small)
    change = sd._join(a.derivative, b.derivative)
    total = replace(a, reference=sd._join(a.reference, b.reference), derivative=change,
                    dipole=-change.first_moment)
    return Result(res.frequency, total, a, b, vector, total.dipole-target)


def kernel(state, distances, directions=None, *, frequency=0., damping=0., polarization=None,
           bond=None, fractional=False, axis=None, origin=None, axis_derivative=None,
           origin_derivative=None, block_size=1024, max_memory=None):
    """Project vibrational changes of complex field-induced densities onto planes.

    A supplied real or complex polarization contracts the incident Cartesian
    field index without conjugation or normalization. The field is fixed in
    the laboratory. The moving-frame options follow displacement_motion.
    """
    response = density(state, directions, frequency=frequency, damping=damping,
                       max_memory=max_memory)
    return response.project(distances, polarization=polarization, bond=bond, fractional=fractional,
                            axis=axis, origin=origin, axis_derivative=axis_derivative,
                            origin_derivative=origin_derivative, block_size=block_size)
