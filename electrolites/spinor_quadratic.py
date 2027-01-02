"""Sum-frequency response of the four-component TDHF density to two dipoles."""
from dataclasses import dataclass

import numpy as np

from . import spinor_response as sr, x2c_coulomb as fixed, x2c_spinor as sp
from ._population import host
from ._sf_dhf import adjoint

__all__ = ['kernel', 'Result']


@dataclass(frozen=True)
class Result:
    """First hyperpolarizability beta[a,b,c] = d² mu_a / d F_b d F_c.

    Frequencies in z include damping. rkb_density[b,c] is the optional
    mixed derivative of the electron density in the original RKB basis.
    residual and nullity refer respectively to z[0], z[1] and their sum.
    """
    z: tuple
    negative: bool
    beta: object
    rkb_density: object
    residual: tuple
    nullity: tuple
    dimension: int
    stationarity: float
    symmetry_error: float
    idempotency_error: float


def _energies(frequency, damping):
    f = host(frequency)
    g = host(damping)
    if f.shape != (2,) or g.shape not in ((), (2,)):
        raise ValueError('use two frequencies and one or two damping values')
    if (f.dtype.kind not in 'iuf' or g.dtype.kind not in 'iuf'
            or not np.isfinite(f).all() or not np.isfinite(g).all() or np.any(g < 0.)):
        raise ValueError('use finite real frequencies and finite nonnegative damping')
    z = tuple(map(complex, f+1j*g))
    if not np.isfinite(sum(z)):
        raise ValueError('nonfinite sum frequency')
    return z


def _potential(system, d):
    """Complex-linear continuation of the Hermitian Coulomb-exchange kernel."""
    herm = .5*(d+adjoint(d))
    anti = -.5j*(d-adjoint(d))
    return system.potential(herm)+1j*system.potential(anti)


def _linear(rot, z, h, r, q):
    w, err, n = sr._solve(h, z, -q)
    d = sr._density(rot, w)
    return d, r+_potential(rot.system, d), err, n


def _mixed(rot, d1, f1, d2, f2, *, explicit=None):
    """Complete idempotency and couple two perturbations, optionally with a mixed Fock term."""
    xp, v, o = rot.xp, rot.v, rot.o
    # Only one row of field directions at a time enters the Coulomb kernel.
    count = len(d1)*len(d2)
    diag = xp.empty((len(d1), *d2.shape), dtype=xp.complex128)
    rhs = xp.empty((len(d1), len(d2), *rot.g.shape, 2), dtype=xp.complex128)
    p = o@adjoint(o)
    defect = 0.
    for b in range(len(d1)):
        prod = d1[b]@d2+d2@d1[b]
        diag[b] = prod-p@prod-prod@p
        check = p@diag[b]+diag[b]@p+prod-diag[b]
        defect = max(defect, float(xp.max(xp.abs(check))))
        cross = f1[b]@d2-d2@f1[b]+f2@d1[b]-d1[b]@f2
        g = _potential(rot.system, diag[b])
        if explicit is not None:
            g += explicit[b]
        # [F,P]_vo has +F_vo and [F,P]_ov has -F_ov. Multiply the
        # de-excitation equation by -1 before changing coordinates.
        a = adjoint(v)@(g+cross)@o
        u = (adjoint(o)@(g-cross)@v).swapaxes(-2, -1)
        rhs[b, ..., 0] = -.5*(a+u)
        rhs[b, ..., 1] = .5j*(a-u)
    return diag.reshape(count, *d2.shape[1:]), rhs.reshape(count, -1).T, defect


def kernel(state, frequency=(0., 0.), *, damping=0., negative=True, origin=None,
           density=False, max_memory=None):
    """Solve the fully coupled quadratic Dirac-Coulomb TDHF equations.

    The two real input frequencies are in atomic units (negative allowed).
    damping is one common nonnegative broadening in Eh or two values.
    The input complex energies are z_i = frequency_i + i*damping_i and
    the output is at z_1 + z_2. For one static input with a broadened
    optical input use damping=(gamma, 0). No factor of 1/2 is included.
    negative=False fixes the positive subspace at the reference. All
    other conventions match spinor_response.kernel.
    """
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    z = _energies(frequency, damping)
    negative = fixed._boolean(negative, 'negative')
    density = fixed._boolean(density, 'density')
    sys = state._system
    xp, m = sys.xp, sys.m
    # Three Hermitian inputs per JK batch, nine complex second derivatives,
    # their off-diagonal amplitudes, and the optional AO back-transformation.
    reserve = 16*1536*m*m
    rot, stat, h, symmetry, r = sr._prepare(state, negative, origin, max_memory, reserve)
    if not len(h):
        beta = xp.zeros((3, 3, 3), dtype=xp.complex128)
        dm = xp.zeros((3, 3, 2*m, 2*m), dtype=xp.complex128) if density else None
        return Result(z, negative, beta, dm, (0.,)*3, (0,)*3, 0, stat, symmetry, 0.)
    q = sr._source(rot, r)
    first = _linear(rot, z[0], h, r, q)
    second = first if z[0] == z[1] else _linear(rot, z[1], h, r, q)
    diag, rhs, defect = _mixed(rot, *first[:2], *second[:2])
    w, error, n = sr._solve(h, sum(z), rhs)
    dd = diag+sr._density(rot, w)
    beta = -xp.einsum('aij,bji->ab', r, dd).reshape(3, 3, 3)
    dm = (sys.ao@dd@sys.ao.T).reshape(3, 3, 2*m, 2*m) if density else None
    return Result(z, negative, beta, dm, (first[2], second[2], error),
                  (first[3], second[3], n), len(h), stat, symmetry, defect)
