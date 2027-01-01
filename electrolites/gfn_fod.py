"""Native GFN fractional occupations and fixed-geometry thermal response.

The existing GFN.fod density uses a fixed occupation boundary. The
Mulliken tables follow ORCA 7 native XTBFOD. See docs/M6_GFN_MOIST_FOD.md.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
import torch

from .gfn_stability import _Curvature
from .xtb import _integer, _positive

ORBITALS = ('s', 'px', 'py', 'pz', 'dxy', 'dyz', 'dz2', 'dxz', 'dx2y2')


@dataclass(frozen=True)
class FOD:
    """Valence density and Mulliken populations in electrons.

    dm_fod is always the spin sum. n_fod_spin is available for spGFN.
    shell_fod follows the valence AO shell order. orbital_fod is the
    per-atom reduced table in ORBITALS order. charge_column reproduces
    the valence reference minus atom_fod as printed with XTBFOD.
    """
    weights: np.ndarray
    dm_fod: np.ndarray
    n_fod: float
    n_fod_spin: np.ndarray | None
    atom_fod: np.ndarray
    shell_fod: np.ndarray
    orbital_fod: np.ndarray
    charge_column: np.ndarray


def _partition(mf, weights, dm, *, derivative=False):
    basis = mf.basis
    total = dm.sum(0) if mf.spin_polarized else dm
    ao = np.einsum('ij,ji->i', total, mf.get_ovlp())
    shell = np.bincount(basis.shell, ao, minlength=len(basis.atom))
    # PySCF orders real spherical functions by increasing l, with l**2
    # entries in all earlier shells. GFN1 H has two separate s shells.
    size = 2*basis.ang+1
    first = np.cumsum(size)-size
    idx = np.arange(len(ao))+(basis.ang**2-first)[basis.shell]
    reduced = np.zeros((len(mf.z), len(ORBITALS)))
    np.add.at(reduced, (basis.ao_atom, idx), ao)
    atom = reduced.sum(1)
    reference = 0. if derivative else np.bincount(basis.atom, basis.refs, minlength=len(mf.z))
    spin = weights.sum(1) if mf.spin_polarized else None
    return FOD(weights, total, float(weights.sum()), spin, atom, shell, reduced, reference-atom)


def analyze(mf):
    """Analyze the converged GFN.fod() density without changing the SCF."""
    dm = mf.fod()
    return _partition(mf, mf._fod_weights(), dm)


@dataclass(frozen=True)
class ThermalResponse:
    """Fixed-number response to electronic temperature in kelvin.

    Entropy, d_free_energy and heat_capacity are in Eh/K, d2_free_energy
    in Eh/K², and internal_energy in Eh. d_density and d_mo_density
    each contain two spin blocks. d_fod contains derivatives per K of
    the corresponding FOD fields. It is absent at an unresolved FOD
    occupation boundary. minimum_gap is that smallest gap in hartree.
    """
    internal_energy: float
    entropy: float
    d_free_energy: float
    d2_free_energy: float
    heat_capacity: float
    d_density: np.ndarray
    d_mo_density: np.ndarray
    d_fod: FOD | None
    minimum_gap: float
    lowest_curvature: float
    dimension: int
    residual: float

    @property
    def d_occupations(self):
        """Spin occupation derivatives in the reference MO frame.

        In a degenerate block use the full d_mo_density block for
        basis-independent information.
        """
        return np.diagonal(self.d_mo_density, axis1=-2, axis2=-1).copy()


def _fod_tangent(mf, op, mo, density, gap_tol):
    eps, w = np.atleast_2d(mf.mo_energy), np.atleast_2d(mf._fod_weights())
    ns = mf.nelec if mf.spin_polarized else mf.nelec[:1]
    gap = min((e[n]-e[n-1] for n, e in zip(ns, eps) if 0 < n < len(e)), default=np.inf)
    if gap <= gap_tol:
        return None, float(gap)
    # Within a fixed block the FOD density equals the particle density
    # or its hole complement. Across the occupation boundary the weight
    # changes definition, so differentiate the orbital projectors.
    # Mulliken moments use one AO index for atom ownership. Their raw
    # derivative must be symmetrized, just as in Model.fock.
    hv = op.potential(density)
    dv = mf._numpy(op.coeff.mT@(.5*(hv+hv.mT))@op.coeff)
    tangent = mo.copy() if mf.spin_polarized else mo.sum(0, keepdims=True)
    for n, e, weight, h, a in zip(ns, eps, w, dv, tangent):
        a[:n, :n] *= -1
        if 0 < n < len(e):
            a[:n, n:] = h[:n, n:]*(weight[:n, None]-weight[n:])/(e[:n, None]-e[n:])
            a[n:, :n] = a[:n, n:].T
    if not mf.spin_polarized:
        tangent = tangent[0]
    d_weights = np.diagonal(tangent, axis1=-2, axis2=-1).copy()
    c = mf.mo_coeff
    dm = c@tangent@c.swapaxes(-1, -2)
    return _partition(mf, d_weights, dm, derivative=True), float(gap)


def _solve(op, rhs, method, tol, max_cycle, threshold):
    if op.n == 0:
        return np.empty(0), np.inf, 0.
    dense = op.n == 1 or method == 'dense' or (method == 'auto' and op.n <= 40)
    values, u = op.eigenpairs(op.n if dense else 1, method, tol, max_cycle)
    lowest = float(values[0])
    error = np.linalg.norm(op.action(u[0])-lowest*u[0])
    if not np.isfinite(lowest) or error > max(1.e-10, 10*tol)*(1+abs(lowest)):
        raise RuntimeError('inaccurate thermal curvature eigenpair')
    if lowest <= threshold:
        raise RuntimeError(f'GFN thermal response needs a stable regular branch, '
                           f'lowest scaled curvature {lowest:.6g}')
    if dense:
        x = u.T@((u@rhs)/values)
    else:
        a = LinearOperator((op.n, op.n), op.action, dtype=float)
        x, info = cg(a, rhs, rtol=tol, atol=0., maxiter=max_cycle)
        if info:
            raise RuntimeError('GFN thermal response did not converge')
    scale = np.linalg.norm(rhs)
    residual = float(np.linalg.norm(op.action(x)-rhs)/(scale or 1.))
    if not np.isfinite(residual) or residual > max(1.e-10, 10*tol):
        raise RuntimeError('inaccurate GFN thermal response')
    return x, lowest, residual


@torch.enable_grad()
def thermal_response(mf, *, method='auto', tol=1.e-9, max_cycle=200,
                     cutoff=1.e-12, threshold=1.e-7, gap_tol=1.e-9):
    """Differentiate a regular SCF minimum at fixed geometry, Nα and Nβ.

    The solvent, including any separate LPB solution temperature, and
    pressure settings are held fixed. The response uses the GFN stability
    operator, with the same solver and weight options. A lowest curvature
    at or below threshold raises RuntimeError. If the fixed xTB FOD
    occupation cut falls in a gap <= gap_tol (Eh), d_fod is None. Other
    fields still give the analytic density and free-energy derivatives.
    """
    mf._check()
    if method not in ('auto', 'dense', 'iterative'):
        raise ValueError("method must be 'auto', 'dense' or 'iterative'")
    tol = _positive('tol', tol)
    cutoff = _positive('cutoff', cutoff)
    threshold = _positive('threshold', threshold)
    gap_tol = _positive('gap_tol', gap_tol)
    max_cycle = _integer('max_cycle', max_cycle, 1)
    # The SLIC warm start and diagnostics belong to the electronic SCF.
    interface = getattr(mf._model.moist, 'interface', None)
    if interface is not None:
        q, info = interface.q, interface.newton_info
        interface.newton_info = info.copy()
    try:
        op = _Curvature(mf, cutoff)
    finally:
        if interface is not None:
            interface.q, interface.newton_info = q, info
    # At stationarity k_B logit(f) = (mu-eps)/T. The tangent mapping
    # already removes one trace per spin and therefore both mu terms.
    eps = np.broadcast_to(mf.mo_energy, mf.occupations.shape)
    rhs = torch.cat([ch.pack(torch.diag(op.m.value(e/mf.temperature)))
                     for ch, e in zip(op.channels, eps)])
    rhs = mf._numpy(rhs)
    x, lowest, residual = _solve(op, rhs, method, tol, max_cycle, threshold)
    mo = op.unpack(op.m.value(x))
    density = op.to_ao(mo)
    mo = mf._numpy(mo)
    tangent, gap = _fod_tangent(mf, op, mo, density, gap_tol)
    minus_ts = mf.components['entropy']
    d2 = -float(rhs@x)
    return ThermalResponse(mf.e_tot-minus_ts, -minus_ts/mf.temperature,
                           minus_ts/mf.temperature, d2, -mf.temperature*d2,
                           mf._numpy(density), mo, tangent, gap, lowest, op.n, residual)
