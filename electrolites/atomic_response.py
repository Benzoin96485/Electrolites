"""Atomic electric moments and frequency-dependent polarizabilities (roadmap I11).

The same fixed Hirshfeld weights partition the SCF density and its three
self-consistent electric-field derivatives. All moments use one common
origin. See docs/M3_ATOMIC_RESPONSE.md and ORCA 7 section 5.21.2.
"""
from numbers import Integral

import numpy as np

from . import stockholder
from ._polar_response import _one_electron, density_response
from .multipole import _frequency
from ._population import host, real_array, spin_dm

__all__ = ['analyze']


def _response(mf, r, xp, tol, max_cycle, freq):
    if xp.asarray(mf.mo_coeff).dtype.kind == 'c':
        raise NotImplementedError('electric response requires real orbitals')
    occ = host(mf.mo_occ)
    single = _one_electron(mf)
    if (occ.ndim not in (1, 2) or (occ.ndim == 2 and len(occ) != 2)
            or occ.sum() != mf.mol.nelectron
            or not np.isin(occ, (0, 2 if occ.ndim == 1 and not single else 1)).all()
            or (not single and not np.all(np.any(occ > 0, axis=-1)))
            or not np.all(np.any(occ == 0, axis=-1))):
        raise NotImplementedError('need integer RHF/RKS or UHF/UKS with occupied and virtual MOs')
    if freq or single:
        from .multipole import _reference
        _reference(mf, tol, max_cycle, allow_single=True)
    return density_response(mf, r, xp, tol, max_cycle, freq)


def analyze(mf, *, origin=None, grids=None, level=3, proatoms='auto', block_size=32768,
            tol=1e-10, max_cycle=80, polar=True, freq=0.):
    """Return per-atom electric moments and optionally electric response.

    freq is zero, real or purely imaginary in atomic units. Only the
    response depends on freq. Use frequencies away from excitation poles.
    quadrupole_response[A,i,j,k] gives a raw ij moment per k field.

    origin is one Cartesian three-vector in bohr (default coordinate zero).
    The dipole and raw quadrupole include each nuclear point charge.
    polarizability[A,i,j] is the derivative of dipole[A,i] with
    respect to field j. symmetric_polarizability is its symmetric part.
    orca_components gives field-first XX YY ZZ XY XZ YZ. Individual
    atomic terms are origin dependent. The sum is checked against the AO
    response via the reported quadrature_error. All units are atomic.
    """
    if any(not isinstance(v, Integral) or isinstance(v, bool) or v <= 0
           for v in (block_size, max_cycle)) or not np.isfinite(tol) or tol <= 0:
        raise ValueError('use positive block_size, max_cycle and tol')
    freq = _frequency(freq)
    if freq and not polar:
        raise ValueError('nonzero frequency requires polar=True')
    mol = mf.mol
    z = stockholder._check_basis(mol)
    xp, d = spin_dm(mf, None)
    origin = np.zeros(3) if origin is None else real_array(np, host(origin), 'origin')
    if origin.shape != (3,):
        raise ValueError('origin must be a 3-vector in bohr')
    centers = xp.asarray(mol.atom_coords())
    model, partition = stockholder._hirshfeld_weights(mol, centers, proatoms, xp)
    coords, weights = stockholder._grid(mol, grids, level, xp)
    ao_values = stockholder._ao_evaluator(xp)
    total = d[0] + d[1]
    if polar:
        with mol.with_common_orig(origin):
            r = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
            rr = xp.asarray(mol.intor_symmetric('int1e_rr', comp=9))
        derivative, residual = _response(mf, r, xp, tol, max_cycle, freq)
        analytic_q = -xp.einsum('ipq,jpq->ij', rr, derivative).reshape(3, 3, 3)
        quad_field = xp.zeros((mol.natm, 9, 3))
        analytic = -xp.einsum('ipq,jpq->ij', r, derivative)
        alpha = xp.zeros((mol.natm, 3, 3))
        dq = xp.zeros((mol.natm, 3))
    origin_xp = xp.asarray(origin)
    pos = centers - origin_xp
    charge = xp.asarray(z, dtype=xp.float64)
    mu = charge[:, None] * pos
    quad = mu[:, :, None] * pos[:, None, :]
    for b in stockholder._blocks(len(coords), block_size):
        ao = ao_values(mol, coords[b])
        w = partition(ao, coords[b]) * weights[b]
        x = coords[b] - origin_xp
        rho = xp.einsum('gi,gi->g', ao @ total, ao)
        assigned = w * rho
        charge -= assigned.sum(axis=1)
        mu -= assigned @ x
        xx = (x[:, :, None]*x[:, None, :]).reshape(-1, 9)
        quad -= (assigned @ xx).reshape(-1, 3, 3)
        if polar:
            for j, dm in enumerate(derivative):
                response = w * xp.einsum('gi,gi->g', ao @ dm, ao)
                dq[:, j] -= response.sum(axis=1)
                alpha[:, :, j] -= response @ x
                quad_field[:, :, j] -= response @ xx
    result = dict(charges=host(charge), dipole=host(mu), quadrupole=host(quad),
                  origin=origin, proatoms=model, backend='cpu' if xp is np else 'gpu')
    if polar:
        raw = host(alpha)
        q_deriv = host(quad_field).reshape(mol.natm, 3, 3, 3)
        result.update(frequency=freq, polarizability=raw,
                      quadrupole_response=q_deriv, analytic_quadrupole_response=host(analytic_q),
                      quadrupole_error=q_deriv.sum(axis=0)-host(analytic_q),
                      symmetric_polarizability=(raw+raw.transpose(0, 2, 1))*.5,
                      orca_components=raw[:, [0, 1, 2, 1, 2, 2], [0, 1, 2, 0, 0, 1]],
                      isotropic=np.trace(raw, axis1=1, axis2=2)/3,
                      charge_response=host(dq), analytic=host(analytic), residual=residual,
                      quadrature_error=raw.sum(axis=0)-host(analytic))
    return result
