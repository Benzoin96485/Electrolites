"""Shared conventions for the CPU and CUDA molecular COSX engines."""
import numbers

import numpy as np
from pyscf import lib


def fit_mode(value):
    if isinstance(value, (bool, np.bool_)):
        return 'symmetric' if value else 'none'
    if isinstance(value, str) and value in ('none', 'one-sided', 'symmetric',
                                            'variational'):
        return value
    raise ValueError("fit_ovlp must be a bool, 'none', 'one-sided', "
                     "'symmetric' or 'variational'")


def positive_int(value, name):
    if (not isinstance(value, numbers.Integral)
            or isinstance(value, bool) or value <= 0):
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def check_relative(value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError('relative_tol must be a boolean')
    return bool(value)


def check_tol(value, name):
    if (not isinstance(value, numbers.Real) or isinstance(value, bool)
            or not np.isfinite(value) or value < 0):
        raise ValueError(f'{name} must be finite and nonnegative')
    return float(value)


def check_level(level):
    from pyscf.sgx.sgx_jk import SGX_RAD_GRIDS
    if (not isinstance(level, numbers.Integral) or isinstance(level, bool)
            or not 0 <= level < len(SGX_RAD_GRIDS)):
        raise ValueError(f'COSX grid level must be 0..{len(SGX_RAD_GRIDS) - 1}')
    return int(level)


def cosx_grids(mol, level):
    """PySCF pruned COSX grids without the extra padding points.

    Levels 0..6 use angular schemes 1..7 of JCP 155, 104109 (2021).
    Return coordinates, weights, owner atoms and the underlying Grids.
    """
    from pyscf.sgx.sgx_jk import get_gridss
    return unpadded(get_gridss(mol, check_level(level), 1e-10,
                               use_opt_grids=True))


def unpadded(grids):
    keep = grids.atm_idx >= 0
    return grids.coords[keep], grids.weights[keep], grids.atm_idx[keep], grids


def get_grid(mol, level, grids, fit):
    xyz, w, atoms, obj = cosx_grids(mol, level) if grids is None else grids
    xyz, w, atoms = np.asarray(xyz), np.asarray(w), np.asarray(atoms)
    if (xyz.ndim != 2 or not len(xyz) or xyz.shape[1] != 3
            or w.shape != (len(xyz),) or atoms.shape != w.shape
            or atoms.dtype.kind not in 'iu' or np.any(atoms < 0)
            or np.any(atoms >= mol.natm) or w.dtype.kind not in 'iuf'
            or xyz.dtype.kind not in 'iuf' or not np.isfinite(xyz).all()
            or not np.isfinite(w).all() or np.any(w < 0)):
        raise ValueError('invalid COSX points, weights or owner atoms')
    if fit and np.count_nonzero(w) < mol.nao:
        raise np.linalg.LinAlgError('too few grid points for the COSX overlap fit')
    return xyz.astype(float, copy=False), w.astype(float, copy=False), atoms, obj


def weight_response(engine, eg):
    """Sum (dw_g/dR) eg for a standard moving atom-centered grid."""
    from pyscf.dft.gen_grid import becke_lko
    from pyscf.grad.rks import get_dw_partition_sorted
    if getattr(engine.grids, 'becke_scheme', None) is not becke_lko:
        raise NotImplementedError('COSX weight derivatives require the LKO partition')
    de = np.zeros((engine.mol.natm, 3))
    blk = max(64, int(2e8 / engine.mol.natm / 24))
    for p0, p1 in lib.prange(0, engine.npts, blk):
        w1 = get_dw_partition_sorted(
            engine.mol, engine.atm_idx[p0:p1], engine.coords[p0:p1],
            engine.weights[p0:p1], engine.grids.radii_adjust,
            engine.grids.atomic_radii)
        de += np.einsum('xag,g->ax', w1, eg[p0:p1])
    return de


def densities(xp, dms, nao, hermi=1, gradient=False):
    """Guard the native kernels, including int32 inputs and complex arrays."""
    if hermi not in (0, 1, 2):
        raise ValueError('hermi must be 0, 1 or 2')
    dms = xp.asarray(dms)
    if not dms.size or dms.shape[-2:] != (nao, nao):
        raise ValueError(f'expected nonempty AO densities ending in ({nao}, {nao})')
    if dms.dtype.kind not in 'iuf':
        raise NotImplementedError('COSX needs real density matrices')
    dms = dms.astype(xp.float64, copy=False)
    if not xp.isfinite(dms).all():
        raise ValueError('nonfinite COSX density')
    if gradient and not xp.allclose(dms, dms.swapaxes(-1, -2),
                                    atol=1e-12, rtol=1e-12):
        raise ValueError('COSX gradients need symmetric densities')
    return dms.reshape(-1, nao, nao), dms.shape


def operators(mol, omega, lr_factor, sr_factor):
    """Return c, d and |omega| for (c + d erf(|omega| r))/r."""
    if omega is None:
        omega = mol.omega
    if any(not isinstance(x, numbers.Real) or not np.isfinite(x)
           for x in (omega, lr_factor, sr_factor) if x is not None):
        raise ValueError('COSX operator coefficients must be real and finite')
    if lr_factor is sr_factor is None:
        lr_factor, sr_factor = float(omega >= 0), float(omega <= 0)
    elif lr_factor is None:
        lr_factor = sr_factor if omega == 0 else 0.
    elif sr_factor is None:
        if omega < 0:
            raise ValueError('a pure long-range operator needs omega >= 0')
        sr_factor = lr_factor if omega == 0 else 0.
    elif omega == 0 and lr_factor != sr_factor:
        raise ValueError('unequal range factors need a nonzero omega')
    return float(sr_factor), float(lr_factor - sr_factor), abs(float(omega))
