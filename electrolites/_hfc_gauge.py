"""One-electron intersite hyperfine gauge term for a real spin density."""

from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import nmr


def _quadrature(nquad):
    if not isinstance(nquad, Integral) or isinstance(nquad, bool) or nquad < 1:
        raise ValueError('nquad must be a positive integer')


def _diamagnetic(mol, dm, first, second, nquad):
    """Contract (m_A × r_A)·(m_B × r_B) / (r_A r_B)^3 with a density."""
    op = nmr.dso_integral(mol, first, second, nquad)
    t = np.einsum('xyij,ji->yx', op, dm)
    return np.eye(3)*np.trace(t)-t


def intersite(mol, dms, residual, atoms, charges, g_factors, g_factor, nquad):
    """Contract the remote spin-orbit centres with a relaxed AO spin density.

    The first index of A is electron spin, the second nuclear moment. Skip
    the divergent point-nucleus self term. See Lang et al. (2020), Eq. (17).
    """
    from . import epr_response as epr
    _quadrature(nquad)
    if mol.has_ecp():
        raise NotImplementedError('the gauge correction of an ECP is not available')
    atoms, isotopes, gn = epr._nuclei(mol, atoms, g_factors)
    z = epr._charges(mol, charges)
    xyz = mol.atom_coords()
    result = np.zeros((len(atoms), 3, 3))
    for i, k in enumerate(atoms):
        for a, q in enumerate(z):
            if a != k and q:
                result[i] += q*_diamagnetic(mol, dms, xyz[a], xyz[k], nquad)
    unit = epr._hyperfine_unit(g_factor, .5*mol.spin)*nist.ALPHA**2/4
    result *= unit*gn[:, None, None]
    return epr.HyperfineGauge(atoms, isotopes, gn, result, {'gauge_1e': result}, residual)
