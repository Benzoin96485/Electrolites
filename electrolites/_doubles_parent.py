"""SCF and response integral choices, independent of the RI doubles fit."""
from copy import deepcopy

import numpy as np

from ._population import array_module


def build_parent(mf, *, gpu, jfit, jkfit, lc=False):
    """Configure the parent before solving SCF. Never retrofit a solved TD."""
    if jfit is not None and jkfit is not None:
        raise ValueError('choose either jfit (RI-J) or jkfit (RI-JK)')
    if gpu:
        if lc:
            # Set the device semilocal exchange omega before the first SCF build.
            from . import xc_omega
            xc_omega.apply()
        if jfit is not None:
            # Repair GPU4PySCF 1.8.1's only_dfj call signature and spin batching.
            from . import patch
            patch('fastdfj')
        mf = mf.to_gpu()
    if jfit is not None:
        return mf.density_fit(auxbasis=deepcopy(jfit), only_dfj=True)
    if jkfit is not None:
        return mf.density_fit(auxbasis=deepcopy(jkfit), only_dfj=False)
    return mf


def parent_info(mf):
    """Identify a molecular DF backend and check its complete canonical Fock.

    density_fit() can inherit converged=True from an already solved SCF
    object. A small TD residual alone would then certify a response built
    from stale orbital energies and a newly chosen interaction.
    """
    fit = getattr(mf, 'with_df', None)
    only_j = getattr(mf, 'only_dfj', None)
    if fit is None and only_j is None:
        return dict(parent_fit='conventional', jfit=None, jkfit=None, parent_residual=None)
    xp = array_module(mf.mo_coeff[0])
    if xp is np:
        from pyscf.df.df import DF
        from pyscf.df.df_jk import _DFHF
    else:
        from gpu4pyscf.df.df import DF
        from gpu4pyscf.df.df_jk import _DFHF
    if (not isinstance(mf, _DFHF) or not isinstance(fit, DF)
            or not isinstance(only_j, (bool, np.bool_)) or fit.mol is not mf.mol):
        raise NotImplementedError('use a molecular density_fit() parent with RI-J or RI-JK')
    if mf.mol.omega or getattr(fit.auxmol, 'omega', 0):
        raise ValueError('the base DF integrals require the full Coulomb operator')
    # Include inactive orbitals and both spins, on the reference device.
    c, eps = xp.asarray(mf.mo_coeff), xp.asarray(mf.mo_energy)
    fock = c.swapaxes(-1, -2) @ mf.get_fock() @ c
    idx = xp.arange(c.shape[-1])
    fock[..., idx, idx] -= eps
    error = float(abs(fock).max())
    if not error <= 1e-5:
        raise ValueError(f'canonical DF Fock residual {error:.2g} Eh exceeds 1e-5 Eh. '
                         'Reconverge SCF and response with the chosen fit')
    basis = fit.auxbasis
    if basis is None:
        basis = getattr(fit.auxmol, 'basis', None)
    basis = deepcopy(basis)
    return dict(parent_fit='ri-j' if only_j else 'ri-jk',
                jfit=basis if only_j else None, jkfit=None if only_j else basis,
                parent_residual=error)
