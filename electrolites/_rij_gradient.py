"""Molecular GPU derivatives with RI-J Coulomb and direct exchange."""

import numpy as np
from pyscf import df, lib


class _GPUJOnly:
    """Combine the GPU Coulomb-fit derivative with direct exchange.

    In GPU4PySCF 1.8.1 a DF gradient fits both J and K even when
    only_dfj is true. Intercept the two-electron contribution locally.
    """

    auxbasis_response = True

    def jk_energy_per_atom(self, dm=None, j_factor=1, k_factor=1, omega=0,
                           hermi=0, verbose=None):
        from copy import copy
        from gpu4pyscf.df.grad.rhf import Gradients
        if dm is None:
            dm = self.base.make_rdm1()
        out = np.zeros((self.mol.natm, 3))
        if j_factor:
            # The DF gradient resets with_df. Keep the SCF caches intact.
            fit = copy(self.base)
            fit.with_df = copy(fit.with_df)
            if fit.with_df.auxmol is None:
                fit.with_df.auxmol = df.addons.make_auxmol(fit.mol, fit.with_df.auxbasis)
            total = dm if dm.ndim == 2 else dm[0]+dm[1]
            driver = Gradients(fit)
            driver.auxbasis_response = self.auxbasis_response
            out += driver.jk_energy_per_atom(
                total, j_factor, 0., omega, hermi=1, verbose=verbose)
        if k_factor:
            out += super().jk_energy_per_atom(dm, 0., k_factor, omega, hermi, verbose)
        return out


def gradient(mf, direct):
    """Keep the parent SCF and use its ordinary four-center gradient for K."""
    direct.base = mf
    return lib.set_class(direct, (_GPUJOnly, type(direct)), 'RIJ'+type(direct).__name__)
