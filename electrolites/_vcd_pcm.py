"""Explicit nuclear terms of a stationary Gaussian PCM reaction field."""
from copy import copy

import numpy as np


class GaussianField:
    """Apply the molecular PCM derivatives on a private copy of a checked field."""

    def __init__(self, pcm, charge, xp):
        # The native derivatives can refresh cached potentials, charges
        # and densities. Keep that cache private to the derivative driver.
        self.model = copy(pcm)
        self.model.surface = copy(pcm.surface)
        self.model._intermediates = dict(pcm._intermediates)
        self.model.equilibrium_solvation = True
        self.charge = charge
        self.xp = xp
        if np.any(pcm.mol.atom_charges() == 0):
            raise NotImplementedError('Gaussian solvent derivatives require real atoms')

    def response(self, dm):
        """Symmetric dielectric map applied to the spin-summed real density."""
        return self.model._B_dot_x(dm)

    def fock1(self):
        """Fixed-density AO derivatives, including both K and R and the moving cavity."""
        if self.xp is np:
            from pyscf.solvent.hessian.pcm import analytical_grad_vmat
            return analytical_grad_vmat(self.model, self.charge)
        from gpu4pyscf.solvent.hessian.pcm import analytical_grad_vmat
        # The GPU routine projects into MO x occupied MO. Return the
        # common AO derivative once and project each spin in tensors().
        n = self.model.mol.nao
        return analytical_grad_vmat(self.model, self.charge, self.xp.eye(n), self.xp.ones(n))

    def ground_hessian(self):
        """Fixed-density solvent Hessian. The orbital response is counted in hess_elec."""
        return self.model.hess(self.charge)
