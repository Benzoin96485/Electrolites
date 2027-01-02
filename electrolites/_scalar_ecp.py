"""First nuclear derivatives of contracted scalar ECP integrals on the host.

PySCF 2.13 screens some primitives in ECPscalar_ipnuc that contribute to
ECPscalar on contracted shells. See benchmarks/ecp_contracted_gradient.py.
No change is made to PySCF's classes or integral routines.
"""
import numpy as np
from pyscf import gto

from .isc.somf_gpu import deriv_basis


def ecp_bra(mol):
    """Return a function evaluating <grad chi | V | chi> at fixed geometry.

    bra = ecp_bra(mol) constructs the Cartesian derivative basis once.
    bra() uses all scalar ECPs and bra(i) only the potential at atom i.
    Each result has shape (3, nao, nao). The derivative acts on electron
    coordinates, so moving the bra AO requires a minus sign.
    """
    # The original basis and its ECP table both index the prefix of the
    # augmented env. The extra shells have l+1 or l-1 and retain all
    # exponents, so the integral code screens contractions as in the energy.
    aux, transform = deriv_basis(mol)
    aux._bas = np.vstack((mol._bas, aux._bas))
    shells = (mol.nbas, aux.nbas, 0, mol.nbas)
    cart = None if mol.cart else mol.cart2sph_coeff()

    def bra(site=None):
        table = mol._ecpbas
        if site is not None:
            table = table[table[:, gto.ATOM_OF] == site]
        if not len(table):
            return np.zeros((3, mol.nao, mol.nao))
        aux._ecpbas = table
        v = aux.intor('ECPscalar_cart', shls_slice=shells)
        return transform @ (v if cart is None else v @ cart)

    return bra


def ecp_derivative_generator(mol):
    """Return d(ECPscalar)/dR_i, including both AO and potential motion."""
    centers = set(mol._ecpbas[:, gto.ATOM_OF])
    slices = mol.aoslice_by_atom()[:, 2:]
    bra = ecp_bra(mol)
    total = bra()

    def derivative(atom):
        # By translation invariance, moving one potential gives the
        # opposite of the two AO derivatives for just that potential.
        delta = np.zeros_like(total)
        if atom in centers:
            delta[:] = total if len(centers) == 1 else bra(atom)
        start, stop = slices[atom]
        delta[:, start:stop] -= total[:, start:stop]
        return delta + delta.swapaxes(1, 2)

    return derivative


def _without_ecp(mol):
    """Keep the effective charges and omit only the semilocal integrals."""
    bare = mol.copy()
    bare._ecpbas = mol._ecpbas[:0]
    return bare


class ScalarECPGrad:
    """Mixin for PySCF molecular HF/KS gradient instances with scalar ECPs.

    Use lib.set_class(grad, (ScalarECPGrad, type(grad))) on a fresh host
    driver. The parent handles all non-ECP terms with effective charges.
    """
    __name_mixin__ = 'ScalarECP'

    def get_hcore(self, mol=None):
        mol = self.mol if mol is None else mol
        if not len(mol._ecpbas):
            return super().get_hcore(mol)
        return super().get_hcore(_without_ecp(mol)) - ecp_bra(mol)()

    def hcore_generator(self, mol=None):
        mol = self.mol if mol is None else mol
        if not len(mol._ecpbas) or getattr(self.base, 'with_x2c', None):
            return super().hcore_generator(mol)
        non_ecp = super().hcore_generator(_without_ecp(mol))
        ecp = ecp_derivative_generator(mol)

        def derivative(atom):
            return non_ecp(atom) + ecp(atom)

        return derivative
