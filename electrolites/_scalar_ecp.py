"""First and second derivatives of contracted scalar ECP integrals on the host.

PySCF 2.13 screens some primitives in ECPscalar_ipnuc that contribute to
ECPscalar on contracted shells. See benchmarks/ecp_contracted_gradient.py.
No change is made to PySCF's classes or integral routines.
"""
import numpy as np
from pyscf import gto, lib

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


def _second_basis(mol):
    """Return <d² chi | V | chi> and <d chi | V | d chi> per ECP site."""
    d, first = deriv_basis(mol)
    dd, second = deriv_basis(d)
    original = mol.nbas
    end = original+d.nbas
    dd._bas = np.vstack((mol._bas, d._bas, dd._bas))
    cart = None if mol.cart else mol.cart2sph_coeff()
    centers = mol._ecpbas[:, gto.ATOM_OF]

    def integrals(site=None):
        dd._ecpbas = mol._ecpbas if site is None else mol._ecpbas[centers == site]
        # Environments are nested prefixes. All three blocks keep their
        # contraction lists even for high-exponent primitives far from V.
        v = dd.intor('ECPscalar_cart', shls_slice=(end, dd.nbas, 0, original))
        t = second @ (v if cart is None else v @ cart)
        aa = first[:, None] @ t[None]
        v = dd.intor('ECPscalar_cart', shls_slice=(original, end, original, end))
        ab = (first @ v)[:, None] @ first[None].swapaxes(-1, -2)
        return aa, ab

    return integrals


def ecp_hessian_generator(mol):
    """Return d²V/dR_i dR_j in (3, 3, nao, nao) blocks for scalar ECPs.

    For a potential on k each moving AO carries the relative displacement
    of its own center from k. Expand the two relative displacements to
    reuse the sum over sites and only request sites i and j for each pair.
    """
    from functools import lru_cache

    centers = set(mol._ecpbas[:, gto.ATOM_OF])
    if not centers:
        return lambda i, j: np.zeros((3, 3, mol.nao, mol.nao))
    integrals = _second_basis(mol)
    aa, ab = integrals()
    # Bound the number of stored integral sets independently of natm.
    site = lru_cache(maxsize=2)(integrals) if len(centers) > 1 else lambda k: (aa, ab)
    rows = [slice(p, q) for p, q in mol.aoslice_by_atom()[:, 2:]]

    def derivative(i, j):
        x, y = rows[i], rows[j]
        delta = np.zeros_like(aa)
        if i == j:
            delta[:, :, x] += aa[:, :, x]
        delta[:, :, x, y] += ab[:, :, x, y]
        if i in centers:
            a, b = site(i)
            delta[:, :, y] -= a[:, :, y]
            delta[:, :, :, y] -= b[:, :, :, y]
            if i == j:
                delta += a
                delta += b
        if j in centers:
            a, b = site(j)
            delta[:, :, x] -= a[:, :, x]
            delta[:, :, x] -= b[:, :, x]
        return delta + delta.swapaxes(-1, -2)

    return derivative


class ScalarECPHess:
    """Local mixin for PySCF molecular Hessians with contracted scalar ECPs."""
    __name_mixin__ = 'ScalarECP'

    def get_hcore(self, mol=None):
        mol = self.mol if mol is None else mol
        if not len(mol._ecpbas):
            return super().get_hcore(mol)
        aa, ab = super().get_hcore(_without_ecp(mol))
        a, b = _second_basis(mol)()
        return aa + a, ab + b

    def hcore_generator(self, mol=None):
        mol = self.mol if mol is None else mol
        if not len(mol._ecpbas) or getattr(self.base, 'with_x2c', None):
            return super().hcore_generator(mol)
        non_ecp = super().hcore_generator(_without_ecp(mol))
        ecp = ecp_hessian_generator(mol)

        def derivative(i, j):
            return non_ecp(i, j) + ecp(i, j)

        return derivative


def _contract_second(mol, dm):
    """Contract one ECP at a time for a partial nuclear Hessian.

    Each potential site contributes the AO-center Hessian T in relative
    coordinates R_i - R_site. Summing rows and columns implements the
    transformation back to nuclear coordinates. This avoids building a
    stack of natm² matrices with two free AO indices.
    """
    centers = np.repeat(np.arange(mol.natm), np.diff(mol.aoslice_by_atom()[:, 2:]).ravel())
    out = np.zeros((mol.natm, mol.natm, 3, 3))
    integrals = _second_basis(mol)
    for k in np.unique(mol._ecpbas[:, gto.ATOM_OF]):
        aa, ab = integrals(k)
        t = np.zeros_like(out)
        np.add.at(t, (centers, centers), np.einsum('xyij,ji->ixy', aa, dm))
        np.add.at(t, (centers[:, None], centers), np.einsum('xyij,ji->ijxy', ab, dm))
        out += t
        out[k] -= t.sum(axis=0)
        out[:, k] -= t.sum(axis=1)
        out[k, k] += t.sum(axis=(0, 1))
    # A real symmetric density gives an equal contribution from the ket.
    return 2*out


class DeviceScalarECPGrad:
    """Replace just the ECP energy derivative in a GPU4PySCF gradient."""
    __name_mixin__ = 'ScalarECP'

    def _hcore_energy(self, dm0, dme0):
        import cupy as cp

        driver = lib.view(self, type(self))
        driver.mol = _without_ecp(self.mol)
        g = super(DeviceScalarECPGrad, driver)._hcore_energy(dm0, dme0)
        dm = cp.asnumpy(dm0)
        ecp = ecp_derivative_generator(self.mol)
        for i in range(self.mol.natm):
            g[i] += np.einsum('xij,ji->x', ecp(i), dm)
        return g


class DeviceScalarECPHess:
    """Contract host ECP derivatives in GPU4PySCF's nuclear and MO layouts."""
    __name_mixin__ = 'ScalarECP'

    def _bare_driver(self):
        # A pickle-based copy drops the SCF integral caches on the GPU.
        driver = lib.view(self, type(self))
        driver.mol = _without_ecp(self.mol)
        driver.base = lib.view(self.base, type(self.base))
        driver.base.mol = driver.mol
        return super(DeviceScalarECPHess, driver)

    def partial_hess_elec(self, mo_energy=None, mo_coeff=None, mo_occ=None, *args, **kwargs):
        import cupy as cp

        c = self.base.mo_coeff if mo_coeff is None else mo_coeff
        w = self.base.mo_occ if mo_occ is None else mo_occ
        de = self._bare_driver().partial_hess_elec(mo_energy, c, w, *args, **kwargs)
        dm = cp.asnumpy(self.base.make_rdm1(c, w))
        if dm.ndim == 3:
            dm = dm.sum(axis=0)
        return de+cp.asarray(_contract_second(self.mol, dm))

    def make_h1(self, mo_coeff, mo_occ, *args, **kwargs):
        import cupy as cp

        h1 = self._bare_driver().make_h1(mo_coeff, mo_occ, *args, **kwargs)
        blocks = [(h1, mo_coeff, mo_occ)] if mo_coeff.ndim == 2 else zip(h1, mo_coeff, mo_occ)
        projections = [(h, c, c[:, w > 0]) for h, c, w in blocks]
        ecp = ecp_derivative_generator(self.mol)
        for i in range(self.mol.natm):
            v = cp.asarray(ecp(i))
            for h, c, o in projections:
                h[i] += c.T @ v @ o
        return h1
