"""Electric field gradient and contact-density response in scalar relativity."""
import numpy as np

from ._efg_hfc_grad import _explicit, _nuclear_efg
from ._nuclear_response import _origin
from ._population import host
from .isc.somf_gpu import cart_mol, deriv_basis, projection_residual


class _MomentumProbe:
    """Differentiate W_ab = <grad i| (d_a d_b G) |grad j> analytically.

    For each center replace the bra by its exact spatial derivative in a
    Cartesian Gaussian basis. The constant derivative map commutes with
    grad. This needs only the existing second probe derivatives of p.Gp.
    """

    def __init__(self, mol, gamma):
        derived, t = deriv_basis(mol)
        if not projection_residual(mol, derived, t) < 1.e-10:
            raise ValueError('inaccurate Gaussian derivative expansion for the EFG')
        self.block = derived + cart_mol(mol)
        self.slices = derived.aoslice_by_atom()[:, 2:]
        self.nd = derived.nbas
        dm = host(gamma)
        if not mol.cart:
            dm = dm @ mol.cart2sph_coeff().T
        self.bra = t.swapaxes(-1, -2) @ dm

    def explicit(self, xyz, zeta):
        m, k = self.block, self.nd
        nd, nc = self.bra.shape[-2:]

        def cross(key, reverse=False):
            block = (k, m.nbas, 0, k) if reverse else (0, k, k, m.nbas)
            val = m.intor(key, comp=9, shls_slice=block)
            if reverse:
                val = val.swapaxes(-1, -2)
            return val.reshape(3, 3, nd, nc)

        with m.with_rinv_origin(xyz), m.with_rinv_zeta(zeta):
            w = cross('int1e_ipipprinvp')
            w += cross('int1e_ipipprinvp', reverse=True)
            mixed = cross('int1e_ipprinvpip')
            w += mixed + mixed.swapaxes(0, 1)
        # Spatial to center derivative gives a minus sign. The ket
        # contributes the same amount for a real symmetric density.
        return -2 * np.stack([
            np.einsum('xpq,abpq->xab', self.bra[:, i:j], w[:, :, i:j])
            for i, j in self.slices])


class Electric:
    """Reuse both transformed densities and the AO derivative map over sites."""

    def __init__(self, helper, densities, axes):
        self.helper, self.axes = helper, axes
        self.mol = helper._build()[0]
        self.ll, self.ss = densities
        self.probe = None if self.ss is None else _MomentumProbe(self.mol, self.ss.x)

    def site(self, atom, zeta, weights, shape):
        m, axes, xp = self.mol, self.axes, self.helper.xp
        xyz = m.atom_coord(atom)
        with m.with_rinv_origin(xyz), m.with_rinv_zeta(zeta):
            explicit = _explicit(m, host(self.ll.x)[None])[0]
        if self.probe is not None:
            explicit += self.probe.explicit(xyz, zeta)
        # The probe translates with its nucleus.
        explicit[atom] = 0.
        explicit[atom] = -explicit.sum(axis=0)
        if axes is not None:
            explicit = np.einsum('pax,axij->pij', axes, explicit)
        total = explicit.reshape(-1, 3, 3)
        with _origin(m):
            v, w = self.helper.field_gradient_operator(atom)
        for g, op in ((self.ll, v), (self.ss, w)):
            if g is not None:
                dy = g.d.reshape(len(total), -1) @ xp.asarray(op).reshape(9, -1).T
                total += host(dy).reshape(total.shape)
        nuc = _nuclear_efg(m, atom)
        if weights is not None:
            total = np.tensordot(weights, total, axes=1)
            nuc = np.einsum('kp,pax,axij->kij', weights, axes, nuc, optimize=True)
        total = total.reshape(*shape, 3, 3)
        total = .5 * (total + total.swapaxes(-1, -2))
        tr = np.trace(total, axis1=-2, axis2=-1)
        el = np.eye(3) * (tr[..., None, None] / 3) - total
        return dict(dV=el+nuc, dV_el=el, dV_nuc=nuc, drho0=-tr/(4*np.pi))
