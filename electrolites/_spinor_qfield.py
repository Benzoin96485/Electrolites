"""First and second nuclear derivatives of a laboratory quadratic field."""
import numpy as np

from . import spinor_multipole as sm
from ._population import host
from ._sf_dhf import adjoint, blocks
from ._spinor_second import _basis, _completion, _group
from .isc.somf_gpu import cart_mol


def _weighted(sys, mol):
    """Contract Q on the two shell levels before transforming momenta."""
    xp = sys.xp

    def potential(m):
        with m.with_common_orig(sys.origin):
            rr = m.intor_symmetric('int1e_rr', comp=9)
        return xp.asarray(np.einsum('t,tij->ij', sys.qfield, rr[[0, 4, 8, 1, 2, 5]]))

    aux, u = sm._momentum(sys, mol)
    large = xp.kron(xp.eye(2), potential(mol))
    small = (adjoint(u) @ (potential(aux) @ u)).sum(axis=0)
    return blocks(large, xp.zeros_like(large), small)


def first(sys):
    """The spatial derivative of the bra commutes with kinetic balance."""
    m, xp = sys.mol, sys.xp
    aux, t = _basis(m)
    pair = aux+cart_mol(m)
    op = _weighted(sys, pair).reshape(4, pair.nao, 4, pair.nao)
    mixed = op[:, :aux.nao, :, aux.nao:].reshape(4*aux.nao, -1)
    if not m.cart:
        mixed = mixed @ xp.kron(xp.eye(4), xp.asarray(m.cart2sph_coeff()))
    jac = -xp.kron(xp.eye(4), xp.asarray(t)) @ mixed
    labels = m.aoslice_by_atom()[:, 2:]

    def derivative(atom):
        a, b = labels[atom]
        mask = xp.zeros(m.nao)
        mask[a:b] = 1.
        bra = jac*xp.tile(mask, 4)[None, :, None]
        return bra+adjoint(bra)
    return derivative


def second(state, atoms, labels):
    """Cross-center blocks plus the derivative of the translation identity."""
    from ._spinor_raman import electric

    sys = state._system
    m, xp, n = sys.mol, sys.xp, sys.n
    aux, t = _basis(m)
    tr = xp.kron(xp.eye(4), xp.asarray(t))
    op = _weighted(sys, aux)
    d = state.rkb_density.reshape(4, n, 4, n)
    mixed = (tr[:, None] @ (op @ adjoint(tr))).reshape(3, 3, 4, n, 4, n)
    pair = 2.*xp.einsum('xyuisj,sjui->xyij', mixed, d).real
    result = _completion(_group(labels, pair))
    # d/dt V(r+t) at zero is F + U.r. The F part is handled separately.
    dipole = electric(sys)
    u = xp.asarray(sys.field_gradient)
    for k in atoms:
        slope = xp.einsum('xaij,ji->xa', dipole(k), state.rkb_density).real
        result[k, k] += slope @ u
    ids = list(atoms)
    return host(result)[ids][:, ids]
