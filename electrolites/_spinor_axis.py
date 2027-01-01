"""Transverse derivatives of the integrated four-component Pauli spin."""
import numpy as np

from ._population import host
from ._sf_dhf import adjoint, blocks


def operator(sys):
    """One-electron diag(sigma,sigma)/2 in the orthogonal RKB basis."""
    xp, n, m = sys.xp, sys.n, sys.m
    sigma = -1j*sys.q[1:]
    overlap = xp.asarray(sys.mol.intor_symmetric('int1e_ovlp'))
    ll = xp.einsum('xab,ij->xaibj', sigma, overlap).reshape(3, m, m)
    pp = xp.asarray(sys.mol.intor('int1e_ipovlpip', comp=9)).reshape(3, 3, n, n)
    coeff = sigma[None, :, None] @ sigma[:, None, None] @ sigma[None, None, :]
    ss = xp.einsum('xyzab,yzij->xaibj', coeff, pp).reshape(3, m, m)
    return .5*sys.ao.T @ blocks(ll, xp.zeros_like(ll), ss) @ sys.ao


def transverse(rot, enabled):
    """Orthonormal real tangent covectors that fix the spin direction."""
    if not enabled:
        return None, None
    from .spinor_response import _source
    xp = rot.xp
    s = operator(rot.system)
    spin = host(xp.trace(adjoint(rot.o) @ s @ rot.o, axis1=1, axis2=2)).real
    size = np.linalg.norm(spin)
    if size < 1.e-8:
        raise ValueError('no resolved integrated spin axis to constrain')
    axis = spin/size
    a = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    a /= np.linalg.norm(a)
    transverse = xp.asarray(np.stack([a, np.cross(axis, a)]))
    q = _source(rot, s) @ transverse.T
    if len(q) < 2 or np.linalg.eigvalsh(host(q.T @ q))[0] < 1.e-16:
        raise ValueError('insufficient transverse modes to fix the spin direction')
    return xp.linalg.qr(q, mode='reduced')[0], axis
