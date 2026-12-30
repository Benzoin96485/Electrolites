"""Full-rank Coulomb RI factors, their orbital pullback and explicit derivatives."""
import numpy as np
from pyscf import df
from pyscf.grad.mp2 import _shell_prange

from ._population import array_module


def _solve(lower, x, xp, trans=False):
    if xp is np:
        from scipy.linalg import solve_triangular
    else:
        from cupyx.scipy.linalg import solve_triangular
    matrix = lower.T if trans else lower
    return solve_triangular(matrix, x.reshape(len(x), -1), lower=not trans).reshape(x.shape)


def _cpu_gradient(mol, aux, c, gamma, lam):
    """Gamma : d(ij|P) - 1/2 Lambda : d(P|Q), with fixed MO coefficients."""
    ao = np.zeros((3, mol.nao))
    auxgrad = np.zeros((3, aux.nao))
    loc = aux.ao_loc_nr()
    for i, j, _ in _shell_prange(aux, 0, aux.nbas, 64):
        shells = (0, mol.nbas, 0, mol.nbas, i, j)
        ix = slice(loc[i], loc[j])
        d = c @ gamma[ix] @ c.T
        v = df.incore.aux_e2(mol, aux, intor='int3c2e_ip1', comp=3, shls_slice=shells)
        ao -= 2*np.einsum('xijp,pij->xi', v, d)
        del v
        v = df.incore.aux_e2(mol, aux, intor='int3c2e_ip2', comp=3, shls_slice=shells)
        auxgrad[:, ix] -= np.einsum('xijp,pij->xp', v, d)
        del d, v
        v = aux.intor('int2c2e_ip1', comp=3, shls_slice=(i, j, 0, aux.nbas))
        auxgrad[:, ix] += np.einsum('xpq,pq->xp', v, lam[ix])
    result = np.zeros((mol.natm, 3))
    for basis, values in ((mol, ao), (aux, auxgrad)):
        for atom, (_, _, p, q) in enumerate(basis.aoslice_by_atom()):
            result[atom] += values[:, p:q].sum(axis=1)
    return result


class Fit:
    """One active index and one complete MO index for the orbital derivative."""

    def __init__(self, mol, aux, c, indices):
        self.mol, self.aux = mol, aux
        self.xp = xp = array_module(c)
        self.indices = idx = xp.asarray(indices)
        self.c = c[:, idx]
        if xp is np:
            try:
                self.lower = np.linalg.cholesky(aux.intor('int2c2e', hermi=1))
            except np.linalg.LinAlgError as exc:
                raise NotImplementedError('requires a full-rank auxiliary Coulomb metric') from exc
            raw = df.incore.aux_e2(mol, aux, aosym='s1')
            raw = c.T @ raw.transpose(2, 0, 1) @ self.c
        else:
            from .dfmp2_grad import _RI
            ri = _RI(mol, aux)
            if ri._u is not None:
                raise NotImplementedError('requires a full-rank auxiliary Coulomb metric')
            self.lower = ri.low
            raw = ri.raw(c, self.c).transpose(2, 0, 1)
        if not bool(xp.all(xp.isfinite(self.lower))) or len(self.lower) != aux.nao:
            raise ValueError('invalid Coulomb metric factor')
        self.all = _solve(self.lower, raw, xp)
        self.active = xp.ascontiguousarray(self.all[:, idx])
        self.coeff = _solve(self.lower, self.active, xp, trans=True)

    def orbitals(self, bar):
        """Derivative of symmetric MO factors for dC = C U."""
        xp = self.xp
        n = self.all.shape[1]
        out = xp.zeros((n, n))
        out[:, self.indices] = 2*xp.einsum('Pik,Pjk->ij', self.all, bar)
        return out

    def gradient(self, bar):
        """Differentiate both the raw three-center tensor and the fit metric."""
        xp = self.xp
        gamma = _solve(self.lower, bar, xp, trans=True)
        n = len(gamma)
        lam = gamma.reshape(n, -1) @ self.coeff.reshape(n, -1).T
        # Auxiliary rotations cancel from the pair products.
        if float(abs(lam-lam.T).max()) > 1.e-7*max(1., float(abs(lam).max())):
            raise RuntimeError('inconsistent RI metric adjoint')
        lam = .5*(lam+lam.T)
        if xp is np:
            return _cpu_gradient(self.mol, self.aux, self.c, gamma, lam)
        from .dfmp2_grad import nonsep_grad
        return nonsep_grad(self.mol, self.aux, self.c, self.c, .5*gamma, .5*lam)
