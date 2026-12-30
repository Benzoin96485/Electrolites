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

    def __init__(self, mol, aux, c, indices, *, rs=None):
        # ORCA 7 NoRI LC excitation controls mix only the three-center
        # integrals. The metric and ground-state MP2 stay full Coulomb.
        self.rs = rs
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
            if rs is not None:
                omega, hf = rs
                raw *= hf
                with mol.with_range_coulomb(omega), aux.with_range_coulomb(omega):
                    raw += (1-hf)*df.incore.aux_e2(mol, aux, aosym='s1')
            raw = c.T @ raw.transpose(2, 0, 1) @ self.c
        else:
            from .dfmp2_grad import _RI
            ri = _RI(mol, aux)
            if ri._u is not None:
                raise NotImplementedError('requires a full-rank auxiliary Coulomb metric')
            self.lower = ri.low
            raw = ri.raw(c, self.c)
            if rs is not None:
                omega, hf = rs
                raw *= hf
                with ri.opt.mol.with_range_coulomb(omega):
                    raw += (1-hf)*ri.raw(c, self.c)
            raw = raw.transpose(2, 0, 1)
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
        return gradient([self], [bar])

    def _pullback(self, bar):
        gamma = _solve(self.lower, bar, self.xp, trans=True)
        n = len(gamma)
        lam = gamma.reshape(n, -1) @ self.coeff.reshape(n, -1).T
        return gamma, lam

    def _contract(self, gamma, lam):
        xp = self.xp

        def contract(mol, aux, g, metric):
            if xp is np:
                return _cpu_gradient(mol, aux, self.c, g, metric)
            from .dfmp2_grad import nonsep_grad
            return nonsep_grad(mol, aux, self.c, self.c, .5*g, .5*metric)

        if self.rs is None:
            return contract(self.mol, self.aux, gamma, lam)
        omega, hf = self.rs
        grad = contract(self.mol, self.aux, hf*gamma, lam)
        mol, aux = self.mol.copy(), self.aux.copy()
        mol.omega = aux.omega = omega
        grad += contract(mol, aux, (1-hf)*gamma, xp.zeros_like(lam))
        return grad


def gradient(fits, bars):
    """Contract one shared metric for the spin-summed RI energy."""
    gamma, metric = zip(*(f._pullback(bar) for f, bar in zip(fits, bars)))
    # Opposite-spin pair products are invariant only under a simultaneous
    # rotation of the two auxiliary axes. Check their sum before symmetrizing.
    lam = sum(metric)
    if float(abs(lam-lam.T).max()) > 1.e-7*max(1., float(abs(lam).max())):
        raise RuntimeError('inconsistent RI metric adjoint')
    grad = fits[0]._contract(gamma[0], .5*(lam+lam.T))
    for f, g in zip(fits[1:], gamma[1:]):
        grad += f._contract(g, f.xp.zeros_like(lam))
    return grad
