"""Small-system CC2 reference using explicit matrices on the entire CI space.

Build the Hamiltonian by direct FCI actions, form both similarity transforms
with matrix exponentials, then differentiate with commutators. This path
uses neither response contractions nor amplitudes from the implementation.
"""
import numpy as np
from pyscf.fci import direct_uhf
from scipy import sparse
from scipy.linalg import expm
from scipy.optimize import root

from .ccsdtq_reference import Reference


class Dense:
    def __init__(self, mf, frozen=0, *, auxbasis=None):
        ref = Reference(mf, frozen, auxbasis=auxbasis)
        if len(ref.ref) > 600:
            raise ValueError('use at most 600 determinants in this dense reference')
        self.ref = ref
        self.e0 = ref.e_hf
        dim = len(ref.ref)
        eye = np.eye(dim)
        self.h = np.stack([ref.action(x) for x in eye], axis=1)-ref.energy*eye
        u = mf if mf.istype('UHF') else mf.to_uhf()
        r = mf.mol.intor('int1e_r')
        center = mf.mol.atom_charges() @ mf.mol.atom_coords()
        self.operators = []
        for a, y in enumerate(r):
            mo = u.mo_coeff.transpose(0, 2, 1) @ y @ u.mo_coeff
            const = -center[a]+sum(np.trace(x[:frozen, :frozen]) for x in mo)
            op = mo[:, frozen:, frozen:]
            self.operators.append(const*eye+np.stack([
                direct_uhf.contract_1e(op, x, ref.n, ref.nelec).ravel() for x in eye
            ], axis=1))
        self.operators = np.stack(self.operators)
        self.index = np.hstack([np.flatnonzero(ref.rank == n) for n in (1, 2)])
        self.ns = int(sum(ref.rank == 1))
        a, b = ref.ops
        self.tau = [sparse.kron(a[i], b[j], format='csr')
                    for i, j in zip(*np.unravel_index(self.index, ref.shape))]
        self.gap = np.diag(np.stack([
            direct_uhf.contract_1e(ref.fock, x, ref.n, ref.nelec).ravel() for x in eye
        ]))
        self.gap = self.gap[self.index]-self.gap[0]
        self.t = self._solve(np.zeros(len(self.index)), np.zeros_like(self.h))
        hbar, hhat, c, d = self._algebra(self.t)
        self.e_tot = self.e0+hbar[0, 0]
        self.j = self._jacobian(hbar, hhat)
        lam = np.linalg.solve(self.j.T, -hbar[0, self.index])
        left = ref.ref.copy()
        left[self.index] = lam
        upper = left.copy()
        upper[ref.rank == 2] = 0.
        self.k = self._hessian(hbar, upper)
        self.k[:self.ns, :self.ns] += self._hessian(
            hhat, left-upper)[:self.ns, :self.ns]
        self.dipole, self.xi, self.eta = [], [], []
        for h in d @ self.operators @ c:
            self.dipole.append(-left @ h[:, 0])
            self.xi.append(h[self.index, 0])
            self.eta.append(left @ self._columns(h))
        self.xi, self.eta = np.array(self.xi).T, np.array(self.eta)

    def _columns(self, h):
        return h[:, self.index]-np.stack([x @ h[:, 0] for x in self.tau], axis=1)

    def _hessian(self, h, left):
        # <L|[[H, tau_m], tau_n]|0>
        bra = np.stack([x.T @ left for x in self.tau])
        a = np.stack([x.T @ (h.T @ left) for x in self.tau])[:, self.index]
        return a-bra @ self._columns(h)-(bra @ h[:, self.index]).T

    def _algebra(self, t):
        op = np.zeros_like(self.h)
        for a, x in zip(t[:self.ns], self.tau):
            op[x.nonzero()] += a*x.data
        hhat = expm(-op) @ self.h @ expm(op)
        for a, x in zip(t[self.ns:], self.tau[self.ns:]):
            op[x.nonzero()] += a*x.data
        c, d = expm(op), expm(-op)
        return d @ self.h @ c, hhat, c, d

    def _jacobian(self, hbar, hhat):
        n, i = self.ns, self.index
        a = self._columns(hbar)[i]
        a[n:, :n] = self._columns(hhat)[i[n:], :n]
        a[n:, n:] = np.diag(self.gap[n:])
        return a

    def _solve(self, guess, field):
        def equations(t):
            h, u, c, d = self._algebra(t)
            n = self.ns
            r = h[self.index, 0]
            r[n:] = u[self.index[n:], 0]+self.gap[n:]*t[n:]
            f = d @ field @ c
            return r+f[self.index, 0], self._jacobian(h, u)+self._columns(f)[self.index]

        sol = root(equations, guess, jac=True, tol=1.e-11)
        if np.max(abs(sol.fun)) > 2.e-11:
            raise RuntimeError(sol.message)
        return sol.x

    def energy(self, field):
        """Re-solve amplitudes at fixed orbitals with a fully dressed field."""
        h = np.einsum('x,xij->ij', field, self.operators)
        t = self._solve(self.t, h)
        b, _, c, d = self._algebra(t)
        return self.e0+b[0, 0]+d[0] @ h @ c[:, 0]

    def response(self, z):
        # Solve the full differentiated constrained problem for both
        # amplitude and multiplier variations at one frequency.
        n = len(self.t)
        mat = np.block([[self.j-z*np.eye(n), np.zeros_like(self.j)],
                        [self.k, self.j.T+z*np.eye(n)]])
        xy = np.linalg.solve(mat, -np.vstack([self.xi, self.eta.T]))
        p = -self.eta @ xy[:n]-self.xi.T @ xy[n:]
        return .5*(p+p.T)
