"""CC2 finite static magnetic fields via determinant-space matrix exponentials.

Use only on tiny systems. No production CC2 amplitudes, response multipliers,
magnetic integral transformation or quadratic-response kernels are used.
"""
import numpy as np
from pyscf.fci import cistring
from scipy.linalg import expm

from benchmarks.cc2_response_dense import Dense


def _generator(h, n):
    # Ordered (create, annihilate) pairs matter for angular momentum.
    links = cistring.gen_linkstr_index(range(len(h)), n)
    a = np.zeros((len(links), len(links)), dtype=h.dtype)
    for col, group in enumerate(links):
        for p, q, row, phase in group:
            a[row, col] += phase*h[p, q]
    return a


def magnetic(mol, origin):
    """Construct +L(O)/2 from L(0) and separately integrated linear momentum."""
    with mol.with_common_orig(np.zeros(3)):
        l0 = -1j*mol.intor('int1e_cg_irxp', comp=3)
    p = 1j*mol.intor('int1e_ipovlp', comp=3)  # gradient on bra
    return .5*(l0-np.cross(origin, p, axis=0))


class FiniteField(Dense):
    def __init__(self, mf, origin, frozen=0, *, auxbasis=None):
        super().__init__(mf, frozen, auxbasis=auxbasis)
        u = mf if mf.istype('UHF') else mf.to_uhf()
        coeff = u.mo_coeff[:, :, frozen:]
        self.zeeman = []
        for h in magnetic(mf.mol, origin):
            a, b = [_generator(c.T @ h @ c, n) for c, n in zip(coeff, self.ref.nelec)]
            self.zeeman.append(np.kron(a, np.eye(len(b)))+np.kron(np.eye(len(a)), b))
        self.zeeman = np.array(self.zeeman)
        self.total = np.stack([op.toarray() for op in self.tau])

    def _complex_field(self, field):
        """Complex Newton iteration with explicit CC2 (not CCSD) doubles."""
        v = np.einsum('x,xij->ij', field, self.zeeman)
        n, i, t = self.ns, self.index, self.t.astype(complex)
        for _ in range(12):
            s = np.einsum('a,aij->ij', t[:n], self.total[:n])
            hat = expm(-s) @ self.h @ expm(s)
            op = np.einsum('a,aij->ij', t, self.total)
            c, d = expm(op), expm(-op)
            h, w = d @ self.h @ c, d @ v @ c
            r = h[i, 0]
            r[n:] = hat[i[n:], 0]+self.gap[n:]*t[n:]
            r += w[i, 0]
            j = self._jacobian(h, hat)+self._columns(w)[i]
            if np.max(np.abs(r)) < 2.e-14:
                return h, hat, w, j, c, d
            t -= np.linalg.solve(j, r)
        raise RuntimeError('finite magnetic field CC2 did not converge')

    def alpha_in_field(self, field, shifts):
        """Reoptimize T and Lambda and solve the full LR saddle-point problem."""
        h, hat, w, j, c, d = self._complex_field(field)
        left = self.ref.ref.astype(complex)
        left[self.index] = np.linalg.solve(j.T, -(h+w)[0, self.index])
        upper = left.copy()
        upper[self.ref.rank == 2] = 0.
        k = self._hessian(h, upper)+self._hessian(w, left)
        n = self.ns
        k[:n, :n] += self._hessian(hat, left-upper)[:n, :n]
        ops = d @ self.operators @ c
        xi = ops[:, self.index, 0].T
        eta = np.array([left @ self._columns(a) for a in ops])
        size = len(j)
        rhs = np.vstack([xi, eta.T])

        def unsym(z):
            m = z*np.eye(size)
            mat = np.block([[j-m, np.zeros_like(j)], [k, j.T+m]])
            xy = np.linalg.solve(mat, -rhs)
            return -eta @ xy[:size]-xi.T @ xy[size:]

        return np.stack([.5*(unsym(z)+unsym(-z.conjugate()).conj()) for z in shifts])

    def derivative(self, step, shifts):
        return np.stack([(self.alpha_in_field(b, shifts)-self.alpha_in_field(-b, shifts))/(2*step)
                         for b in step*np.eye(3)], axis=-1)
