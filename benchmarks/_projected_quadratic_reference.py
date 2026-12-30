"""Small-system references for electric quadratic response.

The cluster reference solves the two *second-order* equations for each
pair of incoming fields. The CI check is a sum over the excited spectrum.
Neither construction calls a production response or gradient routine.
"""

import itertools
from types import SimpleNamespace

import numpy as np
from scipy import linalg, sparse


class Spectrum:
    """Determinant diagonalization, including the ground-dipole subtraction."""

    def __init__(self, full, rank=None):
        h, ops = full.h, full.x
        if rank is not None:
            use = full.ref.rank <= rank
            h, ops = h[use][:, use], ops[:, use][:, :, use]
        e, c = np.linalg.eigh(h)
        self.energy = e[0]
        self.gaps = e[1:]-self.energy
        x = c.T @ ops @ c
        self.mu = x[:, 1:, 0]
        self.y = x[:, 1:, 1:]-x[:, :1, :1]*np.eye(len(self.gaps))

    def linear(self, z):
        d = self.gaps
        return tuple((self.mu*w) @ self.mu.T for w in
                     (2*d/(d*d-z*z), 4*d*z/(d*d-z*z)**2))

    def beta(self, u, v):
        out = np.zeros((4, 3, 3, 3), complex)
        shifts = (-u-v, u, v)
        for a, b, c in itertools.permutations(range(3)):
            left = 1./(self.gaps+shifts[a])
            right = 1./(self.gaps-shifts[c])
            # Differentiate each propagator before imposing frequency conservation.
            for j, weight in [(0, 1), (a+1, -left[:, None]), (c+1, right)]:
                term = np.einsum('ai,bij,cj->abc', self.mu*left, self.y*weight,
                                 self.mu*right, optimize=True)
                out[j] -= term.transpose(np.argsort((a, b, c)))
        return out[0], out[2]-out[1], out[3]-out[1]


def comm(a, x):
    """Dense operator and sparse substitution matrix."""
    return a @ x - x @ a


class Cluster:
    """Full-sector Newton solve followed by explicit second-order multipliers."""

    def __init__(self, full, order, field=None):
        h = full.h
        if field is not None:
            h = h+np.einsum('i,ijk->jk', field, full.x)
        self.n = len(h)
        self.idx, self.data = full._cluster_data(order)
        eye = np.eye(self.n)
        t = np.zeros(len(self.idx))
        for _ in range(30):
            op = self.operator(t)
            em, ep, term = eye.copy(), eye.copy(), eye
            for j in range(1, int(full.ref.rank.max())+1):
                term = (op @ term)/j
                ep += term
                em += (-1)**j*term
            self.h = em @ h @ ep
            a = self.tangent(self.h)
            self.j = a[self.idx]
            r = self.h[self.idx, 0]
            if np.max(abs(r)) < 1.e-13:
                break
            t -= np.linalg.solve(self.j, r)
        else:
            raise RuntimeError('full-space Newton iteration failed')
        self.energy = self.h[0, 0]
        self.v = em @ full.x @ ep
        self.left = np.zeros(self.n)
        self.left[0] = 1.
        self.left[self.idx] = np.linalg.solve(self.j.T, -a[0])

    def operator(self, t):
        r, c, k, sign = self.data
        return sparse.csr_matrix((t[k]*sign, (r, c)), shape=(self.n, self.n))

    def tangent(self, a):
        """Column k contains the vector [A,tau_k]|0> in the entire sector."""
        r, c, k, sign = self.data
        out = a[:, self.idx].copy()
        out[r, k] -= sign*a[c, 0]
        return out

    def propagators(self, w):
        eye = np.eye(len(self.idx))
        return (linalg.lu_factor(self.j-w*eye), linalg.lu_factor(self.j.T+w*eye))

    def first(self, w, ops):
        j, jt = self.propagators(w)
        for v in ops:
            x = self.operator(linalg.lu_solve(j, -v[self.idx, 0]))
            dh = self.tangent(comm(self.h, x)+v)
            left = np.zeros_like(self.left, dtype=dh.dtype)
            left[self.idx] = linalg.lu_solve(jt, -self.left @ dh)
            yield SimpleNamespace(v=v, x=x, dh=dh, left=left)

    def linear(self, w):
        out = np.empty((3, 3), complex)
        for k, i in enumerate(self.first(w, self.v)):
            for a, v in enumerate(self.v):
                out[a, k] = -self.left @ comm(v, i.x)[:, 0]-i.left @ v[:, 0]
        return .5*(out+out.T)

    def signed(self, u, v, ops=None):
        a, b, c = (self.v,)*3 if ops is None else ops
        second, dual = self.propagators(u+v)
        out = np.empty((len(a), len(b), len(c)), complex)
        right = list(self.first(v, c))
        for j, x in enumerate(self.first(u, b)):
            for k, y in enumerate(right):
                mixed = comm(comm(self.h, x.x)+x.v, y.x)+comm(y.v, x.x)
                xy = self.operator(linalg.lu_solve(second, -mixed[self.idx, 0]))
                d2h = self.tangent(mixed+comm(self.h, xy))
                rhs = -self.left @ d2h-x.left @ y.dh-y.left @ x.dh
                d2left = linalg.lu_solve(dual, rhs)
                for m, op in enumerate(a):
                    first = comm(op, x.x)
                    second_op = comm(first, y.x)+comm(op, xy)
                    out[m, j, k] = (-self.left @ second_op[:, 0]
                                    -x.left @ comm(op, y.x)[:, 0]-y.left @ first[:, 0]
                                    -d2left @ op[self.idx, 0])
        return out

    def beta(self, u, v, directions=None):
        ops = None
        if directions is not None:
            ops = [np.einsum('i,ijk->jk', d, self.v)[None] for d in directions]
        a = self.signed(u, v, ops)
        return a if not u and not v else .5*(a+self.signed(-u, -v, ops))
