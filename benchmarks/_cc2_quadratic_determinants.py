"""Independent CC2 quadratic-response and finite-field controls.

Work in the full determinant basis of the existing dense CC2 benchmark.
Use both similarity transforms as explicit matrices. Solve for second
right responses directly instead of introducing first left responses.
"""
import itertools

import numpy as np

from benchmarks.cc2_response_dense import Dense


def _first(h, x, state=None):
    """[H, X] applied to a column, defaulting to the reference."""
    if state is None:
        return h @ x[:, 0]-x @ h[:, 0]
    return h @ (x @ state)-x @ (h @ state)


def _second(h, x, y, state=None):
    v = y[:, 0] if state is None else y @ state
    return _first(h, x, v)-y @ _first(h, x, state)


class Quadratic(Dense):
    """Use only for tiny molecules."""

    def __init__(self, mf, frozen=0, *, auxbasis=None):
        super().__init__(mf, frozen, auxbasis=auxbasis)
        self.hbar, self.hhat, c, d = self._algebra(self.t)
        self.vbar = d @ self.operators @ c
        self.left = self.ref.ref.copy()
        self.left[self.index] = np.linalg.solve(self.j.T, -self.hbar[0, self.index])
        self.upper = self.left.copy()
        self.upper[self.ref.rank == 2] = 0.
        self.doubles = self.left-self.upper
        self.ops = np.stack([x.toarray() for x in self.tau])

    def _leg(self, z):
        x = np.linalg.solve(self.j-z*np.eye(len(self.j)), -self.xi)
        total = np.einsum('pi,pab->iab', x, self.ops)
        single = np.einsum('pi,pab->iab', x[:self.ns], self.ops[:self.ns])
        return x, total, single

    def signed(self, shifts):
        legs = [self._leg(z) for z in shifts]
        b = np.zeros((3,)*3, dtype=complex)
        for a, y, z in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            x, xt, xs = legs[a]
            _, t, ts = legs[y]
            _, u, us = legs[z]
            p = np.empty((3,)*3, dtype=complex)
            rhs = np.empty((len(self.j), 3, 3), dtype=complex)
            for j, k in itertools.product(range(3), repeat=2):
                # Two independent transformations distinguish CC2 from CCSD.
                ht = _second(self.hbar, t[j], u[k])
                hs = _second(self.hhat, ts[j], us[k])
                col = ht[self.index]
                col[self.ns:] = hs[self.index[self.ns:]]
                field = _first(self.vbar[j], u[k])+_first(self.vbar[k], t[j])
                rhs[:, j, k] = col+field[self.index]
                for i in range(3):
                    p[i, j, k] = self.left @ _second(self.vbar[i], t[j], u[k])
                    if a == 0:
                        r = _second(self.hbar, t[j], u[k], xt[i, :, 0])-xt[i] @ ht
                        s = _second(self.hhat, ts[j], us[k], xs[i, :, 0])-xs[i] @ hs
                        p[i, j, k] += self.upper @ r+self.doubles @ s
            sol = np.linalg.solve(self.j+shifts[a]*np.eye(len(self.j)),
                                  -rhs.reshape(len(self.j), 9))
            p += ((self.eta+x.T @ self.k) @ sol).reshape(3, 3, 3)
            b += p.transpose(np.argsort((a, y, z)))
        return b

    def beta(self, u, v):
        shifts = np.array([-u-v, u, v])
        return -.5*(self.signed(shifts)+self.signed(-shifts.conj()).conj())

    def alpha_in_field(self, field, shifts):
        """Resolve CC2 and the multipliers in a static field, then compute alpha."""
        v = np.einsum('x,xij->ij', field, self.operators)
        t = self._solve(self.t, v)
        h, hat, c, d = self._algebra(t)
        w = d @ v @ c
        # R2 uses the fully transformed perturbation even at finite field.
        j = self._jacobian(h, hat)+self._columns(w)[self.index]
        left = self.ref.ref.copy()
        left[self.index] = np.linalg.solve(j.T, -(h+w)[0, self.index])
        upper = left.copy()
        upper[self.ref.rank == 2] = 0.
        k = self._hessian(h, upper)+self._hessian(w, left)
        k[:self.ns, :self.ns] += self._hessian(hat, left-upper)[:self.ns, :self.ns]
        ops = d @ self.operators @ c
        xi = ops[:, self.index, 0].T
        eta = np.array([left @ self._columns(a) for a in ops])
        result = []
        for z in shifts:
            m = np.eye(len(j))
            plus = np.linalg.solve(j-z*m, -xi)
            minus = np.linalg.solve(j+z*m, -xi)
            p = eta @ plus+minus.T @ eta.T+minus.T @ k @ plus
            result.append(-.5*(p+p.T))
        return np.stack(result)
