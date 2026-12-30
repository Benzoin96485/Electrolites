"""Small all-electron CCSD response via dense determinants and left solves.

The production method uses spin-adapted or antisymmetric tensors and mixed
second right responses. This check builds the H4 and H4+ determinants as
occupation strings, solves CCSD from scratch and forms all commutators as
matrix products. No production CCSD contractions are used here.
"""
import itertools

import numpy as np
from pyscf import ao2mo, gto, scf


def hydrogen(spin=0, displaced=False):
    a = np.array([[0., 0., 0.], [.13, -.15, .69], [1.4, .39, .5], [1.73, .89, 1.11]])
    rotation = np.linalg.qr(np.array([[.3, .8, -.2], [1.1, .2, .4], [.1, -.5, .9]]))[0]
    if displaced:
        a = a @ rotation.T+[1., -2., 3.]
    mol = gto.M(atom=[('H', xyz) for xyz in a], basis='sto-3g',
                charge=spin, spin=spin, verbose=0)
    return (scf.UHF if spin else scf.RHF)(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9), rotation


def one_electron(n, nelec):
    """One-body matrices a_p^+ a_q with alpha orbitals before beta."""
    alpha, beta = nelec
    strings = [a+b for a in itertools.combinations(range(n), alpha)
               for b in itertools.combinations(range(n, 2*n), beta)]
    index = {x: k for k, x in enumerate(strings)}
    a = np.zeros((2*n, 2*n, len(index), len(index)))
    for j, state in enumerate(strings):
        for pos, q in enumerate(state):
            rest = state[:pos]+state[pos+1:]
            for p in range(q//n*n, (q//n+1)*n):
                if p in rest:
                    continue
                target = tuple(sorted(rest+(p,)))
                a[p, q, index[target], j] = (-1)**(pos+target.index(p))
    return a


def matrices(mf):
    n = mf.mol.nao
    assert n == 4 and mf.mol.nelec in ((2, 2), (2, 1))
    c = mf.mo_coeff
    mo = (c, c) if c.ndim == 2 else tuple(c)
    ops = one_electron(n, mf.mol.nelec)
    d = ops.shape[-1]
    h = np.zeros((d, d))
    dip = np.zeros((3, d, d))
    singles = []
    # E_pq E_rs - delta_qr E_ps in a fixed-spin determinant basis.
    for s in (0, 1):
        ns = mf.mol.nelec[s]
        es = ops[s*n:(s+1)*n, s*n:(s+1)*n]
        singles.extend(es[a, i] for a in range(ns, n) for i in range(ns))
        h += np.einsum('pq,pqij->ij', mo[s].T @ mf.get_hcore() @ mo[s], es)
        r = mo[s].T @ mf.mol.intor('int1e_r') @ mo[s]
        dip += np.einsum('xpq,pqij->xij', r, es)
        for t in (0, 1):
            et = ops[t*n:(t+1)*n, t*n:(t+1)*n]
            g = ao2mo.general(mf.mol, [mo[s]]*2+[mo[t]]*2, compact=False)
            g = g.reshape((n,)*4)
            h += .5*np.einsum('pqrs,pqik,rskj->ij', g, es, et, optimize=True)
            if s == t:
                h -= .5*np.einsum('pqqs,psij->ij', g, es)
    # Opposite signs for the same signed double span only one direction.
    tau = singles.copy()
    seen = set()
    for x, y in itertools.combinations(singles, 2):
        a = x @ y
        if np.any(a[:, 0]) and np.argmax(abs(a[:, 0])) not in seen:
            seen.add(np.argmax(abs(a[:, 0])))
            tau.append(a)
    return h, dip, np.asarray(tau)


def bracket(a, b):
    return a @ b-b @ a


class Determinants:
    def __init__(self, mf):
        h, dip, t = matrices(mf)
        self.ops = t
        self.basis = t[:, :, 0]
        ident = np.eye(len(h))
        amp = np.zeros(len(t))
        # At most four electrons. exp(T) terminates exactly at power four.
        for _ in range(32):
            x = np.einsum('i,ijk->jk', amp, t)
            even = ident+x@x/2+x@x@x@x/24
            odd = x+x@x@x/6
            hb = (even-odd) @ h @ (even+odd)
            r = self.basis @ hb[:, 0]
            comm = bracket(hb, t)
            self.a = self.basis @ comm[:, :, 0].T
            if np.linalg.norm(r) < 1.e-12:
                break
            amp -= np.linalg.solve(self.a, r)
        else:
            raise RuntimeError('dense CCSD failed to converge')
        self.energy = hb[0, 0]+mf.mol.energy_nuc()
        self.h = h
        self.hbar = hb
        self.l = ident[0]-np.linalg.solve(self.a.T, comm[:, 0, 0]) @ self.basis
        self.dip = (even-odd) @ dip @ (even+odd)
        self.xi = self.basis @ self.dip[:, :, 0].T
        self.eta = np.stack([bracket(d, t)[:, :, 0] @ self.l for d in self.dip], axis=1)
        self.f = np.asarray([bracket(a, t)[:, :, 0] @ self.l for a in comm])

    def right_left(self, z):
        i = np.eye(len(self.a))
        t = np.linalg.solve(self.a-z*i, -self.xi)
        left = np.linalg.solve(self.a.T+z*i, -self.eta-self.f @ t)
        return np.einsum('pt,pij->tij', t, self.ops), left.T @ self.basis

    def ordered(self, shifts):
        t, left = zip(*(self.right_left(z) for z in shifts))
        out = np.empty((3, 3, 3), complex)
        for axes in itertools.product(range(3), repeat=3):
            xt = [u[k] for u, k in zip(t, axes)]
            g = self.l @ bracket(bracket(bracket(self.hbar, xt[0]), xt[1]), xt[2])[:, 0]
            for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                v = self.dip
                g += self.l @ bracket(bracket(v[axes[a]], xt[b]), xt[c])[:, 0]
                source = (bracket(bracket(self.hbar, xt[b]), xt[c])
                          + bracket(v[axes[b]], xt[c])+bracket(v[axes[c]], xt[b]))
                g += left[a][axes[a]] @ source[:, 0]
            out[axes] = g
        return out

    def beta(self, u, v):
        shifts = np.asarray([-u-v, u, v])
        return -.5*(self.ordered(shifts)+self.ordered(-shifts.conj()).conj())
