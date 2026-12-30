"""Independent determinant-space fields for small spin-split CCSD controls."""
from itertools import combinations, product
from math import comb

import numpy as np
from pyscf import ao2mo

from benchmarks.cc_longitudinal import K_UNIT, operators


def _strings(n, no):
    if comb(n, no) > 100:
        raise ValueError('use at most 100 full determinants for the independent control')
    occ = list(combinations(range(n), no))
    index = {s: i for i, s in enumerate(occ)}
    t = np.zeros((n, n, len(occ), len(occ)))
    for i, row in enumerate(occ):
        for k, q in enumerate(row):
            after = row[:k]+row[k+1:]
            for p in range(n):
                if p not in after:
                    col = tuple(sorted((*after, p)))
                    t[p, q, index[col], i] = (-1)**(k+col.index(p))
    return np.array(occ), t


class Determinants:
    """Full electron number sector, allowing arbitrary spin flips and orbital rotations."""

    def __init__(self, mf):
        mol = mf.mol
        n, no = 2*mol.nao, mol.nelectron
        self.no, self.nv = no, n-no
        self.occ, e = _strings(n, no)
        self.order = min(no, n-no)
        c = np.zeros((2, mol.nao, n))
        spin = np.concatenate([np.full(b-a, s) for v in (False, True)
                               for s, o in enumerate(mol.nelec)
                               for a, b in [(o, mol.nao) if v else (0, o)]])
        for s in range(2):
            c[s][:, spin == s] = mf.mo_coeff[s]
        h = np.einsum('smp,mn,snq->pq', c, mf.get_hcore(), c)
        eri = ao2mo.restore(1, mol.intor('int2e'), mol.nao)
        d = np.einsum('smp,snq->mnpq', c, c)
        v = np.einsum('mnpq,mnuv,uvrs->pqrs', d, eri, d, optimize=True)
        # a+_p a+_r a_s a_q = E_pq E_rs - delta_qr E_ps
        self.h = np.einsum('pq,pqij->ij', h-.5*np.einsum('pqqs->ps', v), e)
        self.h += .5*np.einsum('pqrs,pqik,rskj->ij', v, e, e, optimize=True)
        self.ms = (.5-spin[self.occ]).sum(axis=1)
        idx = np.where(self.ms == mol.spin*.5)[0]
        ev, u = np.linalg.eigh(self.h[np.ix_(idx, idx)])
        self.h -= ev[0]*np.eye(len(self.occ))
        self.state = np.zeros(len(self.occ))
        self.state[idx] = u[:, 0]

        def lift(x):
            ab = c[0].T @ x @ c[1]
            return np.einsum('...pq,pqij->...ij', ab+ab.swapaxes(-2, -1), e)

        spatial = np.concatenate([operators(mol, i) for i in (0, 1)])
        self.x = lift(spatial)
        ab = c[0].T @ spatial @ c[1]
        self.y = -1j*np.einsum('apq,pqij->aij', ab-ab.swapaxes(-2, -1), e)
        self.u = lift(mf.get_ovlp())
        self.z = np.einsum('apq,pqij->aij',
                           c[0].T @ spatial @ c[0]-c[1].T @ spatial @ c[1], e)
        s = [e[a, i] for a in range(no, n) for i in range(no)]
        t = [e[a, i] @ e[b, j] for a, b in combinations(range(no, n), 2)
             for i, j in combinations(range(no), 2)]
        self.ops = np.stack(s+t)
        self.basis = self.ops[:, :, 0].T
        self.ns = len(s)
        # Use a spin-projection eigenvector only for the initial guess.
        y = self.state/self.state[0]
        a = self.basis[:, :self.ns].T @ y
        t1 = np.einsum('i,ijk->jk', a, np.array(s))
        self.t0 = self.basis.T @ (y-.5*(t1 @ t1[:, 0]))
        # On these examples no triple occurs at the initial M. Thus
        # the exact zero-field right and left states fix the two
        # constraints without invoking the production CC solver.
        fwd, inv = self._exp(self.t0)
        if np.linalg.norm(fwd[:, 0]-y) > 1.e-10:
            raise ValueError('control requires an exact initial M state')
        self.right = self.basis.T @ inv @ self.u @ y
        self.left = self.state[0]*self.state @ self.u @ fwd @ self.basis
        self.s = self.basis[:, :self.ns].T @ self.u[:, 0]
        self.coeff = (self.state @ self.z @ self.state)/(2*self.ms[0])

    def _exp(self, t):
        a = np.einsum('i,ijk->jk', t, self.ops)
        b = np.eye(len(self.occ))
        fwd = b.copy()
        inv = b.copy()
        for k in range(1, self.order+1):
            b = b @ a/k
            fwd += b
            inv += (-1)**k*b
        return fwd, inv

    def spectrum(self, bias, constrained=False):
        """Exact regular resolvent, excluding all eigenvalues at the target."""
        h = self.h-bias*np.diag(self.ms-self.ms[0])
        ev, u = np.linalg.eigh(h)
        use = abs(ev) > 1.e-9
        op = self.x-self.coeff[:, None, None]*self.u if constrained else self.x
        trans = self.state @ op @ u[:, use]
        k = -2*(trans/ev[use]) @ trans.T
        return K_UNIT*k[:7, 7:], int((~use).sum()), min(abs(ev[use]))

    def exact_fields(self, bias, step, constrained=False):
        """Full diagonalizations with the other zero-field partners excluded."""
        h = self.h-bias*np.diag(self.ms-self.ms[0])
        ev, u = np.linalg.eigh(h)
        use = abs(ev) > 1.e-9
        p = np.column_stack((self.state, u[:, use]))
        h = np.diag(np.r_[0., ev[use]])
        op = self.x-self.coeff[:, None, None]*self.u if constrained else self.x
        op = p.T @ op @ p
        self.overlap = 1.

        def target(mat):
            e, w = np.linalg.eigh(mat)
            i = np.argmax(abs(w[0]))
            self.overlap = min(self.overlap, abs(w[0, i])**2)
            if self.overlap < .99:
                raise RuntimeError('lost the target eigenstate')
            return e[i]

        out = np.zeros((7, 7))
        for i, j in np.ndindex(7, 7):
            val = sum(a*b*target(h+step*(a*op[i]+b*op[7+j]))
                      for a, b in product((-1, 1), repeat=2))
            out[i, j] = K_UNIT*val/(4*step**2)
        return out

    def tensors(self, bias, spin_axis, constrained=False):
        """FC, dipolar and both crosses using all three Pauli matrices."""
        n = np.array(spin_axis, dtype=float)
        n /= np.linalg.norm(n)
        a = np.eye(3)[np.argmin(abs(n))]
        a = a-n*np.dot(a, n)
        a /= np.linalg.norm(a)
        rot = np.stack([a, np.cross(n, a), n], axis=1)
        x, y = self.x, self.y
        if constrained:
            x = x-self.coeff[:, None, None]*self.u
            dy = self.ms[:, None]-self.ms
            y = y+1j*self.coeff[:, None, None]*self.u*dy
        op = np.einsum('pq,qikj->ipkj', rot, np.stack([x, y, self.z]))
        h = self.h-bias*np.diag(self.ms-self.ms[0])
        ev, u = np.linalg.eigh(h)
        use = abs(ev) > 1.e-9
        amps = self.state @ op @ u[:, use]

        def site(i):
            fc, xx, yy, zz, xy, xz, yz = amps[i:i+7]
            sd = np.array([xx[0]+xy[1]+xz[2], xy[0]+yy[1]+yz[2], xz[0]+yz[1]+zz[2]])
            return fc, sd

        def bilinear(first, second):
            return -2*K_UNIT*((first/ev[use]) @ second.conj().T).real

        f, t = site(0)
        g, v = site(7)
        return dict(fc=bilinear(f, g), sd=bilinear(t, v),
                    fc_sd=bilinear(f, v)+bilinear(t, g))

    def rotate(self, t):
        t = t.reshape(self.nv, self.no)

        def root(x):
            e, u = np.linalg.eigh(x.T @ x)
            return (u/np.sqrt(1+e)) @ u.T

        a, b = root(t), root(t.T)
        u = np.block([[a, -t.T @ b], [t @ a, b]])
        return np.linalg.det(u[self.occ[:, None, :, None], self.occ[None, :, None, :]])

    def _orbitals(self, h, anchor):
        def f(x):
            p = self.rotate(x[:self.ns])
            v = h @ p[:, 0]
            r = self.basis[:, :self.ns].T @ (p.T @ v)
            if anchor:
                r = np.r_[r+x[-1]*self.s, self.s @ x[:-1]]
            return r, p

        # Solve for the stationary determinant. Follow the input branch
        # even when the stationary point is a saddle.
        from scipy.optimize import root
        x = root(lambda x: f(x)[0], np.zeros(self.ns+int(anchor)), tol=1.e-11).x
        g, p = f(x)
        self.hf_norm = max(self.hf_norm, np.linalg.norm(g))
        self.overlap = min(self.overlap, p[0, 0]**2)
        if self.hf_norm > 5.e-12 or self.overlap < .99:
            raise RuntimeError('lost the target GHF determinant')
        return p.T @ h @ p

    def energy(self, h, relaxed, anchor):
        if relaxed:
            h = self._orbitals(h, anchor)
        t, mu = self.t0.copy(), 0.
        for _ in range(10):
            fwd, inv = self._exp(t)
            bar = inv @ h @ fwd
            r = self.basis.T @ bar[:, 0]
            if anchor:
                r = np.r_[r+mu*self.right, self.left @ (t-self.t0)]
            if np.linalg.norm(r) < 8.e-15:
                self.cc_norm = max(self.cc_norm, np.linalg.norm(r))
                self.jump = max(self.jump, np.linalg.norm(t-self.t0))
                if self.jump > .1:
                    raise RuntimeError('lost the local CC solution')
                return bar[0, 0]
            jac = self.basis.T @ (bar @ self.basis-(self.ops @ bar[:, 0]).T)
            if anchor:
                jac = np.block([[jac, self.right[:, None]], [self.left[None], np.zeros((1, 1))]])
                change = np.linalg.solve(jac, r)
                t -= change[:-1]
                mu -= change[-1]
            else:
                t -= np.linalg.solve(jac, r)
        raise RuntimeError('determinant CCSD residual failed')

    def compensate(self, bias, relaxed, step):
        """Measure the uniform constraint by displaced energies alone."""
        self.hf_norm = self.cc_norm = self.jump = 0.
        self.overlap = 1.
        h = self.h-bias*np.diag(self.ms-self.ms[0])

        def mixed(t):
            def one(op):
                val = sum(a*b*self.energy(h+t*(a*op+b*self.u), relaxed, False)
                          for a, b in product((-1, 1), repeat=2))
                return val/(4*t*t)
            return np.array([one(op) for op in (*self.x, self.u)])

        chi = (4*mixed(step/2)-mixed(step))/3
        return chi[:-1]/chi[-1]

    def fields(self, bias, relaxed, step, indices=None, compensator=None, anchor=False):
        self.hf_norm = self.cc_norm = self.jump = 0.
        self.overlap = 1.
        ops = self.x
        if anchor:
            if self.ms[0] > .5:
                raise ValueError('use exact_fields to project the entire higher-spin multiplet')
            compensator = self.coeff
        if compensator is not None:
            ops = ops-compensator[:, None, None]*self.u
        h = self.h-bias*np.diag(self.ms-self.ms[0])
        out = np.full((7, 7), np.nan)
        for i, j in np.ndindex(7, 7) if indices is None else indices:
            val = sum(a*b*self.energy(h+step*(a*ops[i]+b*ops[7+j]), relaxed, anchor)
                      for a, b in product((-1, 1), repeat=2))
            out[i, j] = K_UNIT*val/(4*step**2)
        return out
