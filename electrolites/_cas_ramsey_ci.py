"""Determinant sectors, spin-changing one-body actions and reduced resolvents."""
from inspect import signature
from math import comb, sqrt

import numpy as np
from pyscf.fci import cistring, direct_spin1

from ._population import host


def populations(ne, m2):
    return (ne+m2)//2, (ne-m2)//2


def _conserving(xp, c, n, count, ops, out, sign):
    """Add sum_pq O[p,q] a_p^+ a_q acting along the first string axis."""
    if not count:
        return
    tab = xp.asarray(cistring.gen_linkstr_index(range(n), count))
    # The table starts from an output string. Reverse p and q, including
    # for the antisymmetric orbital perturbation.
    size = max(1, 2**18//(tab.shape[1]*(len(ops)+c.shape[1])))
    for start in range(0, len(c), size):
        rows = slice(start, start+size)
        links = tab[rows]
        w = ops[:, links[:, :, 1], links[:, :, 0]]*links[:, :, 3]
        out[:, rows] += sign*xp.einsum('kal,alb->kab', w, c[links[:, :, 2]])


def _raising(xp, c, n, na, nb, ops):
    """Create an alpha and remove a beta. The inter-spin phase is applied outside."""
    # At (A', B'), <A'|a_p^+|A> and <B'|b_q|B> are the reverse links.
    a = xp.asarray(cistring.gen_des_str_index(range(n), na+1))
    b = xp.asarray(cistring.gen_cre_str_index(range(n), nb-1))
    out = xp.empty((len(ops), len(a), len(b)))
    stride = len(c)
    address = a[:, :, 1].astype(xp.int64)*stride+a[:, :, 2]
    # Block beta strings to bound the intermediate at O(norb * nstrings).
    size = max(1, 2**18//(len(ops)*(n*stride+len(a)*(na+1))))
    for start in range(0, len(b), size):
        rows = slice(start, start+size)
        links = b[rows]
        k = len(links)
        holes = xp.zeros((n, k, stride))
        holes[links[:, :, 0], xp.arange(k)[:, None]] = (
            c.T[links[:, :, 2]]*links[:, :, 3, None])
        tmp = ops.reshape(-1, n) @ holes.reshape(n, -1)
        tmp = tmp.reshape(len(ops), n, k, stride).transpose(0, 1, 3, 2)
        rows_by_link = tmp.reshape(len(ops), -1, k)[:, address]
        out[:, :, rows] = xp.einsum('al,kalb->kab', a[:, :, 3].astype(float), rows_by_link)
    return out


def one_body(xp, c, n, nelec, ops, delta, spin=True):
    """Real coefficients of E(alpha,alpha) ± E(beta,beta), E(alpha,beta) or E(beta,alpha).

    delta is the change in M_S. Spin-raising/lowering use unit (not doubled)
    Pauli ladder matrix elements. PySCF stores alpha before beta, with
    descending creation order within each spin string.
    """
    na, nb = nelec
    c = c.reshape(comb(n, na), comb(n, nb))
    if delta == 1:
        out = (-1)**na*_raising(xp, c, n, na, nb, ops)
    elif delta == -1:
        out = (-1)**(na-1)*_raising(xp, c.T, n, nb, na, ops).transpose(0, 2, 1)
    else:
        out = xp.zeros((len(ops), *c.shape))
        _conserving(xp, c, n, na, ops, out, 1)
        _conserving(xp, c.T, n, nb, ops, out.transpose(0, 2, 1), -1 if spin else 1)
    return out.reshape(len(ops), -1)


def multiplet(xp, reference, n, ne, spin):
    """Generate every M_S partner from the minimal-|M_S| determinant sector."""
    m0 = ne % 2
    states = {m0: reference}
    step_op = xp.eye(n)[None]
    for direction in (1, -1):
        m = m0
        while abs(m+2*direction) <= min(ne, 2*n-ne):
            raised = one_body(xp, states[m], n, populations(ne, m), step_op, direction)[0]
            norm = float(xp.linalg.norm(raised))
            expected = .5*sqrt((spin-direction*m)*(spin+direction*m+2))
            if not abs(norm-expected) < 1.e-6:
                actual = round(sqrt(1+4*norm**2+m*(m+2*direction))-1, 7)
                raise ValueError(f'root spin mismatch at 2M_S={m}: expected 2S={spin}, '
                                 f'ladder gives 2S={actual}')
            if expected == 0.:
                break
            m += 2*direction
            states[m] = raised/norm
    if len(states) != spin+1:
        raise ValueError('incomplete spin multiplet')
    return states


class Sector:
    """H in one M_S sector, either dense or through direct spin-free CI products."""

    def __init__(self, model, m):
        self.model = model
        self.xp = xp = model.xp
        self.nelec = populations(model.ne, m)
        self.m = m
        n = model.n
        self.size = comb(n, self.nelec[0])*comb(n, self.nelec[1])
        self.calls = 0
        if model.dense:
            addr, h = direct_spin1.pspace(model.h, model.eri, n, self.nelec, np=self.size)
            if not np.array_equal(addr, np.arange(self.size)):
                raise RuntimeError('unexpected determinant order in the CAS Hamiltonian')
            self.h = xp.asarray(h)
            self.e, self.v = xp.linalg.eigh(self.h)
            if not bool(xp.isfinite(self.e).all()):
                raise RuntimeError('CAS diagonalization failed')
        else:
            self.diag = xp.asarray(direct_spin1.make_hdiag(model.h, model.eri, n, self.nelec))
            if xp is np:
                from scipy.sparse import linalg
                self.links = tuple(cistring.gen_linkstr_index_trilidx(range(n), k)
                                   for k in self.nelec)
            else:
                from cupyx.scipy.sparse import linalg
            self.linalg = linalg
            self.rtol = 'rtol' if 'rtol' in signature(linalg.minres).parameters else 'tol'

    def apply(self, c):
        self.calls += 1
        d = self.model
        if d.dense:
            return self.h @ c
        v = self.xp.ascontiguousarray(c, dtype=float).reshape(-1)
        if self.xp is np:
            return np.asarray(direct_spin1.contract_2e(
                d.packed, v, d.n, self.nelec, link_index=self.links)).ravel()
        from .fci_gpu import _contract_2e_dev
        return _contract_2e_dev(d.packed, v, d.n, self.nelec).ravel()

    def _op(self, matvec):
        return self.linalg.LinearOperator((self.size, self.size), matvec=matvec, dtype=float)

    def _lowest(self, matvec, k, seed):
        xp, d = self.xp, self.model
        v0 = xp.asarray(np.random.default_rng(seed).normal(size=self.size))
        e, vec = self.linalg.eigsh(self._op(matvec), k=k, v0=v0, which='SA',
                                    tol=d.eigen_tol*.01, ncv=d.ncv, maxiter=d.max_cycle)
        if not float(xp.max(abs(vec.T @ vec-xp.eye(k)))) < 1.e-8:
            raise RuntimeError('CAS Krylov eigenvectors are not orthonormal')
        for i in range(k):
            if not float(xp.linalg.norm(matvec(vec[:, i])-e[i]*vec[:, i])) < d.eigen_tol:
                raise RuntimeError('CAS Krylov eigenvector failed the residual check')
        order = xp.argsort(e)
        return host(e[order]), vec[:, order]

    def root(self, index):
        """One state per multiplet in the minimal-|M_S| sector, in energy order."""
        xp = self.xp
        if self.model.dense:
            energies, vector = host(self.e), self.v[:, index].copy()
        elif self.size == 1:
            energies, vector = host(self.diag), xp.ones(1)
        else:
            k = index+1
            low, vectors = self._lowest(self.apply, k, 18)
            vector = vectors[:, -1].copy()
            # A single Lanczos start can miss an independent vector at the
            # same eigenvalue. Independently find the lowest level orthogonal
            # to *all* accepted vectors. The mean remaining eigenvalue is an
            # upper bound on this minimum, so shift the removed states above it.
            mu = (float(self.diag.sum())-sum(low))/(self.size-k)+1.

            def complement(x):
                p = vectors @ (vectors.T @ x)
                y = self.apply(x-p)
                return y-vectors @ (vectors.T @ y)+mu*p

            high, _ = self._lowest(complement, 1, 31)
            energies = np.r_[low, high]
        e = float(energies[index])
        if index+1 < len(energies) and energies[index+1] < e-self.model.gap_tol:
            raise RuntimeError('a lower CAS state was missed in the first Krylov search')
        gap = float(np.min(abs(np.delete(energies, index)-e), initial=np.inf))
        if gap <= self.model.gap_tol:
            raise ValueError(f'multiplet is not isolated (additional state at {gap:.3g} Eh)')
        return e, vector, gap

    def resolvent(self, e, state):
        """Prepare the restricted inverse of E-H, excluding the full target space."""
        xp, d = self.xp, self.model
        self.energy, self.state = e, state
        self.residual = self.state_residual = 0.
        if state is not None:
            err = float(xp.linalg.norm(self.apply(state)-e*state))
            if not err <= d.eigen_tol:
                raise RuntimeError(f'CAS partner at 2M_S={self.m} failed residual check ({err})')
            self.state_residual = err
        if d.dense:
            gaps = e-self.e
            pole = abs(gaps) <= d.gap_tol
            if int(pole.sum()) != int(state is not None):
                raise ValueError('multiplet is not isolated in a spin-connected sector')
            self.inv = xp.zeros_like(gaps)
            self.inv[~pole] = 1./gaps[~pole]
        else:
            self.operator = self._op(self._projected)
            inv = 1./xp.maximum(abs(self.diag-e), .05)
            self.preconditioner = self._op(lambda x: inv*x)

    def _project(self, x):
        if self.state is None:
            return x
        return x-(x @ self.state)[..., None]*self.state

    def _projected(self, x):
        q = self._project(x)
        return self._project(self.apply(q)-self.energy*q)+(x-q)

    def _iterative(self, b):
        """MINRES permits lower eigenvalues on an excited target. Check Q explicitly."""
        d, xp = self.model, self.xp
        scale = max(float(xp.linalg.norm(b)), 1.)
        x = xp.zeros_like(b)
        error = -b
        for iteration in range(4):
            norm = float(xp.linalg.norm(error))/scale
            if norm <= d.tol:
                return x, norm
            if iteration == 3:
                break
            # SciPy and CuPy name this relative tolerance differently.
            kwargs = {self.rtol: d.tol*.001}
            correction, info = self.linalg.minres(
                self.operator, error, M=self.preconditioner, maxiter=d.max_cycle, **kwargs)
            if info < 0:
                raise RuntimeError('CAS MINRES encountered a breakdown')
            x = self._project(x+correction)
            error = -b-self._projected(x)
        raise RuntimeError(f'CAS MINRES failed the residual check at 2M_S={self.m} ({norm:.2g})')

    def inverse(self, sources):
        """Rows are real source vectors. Return the signed reduced-resolvent products."""
        xp, d = self.xp, self.model
        b = self._project(sources)
        if d.dense:
            out = self._project(((b @ self.v)*self.inv) @ self.v.T)
            error = self._project(self.energy*out-out @ self.h)-b
            scale = xp.maximum(xp.linalg.norm(b, axis=1), 1.)
            err = float(xp.max(xp.linalg.norm(error, axis=1)/scale))
            if not err <= d.tol:
                raise RuntimeError(f'dense CAS response failed the residual check ({err:.2g})')
            self.residual = max(self.residual, err)
            return out
        out = xp.empty_like(b)
        for i, x in enumerate(b):
            out[i], err = self._iterative(x)
            self.residual = max(self.residual, err)
        return out
