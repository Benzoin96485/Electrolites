"""Noncanonical cluster MP2 and integral adjoints for :mod:electrolites.cim_grad.

The orbital tape only retains the small bars on the two frames and their
Fock blocks. Accumulate the integral densities once and discard the doubles
for each spin block before starting the next one.
"""
from dataclasses import dataclass

import numpy as np

from ._population import host
from .cc_triples import _need
from .cim import _CD_TOL
from .dlpno import reverse as ad


@dataclass
class Frame:
    occ: ad.Variable
    vir: ad.Variable
    fo: ad.Variable
    fv: ad.Variable
    rotation: np.ndarray

    def variables(self):
        return self.occ, self.vir, self.fo, self.fv


def _project(g, left, right, weights):
    """A(g) = U.T [w * (U g V.T)] V, self adjoint even for asymmetric w."""
    ni, nj = g.shape[:2]

    def rotate(x, u, v):
        return v @ (u @ x.reshape(ni, -1)).reshape(ni, nj, -1)

    return rotate(weights[:, :, None]*rotate(g, left, right), left.T, right.T).reshape(g.shape)


def _block(xp, a, b, k, weights, spin):
    """Energy and bars in the quasi-canonical frame for one spin pair.

    Use the implicit amplitude equation (Fo1 + Fo2 - Fv1 - Fv2) T = H(K).
    The adjoint has the same denominators, but a projected right hand
    side. Keeping the full Fock bars avoids differentiating eigenvectors.
    """
    u, v = xp.asarray(a.rotation), xp.asarray(b.rotation)
    i, j, r, s = (xp.asarray(np.diag(x.v)) for x in (a.fo, b.fo, a.fv, b.fv))
    d = i[:, None, None, None]+j[:, None, None]-r[:, None]-s
    if not bool(xp.all(d < 0.)):
        raise ValueError('CIM MP2 requires strictly negative doubles denominators')
    k = k.reshape(len(i), len(r), len(j), len(s)).transpose(0, 2, 1, 3)

    def rhs(x):
        return x-x.swapaxes(0, 1) if spin == 'ss' else x

    def integral(x):
        if spin == 'rhf':
            return 2*x-x.swapaxes(0, 1)
        return rhs(x)

    t = rhs(k)/d
    source = _project(integral(k), u, v, weights)
    energy = (source*t).sum()
    lam = source/d
    del source, d
    bk = rhs(lam)+integral(_project(t, u, v, weights))
    bk = bk.transpose(0, 2, 1, 3).reshape(len(i)*len(r), len(j)*len(s))

    def contract(axis):
        n = t.shape[axis]
        return lam.swapaxes(0, axis).reshape(n, -1) @ t.swapaxes(0, axis).reshape(n, -1).T

    return energy, bk, (-contract(0), -contract(1), contract(2), contract(3))


def _cholesky(mol):
    """Same integral factor as cc_triples._cholesky, retaining the pivots."""
    from scipy.linalg import lapack
    eri = mol.intor('int2e', aosym='s4')
    chol, piv, rank, info = lapack.dpstrf(np.array(eri, order='F'), lower=1,
                                          tol=_CD_TOL, overwrite_a=1)
    if info < 0 or not rank:
        raise RuntimeError('CIM integral Cholesky failed')
    low = np.zeros((len(piv), rank))
    low[piv-1] = np.tril(chol[:, :rank])
    return low, piv-1


def _cd_pullback(xp, bar, low, piv):
    """In-place adjoint of A[:,P] A[P,P]^-1 A[P,:], P = fixed pivots.

    This equals A minus its Schur complement on the unselected rows U.
    dSchur = [-C I] dA [-C I]^T where C = L[U] L[P]^-1.
    """
    p, u = piv[:low.shape[1]], piv[low.shape[1]:]
    if not len(u):
        return
    if xp is np:
        from scipy.linalg import solve_triangular
    else:
        from cupyx.scipy.linalg import solve_triangular
    c = solve_triangular(low[p], low[u].T, lower=True, trans='T').T
    uu = bar[xp.ix_(u, u)]
    bar[xp.ix_(u, u)] = 0.
    bar[xp.ix_(u, p)] += uu @ c
    bar[xp.ix_(p, u)] += c.T @ uu
    bar[xp.ix_(p, p)] -= c.T @ uu @ c


def _product(o, v, i, j):
    """Unique AO pair products. Pack both off-diagonal contributions."""
    return (o[i, :, None]*v[j, None, :]
            + (i != j)[:, None, None]*o[j, :, None]*v[i, None, :]).reshape(len(i), -1).T


def _product_bars(xp, bar, o, v, idx):
    """Distribute packed product bars to the two coefficient matrices."""
    no, nv = o.shape[1], v.shape[1]
    bo, bv = xp.zeros_like(o), xp.zeros_like(v)
    step = max(1, (32 << 20)//(8*len(o)*no*nv))
    g = bar.T.reshape(-1, no, nv)
    for start in range(0, len(o), step):
        block = slice(start, start+step)
        y = g[idx[block]]
        bo[block] = y.transpose(0, 2, 1, 3).reshape(-1, v.size).dot(v.ravel()).reshape(-1, no)
        bv[block] = y.transpose(0, 3, 1, 2).reshape(-1, o.size).dot(o.ravel()).reshape(-1, nv)
    return bo, bv


class Interactions:
    """Packed AO integrals and their accumulated reverse densities."""

    def __init__(self, base, xp, diagnostics):
        from pyscf import df
        self.mol = mol = base.mf.mol
        self.xp = xp
        self.max_memory = base.mf.max_memory
        self.ao_atom = base.ao_atom
        self.exact = base.integrals == 'exact'
        self.has_blocks = False
        n = mol.nao*(mol.nao+1)//2
        if self.exact:
            _need(np, self.max_memory, 24*n*n, 'CIM exact integral factors')
            _need(xp, self.max_memory, 32*n*n, 'CIM exact integral adjoint')
            low, piv = _cholesky(mol)
            self.piv = xp.asarray(piv)
            self.b = xp.asarray(low)
            self.bar = xp.zeros((n, n))
            diagnostics['cd_rank'] = low.shape[1]
            diagnostics['cd_pairs'] = n
        else:
            self.aux = aux = df.make_auxmol(mol, base.aux)
            self.aux_atom = np.repeat(np.arange(mol.natm), np.diff(aux.aoslice_by_atom()[:, 2:]).ravel())
            size = 8*(n+aux.nao)*aux.nao
            _need(np, self.max_memory, size, 'CIM RI integrals')
            _need(xp, self.max_memory, 3*size, 'CIM RI integral adjoint')
            self.b = xp.asarray(df.incore.aux_e2(mol, aux, intor='int3c2e', aosym='s2ij'))
            self.m = xp.asarray(aux.intor('int2c2e'))
            self.bar, self.bm = xp.zeros_like(self.b), xp.zeros_like(self.m)
        self.i, self.j = (xp.asarray(x) for x in np.tril_indices(mol.nao))
        self.idx = xp.empty((mol.nao, mol.nao), dtype=xp.int64)
        self.idx[self.i, self.j] = self.idx[self.j, self.i] = xp.arange(n)

    def cluster(self, job, frames, weight):
        """Accumulate unit-seed integral bars. Return the orbital tape node."""
        xp = self.xp
        sizes = [a.occ.shape[1]*a.vir.shape[1] for a in frames]
        restricted = len(frames) == 1
        if restricted:
            blocks = [(0, 0, weight, 'rhf')]
        else:
            n = frames[0].occ.shape[1]
            blocks = [(0, 0, .25*weight[:n, :n], 'ss'),
                      (1, 1, .25*weight[n:, n:], 'ss'),
                      (0, 1, .5*(weight[:n, n:]+weight[n:, :n].T), 'os')]
        blocks = [(s, t, w, spin) for s, t, w, spin in blocks
                  if sizes[s]*sizes[t] and np.any(w)
                  and (spin != 'ss' or min(frames[s].occ.shape[1], frames[s].vir.shape[1]) >= 2)]
        if not blocks:
            return 0.
        self.has_blocks = True
        _need(xp, self.max_memory,
              8*(10*sum(sizes)*max(self.b.shape)+10*max(sizes)**2), 'CIM cluster MP2 adjoint')
        keep = xp.asarray(np.isin(self.ao_atom, job.ao_atoms))[:, None]
        if self.exact:
            b = self.b
        else:
            columns = xp.asarray(np.flatnonzero(np.isin(self.aux_atom, job.aux_atoms)))
            b = self.b[:, columns]
            ix = xp.ix_(columns, columns)
            # Do not silently replace the model by an auxiliary pseudoinverse.
            if xp is np:
                from scipy.linalg import solve_triangular
                root = np.linalg.cholesky(self.m[ix])
            else:
                import cupyx
                from cupyx.scipy.linalg import solve_triangular
                with cupyx.errstate(linalg='raise'):
                    root = xp.linalg.cholesky(self.m[ix])
        products, x, y, z = {}, {}, {}, {}
        variables = [p for a in frames for p in a.variables()]
        bars = [[xp.zeros(p.shape) for p in a.variables()] for a in frames]
        for s in sorted({s for pair in blocks for s in pair[:2]}):
            f = frames[s]
            o, v = (xp.asarray(a.v)*keep for a in (f.occ, f.vir))
            q = _product(o, v, self.i, self.j)
            products[s] = o, v, q
            x[s] = q @ b
            if self.exact:
                y[s] = x[s]
            else:
                tmp = solve_triangular(root, x[s].T, lower=True)
                y[s] = solve_triangular(root, tmp, lower=True, trans='T').T
                del tmp
            z[s] = xp.zeros_like(x[s])
        energy = 0.
        for s, t, w, spin in blocks:
            e, bk, bf = _block(xp, frames[s], frames[t], x[s] @ y[t].T, xp.asarray(w), spin)
            energy += e
            for a, slot, dfock in zip((s, t, s, t), (2, 2, 3, 3), bf):
                bars[a][slot] += dfock
            z[s] += bk @ y[t]
            z[t] += bk.T @ y[s]
            if self.exact:
                self.bar += products[s][2].T @ bk @ products[t][2]
            else:
                self.bm[ix] -= y[s].T @ bk @ y[t]
            del bk
        for s, (o, v, q) in products.items():
            if not self.exact:
                self.bar[:, columns] += q.T @ z[s]
            bo, bv = _product_bars(xp, z[s] @ b.T, o, v, self.idx)
            bars[s][:2] = (bo*keep, bv*keep)
        gradients = [host(b) for row in bars for b in row]
        return ad.operation(np.asarray(host(energy)), variables,
                            lambda seed: tuple(seed*b for b in gradients))

    def nuclear(self):
        if self.exact:
            return self._four_center()
        return self._ri()

    def _four_center(self):
        """Scatter packed-pair bars, streaming first-center derivatives by atom."""
        mol, xp = self.mol, self.xp
        bar = self.bar.copy()
        _cd_pullback(xp, bar, self.b, self.piv)
        bar += bar.T.copy()
        out = np.zeros((mol.natm, 3))
        for atom, (a, b, first, stop) in enumerate(mol.aoslice_by_atom()):
            size = 8*(stop-first)*mol.nao*len(self.i)
            _need(np, self.max_memory, 3*size, 'CIM four-center derivative integrals')
            _need(xp, self.max_memory, 5*size, 'CIM four-center derivative contraction')
            block = mol.intor('int2e_ip1', comp=3, aosym='s2kl',
                              shls_slice=(a, b, 0, mol.nbas, 0, mol.nbas, 0, mol.nbas))
            pair = self.idx[first:stop]
            # Diagonal AO pairs have two identical first-center derivatives.
            weights = bar[pair]*(1+(self.i[pair] == self.j[pair]))[:, :, None]
            out[atom] = -host(xp.asarray(block).reshape(3, -1) @ weights.ravel())
            del block, weights
        return out

    def _ri(self):
        """Contract int3c2e_ip1, obtaining the third center by translation."""
        from pyscf import df
        from .cim import _restrict
        xp, mol, aux = self.xp, self.mol, self.aux
        result = np.zeros((mol.natm, 3))

        def distribute(g, owners):
            for xyz, row in enumerate(host(g)):
                result[:, xyz] += np.bincount(owners, row, minlength=mol.natm)

        for atom, (_, _, first, stop) in enumerate(aux.aoslice_by_atom()):
            if first == stop:
                continue
            size = 8*mol.nao**2*(stop-first)
            _need(np, self.max_memory, 3*size, 'CIM RI derivative integrals')
            _need(xp, self.max_memory, 6*size, 'CIM RI derivative contraction')
            ip = df.incore.aux_e2(mol, _restrict(aux, [atom]), intor='int3c2e_ip1',
                                  aosym='s1', comp=3)
            gamma = self.bar[:, first:stop][self.idx]
            gamma[xp.arange(mol.nao), xp.arange(mol.nao)] *= 2
            g = -xp.einsum('xmnP,mnP->xm', xp.asarray(ip), gamma)
            distribute(g, self.ao_atom)
            result[atom] -= host(g.sum(axis=1))
            del ip, gamma
        ip = xp.asarray(aux.intor('int2c2e_ip1', comp=3))
        distribute(-xp.einsum('xPQ,PQ->xP', ip, self.bm+self.bm.T), self.aux_atom)
        return result
