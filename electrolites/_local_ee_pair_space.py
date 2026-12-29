"""Spin-adapted, Frobenius-isometric RHF EE pair coordinates."""
from dataclasses import dataclass

import numpy as np
from pyscf.cc import ccsd, eom_rccsd

from ._local_eom_space import LocalSpace, _array, _rotate

_S = np.sqrt(2.)


@dataclass(frozen=True)
class Pair:
    i: int
    j: int
    q: np.ndarray
    ab: slice
    aa: slice

    @property
    def size(self):
        return self.aa.stop-self.ab.start


def _entries(n, v, triplet):
    m = n*v
    return (m+m*(m-1)//2+n*(n-1)*v*(v-1)//4 if triplet else m+m*(m+1)//2)


class Space:
    """Use IP virtual frames for both particles in a spatial EE problem.

    A single frame serves both pair orientations. Singles are canonical.
    Packed coordinates preserve the sum of Frobenius norms squared of
    singles, opposite-spin doubles and (for triplets) same-spin doubles.
    """
    sector = 'EE'

    def __init__(self, domains, triplet=False):
        if not isinstance(domains, LocalSpace) or domains.sector != 'IP':
            raise ValueError('expected ordered pair domains in an RHF IP LocalSpace')
        if not isinstance(triplet, bool):
            raise ValueError('triplet must be a bool')
        self.domains, self.triplet = domains, triplet
        self.spin = 'T' if triplet else 'S'
        self.nocc, self.nvir = n, v = domains.nocc, domains.nvir
        self.occupied = domains.occupied
        self.ns = cursor = n*v
        self.full_size = _entries(n, v, triplet)
        self.pyscf_size = self.full_size+(n*v if triplet else 0)
        self.sign = -1 if triplet else 1
        pairs, blocks = [], {}
        for i in range(n):
            for j in range(i+1):
                q = domains.blocks[i*n+j]
                k = q.shape[1]
                ab = k*k if i != j else k*(k+self.sign)//2
                aa = k*(k-1)//2 if triplet and i != j else 0
                pairs.append(Pair(i, j, q, slice(cursor, cursor+ab),
                                  slice(cursor+ab, cursor+ab+aa)))
                if ab+aa:
                    blocks[i, j] = blocks[j, i] = q
                cursor += ab+aa
        self.pairs, self.blocks, self.size = tuple(pairs), blocks, cursor

    def _rows(self, rows, size=None):
        x = _array(rows, 'EE amplitudes')
        n = self.size if size is None else size
        if x.ndim not in (1, 2) or x.shape[-1] != n or not x.size:
            raise ValueError(f'expected a vector or rows of length {n}')
        return x

    def _indices(self, xp=np):
        out = {}
        for p in self.pairs:
            k = p.q.shape[1]
            if p.size and k not in out:
                u, v = np.tril_indices(k, -int(self.triplet))
                out[k] = tuple(xp.asarray(a) for a in (u, v, np.where(u == v, 1., _S)))
        return out

    def _split(self, x, left=False, xp=np, indices=None, occupied=None):
        """Singles and ordered pair matrices. Include adjoint symmetry factors."""
        if indices is None:
            indices = self._indices(xp)
        if occupied is None:
            occupied = self.occupied
        a, d = {}, {}
        for p in self.pairs:
            if not p.size:
                continue
            i, j, k = p.i, p.j, p.q.shape[1]
            r = x[:, p.ab]
            if i == j:
                u, v, scale = indices[k]
                z = xp.zeros((len(x), k, k))
                z[:, u, v] = r/scale
                z[:, v, u] = self.sign*z[:, u, v]
            else:
                z = r.reshape(len(x), k, k)/_S
            a[i, j] = z*2 if left else z
            if i != j:
                a[j, i] = self.sign*a[i, j].swapaxes(1, 2)
            if self.triplet:
                w = xp.zeros_like(z)
                if i != j:
                    u, v, _ = indices[k]
                    w[:, u, v], w[:, v, u] = x[:, p.aa]*.5, x[:, p.aa]*(-.5)
                d[i, j] = w*4 if left else w
                if i != j:
                    d[j, i] = -d[i, j]
        singles = x[:, :self.ns].reshape(len(x), self.nocc, self.nvir)
        return occupied.T @ singles, a, d

    def _put(self, y, p, a, d, indices=None):
        """Pack a pair after enforcing its orientation and virtual symmetries."""
        if p.i == p.j or self.triplet:
            k = p.q.shape[1]
            if indices is None:
                u, v = np.tril_indices(k, -int(self.triplet))
                scale = np.where(u == v, 1., _S)
            else:
                u, v, scale = indices[k]
        if p.i == p.j:
            y[:, p.ab] = a[:, u, v]*scale
        else:
            y[:, p.ab] = _S*a.reshape(len(a), -1)
            if self.triplet:
                y[:, p.aa] = 2*d[:, u, v]

    def project(self, source, rows):
        """Project rows from another pair space in the same orbital basis."""
        if (not isinstance(source, Space) or source.triplet != self.triplet
                or source.nvir != self.nvir or not np.array_equal(
                    self.occupied, source.occupied)):
            raise ValueError('projection requires the same EE spin and occupied frame')
        data = source._rows(rows)
        x = np.atleast_2d(data)
        z = np.zeros((len(x), self.size))
        z[:, :self.ns] = x[:, :self.ns]
        _, a, d = source._split(x)
        for p in self.pairs:
            ij = p.i, p.j
            if not p.size or ij not in a:
                continue
            s = p.q.T @ source.blocks[ij]
            self._put(z, p, s @ a[ij] @ s.T, s @ d[ij] @ s.T if d else None)
        return z[0] if data.ndim == 1 else z

    def expand(self, rows):
        """Diagnostic only. Return PySCF packed rows in active canonical MOs."""
        x = self._rows(rows)
        out = []
        n, v = self.nocc, self.nvir
        for row in np.atleast_2d(x):
            _, a, d = self._split(row[None])
            def lift(values):
                z = np.zeros((n, n, v, v))
                for ij, b in values.items():
                    q = self.blocks[ij]
                    z[ij] = q @ b[0] @ q.T
                return _rotate(z, self.occupied.T)
            t = row[:self.ns].reshape(n, v)
            if self.triplet:
                y = eom_rccsd.amplitudes_to_vector_triplet(t, (lift(d), lift(a)))
            else:
                y = ccsd.amplitudes_to_vector(t, lift(a))
            out.append(y)
        return out[0] if x.ndim == 1 else np.stack(out)

    def compress(self, rows):
        """Project PySCF packed vectors onto the physical pair coordinates."""
        x = self._rows(rows, self.pyscf_size)
        n, v = self.nocc, self.nvir
        out = np.empty((len(np.atleast_2d(x)), self.size))
        for k, row in enumerate(np.atleast_2d(x)):
            if self.triplet:
                t, (d, a) = eom_rccsd.vector_to_amplitudes_triplet(row, n+v, n)
                if np.max(abs(a+a.transpose(1, 0, 3, 2))) > 1e-10:
                    raise ValueError('triplet opposite-spin diagonal must vanish')
                d = _rotate(d, self.occupied)
            else:
                t, a = ccsd.vector_to_amplitudes(row, n+v, n)
            a = _rotate(a, self.occupied)
            out[k, :self.ns] = t.ravel()
            for p in self.pairs:
                if not p.size:
                    continue
                i, j, q = p.i, p.j, p.q
                self._put(out[k:k+1], p, (q.T @ a[i, j] @ q)[None],
                          (q.T @ d[i, j] @ q)[None] if self.triplet else None)
        return out[0] if x.ndim == 1 else out

    def metric(self, rows, *, inverse=False):
        """Spin determinant Gram matrix G or its inverse on the reduced rows."""
        x = self._rows(rows)
        z = x.copy()
        z[..., :self.ns] *= .5 if inverse else 2.
        for p in self.pairs:
            if self.triplet:
                z[..., p.aa] *= 2. if inverse else .5
            elif p.i != p.j and p.size:
                a = z[..., p.ab]
                b = a.reshape(*a.shape[:-1], p.q.shape[1], p.q.shape[1])
                a[...] = ((2*b+b.swapaxes(-2, -1))/3 if inverse
                          else 2*b-b.swapaxes(-2, -1)).reshape(a.shape)
        return z
