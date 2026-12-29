"""Determinant coordinates of spin-conserving UCCSD neutral excitations."""
from dataclasses import dataclass

import numpy as np
from pyscf.cc import uccsd

from ._local_eom_space import _array, _integer, _matrix, _rotate

SPINS = (0, 1)


def labels(nocc):
    """Independent alpha-alpha, alpha-beta and beta-beta hole pairs."""
    for s, t in ((0, 0), (0, 1), (1, 1)):
        for i in range(nocc[s]):
            for j in range(i if s == t else nocc[t]):
                yield s, t, i, j


def reverse(key):
    s, t, i, j = key
    return t, s, j, i


@dataclass(frozen=True)
class Pair:
    key: tuple
    q: np.ndarray
    r: np.ndarray
    sl: slice

    @property
    def same(self):
        return self.key[0] == self.key[1]

    @property
    def size(self):
        return self.sl.stop-self.sl.start


def _choose(n):
    return n*(n-1)//2


class Space:
    """One shared frame for an equal-spin pair, two for an unlike pair.

    Ordered frames in frames[(s,t,i,j)] follow labels(nocc). Equal-spin
    holes have i > j. Alpha-beta has all ordered i,j. All active singles
    stay in the canonical MO basis and are packed before doubles.
    """
    sector = 'EE'
    spin = 'conserving'

    def __init__(self, occupied, nvir, frames):
        if len(occupied) != 2 or len(nvir) != 2:
            raise ValueError('expected alpha and beta orbital spaces')
        self.occupied = tuple(_matrix(x, len(x), 'occupied LMOs') for x in occupied)
        if any(len(u) == 0 or u.shape[1] != len(u) for u in self.occupied):
            raise ValueError('expected square occupied rotations')
        self.nocc = o = tuple(map(len, self.occupied))
        self.nvir = v = tuple(_integer(n, 'nvir') for n in nvir)
        if set(frames) != set(labels(o)):
            raise ValueError('provide exactly one frame tuple per independent pair')
        self.ns = o[0]*v[0]+o[1]*v[1]
        self.ss = slice(0, o[0]*v[0]), slice(o[0]*v[0], self.ns)
        self.full_size = self.ns+o[0]*o[1]*v[0]*v[1]+sum(_choose(o[s])*_choose(v[s])
                                                            for s in SPINS)
        pairs, self.frames, self.blocks = [], {}, {}
        cursor = self.ns
        cache = {}
        for key in labels(o):
            s, t, _, _ = key
            if len(frames[key]) != 1+int(s != t):
                raise ValueError('expected one frame for equal spins and two otherwise')
            local = []
            for spin, frame in zip((s, t), frames[key]):
                tag = id(frame), v[spin]
                if tag not in cache:
                    cache[tag] = _matrix(frame, v[spin], 'pair frame')
                local.append(cache[tag])
            self.frames[key] = tuple(local)
            q, r = local[0], local[-1]
            size = _choose(q.shape[1]) if s == t else q.shape[1]*r.shape[1]
            if size:
                self.blocks[key] = q, r
                self.blocks[reverse(key)] = r, q
            pairs.append(Pair(key, q, r, slice(cursor, cursor+size)))
            cursor += size
        self.pairs, self.size = tuple(pairs), cursor
        self._indices = {p.q.shape[1]: np.tril_indices(p.q.shape[1], -1)
                         for p in pairs if p.same and p.size}

    @classmethod
    def from_reference(cls, ref, *, full=False):
        o, v = zip(*(a.shape for a in ref.singles))
        eyes = tuple(map(np.eye, v))

        def frame(i, j, s):
            if full:
                return eyes[s]
            return ref.blocks[i, j, s] if ref.strong[i, j] else eyes[s][:, :0]

        frames = {(s, t, i, j): tuple(frame(i, j, a) for a in range(s, t+1))
                  for s, t, i, j in labels(o)}
        return cls(ref.occupied, v, frames)

    def _rows(self, x, size=None):
        a = _array(x, 'unrestricted EE vectors')
        n = self.size if size is None else size
        if a.ndim not in (1, 2) or a.shape[-1] != n or not a.size:
            raise ValueError(f'expected a vector or rows of length {n}')
        return a

    def _split(self, x, *, xp=np, occupied=None, indices=None):
        u = self.occupied if occupied is None else occupied
        index = self._indices if indices is None else indices
        a = [u[s].T @ x[:, self.ss[s]].reshape(len(x), self.nocc[s], self.nvir[s])
             for s in SPINS]
        blocks = {}
        for p in self.pairs:
            if not p.size:
                continue
            k, m = p.q.shape[1], p.r.shape[1]
            if p.same:
                i, j = index[k]
                y = xp.zeros((len(x), k, k))
                y[:, i, j] = x[:, p.sl]
                y[:, j, i] = -x[:, p.sl]
            else:
                y = x[:, p.sl].reshape(len(x), k, m)
            blocks[p.key], blocks[reverse(p.key)] = y, y.swapaxes(1, 2)
        return a, blocks

    def _put(self, out, p, value, indices=None):
        if p.same:
            i, j = (self._indices if indices is None else indices)[p.q.shape[1]]
            out[:, p.sl] = value[:, i, j]
        else:
            out[:, p.sl] = value.reshape(len(out), -1)

    def _panels(self, row):
        """Singles and a T2-shaped strip at fixed spectator hole j of spin t."""
        singles, blocks = self._split(row[None])

        def panel(s, t, j):
            out = np.zeros((self.nocc[s], self.nvir[s], self.nvir[t]))
            for i in range(len(out)):
                key = s, t, i, j
                if key in blocks:
                    q, r = self.blocks[key]
                    out[i] = q @ blocks[key][0] @ r.T
            return out

        return tuple(x[0] for x in singles), panel

    def _put_singles(self, out, singles, occupied=None):
        u = self.occupied if occupied is None else occupied
        for s in SPINS:
            out[:, self.ss[s]] = (u[s] @ singles[s]).reshape(len(out), -1)

    def project(self, source, rows):
        """Transfer reduced rows between frames on one ground reference."""
        if (not isinstance(source, Space) or self.nvir != source.nvir
                or any(not np.array_equal(x, y) for x, y in zip(self.occupied, source.occupied))):
            raise ValueError('projection requires the same active orbital frame')
        x = source._rows(rows)
        _, d = source._split(np.atleast_2d(x))
        out = np.zeros((len(np.atleast_2d(x)), self.size))
        out[:, :self.ns] = x[..., :self.ns]
        for p in self.pairs:
            if p.size and p.key in d:
                q, r = source.blocks[p.key]
                self._put(out, p, (p.q.T @ q) @ d[p.key] @ (r.T @ p.r))
        return out[0] if x.ndim == 1 else out

    def expand(self, rows):
        """Diagnostic expansion to PySCF's unrestricted CCSD packed order."""
        data = self._rows(rows)
        o, v = self.nocc, self.nvir
        results = []
        for row in np.atleast_2d(data):
            _, d = self._split(row[None])
            a = tuple(row[self.ss[s]].reshape(o[s], v[s]) for s in SPINS)
            b = []
            for s, t in ((0, 0), (0, 1), (1, 1)):
                z = np.zeros((o[s], o[t], v[s], v[t]))
                for key, (q, r) in self.blocks.items():
                    if key[:2] == (s, t):
                        z[key[2:]] = q @ d[key][0] @ r.T
                b.append(_rotate(z, self.occupied[s].T, self.occupied[t].T))
            results.append(uccsd.amplitudes_to_vector(a, b))
        return results[0] if data.ndim == 1 else np.stack(results)

    def compress(self, rows):
        """Diagnostic projection from PySCF's unrestricted CCSD packed order."""
        data = self._rows(rows, self.full_size)
        nm = tuple(i+j for i, j in zip(self.nocc, self.nvir))
        out = np.zeros((len(np.atleast_2d(data)), self.size))
        for k, row in enumerate(np.atleast_2d(data)):
            a, b = uccsd.vector_to_amplitudes(row, nm, self.nocc)
            for s in SPINS:
                out[k, self.ss[s]] = a[s].ravel()
            d = [_rotate(b[s+t], self.occupied[s], self.occupied[t])
                 for s, t in ((0, 0), (0, 1), (1, 1))]
            for p in self.pairs:
                if p.size:
                    s, t, i, j = p.key
                    self._put(out[k:k+1], p, (p.q.T @ d[s+t][i, j] @ p.r)[None])
        return out[0] if data.ndim == 1 else out
