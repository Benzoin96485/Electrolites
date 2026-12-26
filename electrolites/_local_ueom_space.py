"""Spin-selected local IP spaces in the PySCF UCCSD packed convention."""
from dataclasses import dataclass, field

import numpy as np

from ._local_eom_space import _array, _extend, _integer, _matrix, _natural, _rotate, boys


def _spin(spin):
    if spin not in ('alpha', 'beta'):
        raise ValueError("spin must be 'alpha' or 'beta'")
    return int(spin == 'beta')


def _dimensions(cc):
    if not (isinstance(cc.t1, (tuple, list)) and len(cc.t1) == 2
            and isinstance(cc.t2, (tuple, list)) and len(cc.t2) == 3):
        raise ValueError('expected unrestricted CCSD amplitudes')
    o, v = zip(*(a.shape for a in cc.t1))
    if min(*o, *v) < 1:
        raise ValueError('each spin must have active occupied and virtual orbitals')
    for i, j in ((0, 0), (0, 1), (1, 1)):
        if cc.t2[i+j].shape != (o[i], o[j], v[i], v[j]):
            raise ValueError('inconsistent unrestricted CCSD amplitudes')
    return o, v


def _indices(n, m):
    # Ordering of PySCF's packed same-spin and mixed-spin blocks.
    yield from ((int(i), int(j), True) for i, j in zip(*np.tril_indices(n, -1)))
    yield from ((i, j, False) for i in range(n) for j in range(m))


def _transform(x, a, b):
    return np.einsum('kijv,iI,jJ->kIJv', x, a, b, optimize=True)


@dataclass(frozen=True)
class SpinSpace:
    """One spin-removal sector in the *joint* unrestricted IP vector.

    The first blocks correspond to unique same-spin holes i > j. The
    remaining blocks are ordered (primary, spectator) unlike-spin pairs.
    Each block contains virtuals for the spectator spin only.
    """
    spin: str
    occupied: tuple
    nvir: tuple
    blocks: tuple
    _offset: np.ndarray = field(init=False, repr=False)
    _slices: tuple = field(init=False, repr=False)
    sector = 'IP'

    def __post_init__(self):
        s = _spin(self.spin)
        if len(self.occupied) != 2 or len(self.nvir) != 2:
            raise ValueError('alpha and beta orbital spaces are required')
        u = tuple(_matrix(a, len(a), 'LMOs') for a in self.occupied)
        if any(a.shape[1] != len(a) or not len(a) for a in u):
            raise ValueError('expected square occupied rotations')
        o = tuple(map(len, u))
        v = tuple(_integer(x, 'nvir') for x in self.nvir)
        n, m = o[s], o[1-s]
        if len(self.blocks) != n*(n-1)//2 + n*m:
            raise ValueError('wrong number of spin-pair blocks')
        cache, blocks = {}, []
        for (_, _, same), q in zip(_indices(n, m), self.blocks):
            nv = v[s if same else 1-s]
            key = (nv, id(q))
            if key not in cache:
                cache[key] = _matrix(q, nv, 'spin virtual frame')
            blocks.append(cache[key])
        sizes = [*o, o[0]*(o[0]-1)//2*v[0], n*m*v[0], n*m*v[1], o[1]*(o[1]-1)//2*v[1]]
        split = np.cumsum([0] + sizes)
        slices = tuple(slice(i, j) for i, j in zip(split, split[1:]))
        object.__setattr__(self, 'occupied', u)
        object.__setattr__(self, 'nvir', v)
        object.__setattr__(self, 'blocks', tuple(blocks))
        object.__setattr__(self, '_offset', np.cumsum([n] + [b.shape[1] for b in blocks]))
        object.__setattr__(self, '_slices', slices)

    @property
    def nocc(self):
        return tuple(map(len, self.occupied))

    @property
    def ranks(self):
        return np.diff(self._offset)

    @property
    def size(self):
        return int(self._offset[-1])

    @property
    def full_size(self):
        """PySCF packed vector size, including the other spin."""
        return int(self._slices[-1].stop)

    @property
    def sector_size(self):
        return int(sum(sl.stop-sl.start for sl in self._selected()))

    def _selected(self):
        s = _spin(self.spin)
        return tuple(self._slices[i] for i in (s, 2+3*s, 4-s))

    def _rows(self, vectors, dim):
        a = _array(vectors, 'IP vectors')
        if a.ndim not in (1, 2) or a.shape[-1] != dim or a.size == 0:
            raise ValueError(f'expected a vector or rows of length {dim}')
        return a

    def _local(self, rows):
        s = _spin(self.spin)
        u, w = self.occupied[s], self.occupied[1-s]
        n, m, k = len(u), len(w), len(rows)
        a, b = self.nvir[s], self.nvir[1-s]
        _, same, mixed = self._selected()
        i, j = np.tril_indices(n, -1)
        ss = np.zeros((k, n, n, a))
        ss[:, i, j] = rows[:, same].reshape(k, len(i), a)
        ss[:, j, i] = -ss[:, i, j]
        ss = _transform(ss, u, u)[:, i, j]
        su = _transform(rows[:, mixed].reshape(k, n, m, b), u, w)
        return [*ss.transpose(1, 0, 2), *su.reshape(k, n*m, b).transpose(1, 0, 2)]

    def compress(self, vectors):
        x = self._rows(vectors, self.full_size)
        rows = np.atleast_2d(x)
        out = np.empty((len(rows), self.size))
        out[:, :self._offset[0]] = rows[:, self._selected()[0]]
        for p, (z, q) in enumerate(zip(self._local(rows), self.blocks)):
            i, j = self._offset[p:p+2]
            out[:, i:j] = z @ q
        return out[0] if x.ndim == 1 else out

    def expand(self, vectors):
        x = self._rows(vectors, self.size)
        rows = np.atleast_2d(x)
        s = _spin(self.spin)
        u, w = self.occupied[s], self.occupied[1-s]
        n, m, k = len(u), len(w), len(rows)
        a, b = self.nvir[s], self.nvir[1-s]
        one, same, mixed = self._selected()
        out = np.zeros((k, self.full_size))
        out[:, one] = rows[:, :n]
        ss, su = np.zeros((k, n, n, a)), np.empty((k, n, m, b))
        for p, (i, j, equal) in enumerate(_indices(n, m)):
            first, last = self._offset[p:p+2]
            z = rows[:, first:last] @ self.blocks[p].T
            if equal:
                ss[:, i, j], ss[:, j, i] = z, -z
            else:
                su[:, i, j] = z
        i, j = np.tril_indices(n, -1)
        out[:, same] = _transform(ss, u.T, u.T)[:, i, j].reshape(k, -1)
        out[:, mixed] = _transform(su, u.T, w.T).reshape(k, -1)
        return out[0] if x.ndim == 1 else out

    def enlarge(self, residuals, add=1):
        add = _integer(add, 'add')
        rows = np.atleast_2d(self._rows(residuals, self.full_size))
        blocks = tuple(_extend(q, z, add) if q.shape[1] < len(q) else q
                       for q, z in zip(self.blocks, self._local(rows)))
        return SpinSpace(self.spin, self.occupied, self.nvir, blocks)


def full_space(cc, spin):
    """Complete alpha or beta IP sector, with all virtual orbitals."""
    o, v = _dimensions(cc)
    s = _spin(spin)
    eye = tuple(map(np.eye, v))
    blocks = tuple(eye[s if same else 1-s] for _, _, same in _indices(o[s], o[1-s]))
    return SpinSpace(spin, tuple(map(np.eye, o)), v, blocks)


def pno_space(cc, spin, *, cutoff=1e-7, min_rank=1, rotation=None, pair_cutoff=0.):
    """Use the T2 spectator-spin virtual density for each localized hole pair."""
    if not getattr(cc, 'converged', False):
        raise RuntimeError('converge UCCSD before constructing PNOs')
    s = _spin(spin)
    o, v = _dimensions(cc)
    min_rank = _integer(min_rank, 'min_rank', 0)
    if min_rank > min(v):
        raise ValueError('min_rank exceeds a virtual dimension')
    if not (np.isfinite([cutoff, pair_cutoff]).all() and min(cutoff, pair_cutoff) >= 0):
        raise ValueError('cutoffs must be nonnegative and finite')
    if rotation is None:
        rotation = tuple(boys(cc.mol, _array(mo, 'MO')[:, mask][:, :n])
                         for mo, mask, n in zip(cc.mo_coeff, cc.get_frozen_mask(), o))
    if len(rotation) != 2:
        raise ValueError('need alpha and beta occupied rotations')
    u = tuple(_matrix(a, n, 'LMOs') for a, n in zip(rotation, o))
    if any(a.shape[1] != len(a) for a in u):
        raise ValueError('expected square occupied rotations')
    ss = _rotate(_array(cc.t2[2*s], 'same-spin T2'), u[s])
    ab = _array(cc.t2[1], 'mixed-spin T2')
    if s:
        ab = ab.transpose(1, 0, 3, 2)
    su = _rotate(ab, u[s], u[1-s])
    blocks = []
    for i, j, same in _indices(o[s], o[1-s]):
        t = (ss if same else su)[i, j]
        d = t.T @ t
        q = (np.empty((len(d), 0)) if d.trace() < pair_cutoff
             else _natural(d, cutoff, min_rank))
        blocks.append(q)
    return SpinSpace(spin, u, v, tuple(blocks))
