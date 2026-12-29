"""Spin-selected local IP and EA spaces in the PySCF UCCSD convention."""
from dataclasses import dataclass, field

import numpy as np

from ._local_eom_space import (_array, _extend, _integer, _matrix, _natural,
                               _rotate, _sector, boys)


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


class _Channel:
    """One of the two independently conserved spin channels."""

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
        a = _array(vectors, self.sector+' vectors')
        if a.ndim not in (1, 2) or a.shape[-1] != dim or a.size == 0:
            raise ValueError(f'expected a vector or rows of length {dim}')
        return a

    def _rotations(self):
        if len(self.occupied) != 2 or len(self.nvir) != 2:
            raise ValueError('alpha and beta orbital spaces are required')
        u = tuple(_matrix(a, len(a), 'LMOs') for a in self.occupied)
        if any(a.shape[1] != len(a) or not len(a) for a in u):
            raise ValueError('expected square occupied rotations')
        v = tuple(_integer(x, 'nvir') for x in self.nvir)
        return u, tuple(map(len, u)), v

    def _set(self, occupied, nvir, blocks, ranks, sizes):
        split = np.cumsum([0] + sizes)
        slices = tuple(slice(i, j) for i, j in zip(split, split[1:]))
        object.__setattr__(self, 'occupied', occupied)
        object.__setattr__(self, 'nvir', nvir)
        object.__setattr__(self, 'blocks', tuple(blocks))
        object.__setattr__(self, '_offset', np.cumsum(ranks))
        object.__setattr__(self, '_slices', slices)


@dataclass(frozen=True)
class SpinSpace(_Channel):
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
        u, o, v = self._rotations()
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
        self._set(u, v, blocks, [n] + [b.shape[1] for b in blocks], sizes)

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


def _unpack(rows, n):
    i, j = np.tril_indices(n, -1)
    x = np.zeros((*rows.shape[:-1], n, n))
    x[..., i, j], x[..., j, i] = rows, -rows
    return x


def _pack(x):
    i, j = np.tril_indices(x.shape[-1], -1)
    return x[..., i, j]


@dataclass(frozen=True)
class AttachmentSpace(_Channel):
    """One spin-attachment channel in the joint unrestricted EA vector.

    For each same-spin hole supply (Q,) to span both antisymmetric legs.
    Next supply (Q,R) for each opposite-spin hole, with Q spanning the
    attached spin and R spanning the spectator. ranks reports the number
    of retained doubles coordinates per hole. The 1p block is complete.
    """
    spin: str
    occupied: tuple
    nvir: tuple
    blocks: tuple
    _offset: np.ndarray = field(init=False, repr=False)
    _slices: tuple = field(init=False, repr=False)
    sector = 'EA'

    def __post_init__(self):
        s = _spin(self.spin)
        u, o, v = self._rotations()
        if len(self.blocks) != sum(o):
            raise ValueError('one EA domain per active spin hole required')
        a, b = v
        sizes = [a, b, o[0]*a*(a-1)//2, o[0]*a*b, o[1]*a*b, o[1]*b*(b-1)//2]
        cache, blocks, ranks = {}, [], [v[s]]
        for i, frame in enumerate(self.blocks):
            if len(frame) != 1+int(i >= o[s]):
                raise ValueError('expected one same-spin or two unlike-spin frames')
            q = []
            for m, x in zip((v[s], v[1-s]), frame):
                key = (m, id(x))
                if key not in cache:
                    cache[key] = _matrix(x, m, 'EA spin virtual frame')
                q.append(cache[key])
            k = q[0].shape[1]
            ranks.append(k*(k-1)//2 if len(q) == 1 else k*q[1].shape[1])
            blocks.append(tuple(q))
        self._set(u, v, blocks, ranks, sizes)

    def _local(self, rows):
        s = _spin(self.spin)
        n, m = self.nocc[s], self.nocc[1-s]
        a, b = self.nvir[s], self.nvir[1-s]
        _, same, mixed = self._selected()
        aa = np.einsum('kiA,iI->IkA', rows[:, same].reshape(len(rows), n, -1),
                       self.occupied[s], optimize=True)
        ab = np.einsum('kiab,iI->Ikab', rows[:, mixed].reshape(len(rows), m, a, b),
                       self.occupied[1-s], optimize=True)
        return [*_unpack(aa, a), *ab]

    def compress(self, vectors):
        x = self._rows(vectors, self.full_size)
        rows = np.atleast_2d(x)
        out = np.empty((len(rows), self.size))
        out[:, :self._offset[0]] = rows[:, self._selected()[0]]
        for p, (m, frame) in enumerate(zip(self._local(rows), self.blocks)):
            i, j = self._offset[p:p+2]
            q = frame[0].T @ m @ frame[-1]
            out[:, i:j] = _pack(q) if len(frame) == 1 else q.reshape(len(rows), -1)
        return out[0] if x.ndim == 1 else out

    def expand(self, vectors):
        x = self._rows(vectors, self.size)
        rows = np.atleast_2d(x)
        s = _spin(self.spin)
        n, m = self.nocc[s], self.nocc[1-s]
        a, b = self.nvir[s], self.nvir[1-s]
        one, same, mixed = self._selected()
        k = len(rows)
        out = np.zeros((k, self.full_size))
        out[:, one] = rows[:, :a]
        aa = np.empty((k, n, a*(a-1)//2))
        ab = np.empty((k, m, a, b))
        for p, frame in enumerate(self.blocks):
            i, j = self._offset[p:p+2]
            q = frame[0]
            if p < n:
                aa[:, p] = _pack(q @ _unpack(rows[:, i:j], q.shape[1]) @ q.T)
            else:
                r = frame[1]
                z = rows[:, i:j].reshape(k, q.shape[1], r.shape[1])
                ab[:, p-n] = q @ z @ r.T
        for sl, block, u in ((same, aa, self.occupied[s]), (mixed, ab, self.occupied[1-s])):
            out[:, sl] = np.einsum('kI...,iI->ki...', block, u, optimize=True).reshape(k, -1)
        return out[0] if x.ndim == 1 else out

    def enlarge(self, residuals, add=1):
        add = _integer(add, 'add')
        rows = np.atleast_2d(self._rows(residuals, self.full_size))
        blocks = [_extend_ea(frame, m, add) for m, frame in zip(self._local(rows), self.blocks)]
        return AttachmentSpace(self.spin, self.occupied, self.nvir, tuple(blocks))


def _extend_ea(frame, m, add):
    group = []
    for q, z in zip(frame, (m.swapaxes(1, 2), m)):
        # An empty antisymmetric block needs a pair of directions.
        count = max(2, add) if len(frame) == 1 and q.shape[1] == 0 else add
        full = q.shape[1] == len(q)
        group.append(q if full else _extend(q, z.reshape(-1, len(q)), count))
    return tuple(group)


def full_space(cc, spin, *, sector='IP'):
    """Complete alpha or beta IP or EA sector, with all virtual orbitals."""
    o, v = _dimensions(cc)
    s = _spin(spin)
    eye = tuple(map(np.eye, v))
    if _sector(sector) == 'EA':
        blocks = ((eye[s],),)*o[s] + ((eye[s], eye[1-s]),)*o[1-s]
        return AttachmentSpace(spin, tuple(map(np.eye, o)), v, blocks)
    blocks = tuple(eye[s if same else 1-s] for _, _, same in _indices(o[s], o[1-s]))
    return SpinSpace(spin, tuple(map(np.eye, o)), v, blocks)


def _attachment(t2, spin, u, v, threshold, min_rank):
    """Natural particle spaces conditional on each localized spin hole."""
    s = _spin(spin)
    ab = _rotate(_array(t2[1], 'mixed-spin T2'), u[0], u[1])
    blocks = []
    for h in (s, 1-s):
        same = _rotate(_array(t2[2*h], 'same-spin T2'), u[h])
        mixed = ab if h == 0 else ab.transpose(1, 0, 3, 2)
        for i, (a, b) in enumerate(zip(same, mixed)):
            cutoff = threshold(i, i)
            d = np.einsum('jab,jcb->ac', a, a) + np.einsum('jab,jcb->ac', b, b)
            q = _natural(d, cutoff, min_rank)
            if h == s:
                blocks.append((q,))
            else:
                other = np.einsum('jab,jac->bc', b, b)
                blocks.append((_natural(other, cutoff, min_rank), q))
    return AttachmentSpace(spin, u, v, tuple(blocks))


def pno_space(cc, spin, *, sector='IP', cutoff=1e-7, min_rank=1, rotation=None,
              pair_cutoff=0.):
    """Use T2 virtual densities conditional on a pair of holes (IP) or one hole (EA)."""
    if not getattr(cc, 'converged', False):
        raise RuntimeError('converge UCCSD before constructing PNOs')
    _spin(spin)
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
    sec = _sector(sector)
    if sec == 'EA' and pair_cutoff:
        raise ValueError('pair_cutoff is defined only for IP')
    return _density_space(cc.t2, spin, sec, u, v, lambda i, j: cutoff, min_rank, pair_cutoff)


def _density_space(t2, spin, sec, u, v, threshold, min_rank, pair_cutoff=0.):
    """Use one occupation threshold per pair (IP) or spin hole (EA)."""
    if sec == 'EA':
        return _attachment(t2, spin, u, v, threshold, min_rank)
    s = _spin(spin)
    o = tuple(map(len, u))
    ss = _rotate(_array(t2[2*s], 'same-spin T2'), u[s])
    ab = _array(t2[1], 'mixed-spin T2')
    if s:
        ab = ab.transpose(1, 0, 3, 2)
    su = _rotate(ab, u[s], u[1-s])
    blocks = []
    for i, j, same in _indices(o[s], o[1-s]):
        t = (ss if same else su)[i, j]
        d = t.T @ t
        q = (np.empty((len(d), 0)) if d.trace() < pair_cutoff
             else _natural(d, threshold(i, j), min_rank))
        blocks.append(q)
    return SpinSpace(spin, u, v, tuple(blocks))
