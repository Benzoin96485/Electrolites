"""Real restricted IP/EA subspaces in the PySCF spatial amplitude convention."""
from dataclasses import dataclass, field

import numpy as np

from ._localize import _joint_diagonalize


def _array(x, what):
    a = np.asarray(x.get() if hasattr(x, '__cuda_array_interface__') else x)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'{what} must be real and finite')
    return a.astype(float, copy=False)


def _matrix(x, rows, what):
    a = _array(x, what)
    if (a.ndim != 2 or len(a) != rows or a.shape[1] > rows
            or not np.allclose(a.T @ a, np.eye(a.shape[1]), rtol=0, atol=1e-8)):
        raise ValueError(f'{what} must have {rows} rows and orthonormal columns')
    return a


def _sector(x):
    if not isinstance(x, str) or x.upper() not in ('IP', 'EA'):
        raise ValueError("sector must be 'IP' or 'EA'")
    return x.upper()


def _integer(n, what, low=1):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < low:
        raise ValueError(f'{what} must be an integer >= {low}')
    return int(n)


def _rotate(t, u, u2=None):
    """Rotate both occupied indices into the columns of u."""
    return np.einsum('ijab,iI,jJ->IJab', t, u, u if u2 is None else u2, optimize=True)


def _natural(d, cutoff, min_rank):
    w, q = np.linalg.eigh(d)
    keep = len(w) if cutoff == 0 else max(min_rank, np.count_nonzero(w >= cutoff))
    # Respect a tied cluster at the rank floor or the cutoff.
    while 0 < keep < len(w) and np.isclose(w[-keep], w[-keep-1],
                                           rtol=1e-8, atol=1e-14*w[-1]):
        keep += 1
    return q[:, ::-1][:, :keep].copy()


def _extend(q, m, add):
    m = m - (m @ q) @ q.T
    _, s, vt = np.linalg.svd(m, full_matrices=False)
    # A thin QR after appending restores orthogonality even near a
    # vanishing singular value.
    r = min(add, q.shape[0]-q.shape[1], np.count_nonzero(s > 1e-13))
    return np.linalg.qr(np.column_stack((q, vt[:r].T)))[0] if r else q


@dataclass(frozen=True)
class LocalSpace:
    """Isometric map between reduced and full *spatial* EOM coordinates.

    Columns of occupied are LMOs in active occupied MO coordinates.
    Each block is an orthonormal virtual frame in active virtual MO
    coordinates. Supply ordered (i,j) blocks in row-major order for
    IP, and one block per i for EA. Empty blocks remove doubles. Singles
    always use the original active MOs. Treat these arrays as read only.
    """
    sector: str
    occupied: np.ndarray
    blocks: tuple
    _offset: np.ndarray = field(init=False, repr=False)
    _identity: bool = field(init=False, repr=False)

    def __post_init__(self):
        sec = _sector(self.sector)
        u = _array(self.occupied, 'LMOs')
        if u.ndim != 2 or len(u) == 0 or u.shape[0] != u.shape[1]:
            raise ValueError('expected a square occupied rotation')
        _matrix(u, len(u), 'LMOs')
        blocks = tuple(self.blocks)
        if len(blocks) != (len(u)**2 if sec == 'IP' else len(u)):
            raise ValueError('wrong number of virtual blocks')
        if np.ndim(blocks[0]) != 2 or len(blocks[0]) == 0:
            raise ValueError('expected at least one virtual orbital')
        nv = len(blocks[0])
        # In particular, a full-space solve should only test one identity.
        cache = {}
        for q in blocks:
            if id(q) not in cache:
                cache[id(q)] = _matrix(q, nv, 'virtual frame')
        blocks = tuple(cache[id(q)] for q in blocks)
        if sec == 'IP':
            for i in range(len(u)):
                for j in range(i):
                    a, b = blocks[i*len(u)+j], blocks[j*len(u)+i]
                    if a is b:
                        continue
                    if a.shape != b.shape or not np.allclose(
                            a, b @ (b.T @ a), rtol=0, atol=1e-8):
                        raise ValueError('IP reverse pairs require the same virtual span')
        n1 = len(u) if sec == 'IP' else nv
        sizes = [q.shape[1]**(1 if sec == 'IP' else 2) for q in blocks]
        identity = (len(cache) == 1 and np.array_equal(u, np.eye(len(u)))
                    and np.array_equal(blocks[0], np.eye(nv)))
        object.__setattr__(self, 'sector', sec)
        object.__setattr__(self, 'occupied', u)
        object.__setattr__(self, 'blocks', blocks)
        object.__setattr__(self, '_offset', np.cumsum([n1] + sizes))
        object.__setattr__(self, '_identity', identity)

    @property
    def nocc(self):
        return len(self.occupied)

    @property
    def nvir(self):
        return len(self.blocks[0])

    @property
    def ranks(self):
        """Number of retained virtuals per ordered hole pair or hole."""
        n = self.nocc
        return np.array([q.shape[1] for q in self.blocks]).reshape(
            (n, n) if self.sector == 'IP' else (n,))

    @property
    def size(self):
        return int(self._offset[-1])

    @property
    def full_size(self):
        return int(self._offset[0] + self.nocc * self.nvir * self._offset[0])

    def _local(self, rows):
        n, v, k = self.nocc, self.nvir, self._offset[0]
        u = self.occupied
        d = rows[:, k:]
        if self.sector == 'IP':
            x = np.einsum('bija,iI,jJ->bIJa', d.reshape(-1, n, n, v), u, u, optimize=True)
            return x.reshape(-1, n*n, v)
        return np.einsum('biac,iI->bIac', d.reshape(-1, n, v, v), u, optimize=True)

    def _rows(self, x, dim):
        a = _array(x, 'EOM vectors')
        if a.ndim not in (1, 2) or a.shape[-1] != dim or a.size == 0:
            raise ValueError(f'expected a vector or rows of length {dim}')
        return a

    def compress(self, x):
        """Apply P.T to one full vector or a batch of rows."""
        a = self._rows(x, self.full_size)
        if self._identity:
            return a.copy()
        rows = a.reshape(-1, self.full_size)
        local = self._local(rows)
        out = np.empty((len(rows), self.size))
        k = self._offset[0]
        out[:, :k] = rows[:, :k]
        for p, q in enumerate(self.blocks):
            i, j = self._offset[p:p+2]
            if i == j:
                continue
            z = local[:, p] @ q
            if self.sector == 'EA':
                z = (q.T @ z).reshape(len(rows), -1)
            out[:, i:j] = z
        return out[0] if a.ndim == 1 else out

    def expand(self, x):
        """Apply P to one reduced vector or a batch of rows."""
        a = self._rows(x, self.size)
        if self._identity:
            return a.copy()
        rows = a.reshape(-1, self.size)
        n, v, k = self.nocc, self.nvir, self._offset[0]
        ip = self.sector == 'IP'
        local = np.zeros((len(rows), n*n, v) if ip else (len(rows), n, v, v))
        for p, q in enumerate(self.blocks):
            i, j = self._offset[p:p+2]
            if i == j:
                continue
            z = rows[:, i:j]
            if not ip:
                z = q @ z.reshape(len(rows), q.shape[1], q.shape[1])
            local[:, p] = z @ q.T
        u = self.occupied
        if ip:
            d = np.einsum('bIJa,iI,jJ->bija', local.reshape(-1, n, n, v), u, u,
                          optimize=True)
        else:
            d = np.einsum('bIac,iI->biac', local, u, optimize=True)
        out = np.hstack((rows[:, :k], d.reshape(len(rows), -1)))
        return out[0] if a.ndim == 1 else out

    def enlarge(self, residuals, add=1):
        """Append leading missing virtual directions of full-space residual rows.

        Include both IP pair orders and both EA particle legs to preserve
        spin adaptation. A previously empty block can re-enter.
        """
        add = _integer(add, 'add')
        a = np.atleast_2d(self._rows(residuals, self.full_size))
        z = self._local(a)
        n, v = self.nocc, self.nvir
        blocks = list(self.blocks)
        for p, q in enumerate(self.blocks):
            if q.shape[1] == v:
                continue
            if self.sector == 'IP':
                i, j = divmod(p, n)
                if i > j:
                    continue
                partner = j*n + i
                m = np.vstack((z[:, p], z[:, partner]))
            else:
                partner = p
                m = np.vstack((z[:, p], z[:, p].transpose(0, 2, 1))).reshape(-1, v)
            blocks[p] = blocks[partner] = _extend(q, m, add)
        return LocalSpace(self.sector, self.occupied, tuple(blocks))


def full_space(cc, sector):
    """Identity in the active canonical EOM basis."""
    sec = _sector(sector)
    o, v = cc.t1.shape
    return LocalSpace(sec, np.eye(o), (np.eye(v),) * (o*o if sec == 'IP' else o))


def boys(mol, occupied):
    """Rotation from active occupied MOs to Boys LMOs, on the host."""
    c = _array(occupied, 'occupied orbitals')
    with mol.with_common_orig(mol.atom_coords().mean(axis=0)):
        dip = c.T @ mol.intor_symmetric('int1e_r', comp=3) @ c
    return _joint_diagonalize(dip, 1e-12, 96, 'Boys')


def pno_space(cc, sector, *, cutoff=1e-7, min_rank=1, rotation=None,
              pair_cutoff=0.):
    """Build an EOM space from a converged restricted CCSD T2.

    IP uses an occupation cutoff per pair. For off-diagonal IP pairs,
    pair_cutoff discards the entire pair below this *density trace*.
    EA uses the diagonal-pair cutoff on each of the two particle legs.
    Both cutoffs zero recover the entire space, including null directions.
    rotation is a square active occupied MO -> LMO map (default Boys).
    """
    sec = _sector(sector)
    if not getattr(cc, 'converged', False):
        raise RuntimeError('converge CCSD before constructing PNOs')
    t1 = _array(cc.t1, 'T1')
    if t1.ndim != 2 or min(t1.shape) == 0:
        raise ValueError('expected restricted CCSD amplitudes')
    n, v = t1.shape
    min_rank = _integer(min_rank, 'min_rank', 0)
    if min_rank > v:
        raise ValueError('min_rank exceeds the virtual dimension')
    if not (np.isfinite([cutoff, pair_cutoff]).all() and min(cutoff, pair_cutoff) >= 0):
        raise ValueError('cutoffs must be nonnegative and finite')
    if sec == 'EA' and pair_cutoff:
        raise ValueError('pair_cutoff applies to IP only')
    if rotation is None:
        mo = _array(cc.mo_coeff, 'MO coefficients')
        mask = cc.get_frozen_mask()
        if hasattr(mask, '__cuda_array_interface__'):
            mask = mask.get()
        rotation = boys(cc.mol, mo[:, mask][:, :n])
    u = _matrix(rotation, n, 'LMOs')
    if u.shape[1] != n:
        raise ValueError('expected a square occupied rotation')
    t = _array(cc.t2, 'T2')
    if t.shape != (n, n, v, v):
        raise ValueError('inconsistent restricted CCSD amplitudes')
    return _density_space(t, sec, u, lambda i, j: cutoff, min_rank, pair_cutoff)


def _density_space(t, sec, u, threshold, min_rank, pair_cutoff=0.):
    """The same natural spaces for canonical or explicitly supplied densities."""
    n, v = len(u), t.shape[-1]
    t = _rotate(t, u)
    ip = sec == 'IP'
    blocks = [None] * (n*n if ip else n)
    for i in range(n):
        for j in range(i, n if ip else i+1):
            a = t[i, j]
            b = 2*a - a.T
            d = (b @ a.T + b.T @ a) / (1 + int(i == j))
            if i != j and d.trace() < pair_cutoff:
                q = np.empty((v, 0))
            else:
                q = _natural(d, threshold(i, j), min_rank)
            if ip:
                blocks[i*n+j] = blocks[j*n+i] = q
            else:
                blocks[i] = q
    return LocalSpace(sec, u, tuple(blocks))
