"""Optional dense batches of small, factorized neutral EE link products.

Each family is a disjoint union of complete ordered grids. Pad particle
ranks and group widths, never assemble the Jacobian or a four-particle
operator. The original links remain available for low-memory fallback.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class BatchInfo:
    """Storage of the optional batches in addition to ordinary projected links."""
    limit_bytes: int
    retained_bytes: int
    work_bytes_per_row: int
    max_rows: int
    rank: int
    failures: int


def batch_limit(mode, batch_mb):
    if batch_mb is None:
        return 0
    if mode != 'projected':
        raise ValueError("batch_mb requires mode='projected'")
    if (isinstance(batch_mb, bool) or not isinstance(batch_mb, Real)
            or not np.isfinite(batch_mb) or batch_mb < 0):
        raise ValueError('batch_mb must be finite and nonnegative')
    return int(batch_mb*1e6)


def _transpose(z):
    return z.swapaxes(-1, -2)


def _group(key, family, spin):
    if not spin:
        return () if family == 'occupied' else key[:1]
    s, t, i, _ = key
    if family == 'occupied':
        return s, t
    if family == 'mixed':
        return s, i
    return s, t, i


def _factors(link, family, spin):
    """Two (or three) maps in target-by-source order, plus optional weight."""
    if not spin:
        weight, ov, mixed = link
        return (ov, weight) if family == 'occupied' else (ov, *mixed)
    weight, ov, b, mixed, cross = link
    if family == 'occupied':
        return ov, b.T, weight
    if family == 'mixed':
        return ov, mixed.T
    return cross, b.T


class _Grid:
    """Pack all groups of one family. Both directions share the same storage."""
    def __init__(self, keys, family, rank, spin):
        self.family, self.rank, self.spin = family, rank, spin
        groups = {}
        for i, key in enumerate(keys):
            groups.setdefault(_group(key, family, spin), []).append((i, key))
        self.groups = list(groups.values())
        self.shape = g, w = len(groups), max(map(len, self.groups))
        self.edges = g*w*w
        weight = family == 'occupied'
        self.lengths = ((rank, rank) if spin else ((rank,) if weight else (rank,)*3))
        if weight:
            self.lengths += (1,)
        self.nbytes = 8*(self.edges*sum(n*n for n in self.lengths)+g*w+len(keys))

    def build(self, links, xp):
        g, w = self.shape
        source = np.zeros((g, w), dtype=np.int64)
        target = np.empty(sum(map(len, self.groups)), dtype=np.int64)
        coef = [np.zeros((g, w, w, 1, k, k)) for k in self.lengths]
        for b, group in enumerate(self.groups):
            for i, (index, dst) in enumerate(group):
                source[b, i] = index
                target[index] = b*w+i
                for j, (_, src) in enumerate(group):
                    factors = _factors(links[dst, src], self.family, self.spin)
                    for z, a in zip(coef, factors):
                        if a is None:  # no crossed term in same-spin groups
                            continue
                        if np.isscalar(a):
                            z[b, i, j] = a
                        else:
                            z[b, i, j, 0, :a.shape[0], :a.shape[1]] = a
        self.coef = tuple(xp.asarray(z) for z in coef)
        self.source, self.target = xp.asarray(source), xp.asarray(target)

    def terms(self, left):
        if not left:
            return self.coef
        return tuple(_transpose(x.swapaxes(1, 2)) for x in self.coef)

    def gather(self, x):
        return x[self.source][:, None]

    def reduce(self, y):
        return y.sum(axis=2).reshape(-1, *y.shape[3:])[self.target]


class Batches:
    """Optional projected links with bounded row batches and scalar-link fallback."""
    def __init__(self, xp, keys, shapes, limit):
        self.xp, self.keys, self.shapes, self.limit = xp, keys, shapes, limit
        self.rank = max((max(s) for s in shapes), default=0)
        self.max_rows = self.nbytes = self.work = self.failures = 0
        torch = getattr(xp, 'torch', None)
        self.oom = (MemoryError, getattr(torch, 'OutOfMemoryError', MemoryError))

    @property
    def info(self):
        return BatchInfo(self.limit, self.nbytes, self.work, self.max_rows,
                         self.rank, self.failures)

    def build(self, links, spin):
        if not self.keys:
            return
        kinds = ('occupied', 'mixed', 'cross') if spin else ('occupied', 'mixed')
        grids = [_Grid(self.keys, kind, self.rank, spin) for kind in kinds]
        n = len(self.keys)
        payload = sum(g.nbytes for g in grids)+(8*n if spin else 0)
        # Allow multiple broadcasted operands, temporary matrix products,
        # per-pair inputs and accumulators. Excludes BLAS-private workspaces.
        self.work = 8*self.rank**2*(8*max(g.edges for g in grids)+16*n)
        rows = (self.limit-payload)//self.work
        if rows < 1:
            return
        try:
            mapping = {(dst, src): terms for dst, src, *terms in links}
            for g in grids:
                g.build(mapping, self.xp)
            if spin:
                mask = np.array([float(s == t) for s, t, _, _ in self.keys])
                self.same = self.xp.asarray(mask[:, None, None, None])
        except self.oom:
            self.failures += 1
            return
        self.grids = grids
        self.nbytes, self.max_rows = payload, rows

    def split(self, callback, x, left):
        out = self.xp.empty_like(x)
        step = self.max_rows
        for start in range(0, len(x), step):
            out[start:start+step] = callback(x[start:start+step], left)
        return out

    def _pad(self, blocks):
        n = len(blocks[self.keys[0]])
        x = self.xp.zeros((len(self.keys), n, self.rank, self.rank))
        for i, (key, (k, m)) in enumerate(zip(self.keys, self.shapes)):
            x[i, :, :k, :m] = blocks[key]
        return x

    def _uhf(self, a, left):
        occ, mix, cross = self.grids
        u, v, w = occ.terms(left)
        y = occ.reduce(w*(u @ occ.gather(a) @ _transpose(v)))
        u, v = mix.terms(left)
        m = mix.reduce(u @ mix.gather(a) @ _transpose(v))
        y += m-self.same*_transpose(m)
        u, v = cross.terms(left)
        y += cross.reduce(u @ cross.gather(a) @ _transpose(v))
        return (y,)

    def _rhf(self, a, d, left):
        occ, mix = self.grids
        u, w = occ.terms(left)
        ya = occ.reduce(w*(u @ occ.gather(a) @ _transpose(u)))
        yd = z = None
        if d is not None:
            yd = occ.reduce((.5*w)*(u @ occ.gather(d) @ _transpose(u)))
        # Same Wovvo and Wovov maps as _local_ee_pair_direct._couple.
        s, c, b = mix.terms(left)
        x = mix.gather(a)
        sx, bx = s @ x, b @ x
        ya -= mix.reduce(sx @ _transpose(b)+bx @ _transpose(s))
        if left:
            z = mix.reduce(sx @ _transpose(c))
            if yd is not None:
                v = mix.gather(d)
                z += mix.reduce(s @ v @ _transpose(c-b))
                ya -= mix.reduce(s @ _transpose(v) @ _transpose(b))
        else:
            theta = 2*x-_transpose(x) if d is None else x+mix.gather(d)
            st = s @ theta
            ya += mix.reduce(st @ _transpose(c))
            if yd is not None:
                yd += mix.reduce(st @ _transpose(c-b)-b @ _transpose(x) @ _transpose(s))
        return ya, yd, z

    def apply(self, a, left, d=None):
        """Complete all link sums before handing any result to the caller."""
        if self.max_rows == 0:
            return None
        try:
            x = self._pad(a)
            if len(self.grids) == 3:
                images = self._uhf(x, left)
            else:
                images = self._rhf(x, self._pad(d) if d else None, left)
            return {key: tuple(None if z is None else z[i, :, :k, :m] for z in images)
                    for i, (key, (k, m)) in enumerate(zip(self.keys, self.shapes))}
        except self.oom:
            self.failures += 1
            self.max_rows = len(a[self.keys[0]])//2
            return None


def prepare(space, links, xp, limit, *, spin):
    if not limit:
        return None
    keys = tuple(space.blocks)
    if spin:
        shapes = [(q.shape[1], r.shape[1]) for q, r in space.blocks.values()]
    else:
        shapes = [(q.shape[1],)*2 for q in space.blocks.values()]
    result = Batches(xp, keys, shapes, limit)
    result.build(links, spin)
    return result
