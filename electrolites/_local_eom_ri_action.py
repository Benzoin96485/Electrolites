"""Projected IP and EA actions on local coordinates, with algebraic transpose.

The input is a batch of row vectors. Each side uses the same projected
coefficients, including the occupied-only term and the RI particle ladder.
"""
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

from . import _local_eom_ea_links as ea_links
from ._local_eom_ea_cache import CacheInfo, ParticleFactors, active_rows, diagonal, rotate
from ._local_eom_ea_cache import ladder as _ladder
from ._local_eom_panels import project


def _ranges(space):
    n = space._offset[0]
    for p, q in enumerate(space.blocks):
        start, end = space._offset[p:p+2]
        if start != end:
            yield p, q, slice(int(start-n), int(end-n))


def _memory(items, seen=None):
    if seen is None:
        seen = set()
    if isinstance(items, (list, tuple)):
        return sum(_memory(x, seen) for x in items)
    if id(items) in seen:
        return 0
    seen.add(id(items))
    if hasattr(items, 'indptr'):
        return items.data.nbytes + items.indptr.nbytes + items.indices.nbytes
    return getattr(items, 'nbytes', 0)


def _device(x, xp, cache=None):
    if xp is np:
        return x
    if cache is None:
        cache = {}
    if isinstance(x, tuple):
        return tuple(_device(y, xp, cache) for y in x)
    if isinstance(x, list):
        return [_device(y, xp, cache) for y in x]
    if isinstance(x, csr_matrix):
        from cupyx.scipy.sparse import csr_matrix as device_csr
        return device_csr(x)
    if isinstance(x, np.ndarray):
        if id(x) not in cache:
            cache[id(x)] = xp.asarray(x)
        return cache[id(x)]
    return x


class _Projected:
    def _finish(self, single, h12, h21, t, g, extra, diag, xp):
        self.xp = xp
        self.ns = len(single)
        self.diagonal = np.concatenate((single.diagonal(), diag-np.sum(t * g.T, axis=1)))
        packed = single, h12, h21, t, g, extra
        self.nbytes = _memory(packed) + self.diagonal.nbytes
        self.data = _device(packed, xp)

    def apply(self, vectors, left):
        xp, n = self.xp, self.ns
        x = xp.asarray(vectors)
        a, b = x[:, :n], x[:, n:]
        single, h12, h21, t, g, extra = self.data
        if left:
            single, h12, h21, t, g = single.T, h21.T, h12.T, g.T, t.T
        out = xp.empty_like(x)
        out[:, :n] = a @ single.T + b @ h12.T
        if b.shape[1]:
            out[:, n:] = a @ h21.T - (b @ g.T) @ t.T
            self.doubles(b, out[:, n:], left, extra)
        return out if xp is np else out.get()


def _ip_sparse(h, blocks, size):
    """CSR for the Lvv and three shared-hole couplings only."""
    n = len(h.u)
    source = {p: (q, sl) for p, q, sl in blocks}
    graph = {p: {p: q.T @ h.lv @ q} for p, q, _ in blocks}

    def add(out, inp, value):
        if out in source and inp in source:
            term = source[out][0].T @ value @ source[inp][0]
            graph[out][inp] = graph[out].get(inp, 0.) + term

    for j in range(n):
        _, _, wa, wb = h.column(j)
        for ell in range(n):
            m = 2*wa[ell] - wb[ell]
            for i in range(n):
                add(i*n+j, i*n+ell, m)
                add(i*n+j, ell*n+i, -wa[ell])
                add(j*n+i, ell*n+i, -wb[ell])
    data, indices, counts = [], [], []
    for pair, _, _ in blocks:
        links = graph.pop(pair)
        idx = sorted(links)
        panel = np.hstack([links[p] for p in idx])
        cols = np.concatenate([np.arange(source[p][1].start, source[p][1].stop) for p in idx])
        data.append(panel.ravel())
        indices.append(np.tile(cols, len(panel)))
        counts.extend([len(cols)]*len(panel))
    if not data:
        return csr_matrix((0, 0))
    mat = csr_matrix((np.concatenate(data), np.concatenate(indices), np.cumsum([0]+counts)),
                     shape=(size, size))
    mat.eliminate_zeros()
    return mat


def _occupied(h, blocks):
    """Select the scalar part of H22 only for retained IP pairs."""
    n = len(h.u)
    pairs = np.array([p for p, _, _ in blocks], dtype=int)
    i, j = np.divmod(pairs, n)
    w = np.empty((len(pairs), len(pairs)))
    for k in np.unique(i):
        cols = np.flatnonzero(i == k)
        z = h.occupied(k)
        z[:, k, :] -= h.lo
        for ell in range(n):
            z[ell, :, ell] -= h.lo[k]
        w[:, cols] = z[j[cols, None], i, j].T
    return w

class IP(_Projected):
    def __init__(self, h, space, xp, tile):
        n, v = h.t.shape
        m = space.size-n
        self.tile = tile
        blocks = list(_ranges(space))
        f = np.empty((n, m))
        r = np.empty((m, n))
        t = np.empty((m, v))
        g = np.empty((v, m))
        w = _occupied(h, blocks)
        sparse = _ip_sparse(h, blocks, m)
        diag = sparse.diagonal().copy()
        groups = {}
        for idx, (p, q, sl) in enumerate(blocks):
            i, j = divmod(p, n)
            a = h.e[j, i]-2*h.e[i, j]
            a[i] += 2*h.f[j]
            a[j] -= h.f[i]
            f[:, sl] = h.u @ a @ q
            r[sl] = -q.T @ h.y[:, :, i, j].T @ h.u.T
            t[sl] = q.T @ h.d[i, j].T
            g[:, sl] = h.j[i, j] @ q
            diag[sl] += w[idx, idx]*np.sum(q*q, axis=0)
            groups.setdefault(q.shape[1], []).append((idx, q, np.arange(sl.start, sl.stop)))
        # Group equal ranks to use batched matrix products without padding.
        groups = [tuple(np.stack(col) for col in zip(*group)) for group in groups.values()]
        extra = (sparse, w, groups)
        self.nnz = sparse.nnz
        self._finish(-h.u @ h.lo.T @ h.u.T, f, r, t, g, extra, diag, xp)

    def doubles(self, x, y, left, extra):
        sparse, w, groups = extra
        if left:
            sparse, w = sparse.T, w.T
        y += (sparse @ x.T).T
        v = groups[0][1].shape[1]
        for start in range(0, v, self.tile):
            sl = slice(start, min(v, start+self.tile))
            z = self.xp.empty((len(w), len(x), sl.stop-sl.start))
            for rows, q, idx in groups:
                z[rows] = x[:, idx].transpose(1, 0, 2) @ q[:, sl].transpose(0, 2, 1)
            z = (w @ z.reshape(len(w), -1)).reshape(z.shape)
            for rows, q, idx in groups:
                y[:, idx] += (z[rows] @ q[:, sl]).transpose(1, 0, 2)


def ladder(c, x, left, tile, xp, *, merge=False):
    """Sum_P C_P X C_P.T, or its transpose, in auxiliary tiles."""
    if left:
        c = c.swapaxes(1, 2)
    return _ladder(c, c, x, tile, xp, merge=merge)


def coupling(h, j, ell, wa, wb, left=False):
    """Virtual matrices for the (j,ell) EA link, before its two projections."""
    p, n = wa[ell], wb[ell]
    m = 2*p-n-(h.lo[j, ell] if left else h.lo[ell, j])*np.eye(len(n))
    if j == ell:
        m = m+h.lv
        n = n-h.lv
    return m, n, p


class EA(_Projected):
    def __init__(self, h, space, xp, tile, *, ea_cache='auto'):
        n, v = h.t.shape
        size = space.size-v
        self.tile = tile
        f, r = np.empty((v, size)), np.empty((size, v))
        t, g = np.empty((size, n)), np.empty((n, size))
        diag = np.empty(size)
        blocks = list(_ranges(space))
        ladders, links = [], []
        factors = ParticleFactors(ea_cache, h.c, ((q, False) for _, q, _ in blocks))
        cache = {}
        uses = Counter(id(q) for _, q, _ in blocks)
        for j, q, sl in blocks:
            a, b, wa, wb = h.column(j)
            c, rotation = factors.get(q)
            uses[id(q)] -= 1
            if id(q) in cache:
                local, d, b2 = cache[id(q)]
                if not uses[id(q)]:
                    del cache[id(q)]
            else:
                local = project(h.d, q)
                b2 = project(h.g, q).reshape(n*n, -1)
                d, b2 = active_rows(local.reshape(n*n, -1), b2, ea_cache)
                if uses[id(q)] and ea_cache != 'local':
                    cache[id(q)] = local, d, b2
            f[:, sl] = h.ea12(j, q=q).reshape(v, -1)
            r[sl] = h.ea21(j, a, b, q=q, local_t=local).reshape(-1, v)
            t[sl] = local[:, j].reshape(n, -1).T
            g[:, sl] = (q.T @ h.j[:, j] @ q).reshape(n, -1)
            ladders.append((sl, c, d, b2, rotation))
            a, _ = diagonal(c, rotation, tile)
            diag[sl] = (a.T @ a).ravel()+np.sum(d*b2, axis=0)
            for ell, u, ix in blocks:
                s = q.T @ u
                m, w, p = (q.T @ z @ u for z in coupling(h, j, ell, wa, wb))
                if j == ell:
                    diag[sl] += (np.outer(s.diagonal(), m.diagonal())
                                 - np.outer(w.diagonal(), s.diagonal()) - s*p.T).ravel()
                links.append((sl, ix, s, m, w, p))
        keys = [(q.shape[1], q.shape[1], False) for _, q, _ in blocks]
        self.batched, links = ea_links.pack(keys, links, tile, xp, ea_cache)
        self.ea_cache_info = CacheInfo(
            ea_cache, len(ladders), sum(z[4] is not None for z in ladders),
            _memory([z[1] for z in ladders]), _memory([z[4] for z in ladders]),
            _memory([z[2:4] for z in ladders]), len(keys)**2, len(links))
        self._finish(h.lv, f, r, t, g, (ladders, links), diag, xp)

    def doubles(self, x, y, left, extra):
        ladders, links = extra
        panels = []
        for sl, c, d, g, q in ladders:
            z = x[:, sl]
            k = c.shape[1] if q is None else q.shape[1]
            if left:
                g, d = d, g
            local = z.reshape(len(z), k, k)
            if self.batched:
                panels.append(local)
            a = rotate(local, q, q)
            a = ladder(c, a, left, self.tile, self.xp, merge=self.ea_cache_info.policy != 'local')
            a = rotate(a, q, q, back=True)
            y[:, sl] += (z @ g.T) @ d + a.reshape(len(z), -1)
        if self.batched:
            layout = [(z[0], None) for z in ladders]
            return ea_links.add(y, panels, layout, links, left, self.xp, spin=False)
        for out, source, s, m, n, p in links:
            if left:
                out, source = source, out
                s, m, n, p = s.T, m.T, n.T, p.T
            z = x[:, source].reshape(len(x), s.shape[1], s.shape[1])
            # Transpose of S X.T P.T is P.T Y.T S.
            a, b = (p, s) if left else (s, p)
            y[:, out] += (s @ z @ m.T - n @ z @ s.T -
                          a @ z.swapaxes(1, 2) @ b.T).reshape(len(x), -1)
