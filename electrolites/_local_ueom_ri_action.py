"""Packed local IP and EA spin actions and their transposes."""
import numpy as np
from scipy.sparse import csr_matrix

from ._local_eom_panels import Panels, project
from ._local_eom_ri_action import _Projected, _ranges
from ._local_eom_ri_factors import contract
from ._local_ueom_space import _indices, _pack, _spin


def ip_labels(space):
    s = _spin(space.spin)
    return [(s if same else 1-s, i, j)
            for i, j, same in _indices(space.nocc[s], space.nocc[1-s])]


def ip_index(s, blocks):
    """Both orientations of a retained same-spin pair refer to one row."""
    index = {}
    for (t, i, j), q, sl in blocks:
        index[t, i, j] = q, sl, 1
        if s == t:
            index[t, j, i] = q, sl, -1
    return index


def _ip_sparse(h, s, blocks, size):
    """One shared hole gives a sparse graph of projected particle links."""
    index = ip_index(s, blocks)
    graph = {sl.start: {sl.start: q.T @ h.fv[t] @ q} for (t, i, j), q, sl in blocks}

    def add(out, source, w):
        if out is not None and source is not None:
            q, row, a = out
            r, col, b = source
            links = graph[row.start]
            v = q.T @ w @ r
            if a != b:
                v = -v
            links[col.start] = links.get(col.start, 0.) + v

    # Hold the primary hole fixed. Reversing a same-spin target
    # supplies the second half of P(ij).
    n, m = len(h.u[s]), len(h.u[1-s])
    for t in (0, 1):
        for j in range(len(h.u[t])):
            for u in (0, 1):
                panel = h.link(u, t, j)
                for i in range(n):
                    out = index.get((t, i, j))
                    if out:
                        for k, w in enumerate(panel):
                            add(out, index.get((u, i, k)), w)
    # For an unlike-spin spectator the shared hole can instead be j.
    t = 1-s
    for i in range(n):
        panel = h.link(s, t, i, exchange=True)
        for j in range(m):
            out = index.get((t, i, j))
            if out:
                for k, w in enumerate(panel):
                    add(out, index.get((t, k, j)), w)
    data, indices, counts = [], [], []
    for _, _, sl in blocks:
        links = graph.pop(sl.start)
        cols = sorted(links)
        panel = np.hstack([links[p] for p in cols])
        ix = np.concatenate([np.arange(p, p+links[p].shape[1]) for p in cols])
        data.append(panel.ravel())
        indices.append(np.tile(ix, len(panel)))
        counts.extend([len(ix)]*len(panel))
    if not data:
        return csr_matrix((0, 0))
    mat = csr_matrix((np.concatenate(data), np.concatenate(indices), np.cumsum([0]+counts)),
                     shape=(size, size))
    mat.eliminate_zeros()
    return mat


class IP(_Projected):
    """Unique hole pairs with one local particle frame per pair."""

    def __init__(self, h, space, xp, tile):
        self.tile = tile
        s = _spin(space.spin)
        n, v = space.nocc[s], space.nvir[s]
        size = space.size-n
        labels = ip_labels(space)
        blocks = [(labels[p], q, sl) for p, q, sl in _ranges(space)]
        f, r = np.empty((n, size)), np.empty((size, n))
        d, g = np.empty((size, v)), np.empty((v, size))
        sparse = _ip_sparse(h, s, blocks, size)
        diag = sparse.diagonal().copy()
        occupied = []
        for t in (s, 1-s):
            group = [b for b in blocks if b[0][0] == t]
            if not group:
                continue
            w = np.empty((len(group), len(group)))
            _, rows, cols = zip(*(x[0] for x in group))
            ranks = {}
            for k, ((_, i, j), q, sl) in enumerate(group):
                f[:, sl] = h.ip12(s, t, i, j) @ q
                r[sl] = h.ip21(s, t, i, j, tile, q=q)
                d[sl] = q.T @ h.d(s, t)[i, j].T
                g[:, sl] = h.g(s, t)[i, j] @ q
                w[k] = h.occupied(s, t, i, j)[rows, cols]
                diag[sl] += w[k, k]*np.sum(q*q, axis=0)
                ranks.setdefault(q.shape[1], []).append((k, q, np.arange(sl.start, sl.stop)))
            grouped = [tuple(np.stack(col) for col in zip(*group)) for group in ranks.values()]
            occupied.append((w, grouped))
        self.nnz = sparse.nnz
        single = -h.u[s] @ h.fo[s].T @ h.u[s].T
        self._finish(single, f, r, d, g, (sparse, occupied), diag, xp)

    def doubles(self, x, y, left, extra):
        sparse, occupied = extra
        y += ((sparse.T if left else sparse) @ x.T).T
        for w, groups in occupied:
            if left:
                w = w.T
            v = groups[0][1].shape[1]
            for start in range(0, v, self.tile):
                sl = slice(start, min(v, start+self.tile))
                z = self.xp.empty((len(w), len(x), sl.stop-sl.start))
                for rows, q, idx in groups:
                    z[rows] = x[:, idx].transpose(1, 0, 2) @ q[:, sl].transpose(0, 2, 1)
                z = (w @ z.reshape(len(w), -1)).reshape(z.shape)
                for rows, q, idx in groups:
                    y[:, idx] += (z[rows] @ q[:, sl]).transpose(1, 0, 2)


def ea_labels(space):
    s = _spin(space.spin)
    return [(t, j) for t in (s, 1-s) for j in range(space.nocc[t])]


def ladder(c, b, x, tile, xp):
    """RI product on a rectangular or antisymmetric particle pair."""
    y = xp.zeros((len(x), c.shape[1], b.shape[1]), dtype=x.dtype)
    for start in range(0, len(c), tile):
        a = c[start:start+tile]
        w = b[start:start+tile]
        y += ((a @ x[:, None]) @ w.swapaxes(1, 2)).sum(axis=1)
    return y


def links(h, s, t, j, left=False):
    """Mixed links to one hole, with spin s attached and t spectator."""
    direct = [h.link(u, t, j, left=left) for u in (0, 1)]
    second = direct[t] if s == t else h.link(t, s, j, exchange=True, left=left)
    direct[t][j] += h.fv[t].T if left else h.fv[t]
    if s != t:
        second[j] += h.fv[s].T if left else h.fv[s]
    fo = h.fo[t][j] if left else h.fo[t][:, j]
    return direct, second, fo


def _product(x, a, m, n, b, same):
    """One EA link, antisymmetrizing the target when only it is a wedge."""
    z = a @ x @ m.T
    if n is not None:
        z += n @ x @ b.T
    elif same:
        z -= z.swapaxes(1, 2).copy()
    return z


def _unfold(x, block, xp):
    sl, i, j, tri = block
    if tri is None:
        return x[:, sl].reshape(len(x), i, j)
    a, b = tri
    z = xp.zeros((len(x), i, j), dtype=x.dtype)
    z[:, a, b] = x[:, sl]
    z[:, b, a] = -x[:, sl]
    return z


def _fold(x, tri):
    return x[:, tri[0], tri[1]] if tri is not None else x.reshape(len(x), -1)


def _occupied_pairs(d, same):
    if same:
        return _pack(d[np.tril_indices(len(d), -1)])
    return d.reshape(-1, d.shape[-2]*d.shape[-1])


class EA(_Projected):
    """EA on wedge and rectangular product domains, without a local v^4 block."""

    def __init__(self, h, space, xp, tile):
        self.tile = tile
        s = _spin(space.spin)
        n, v = space.nocc[s], space.nvir[s]
        size = space.size-v
        f, r = np.empty((v, size)), np.empty((size, v))
        d, g = np.empty((size, n)), np.empty((n, size))
        diag = np.empty(size)
        labels = ea_labels(space)
        blocks = []
        for p, frame, sl in _ranges(space):
            k, l = frame[0].shape[1], frame[-1].shape[1]
            tri = np.tril_indices(k, -1) if len(frame) == 1 else None
            blocks.append((*labels[p], frame[0], frame[-1], (sl, k, l, tri)))
        ladders, projected, operators = [], [], []
        cache = {}
        for target, (t, j, a, b, out) in enumerate(blocks):
            sl, k, l, tri = out
            f[:, sl] = _fold(h.ea12(s, t, j, a, b), tri)
            p = project(h.d(s, t), a, b)
            singles = h.ea21(s, t, j, a, b, local_t=p)
            r[sl] = _fold(singles.transpose(2, 0, 1), tri).T
            z = project(h.g(s, t), a, b)
            d[sl] = _fold(p[:, j], tri).T
            g[:, sl] = _fold(z[:, j], tri)
            p, z = _occupied_pairs(p, s == t), _occupied_pairs(z, s == t)
            c = a.T @ h.c[s] @ a
            e = None if s == t else b.T @ h.c[t] @ b
            # A full pair of particle frames only changes gauge. Share one
            # ladder per spin combination, retaining rotations at each hole.
            full = k == len(a) and l == len(b) and not isinstance(h.d(s, t), Panels)
            key = (t,) if full else (t, id(a), id(b))
            if key not in cache:
                cache[key] = len(operators)
                if full:
                    d0 = _occupied_pairs(h.d(s, t), s == t)
                    g0 = _occupied_pairs(h.g(s, t), s == t)
                    operators.append((h.c[s], None if s == t else h.c[t], d0, g0))
                else:
                    operators.append((c, e, p, z))
            rotation = (a, None if s == t else b) if full else None
            ladders.append((out, cache[key], rotation))
            b2 = c if e is None else e
            direct, second, fo = links(h, s, t, j)
            value = c.diagonal(axis1=1, axis2=2).T @ b2.diagonal(axis1=1, axis2=2)
            if s == t:
                value -= contract('Pab,Pba->ab', c, c)
            for source, (u, i, q, w, _) in enumerate(blocks):
                overlap = a.T @ q
                m = b.T @ direct[u][i] @ w
                h1 = h2 = None
                if u == t:
                    h1 = a.T @ second[i] @ q - fo[i]*overlap
                    h2 = b.T @ w
                    if i == j:
                        value += np.outer(overlap.diagonal(), m.diagonal())
                        value += np.outer(h1.diagonal(), h2.diagonal())
                        if t == s:
                            value -= overlap*m.T + h1*h2.T
                projected.append((target, source, overlap, m, h1, h2))
            diag[sl] = _fold(value[None], tri)[0]+np.sum(p*z, axis=0)
        self._finish(h.fv[s], f, r, d, g, (ladders, projected, operators), diag, xp)

    def doubles(self, x, y, left, extra):
        ladders, projected, operators = extra
        panels = []
        for block, op, rotation in ladders:
            sl, _, _, tri = block
            c, e, p, z = operators[op]
            a = _unfold(x, block, self.xp)
            panels.append(a)
            e = c if e is None else e
            if left:
                p, z = z, p
                c, e = c.swapaxes(1, 2), e.swapaxes(1, 2)
            if rotation is None:
                w = ladder(c, e, a, self.tile, self.xp)
                y[:, sl] += _fold(w, tri) + (x[:, sl] @ z.T) @ p
            else:
                q, r = rotation
                r = q if r is None else r
                v = q @ a @ r.T
                w = ladder(c, e, v, self.tile, self.xp)
                corr = (_fold(v, tri) @ z.T) @ p
                if tri is None:
                    w += corr.reshape(w.shape)
                else:
                    i, j = tri
                    w[:, i, j] += corr
                    w[:, j, i] -= corr
                y[:, sl] += _fold(q.T @ w @ r, tri)
        for out, source, a, m, n, b in projected:
            if left:
                out, source = source, out
                a, m = a.T, m.T
                if n is not None:
                    n, b = n.T, b.T
            sl, _, _, tri = ladders[out][0]
            z = _product(panels[source], a, m, n, b, tri is not None)
            y[:, sl] += _fold(z, tri)
