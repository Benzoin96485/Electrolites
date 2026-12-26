"""Spin-conserving UCCSD neutral action in occupied pair coordinates."""
import numpy as np

from ._local_eom_ea_cache import ladder
from ._local_eom_ri_factors import contract as ein
from ._local_uee_pair_global import _weights, finish, start
from ._local_uee_pair_space import SPINS, reverse


def _ladder(h, key, q, r, p, w, x, tile, left):
    s, t = key[:2]
    c, b = h.c[s], h.c[t]
    g, d = h.g(s, t), h.d(s, t)
    if left:
        g, d = d, g
        c, b = c.swapaxes(1, 2), b.swapaxes(1, 2)
    y = ladder(q.T @ c @ p, r.T @ b @ w, x, tile, np)
    scale = _weights(key)**2
    for m in range(len(h.u[s])):
        z = ein('kab,rab->rk', p.T @ g[m] @ w, x)
        y += scale*ein('rk,kab->rab', z, q.T @ d[m] @ r)
    return y


def _symmetry(a, b, same):
    z = a+b.swapaxes(1, 2)
    return .5*(z-z.swapaxes(1, 2)) if same else z


def _mixed(h, key, left):
    s, t, _, j = key
    direct = [h.link(k, t, j, left=left) for k in SPINS]
    cross = None if s == t else h.link(t, s, j, exchange=True, left=left)
    return direct, cross


class Direct:
    """Stream pair labels with full one-body matrices only."""
    def __init__(self, h, space, tile):
        self.h, self.space, self.tile = h, space, tile
        self._last = self._links = None

    def _orientation(self, key, q, r, args, left):
        h, sp = self.h, self.space
        s, t, i, j = key
        a = args[1]
        out = finish(h, key, q, r, args, left, self.tile)
        if not a:
            return out
        if key in a:
            p, w = sp.blocks[key]
            fv = h.fv[s].T if left else h.fv[s]
            out += (q.T @ fv @ p) @ a[key] @ (w.T @ r)
            out += .5*_ladder(h, key, q, r, p, w, a[key], self.tile, left)
        occ = h.occupied(*key, left=left)
        if self._last != (s, t, j, left):
            self._last = s, t, j, left
            self._links = _mixed(h, key, left)
        direct, cross = self._links
        for src, (p, w) in sp.blocks.items():
            u, v, k, m = src
            if (s, t) == (u, v):
                z = (q.T @ p) @ a[src] @ (w.T @ r)
                out += .5*_weights(key)*occ[k, m]*z
            if s == u and k == i:
                z = (q.T @ p) @ a[src] @ (r.T @ direct[v][m] @ w).T
                if s == t:
                    z -= z.swapaxes(1, 2).copy()
                elif v == t:
                    z += (q.T @ cross[m] @ p) @ a[src] @ (w.T @ r)
                out += z
        return out

    def pair(self, key, q, r, args, left):
        a = self._orientation(key, q, r, args, left)
        b = self._orientation(reverse(key), r, q, args, left)
        return _symmetry(a, b, key[0] == key[1])

    def start(self, x, left):
        return start(self.h, self.space.blocks, *self.space._split(x), left, self.tile)

    def apply(self, rows, left):
        y = np.empty_like(rows)
        singles, args = self.start(rows, left)
        self.space._put_singles(y, singles)
        for p in self.space.pairs:
            if p.size:
                z = self.pair(p.key, p.q, p.r, args, left)
                self.space._put(y, p, z)
        return y
