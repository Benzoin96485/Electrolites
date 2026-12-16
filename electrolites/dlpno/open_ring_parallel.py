"""Spatial-pair partition of mixed CCSD ring sources and their derivatives.

All (K,J) rows of a left pair share one auxiliary metric. Move the
triangular solve onto the occupied weights and form the two contractions
before projecting the right virtual. Only the union of right columns
within the current tile is needed. The outer response graph stays on the host.
"""
from collections import defaultdict
from math import prod
import os
import time

import numpy as np

from . import reverse as ad


def ring_devices():
    value = os.environ.get('DLPNO_OPEN_RING_DEVICES', '').strip()
    if not value:
        return ()
    import cupy as cp
    ids = tuple(int(i) for i in value.split(','))
    if min(ids) < 0 or max(ids) >= cp.cuda.runtime.getDeviceCount() or len(set(ids)) != len(ids):
        raise ValueError('DLPNO_OPEN_RING_DEVICES requires distinct visible CUDA devices')
    return ids


def _union(groups):
    return np.unique(np.concatenate(groups)).astype(np.intp, copy=False)


class RingTile:
    """All spin orientations of several right pairs for the same left pair."""

    def __init__(self, state, p, groups):
        self.p = p
        self.groups = groups
        right = [q for q, _ in groups]
        rows = [(i, k, j) for i, (_, group) in enumerate(groups) for k, j in group]
        self.v = _union([state.pao[q] for q in right])
        self.s = _union([state._somos(q) for q in right])
        self.k = np.unique([state.so[k][0] for _, k, _ in rows])
        self.j = np.unique([j for _, _, j in rows])
        self.pos = np.array([(k, j) for _, k, j in rows])
        self.ix = np.asarray([(i, jpos*len(self.k)+kpos, state.so[k][1])
                              for (i, k, _), jpos, kpos in zip(
                                  rows, np.searchsorted(self.j, self.pos[:, 1]),
                                  np.searchsorted(self.k, [state.so[k][0] for _, k, _ in rows]))],
                             dtype=np.int32)
        self.nva = np.asarray([state.nva(q) for q in right], dtype=np.int32)
        self.left_alpha = state.nva(p)
        a, u, v = len(state.ribfs[p]), len(state.pao[p])+len(state._somos(p)), len(self.v)+len(self.s)
        m, n = state.nv(p), max(state.nv(q) for q in right)
        r, g, h, k = len(rows), len(groups), len(self.j), len(self.k)
        self.shapes = ((a, a), (a, r+h*m), (a, u, v), (a, k, v), (u, m), (g, v, n))
        self.offsets = np.cumsum([0]+[prod(s) for s in self.shapes])
        self.out = (r, m, n)
        self.size = prod(self.out)
        # Include simultaneous primals, bars, triangular-solve copies, gathers,
        # masks, products and flat I/O buffers. CUDA library workspaces are extra.
        self.estimate = 8*(6*int(self.offsets[-1])+r*(4*u*v+8*m*v+4*v*n+6*m*n)+3*h*m*k*v)
        self.cost = a*(a*(r+h*m)+r*u*v+h*m*k*v)+r*m*v*(u+2*n)
        self.indices = []
        for q in right:
            i = np.searchsorted(self.v, state.pao[q])
            j = len(self.v)+np.searchsorted(self.s, state._somos(q))
            self.indices.append((i, np.concatenate((i, j)), state.nva(q), state.nv(q)))

    def operands(self, state):
        p, v, s, k = self.p, self.v, self.s, self.k
        d = state.cc[p]
        # Only the selected occupied columns cross the AD boundary.
        pk, pj = np.asarray([(d['pos'][i], d['pos'][j]) for i, j in self.pos]).T
        a, u, i = state.ribfs[p], state.pao[p], state._somos(p)

        def read(source, left, right):
            return source[np.ix_(a, left, right)] if len(left) and len(right) else None

        inputs = [state._halfL(p), d['B'][:, pk, pj], d['Bov'][:, [d['pos'][j] for j in self.j]],
                  read(state.qab, u, v), read(state.qia, i, v), read(state.qia, s, u),
                  read(state.qij, i, s), read(state.qia, k, v), read(state.qij, k, s),
                  state.Xa[p], state.Xb[p]]
        for q, _ in self.groups:
            inputs.extend((state.Xa[q], state.Xb[q]))
        return inputs

    def views(self, flat):
        return [flat[lo:hi].reshape(shape) for lo, hi, shape in
                zip(self.offsets, self.offsets[1:], self.shapes)]

    def pack(self, values):
        flat = np.zeros(self.offsets[-1])
        l, rhs, q, o, x, y = self.views(flat)
        factor, w, col, vv, sv, vs, ss, ov, os_, xa, xb, *coefs = values
        r, u, v = self.out[0], vv.shape[1], vv.shape[2]
        l[:] = factor
        rhs[:, :r], rhs[:, r:] = w, col.reshape(len(w), -1)
        q[:, :u, :v], o[:, :, :v] = vv, ov
        if sv is not None:
            q[:, u:, :v] = sv
        if vs is not None:
            q[:, :u, v:] = vs.swapaxes(1, 2)
        if ss is not None:
            q[:, u:, v:] = ss
        if os_ is not None:
            o[:, :, v:] = os_
        x[:u, :self.left_alpha], x[:, self.left_alpha:] = xa, xb
        for row, (i, j, cut, n) in enumerate(self.indices):
            # The union map can repeat a PAO column. Sum in the forward
            # embedding, then gather each original occurrence in reverse.
            np.add.at(y[row, :, :cut], i, coefs[2*row])
            np.add.at(y[row, :, cut:n], j, coefs[2*row+1])
        return flat

    def unpack(self, flat, values):
        l, rhs, q, o, x, y = self.views(flat)
        r, u, v = self.out[0], values[3].shape[1], values[3].shape[2]
        bars = [l, rhs[:, :r], rhs[:, r:].reshape(values[2].shape),
                q[:, :u, :v], q[:, u:, :v], q[:, :u, v:].swapaxes(1, 2),
                q[:, u:, v:], o[:, :, :v], o[:, :, v:], x[:u, :self.left_alpha],
                x[:, self.left_alpha:]]
        for row, (i, j, cut, n) in enumerate(self.indices):
            bars.extend((y[row, i, :cut], y[row, j, cut:n]))
        return bars

    def evaluate(self, xp, flat, seed=None):
        if xp is np:
            from scipy.linalg import solve_triangular
        else:
            from cupyx.scipy.linalg import solve_triangular
        l, rhs, q, o, x, y = self.views(flat)
        r, m, n = self.out
        a, u, v = q.shape
        h, k = len(self.j), len(self.k)
        qi, jk, spin = xp.asarray(self.ix).T
        beta = xp.arange(n)[None, :] >= xp.asarray(self.nva)[qi, None]
        direct = beta[:, None, :] == (xp.arange(m) >= self.left_alpha)[None, :, None]
        exchange = (beta == spin[:, None])[:, None, :]

        # [W,A] = L^-T [B_KJ,B_Jb]. Select the (J,K) columns after
        # reducing the auxiliary dimension once over all local K and J.
        z = solve_triangular(l, rhs, lower=True, trans='T', check_finite=False)
        w, col = z[:, :r], z[:, r:]
        q2, o2 = q.reshape(a, -1), o.reshape(a, -1)
        g = (w.T @ q2).reshape(r, u, v)
        d = x.T @ g
        e = (col.T @ o2).reshape(h, m, k, v).swapaxes(1, 2).reshape(h*k, m, v)
        b = y[qi]
        if seed is None:
            return ((e[jk] @ b)*exchange - (d @ b)*direct).ravel()

        incoming = seed.reshape(self.out)
        zd, ze = -incoming*direct, incoming*exchange
        dy = xp.zeros_like(y)
        xp.add.at(dy, qi, d.swapaxes(1, 2) @ zd + e[jk].swapaxes(1, 2) @ ze)
        de = xp.zeros_like(e)
        xp.add.at(de, jk, ze @ b.swapaxes(1, 2))
        de = de.reshape(h, k, m, v).swapaxes(1, 2).reshape(h*m, k*v)
        dd = zd @ b.swapaxes(1, 2)
        dx = (g @ dd.swapaxes(1, 2)).sum(axis=0)
        dg = (x @ dd).reshape(r, u*v)
        dz = xp.concatenate((q2 @ dg.T, o2 @ de.T), axis=1)
        drhs = solve_triangular(l, dz, lower=True, check_finite=False)
        dl = -(z @ drhs.T)
        return xp.concatenate([t.ravel() for t in (dl, drhs, w @ dg, col @ de, dx, dy)])


def _execute(tiles, values, seeds, devices):
    """Issue every device's work before the first host result is consumed."""
    if not devices:
        return [tile.evaluate(np, tile.pack(x), z) for tile, x, z in zip(tiles, values, seeds)]
    import cupy as cp
    streams, outputs = [], []
    try:
        for device, tile, x, z in zip(devices, tiles, values, seeds):
            with cp.cuda.Device(device):
                stream = cp.cuda.Stream(non_blocking=True)
                streams.append((device, stream))
                with stream:
                    data = cp.asarray(tile.pack(x))
                    seed = None if z is None else cp.asarray(z)
                    out = tile.evaluate(cp, data, seed)
                    buf = np.frombuffer(cp.cuda.alloc_pinned_memory(out.nbytes),
                                        dtype=np.float64, count=out.size)
                    out.get(out=buf, blocking=False)
                    outputs.append(buf)
                    del data, seed, out
    finally:
        for device, stream in streams:
            with cp.cuda.Device(device):
                stream.synchronize()
    return outputs


def _wave(state, tiles, devices, stats):
    operands = [tile.operands(state) for tile in tiles]
    values = [tuple(map(ad.primal, row)) for row in operands]
    offsets = np.cumsum([0]+[t.size for t in tiles])
    shards = stats['shards']

    def run(seed=None):
        phase = 'forward' if seed is None else 'reverse'
        start = time.perf_counter()
        seeds = ([None]*len(tiles) if seed is None else
                 [seed[lo:hi] for lo, hi in zip(offsets, offsets[1:])])
        outputs = _execute(tiles, values, seeds, devices)
        stats[phase+'_seconds'] += time.perf_counter()-start
        for shard, tile in zip(shards, tiles):
            shard[phase+'_tiles'] += 1
            shard[phase+'_rows'] += tile.out[0]
        return outputs

    def reverse(seed):
        outs = run(seed)
        # Release pinned host transfer storage before returning to the graph.
        return tuple(bar for t, y, x in zip(tiles, outs, values) for bar in t.unpack(y.copy(), x))

    out = ad.operation(np.concatenate(run()), [x for row in operands for x in row], reverse,
                       owns_cotangents=True)
    start = 0
    for tile in tiles:
        _, m, n = tile.out
        for (_, group), (_, _, _, width) in zip(tile.groups, tile.indices):
            for keys in group.values():
                key = slice(start, start+m*n)
                term = _view(out, key, m, n, width)
                for alias in keys:
                    state._np[alias] = term
                start += m*n


def _view(block, key, m, n, width):
    shape = block.shape

    def reverse(seed):
        if width != n:
            padded = np.zeros((m, n))
            padded[:, :width] = seed
            seed = padded
        return (ad.IndexedCotangent(shape, key, seed.ravel()),)

    return ad.operation(block.v[key].reshape(m, n)[:, :width], (block,), reverse)


def _tiles(state, p, groups, limit):
    tile = RingTile(state, p, groups)
    if tile.estimate <= limit:
        yield tile
    elif len(groups) > 1:
        mid = len(groups)//2
        yield from _tiles(state, p, groups[:mid], limit)
        yield from _tiles(state, p, groups[mid:], limit)
    # A single oversized right domain remains in the original path.


def mixed_rings(state, rings, devices, *, limit=None):
    """Consume mixed domains only. Leave self pairs and oversized tiles in rings."""
    if limit is None:
        limit = int(os.environ.get('DLPNO_OPEN_RING_WORKSPACE_MIB', '256')) << 20
    if limit <= 0:
        raise ValueError('Open-shell ring workspace must be positive')
    stats = dict(workspace_bytes=limit, largest_tile_bytes=0, domains=0, fallback_domains=0,
                 waves=0, forward_seconds=0., reverse_seconds=0., shards=[
                     dict(device=d, cost=0, forward_tiles=0, reverse_tiles=0,
                          forward_rows=0, reverse_rows=0) for d in devices or (None,)])
    by_pair = defaultdict(list)
    for (p, q), group in rings.items():
        if p != q:
            by_pair[p].append((q, group))
    tiles = []
    for p, groups in by_pair.items():
        tiles.extend(_tiles(state, p, groups, limit))
    # Pair heavy tiles with similarly expensive ones and alternate the
    # order of full waves to reduce the imbalance between devices.
    tiles.sort(key=lambda t: -t.cost)
    count = len(stats['shards'])
    for i in range(0, len(tiles), count):
        wave = tiles[i:i+count]
        if (i//count) % 2 and len(wave) == count:
            wave.reverse()
        for shard, tile in zip(stats['shards'], wave):
            stats['largest_tile_bytes'] = max(stats['largest_tile_bytes'], tile.estimate)
            shard['cost'] += tile.cost
            stats['domains'] += len(tile.groups)
            for q, _ in tile.groups:
                rings.pop((tile.p, q))
        _wave(state, wave, devices, stats)
        stats['waves'] += 1
    stats['fallback_domains'] = sum(p != q for p, q in rings)
    return stats
