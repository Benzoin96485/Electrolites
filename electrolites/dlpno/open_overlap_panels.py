"""Local panels of directed overlaps for the iterative spin triples residual.

Each pair appears once after reducing occupied links. Opposite directions
may have unrelated seeds, so the pullback keeps them independent even
when the PAO metric is symmetric.
"""
from collections import defaultdict
from math import prod
import os

import numpy as np

from . import reverse as ad
from .open_source_devices import source_wave
from .open_triples_projected import _Basis


class _Panel:
    def __init__(self, state, pairs):
        self.pairs = pairs
        self.rows = len(pairs)
        left = list(dict.fromkeys(p for p, _ in pairs))
        right = list(dict.fromkeys(q for _, q in pairs))
        self.m = max(state.nv(p) for p in left)
        self.n = max(state.nv(p) for p in right)
        self.size = self.rows*self.m*self.n
        self.x = _Basis(state, left, self.m)
        self.y = _Basis(state, right, self.n)
        self.metric = self.x.width, self.y.width
        self.ns = prod(self.metric)
        self.end = self.ns+prod(self.x.shape)
        self.input_bytes = 8*(self.end+prod(self.y.shape))
        # Include packed inputs, their bars, the masked product, its seed,
        # projected coefficients, output and gather indices.
        area = self.x.shape[0]*self.y.shape[0]
        self.workspace = 4*self.input_bytes+8*(5*area+3*self.size+
                         4*self.x.shape[0]*self.y.width+2*self.rows)
        i = {p: r for r, p in enumerate(left)}
        j = {q: r for r, q in enumerate(right)}
        self.indices = np.array([(i[p], j[q]) for p, q in pairs], dtype=np.int64)
        self.shapes = [(state.nv(p), state.nv(q)) for p, q in pairs]
        self.common = np.intersect1d(self.x.somo, self.y.somo, return_indices=True)[1:]

    def operands(self, state):
        metric = state.orb.S_pao[np.ix_(self.x.pao, self.y.pao)]
        return [metric, *self.x.operands(state), *self.y.operands(state)]

    def views(self, buf):
        return (buf[:self.ns].reshape(self.metric), buf[self.ns:self.end].reshape(self.x.shape),
                buf[self.end:].reshape(self.y.shape))

    def pack(self, values):
        buf = np.zeros(self.input_bytes//8)
        metric, x, y = self.views(buf)
        u, v = len(self.x.pao), len(self.y.pao)
        metric[:u, :v] = values[0]
        i, j = self.common
        metric[u+i, v+j] = 1.
        self.x.embed(x, values[1:])
        self.y.embed(y, values[1+2*len(self.x.spaces):])
        return buf

    def unpack(self, buf, values):
        metric, x, y = self.views(buf)
        yield metric[:len(self.x.pao), :len(self.y.pao)]
        yield from self.x.extract(x)
        yield from self.y.extract(y)

    def evaluate(self, xp, data, seed=None):
        metric, x, y = self.views(data)
        i, j = xp.asarray(self.indices).T
        mask = xp.asarray(self.x.beta.ravel())[:, None] == xp.asarray(self.y.beta.ravel())
        left = x @ metric

        def blocks(a):
            return a.reshape(len(self.x.spaces), self.m, len(self.y.spaces), self.n).swapaxes(1, 2)

        if seed is None:
            return blocks((left @ y.T)*mask)[i, j].ravel()
        # pairs is a subset of the distinct ordered keys in _spin_links.
        z = xp.zeros(mask.shape)
        blocks(z)[i, j] = seed.reshape(self.rows, self.m, self.n)
        z *= mask
        dl = z @ y
        return xp.concatenate(((x.T @ dl).ravel(), (dl @ metric.T).ravel(), (z.T @ left).ravel()))


def _panels(state, pairs, limit, width):
    spaces = sorted({p for pq in pairs for p in pq})
    index = {p: i//width for i, p in enumerate(spaces)}
    groups = defaultdict(list)
    for p, q in pairs:
        groups[index[p], index[q]].append((p, q))

    def divide(rows):
        panel = _Panel(state, rows)
        if panel.workspace <= limit:
            yield panel
        elif len(rows) == 1:
            yield None
        else:
            middle = len(rows)//2
            yield from divide(rows[:middle])
            yield from divide(rows[middle:])

    for rows in groups.values():
        yield from divide(rows)


def link_overlaps(state, pairs, devices, stats, *, limit=64 << 20, width=32):
    """Return packed graph inputs, ordered dense views and their seed packer."""
    capacity = int(os.environ.get('DLPNO_OPEN_LINK_RESIDENT_MIB', '0')) << 20
    if capacity < 0:
        raise ValueError('DLPNO_OPEN_LINK_RESIDENT_MIB must be nonnegative')
    panels = list(_panels(state, pairs, limit, width))
    if any(p is None for p in panels):
        stats['panel_fallback'] = True
        return None
    shards = [dict(device=d, forward_rows=0, reverse_rows=0, forward_tiles=0, reverse_tiles=0,
                   resident_bytes=0) for d in devices or (None,)]
    info = stats['overlap_panels'] = dict(shards=shards, workspace_bytes=limit,
        resident_limit_bytes=capacity, largest_tile_bytes=max(p.workspace for p in panels),
        forward_seconds=0., reverse_seconds=0., links=len(pairs))
    inputs, slots = [], []
    matrices = [None]*len(pairs)
    for start in range(0, len(panels), len(shards)):
        tiles = panels[start:start+len(shards)]
        keep = bool(devices) and all(s['resident_bytes']+t.input_bytes <= capacity
                                     for s, t in zip(shards, tiles))
        block = source_wave(tiles, [t.operands(state) for t in tiles], devices, info, retain=keep)
        inputs.append(block)
        offset = 0
        for tile, shard in zip(tiles, shards):
            if keep:
                shard['resident_bytes'] += tile.input_bytes
            for key, (m, n) in zip(tile.pairs, tile.shapes):
                stop = offset+tile.m*tile.n
                index = pairs[key]
                matrices[index] = block.v[offset:stop].reshape(tile.m, tile.n)[:m, :n]
                slots.append((len(inputs)-1, offset, stop, tile.m, tile.n, index))
                offset = stop

    sizes = [x.size for x in inputs]

    def pack_bars(bars):
        if bars[0] is None:
            return [None]*len(sizes)
        packed = [np.zeros(n) for n in sizes]
        for pos, lo, hi, m, n, index in slots:
            z = bars[index]
            packed[pos][lo:hi].reshape(m, n)[:z.shape[0], :z.shape[1]] = z
        return packed

    return inputs, matrices, pack_bars
