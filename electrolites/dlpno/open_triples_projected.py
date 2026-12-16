"""Distribute whole TNO domains and form TNO–PNO overlaps on their GPU.

Every tile uses only the PAO/SOMO labels participating in its local domains.
The host graph sees coefficient blocks, one PAO metric selection and the
original amplitude, energy, Fock and fitted RI inputs. It never stores the
individual overlap matrices or a dense global overlap derivative per tile.
"""
from math import prod
import numpy as np

from .open_source_devices import source_wave
from .open_triples_sources import _dimensions, _estimate, _pack, _source_tile, _work


class _Basis:
    """Embed rectangular spin spaces in the union of the tile's labels."""

    def __init__(self, state, spaces, rank):
        self.spaces = spaces
        self.pao = np.unique(np.concatenate([state.pao[p] for p in spaces])).astype(np.intp)
        self.somo = np.unique(np.concatenate([state._somos(p) for p in spaces])).astype(np.intp)
        self.maps = []
        for p in spaces:
            u = np.searchsorted(self.pao, state.pao[p])
            s = len(self.pao)+np.searchsorted(self.somo, state._somos(p))
            self.maps.append((u, np.concatenate((u, s)), state.nva(p), state.nv(p)))
        self.width = len(self.pao)+len(self.somo)
        self.shape = (len(spaces)*rank, self.width)
        self.beta = np.arange(rank)[None, :] >= np.asarray([t[2] for t in self.maps])[:, None]

    def operands(self, state):
        return [x for p in self.spaces for x in (state.Xa[p], state.Xb[p])]

    def embed(self, dest, values):
        rows = dest.reshape(len(self.spaces), -1, self.width)
        for i, (u, v, cut, n) in enumerate(self.maps):
            np.add.at(rows[i, :cut].T, u, values[2*i])
            np.add.at(rows[i, cut:n].T, v, values[2*i+1])

    def extract(self, buf):
        rows = buf.reshape(len(self.spaces), -1, self.width)
        for i, (u, v, cut, n) in enumerate(self.maps):
            yield rows[i, :cut].T[u]
            yield rows[i, cut:n].T[v]


class ProjectedTile:
    """Compute the overlap, W/V contractions and their joint pullback."""

    def __init__(self, state, batch, save):
        self.save = save
        self.dims = _dimensions(batch)
        g, b, n, a, m, _, p = self.dims
        self.rows = b
        self.size = b*(1+3*n**3) if save else b
        # Preserve ordered T2 values. Only the virtual spaces of ij and
        # ji are aliases. Missing pairs have neither a slot nor a bar.
        pairs = {}
        links = {'s': [], 'ss': []}
        for row, domain in enumerate(batch):
            for local, i in enumerate(domain.active):
                label = row*a+local
                for j, other in enumerate(domain.occ):
                    pair = state._sp((i, other))
                    if pair < 0:
                        continue
                    pair = min(pair, state.pl.ji[pair])
                    col = pairs.setdefault(pair, len(pairs))
                    if i == other:
                        links['ss'].append((label, row, col))
                    else:
                        links['s'].append((label*m+j, row, col))
        self.links = {key: np.asarray(v, dtype=np.int64).reshape(-1, 3) for key, v in links.items()}
        self.left = _Basis(state, [d.q for d in batch], n)
        self.right = _Basis(state, list(pairs), p)
        self.metric_shape = (self.left.width, self.right.width)
        self.identity = np.intersect1d(self.left.somo, self.right.somo, return_indices=True)[1:]
        self.matrix = (g*n, len(pairs)*p)
        self.overlaps = len({(i, j) for rows in links.values() for _, i, j in rows})
        self.shapes = dict(metric=self.metric_shape, left=self.left.shape, right=self.right.shape)
        # The original estimate already accounts for s, ss, their adjoints
        # and the contractions. Bound the additional dense local panels.
        self.estimate = _estimate(batch)+8*(5*sum(map(prod, self.shapes.values())) +
                                           6*prod(self.matrix)+3*g*n*self.right.width)

    def operands(self, state, batch):
        shapes, inputs, self.slots, self.labels = _pack(state, batch, project=True)
        self.cut = len(inputs)
        self.sizes = {k: shapes.pop(k) for k in ('s', 'ss')}
        self.shapes.update(shapes)
        self.offsets = np.cumsum([0]+[prod(s) for s in self.shapes.values()])
        inputs.append(state.orb.S_pao[np.ix_(self.left.pao, self.right.pao)])
        inputs.extend(self.left.operands(state))
        inputs.extend(self.right.operands(state))
        return inputs

    def views(self, buf):
        return {k: buf[lo:hi].reshape(shape) for (k, shape), lo, hi in
                zip(self.shapes.items(), self.offsets, self.offsets[1:])}

    def pack(self, values):
        buf = np.zeros(self.offsets[-1])
        fields = self.views(buf)
        for (name, slot), x in zip(self.slots, values):
            fields[name][slot] = x
        u, v = len(self.left.pao), len(self.right.pao)
        fields['metric'][:u, :v] = values[self.cut]
        i, j = self.identity
        fields['metric'][u+i, v+j] = 1.
        start = self.cut+1
        self.left.embed(fields['left'], values[start:])
        self.right.embed(fields['right'], values[start+2*len(self.left.spaces):])
        return buf

    def unpack(self, buf, values):
        bars = self.views(buf)
        for name, slot in self.slots:
            yield bars[name][slot]
        yield bars['metric'][:len(self.left.pao), :len(self.right.pao)]
        yield from self.left.extract(bars['left'])
        yield from self.right.extract(bars['right'])

    def evaluate(self, xp, data, seed=None):
        fields = self.views(data)
        x, y, metric = (fields.pop(k) for k in ('left', 'right', 'metric'))
        g, _, n, _, _, _, p = self.dims
        h = len(self.right.spaces)

        def blocks(t):
            return t.reshape(g, n, h, p).swapaxes(1, 2)

        # The SOMO block of the metric is a fixed identity on common
        # labels. Reject opposite spin combinations in both directions.
        allowed = (xp.asarray(self.left.beta).ravel()[:, None] ==
                   xp.asarray(self.right.beta).ravel()[None, :])
        left = x @ metric
        overlap = blocks((left @ y.T)*allowed)
        indices = {k: xp.asarray(ix).T for k, ix in self.links.items()}
        for key, (dst, i, j) in indices.items():
            target = fields[key] = xp.zeros(self.sizes[key])
            target.reshape(-1, n, p)[dst] = overlap[i, j]
        result = _work(xp, self.dims, fields, self.labels, self.save, seed)
        if seed is None:
            return result
        # Several spin ordered amplitude rows can share one overlap.
        total = xp.zeros(self.matrix)
        for key, (dst, i, j) in indices.items():
            xp.add.at(blocks(total), (i, j), result.pop(key).reshape(-1, n, p)[dst])
        total *= allowed
        dleft = total @ y
        result.update(metric=x.T @ dleft, left=dleft @ metric.T, right=total.T @ left)
        return xp.concatenate([result[key].ravel() for key in self.shapes])


def _partition(state, batch, save, limit):
    if _estimate(batch) > limit:
        yield batch, None
        return
    tile = ProjectedTile(state, batch, save)
    if tile.estimate <= limit:
        yield batch, tile
    elif len(batch) > 1:
        mid = len(batch)//2
        yield from _partition(state, batch[:mid], save, limit)
        yield from _partition(state, batch[mid:], save, limit)
    else:
        yield batch, None


def projected_sources(state, batches, save, limit, stats, devices):
    """One bounded tile per device, preserving the input order and masks."""
    if 'shards' not in stats:
        stats.update(shards=[dict(device=d, forward_rows=0, reverse_rows=0,
                                  forward_tiles=0, reverse_tiles=0, overlaps=0)
                             for d in devices or (None,)], waves=0, unprojected_tiles=0)

    def flush(entries):
        tiles = [t for _, t in entries]
        operands = [tile.operands(state, batch) for batch, tile in entries]
        for shard, tile in zip(stats['shards'], tiles):
            stats['spin_triples'] += tile.rows
            stats['tiles'] += 1
            stats['estimated_peak_tile_bytes'] = max(stats['estimated_peak_tile_bytes'], tile.estimate)
            shard['overlaps'] += tile.overlaps
        stats['waves'] += 1
        # Keep the prescreen disconnected. Only a discarded spatial
        # triplet can seed a reverse pass through its energy-only tile.
        separate = getattr(state, '_prescreen', False) and getattr(state, '_share_tno', False)
        outputs = source_wave(tiles, operands, devices, stats, separate=separate)
        start = 0
        for i, (batch, tile) in enumerate(entries):
            if separate:
                out = outputs[i]
            elif len(entries) == 1:
                out = outputs
            else:
                out = outputs[start:start+tile.size]
            yield batch, out
            start += tile.size

    queue = []
    for batch in batches:
        for group, tile in _partition(state, batch, save, limit):
            if tile is None:
                if queue:
                    yield from flush(queue)
                    queue = []
                if _estimate(group) > limit:
                    yield group, None
                else:
                    stats['unprojected_tiles'] += 1
                    yield group, _source_tile(state, group, save, stats)
                continue
            queue.append((group, tile))
            if len(queue) == len(stats['shards']):
                yield from flush(queue)
                queue = []
    if queue:
        yield from flush(queue)
