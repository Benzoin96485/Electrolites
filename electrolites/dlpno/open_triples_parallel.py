"""Disjoint virtual-spin sectors for the open-shell iterative triples equations.

Replacing an occupied orbital does not permute the three virtual axes.
A spin-diagonal overlap therefore connects only identical ordered virtual
spin sectors. Pack each sector on a single device, including its transpose.
The host residual and its amplitude VJP remain independent of the packing.
"""
from dataclasses import dataclass
from itertools import product
import os

import numpy as np


def triples_devices():
    raw = os.environ.get('DLPNO_OPEN_TRIPLES_DEVICES', '').strip()
    if not raw:
        return ()
    import cupy as cp
    devices = tuple(int(s) for s in raw.split(','))
    if (min(devices) < 0 or max(devices) >= cp.cuda.runtime.getDeviceCount()
            or len(devices) != len(set(devices))):
        raise ValueError('DLPNO_OPEN_TRIPLES_DEVICES requires distinct visible CUDA devices')
    return devices


@dataclass
class SpinShard:
    device: int
    sectors: tuple
    cost: int
    indices: np.ndarray
    blocks: np.ndarray
    matrices: np.ndarray
    slices: list
    edges: np.ndarray


def _edge_cost(left, right):
    a, b, c = left
    x, y, z = right
    return a*y*z*x + a*b*z*y + a*b*c*z


class SpinTriples:
    """Pack only allowed T3 coordinates, retaining their original mask order."""

    def __init__(self, state, masks, diagonal, devices):
        self.diagonal = diagonal
        self.masks = tuple(masks.values())
        self.devices = devices
        positions = {k: i for i, k in enumerate(masks)}
        self.rows, self.fock = [], {}
        domains = {k: state.tp[state._sot_trip[k]] for k in masks}
        ranks = {p: (state.nva(p), state.nvb(p)) for p in set(domains.values())}
        slots, costs, links = {}, {}, {}
        offset = 0
        for key, mask in masks.items():
            ra, rb = ranks[domains[key]]
            n = ra+rb
            # Only a complete Cartesian product can be addressed as a dense
            # block. A changed mask must never silently drop coordinates.
            if mask.shape != (n, n, n):
                raise ValueError('T3 mask disagrees with local alpha and beta ranks')
            selected = np.full(mask.shape, -1, dtype=np.int64)
            count = int(mask.sum())
            selected[mask] = np.arange(offset, offset+count)
            offset += count
            cuts = (slice(0, ra), slice(ra, n))
            for spins in product((0, 1), repeat=3):
                block = selected[tuple(cuts[s] for s in spins)]
                if not block.size or (block < 0).all():
                    continue
                if (block < 0).any() or sum(spins) != sum(state.so[i][1] for i in key):
                    raise ValueError('T3 mask is not a union of allowed virtual spin sectors')
                slots.setdefault(spins, {})[key] = block
                costs[spins] = costs.get(spins, 0)+block.size
                links.setdefault(spins, [])
        if offset != len(diagonal):
            raise ValueError('T3 diagonal and mask sizes disagree')
        for key, p in domains.items():
            for other, (sign, l, i) in state._triples_links(key, masks, indexed=True):
                if state.so[l][1] != state.so[i][1]:
                    continue
                q = domains[other]
                self.rows.append((key, other, p, q, l, i, -sign))
                fi = self.fock.setdefault((l, i), len(self.fock))
                for spins, blocks in slots.items():
                    if key in blocks and other in blocks:
                        links[spins].append((key, other, p, q, fi, -sign))
                        left, right = blocks[key].shape, blocks[other].shape
                        costs[spins] += _edge_cost(left, right)+_edge_cost(right, left)
        self.factors = np.array([state._fock_oo(l, i) for l, i in self.fock], dtype=float)
        assignments = [[] for _ in devices]
        loads = [0]*len(devices)
        for spins in sorted(costs, key=lambda s: (-costs[s], s)):
            j = min(range(len(devices)), key=loads.__getitem__)
            assignments[j].append(spins)
            loads[j] += costs[spins]
        self.shards = []
        for device, sectors, cost in zip(devices, assignments, loads):
            if not sectors:
                continue
            indices, edges, slices, matrices, rows = [], [], [], [], []
            lookup = {}
            base = end = 0
            for spins in sectors:
                starts = {}
                for key, block in slots[spins].items():
                    starts[key] = base
                    rows.append((base, base+block.size, positions[key]))
                    base += block.size
                    indices.append(block.ravel())
                for dst, src, p, q, fi, sign in links[spins]:
                    mat = []
                    for spin in spins:
                        label = (p, q, spin)
                        if label not in lookup:
                            ix = state._vslice(p, spin), state._vslice(q, spin)
                            s = state.S(p, q)[ix]
                            lookup[label] = end
                            matrices.append(s.ravel())
                            slices.append(((p, q), ix, slice(end, end+s.size), s.shape))
                            end += s.size
                        mat.append(lookup[label])
                    edges.append((starts[dst], starts[src], *mat, *slots[spins][dst].shape,
                                  *slots[spins][src].shape, fi, sign))
            self.shards.append(SpinShard(
                device, tuple(sectors), cost, np.concatenate(indices), np.asarray(rows, dtype=np.int64),
                np.concatenate(matrices) if matrices else np.empty(0), slices,
                np.asarray(edges, dtype=np.int64).reshape(-1, 13)))

    def build(self, xp, *, forward=False):
        from .open_triples_parallel_gpu import SpinAction
        return SpinAction(self, forward)

    def solve_triples(self, state, masks, xp):
        action = self.build(xp, forward=True)
        try:
            return action.forward(state, masks), action.statistics
        finally:
            action.close()

    def source_bars(self, amplitudes, blocks, pairs, fock, matrices, stats):
        from .open_triples_parallel_gpu import source_bars
        t, z = [np.concatenate([x[m] for x, m in zip(xs, self.masks)])
                for xs in (amplitudes, blocks)]
        ds = [np.zeros_like(x) for x in matrices]
        df = np.zeros(len(fock))
        for shard, sbar, fbar in source_bars(self, t, z, stats):
            for pq, ix, sl, shape in shard.slices:
                ds[pairs[pq]][ix] += sbar[sl].reshape(shape)
            for li, pos in self.fock.items():
                df[fock[li]] += fbar[pos]
        return ds, df
