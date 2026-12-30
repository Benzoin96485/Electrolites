"""Batch the amplitude-independent DF products of a high-spin CCSD residual.

A tile computes A.T @ B over an auxiliary index. The same address table
drives both pullbacks. Equal input records share storage and receive the
sum of their cotangents. Only one tile of scratch is resident on the GPU.
"""

from collections import defaultdict
import os

import numpy as np

from . import reverse as ad


def _device_product(x, table, output_size, seed=None):
    """Variable-size Q reductions and their adjoints via the closed-shell kernel."""
    import cupy as cp
    from .vbatch import _kern

    kernel = _kern('vgemm')
    inputs = cp.asarray(x)
    reverse = seed is not None
    if reverse:
        bars = cp.zeros_like(inputs)
        outputs = cp.asarray(seed)
    else:
        outputs = cp.empty(output_size, dtype=cp.float64)

    def launch(a, b, c, offsets, dims, ta, tb):
        pointers = np.array([v.data.ptr for v in (a, b, c)], dtype=np.int64) + 8*offsets
        # Avoid a grid set by the largest local rank in a heterogeneous batch.
        tiles = (dims[:, :2]+31)//32
        groups = defaultdict(list)
        for i, shape in enumerate(map(tuple, tiles)):
            groups[shape].append(i)
        for (tm, tn), selected in groups.items():
            ptr = pointers[selected]
            args = tuple(cp.asarray(np.ascontiguousarray(col)) for col in ptr.T)
            args += (cp.asarray(dims[selected], dtype=cp.int32), cp.ones(len(selected)),
                     np.int32(tn), np.int32(ta), np.int32(tb), np.int32(reverse))
            kernel((len(selected), int(tm*tn)), (16, 16), args)

    # Table rows contain flat offsets followed by (Q,m,n). All arrays
    # have C layout, including each local block within a packed buffer.
    if reverse:
        # dA = B dY.T and dB = A dY. Different pairs may share A or B.
        launch(inputs, outputs, bars, table[:, [1, 2, 0]], table[:, [3, 4, 5, 5, 5, 4]], 0, 1)
        launch(inputs, outputs, bars, table[:, [0, 2, 1]], table[:, [3, 5, 4, 4, 5, 5]], 0, 0)
        return bars.get()
    launch(inputs, inputs, outputs, table[:, :3], table[:, [4, 5, 3, 4, 5, 5]], 1, 0)
    return outputs.get()


def _tile(inputs, tasks, output_size, device, stats):
    table = np.asarray(tasks, dtype=np.int64)
    values = [ad.primal(x) for x in inputs]
    bounds = np.cumsum([0]+[a.size for a in values])

    def evaluate(seed=None):
        packed = np.concatenate([a.ravel() for a in values])
        if device:
            return _device_product(packed, table, output_size, seed)
        y = np.empty(output_size) if seed is None else seed
        if seed is not None:
            bars = np.zeros_like(packed)
        for a, b, c, q, m, n in tasks:
            left = packed[a:a+q*m].reshape(q, m)
            right = packed[b:b+q*n].reshape(q, n)
            out = y[c:c+m*n].reshape(m, n)
            if seed is None:
                out[:] = left.T @ right
            else:
                bars[a:a+q*m].reshape(q, m)[:] += right @ out.T
                bars[b:b+q*n].reshape(q, n)[:] += left @ out
        return y if seed is None else bars

    def reverse(seed):
        result = evaluate(seed)
        stats['reverse_products'] += 2*len(tasks)
        return tuple(result[lo:hi].reshape(a.shape)
                     for lo, hi, a in zip(bounds, bounds[1:], values))

    stats['tiles'] += 1
    stats['products'] += len(tasks)
    stats['largest_tile_bytes'] = max(stats['largest_tile_bytes'],
                                       int(8*(2*bounds[-1]+output_size)))
    return ad.operation(evaluate(), inputs, reverse)


def _matrix_view(tile, offset, m, n):
    """Extract one product without tracing a flat slice and a reshape."""
    key = slice(offset, offset+m*n)
    shape = tile.shape
    value = tile.v[key].reshape(m, n)
    return ad.operation(value, [tile],
                        lambda z: (ad.IndexedCotangent(shape, key, z.reshape(-1)),))


def _ring_difference(exchange, direct, row):
    shape = direct.shape
    value = exchange.v - direct.v[row].reshape(exchange.shape)

    def reverse(z):
        return z, ad.IndexedCotangent(shape, row, -z.reshape(-1))

    return ad.operation(value, [exchange, direct], reverse)


def products(requests, device, stats, limit=64 << 20):
    """Return keyed 2D blocks, splitting at the estimated reverse workspace."""
    result = {}
    offsets, inputs, tasks, keys = {}, [], [], []
    size = output_size = 0

    def flush():
        out = _tile(inputs, tasks, output_size, device, stats)
        for key, (_, _, start, _, m, n) in zip(keys, tasks):
            result[key] = _matrix_view(out, start, m, n)

    for key, a, b in requests:
        q, m = a.shape
        n = b.shape[1]
        if b.shape[0] != q or not min(q, m, n) or a.dtype != np.float64 or b.dtype != np.float64:
            raise ValueError('Expected nonempty FP64 matrices with a common auxiliary dimension')
        extra = sum(x.size for x in (a, b) if x._record not in offsets)
        if tasks and 8*(2*(size+extra)+output_size+m*n) > limit:
            flush()
            offsets, inputs, tasks, keys = {}, [], [], []
            size = output_size = 0
        for x in (a, b):
            if x._record not in offsets:
                offsets[x._record] = size
                inputs.append(x)
                size += x.size
        tasks.append((offsets[a._record], offsets[b._record], output_size, q, m, n))
        keys.append(key)
        output_size += m*n
    if tasks:
        flush()
    return result


def refinement_inputs(state, g):
    """Borrow only amplitude-independent values for a numerical CCSD retry.

    The host iteration reads B, f, Bov and the precomputed exchange, ring
    and external blocks. It owns its mutable dictionaries and all amplitudes.
    The tracked values stay alive for the subsequent source pullback.
    """
    def numeric(mapping):
        return {k: ad.primal(v) for k, v in mapping.items()}

    blocks = {}
    for d in state.cc:
        if id(d) not in blocks:
            blocks[id(d)] = {k: numeric(v) if isinstance(v, dict) else ad.primal(v)
                             for k, v in d.items()}
    return ([blocks[id(d)] for d in state.cc], state.pairs_for_lmo,
            numeric(state._np), numeric(g))


def prepare(state, *, external=False, numeric=False):
    """Build only the pair, ladder and ring blocks used by the spin equations."""
    pl = state.pl
    rank_key = 'DLPNO_OPEN_CCSD_EXTERNAL_MAX_RANK'
    max_rank = int(os.environ.get(rank_key, '64')) if external else 0
    if max_rank < 0:
        raise ValueError(f'{rank_key} must be nonnegative')
    compact = os.environ.get('DLPNO_OPEN_COMPACT_RING', '1') == '1'
    projection = getattr(state, '_fitted', None)
    reduce_ring = (not numeric and compact and projection is not None and projection.compact
                   and projection.min_elements is None
                   and os.environ.get('DLPNO_OPEN_RING_REDUCE', '0') == '1')
    fitted = None
    if numeric and compact:
        from .open_fitted import FittedBlocks
        fitted = FittedBlocks(state.diagnostics, reuse_spatial=True)
    canonical = np.minimum(np.arange(len(pl)), pl.ji)
    rings = defaultdict(lambda: defaultdict(list))
    for i, j in state.sop:
        if i > j:
            continue
        p = state._sp((i, j))
        if not state.strong[p]:
            continue
        for u, v in ((i, j), (j, i)):
            for k in state.cc[p]['occ']:
                if k != u:
                    q = state._sp((u, k))
                    rings[canonical[p], canonical[q]][k, v].append((p, k, v, q))

    exchange, external_rows, reduced = {}, {}, {}
    def requests():
        columns = {}
        def column(p, k):
            if (p, k) not in columns:
                d = state.cc[p]
                columns[p, k] = d['Bov'][:, d['pos'][k]]
            return columns[p, k]

        for p in range(len(pl)):
            if p != canonical[p]:
                continue
            d = state.cc[p]
            d['exchange'] = {}
            for k in d['occ']:
                for l in d['occ']:
                    if k >= l:
                        continue
                    kl = state._sp((k, l))
                    if kl < 0 or (not state.strong[p] and canonical[kl] != p):
                        continue
                    exchange[p, k, l] = d
                    yield (p, k, l), column(p, k), column(p, l)
            if external:
                # C_ac,Kd = (ac|Kd) is shared by singles and the ring.
                # Keep the DF form when compression would increase memory
                # or when a cubic block would exceed the local tile budget.
                x, y = pl.pairs[p]
                occ = [k for k in d['occ'] if state.so[k][0] in (x, y)]
                q, o, v = d['B'].shape[0], d['o'], state.nv(p)
                if v*len(occ) > q or v > max_rank or 8*len(occ)*v**3 > (16 << 20):
                    stats['external_fallbacks'] += 1
                    continue
                external_rows[p] = occ
                pos = [d['pos'][k] for k in occ]
                yield ('external', p), d['B'][:, o:, o:].reshape(q, v*v), (
                    d['B'][:, pos, o:].reshape(q, len(occ)*v))

        for (p, q), group in rings.items():
            d = state.cc[p]
            labels = sorted({k for k, _ in group})
            pk, pj = np.array([(d['pos'][k], d['pos'][j]) for k, j in group]).T
            weights = d['B'][:, pk, pj]
            # Only a few occupied pairs usually share the same mixed space.
            # Self blocks already exist and are also used by the residual.
            early = reduce_ring and p != q and len(group) < len(weights)
            if compact and p != q:
                if fitted is None:
                    ov = state._B_ov(p, labels, q)
                    if early:
                        out = projection.vv(state, p, p, q, weights=weights)
                        reduced[p, q] = out.reshape(len(group), -1)
                        stats['reduced_domains'] += 1
                        stats['omitted_vv_elements'] += (len(weights)-len(group))*state.nv(p)*state.nv(q)
                    else:
                        vv = state._B_vv(p, p, q)
                else:
                    ov = ad.primal(fitted.ov(state, p, labels, q))
                    vv = ad.primal(fitted.vv(state, p, p, q))
                locations = {k: i for i, k in enumerate(labels)}
                stats['omitted_occupied_columns'] += len(d['occ'])-len(labels)
            else:
                ov, vv = state._mixed(p, q)
                locations = d['pos']
            if not early:
                yield (p, q), weights, vv.reshape(vv.shape[0], -1)
            other = {k: ov[:, locations[k]] for k in labels}
            for k, j in group:
                yield (p, q, k, j), column(p, j), other[k]

    stats = state.diagnostics['ccsd_sources'] = dict(
        backend='numpy' if numeric else state.backend, tiles=0, products=0, reverse_products=0,
        omitted_occupied_columns=0,
        largest_tile_bytes=0, mixed_domains=len(rings), external_fallbacks=0, external_max_rank=max_rank,
        external_bytes=0, external_blocks=0, reduced_domains=0, omitted_vv_elements=0)
    if numeric:
        blocks = {key: a.T @ b for key, a, b in requests()}
        stats['products'] = len(blocks)
    else:
        if state.backend == 'cupy' and os.environ.get('DLPNO_OPEN_RING_DEVICES', '').strip():
            from .open_ring_parallel import mixed_rings, ring_devices
            stats['mixed_ring'] = mixed_rings(state, rings, ring_devices())
        blocks = products(requests(), state.backend == 'cupy', stats)
        blocks.update(reduced)
    for p, occ in external_rows.items():
        v = state.nv(p)
        c = blocks['external', p].reshape(v, v, len(occ), v)
        stats['external_bytes'] += ad.primal(c).nbytes
        stats['external_blocks'] += len(occ)
        state.cc[p]['external'] = {k: c[:, :, row] for row, k in enumerate(occ)}
    for key, d in exchange.items():
        _, k, l = key
        d['exchange'][k, l] = blocks[key]
        d['exchange'][l, k] = blocks[key].T
    for (p, q), group in rings.items():
        for r, ((k, j), keys) in enumerate(group.items()):
            term = blocks[p, q, k, j]
            integral = (term - blocks[p, q][r].reshape(term.shape) if numeric else
                        _ring_difference(term, blocks[p, q], r))
            for key in keys:
                state._np[key] = integral
    g = {}
    for i, j in state.sop:
        if i < j:
            d = state.cc[state._sp((i, j))]
            g[i, j] = d['exchange'][i, j] - d['exchange'][j, i]
            g[j, i] = -g[i, j]
    return g
