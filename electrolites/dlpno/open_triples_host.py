"""Independent FP64 T3 link check in original host tensor order.

Keep one output cube per spin triple. A worker owns a complete set of
destinations, so repeated incoming links are summed in their original
order even when the transposed product has a different destination.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
import time

import numpy as np


def _contract(rows, weights, matrices, tensors, output):
    for r in range(len(rows)):
        src, dst, mat, ma, mb, na, nb, beta = rows[r]
        m, n = ma+mb, na+nb
        s = matrices[mat:mat+m*n].reshape(m, n)
        x = tensors[src:src+n**3].reshape(n, n, n)
        y = output[dst:dst+m**3].reshape(m, m, m)
        aa = np.ascontiguousarray(s[:ma, :na])
        bb = np.ascontiguousarray(s[ma:, na:])
        for bits in range(8):
            sa, sb, sc = (bits >> 2) & 1, (bits >> 1) & 1, bits & 1
            if sa+sb+sc != beta:
                continue
            a, b, c = bb if sa else aa, bb if sb else aa, bb if sc else aa
            i, l = a.shape
            j, h = b.shape
            k, g = c.shape
            if min(i, j, k, l, h, g) == 0:
                continue
            u, v, w = na*sa, na*sb, na*sc
            block = np.ascontiguousarray(x[u:u+l, v:v+h, w:w+g]).reshape(l, h*g)
            left = (a @ block).reshape(i, h, g)
            middle = np.ascontiguousarray(left.transpose(1, 0, 2)).reshape(h, i*g)
            value = ((b @ middle).reshape(j*i, g) @ c.T).reshape(j, i, k)
            for ia in range(i):
                for ib in range(j):
                    for ic in range(k):
                        y[ma*sa+ia, ma*sb+ib, ma*sc+ic] += weights[r]*value[ib, ia, ic]


@lru_cache(maxsize=1)
def _compiled():
    try:
        from numba import njit
    except ImportError:
        return None
    return njit(nogil=True, cache=True)(_contract)


def host_check(state, keys, tiles, amplitudes, matrices, factors, stats):
    """Build host offsets from physical domains, independently of GPU shards."""
    if os.environ.get('DLPNO_OPEN_TRIPLES_HOST_CHECK', '1') != '1' or _compiled() is None:
        return None
    workers = 1+getattr(getattr(state, '_source_window', None), 'workers', 0)
    ranks = []
    for key, t in zip(keys, amplitudes):
        p = state.tp[state._sot_trip[key]]
        a, b = state.nva(p), state.nvb(p)
        if t.shape != (a+b,)*3:
            raise ValueError('T3 host block does not match its orbital ranks')
        ranks.append((a, b))
    beta = [sum(state.so[i][1] for i in key) for key in keys]
    offsets = np.cumsum([0]+[x.size for x in amplitudes])
    starts = np.cumsum([0]+[x.size for x in matrices])
    links, weights = [], []
    for tile in tiles:
        for dst, src, si, fi, sign in tile:
            if matrices[si].shape != (sum(ranks[dst]), sum(ranks[src])) or beta[dst] != beta[src]:
                raise ValueError('Invalid host T3 link')
            links.append((offsets[src], offsets[dst], starts[si], *ranks[dst], *ranks[src], beta[dst]))
            weights.append(sign*factors[fi])
    rows = np.asarray(links, dtype=np.int64)
    weight = np.asarray(weights, dtype=float)
    stats['host_workers'] = workers

    def apply(blocks, transpose):
        start = time.perf_counter()
        # All ranks are local. Pack the primal only for this check, without
        # retaining a second copy of T3 until the adjoint verification.
        s = np.concatenate([(x.T if transpose else x).ravel() for x in matrices])
        t = np.concatenate([x.ravel() for x in blocks])
        out = np.zeros_like(t)
        active = rows[:, [1, 0, 2, 5, 6, 3, 4, 7]].copy() if transpose else rows
        _, targets = np.unique(active[:, 1], return_inverse=True)
        assignment = targets % workers

        def run(owner):
            use = assignment == owner
            _compiled()(active[use], weight[use], s, t, out)

        if workers == 1:
            run(0)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(run, range(workers)))
        stats['host_transpose_seconds' if transpose else 'host_forward_seconds'] = time.perf_counter()-start
        return [out[lo:hi].reshape(x.shape) for lo, hi, x in zip(offsets, offsets[1:], blocks)]

    return apply
