"""Projections and their adjoints in local open-shell virtual spaces."""

from collections import defaultdict
import time

import numpy as np

from . import reverse as ad


def spin_overlap(state, p, q):
    """One graph record for both spins, with a sparse PAO metric derivative."""
    key = np.ix_(state.pao[p], state.pao[q])
    inputs = (state.orb.S_pao, state.Xa[p], state.Xa[q], state.Xb[p], state.Xb[q])
    metric, a, c, b, d = map(ad.primal, inputs)
    m = metric[key]
    l, r = m.shape
    lp, rq = a.shape[1], c.shape[1]
    # The SOMO metric is the identity in the global label space.
    if state.somo_domains is not None:
        _, i, j = np.intersect1d(state._somos(p), state._somos(q),
                                  assume_unique=True, return_indices=True)
        i, j = i+l, j+r
    else:
        i, j = slice(l, None), slice(r, None)
    result = np.zeros((lp+b.shape[1], rq+d.shape[1]))
    result[:lp, :rq] = a.T @ m @ c
    result[lp:, rq:] = b[:l].T @ m @ d[:r] + b[i].T @ d[j]

    def reverse(seed):
        u, v = seed[:lp, :rq], seed[lp:, rq:]
        au, bv = a @ u, b[:l] @ v
        dm = au @ c.T + bv @ d[:r].T
        db, dd = np.zeros_like(b), np.zeros_like(d)
        db[:l], dd[:r] = m @ (d[:r] @ v.T), m.T @ bv
        db[i], dd[j] = d[j] @ v.T, b[i] @ v
        return (ad.IndexedCotangent(metric.shape, key, dm), m @ (c @ u.T), m.T @ au, db, dd)

    return ad.operation(result, inputs, reverse, owns_cotangents=True)


def _step(s, x):
    """Transform the first index and rotate it to the end."""
    b, m, n = s.shape
    y = s @ x.reshape(b, n, -1)
    return y.reshape(b, m, *x.shape[2:]).transpose(0, 2, 3, 1)


def _project(s, t):
    return _step(s, _step(s, _step(s, t)))


def _link_bars(s, t, z):
    """Derivatives of <z, S^⊗3 t> with respect to S and an overall factor.

    Keep the three axis contributions independent. Neither t nor z needs
    permutation symmetry. The last product also gives the scalar pairing.
    """
    b, m, n = s.shape
    u = _step(s, t)
    v = _step(s, u)
    st = s.swapaxes(1, 2)
    ds = 0.
    for x in (v, u, t):
        y = z.transpose(0, 3, 1, 2).reshape(b, m, -1)
        ds = ds + y @ x.reshape(b, n, -1).swapaxes(1, 2)
        if x is v:
            df = (ds*s).sum(axis=(1, 2))
        if x is not t:
            z = (st @ y).reshape(b, *x.shape[1:])
    return ds, df


def _tile(rows, device, stats):
    """Sum a tile of directed links by destination, keeping host root checks."""
    keys = list(dict.fromkeys(row[0] for row in rows))
    positions = {k: i for i, k in enumerate(keys)}
    dst = np.array([positions[k] for k, *_ in rows])
    _, s, t, f, sign = zip(*rows)
    inputs = (*s, *t, *f)
    weights = np.asarray(sign)
    w = weights * np.asarray([ad.primal(x) for x in f])
    overlaps = tuple(ad.primal(x) for x in s)
    triples = tuple(ad.primal(x) for x in t)
    b, m = len(rows), overlaps[0].shape[0]
    out = np.zeros((len(keys), m, m, m))
    projected = _project(np.stack(overlaps), np.stack(triples))
    for index, factor, block in zip(dst, w, projected):
        out[index] += factor*block

    def reverse(seed, needed=None):
        # Independent amplitude VJP for the host verification of GMRES.
        # The final source sweep needs S and f, with t fixed at the root.
        ds = dt = df = (None,)*b
        z, a = seed[dst], np.stack(overlaps)
        if needed is None or any(needed[b:2*b]):
            dt = _project(a.swapaxes(1, 2), z)
            dt *= w[:, None, None, None]
        if needed is None or any(needed[:b]) or any(needed[2*b:]):
            start = time.perf_counter()
            x = np.stack(triples)
            if device:
                import cupy as cp
                ds, df = _link_bars(cp.asarray(a), cp.asarray(x), cp.asarray(z))
                ds, df = ds.get(), df.get()
            else:
                ds, df = _link_bars(a, x, z)
            ds *= w[:, None, None]
            df *= weights
            stats['reverse_links'] += b
            stats['reverse_seconds'] += time.perf_counter()-start
        return (*ds, *dt, *df)

    return keys, ad.operation(out, inputs, reverse, reverse)


def triples_residual(state, numeric, masks, limit=64 << 20):
    """Grouped overlap part of the spin-resolved residual on the converged T3."""
    stats = state.diagnostics['triples_links'] = dict(
        backend=state.backend, tiles=0, links=0, reverse_links=0, reverse_seconds=0.,
        estimated_peak_bytes=0, scalar_links=0)
    result = {k: state.W3[k] - state.D3[k]*state.T3[k] for k in masks}
    groups = defaultdict(list)
    fock = {}

    def flush(rows):
        keys, values = _tile(rows, state.backend == 'cupy', stats)
        for i, k in enumerate(keys):
            result[k] += values[i]
        stats['tiles'] += 1
        stats['links'] += len(rows)

    # Bucket integer labels only. Filter on the detached occupied Fock,
    # then connect each surviving matrix entry to the actual orbital graph.
    for k in masks:
        p = state.tp[state._sot_trip[k]]
        for other, (sign, l, i) in numeric._triples_links(k, masks, indexed=True):
            if state.so[l][1] != state.so[i][1]:
                continue
            q = state.tp[state._sot_trip[other]]
            groups[state.nv(p), state.nv(q)].append((k, other, p, q, l, i, -sign))
    for (m, n), entries in groups.items():
        per_link = 8*(14*max(n, m)**3 + 6*m*n + 8)
        count = min(256, limit//per_link)
        rows = []
        for k, other, p, q, l, i, sign in entries:
            if (l, i) not in fock:
                fock[l, i] = state._fock_oo(l, i)
            s, t, f = state.S(p, q), state.T3[other], fock[l, i]
            if not count:
                result[k] += sign*f*ad.einsum('aA,bB,cC,ABC->abc', s, s, s, t)
                stats['scalar_links'] += 1
                continue
            rows.append((k, s, t, f, sign))
            stats['estimated_peak_bytes'] = max(stats['estimated_peak_bytes'], per_link*len(rows))
            if len(rows) == count:
                flush(rows)
                rows = []
        if rows:
            flush(rows)
    return ad.concatenate([result[k][mask] for k, mask in masks.items()])
