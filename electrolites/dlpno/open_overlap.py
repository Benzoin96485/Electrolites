"""Projections and their adjoints in local open-shell virtual spaces."""

from collections import defaultdict
from itertools import product
import os
import time

import numpy as np

from . import reverse as ad
from .local_projection import projection_bars
from .open_ri import CartesianBar


def mp2_row(state, key, ix, integral):
    """One selected local MP2 residual row and its complete source VJP.

    ix contains the allowed, unique upper-triangle coordinates of this
    spin pair. Keep ordered neighbor amplitudes as separate operands.
    """
    i, j = key
    p = state._sp(key)
    inputs = [integral, state.T2[key], state.ea[p].fock, state.eb[p].fock,
              state._fdiag(i), state._fdiag(j)]
    g, t, fa, fb, fi, fj = map(ad.primal, inputs)
    e = np.concatenate((np.diag(fa), np.diag(fb)))
    diagonal = e[:, None] + e[None, :] - fi - fj
    value = g + diagonal*t
    terms = []
    for other, q, f in state._mp2_links(i, j):
        row = state.S(p, q), state.T2[other], f
        inputs.extend(row)
        s, u, w = map(ad.primal, row)
        value -= w*(s @ u @ s.T)
        terms.append((s, u, w))

    def reverse(seed, needed):
        z = np.zeros_like(g)
        z[ix] = seed
        bars = [z, diagonal*z if needed[1] else None]
        if any(needed[2:6]):
            h = z*t
            df = -h.sum()
            dv = z @ t.T + z.T @ t
            na = len(fa)
            bars.extend((dv[:na, :na], dv[na:, na:], df, df))
        else:
            bars.extend((None,)*4)
        for off, (s, u, w) in enumerate(terms):
            pos = 6+3*off
            ds, du, dw = projection_bars(s, u, z, *needed[pos:pos+3])
            if ds is not None:
                ds *= -w
            if du is not None:
                du *= -w
            bars.extend((ds, du, -dw if dw is not None else None))
        return bars

    return ad.operation(value[ix], inputs, None, reverse)


def spin_overlap(state, p, q):
    """One graph record for both spins, with a sparse PAO metric derivative."""
    key = np.ix_(state.pao[p], state.pao[q])
    bar_type = (CartesianBar if getattr(getattr(state, 'qia', None), 'compiled', False)
                else ad.IndexedCotangent)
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
        return (bar_type(metric.shape, key, dm), m @ (c @ u.T), m.T @ au, db, dd)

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


def _axis_product(a, b, c, x):
    """Three rectangular GEMMs without moving an axis of a cubic array."""
    y = (a @ x.reshape(a.shape[1], -1)).reshape(a.shape[0], *x.shape[1:])
    return (b @ y) @ c.T


def _spin_links(state, masks, batches, stats, spin_plan=None):
    """Accumulate all occupied replacements into one masked residual.

    For arbitrary tensors, S and Fock derivatives use the unrestricted
    three-axis product. The optional spin plan requires physical masks.
    """
    keys = list(masks)
    positions = {k: i for i, k in enumerate(keys)}
    slots = {}
    sectors = []
    for key in keys:
        q = state.tp[state._sot_trip[key]]
        if q not in slots:
            slots[q] = (state._vslice(q, 0), state._vslice(q, 1))
        sectors.append([bits for bits in product((0, 1), repeat=3)
                        if masks[key][tuple(slots[q][i] for i in bits)].any()])

    # Retain a single reference per input, even when an orbital replacement
    # appears in several tiles. No per-link cubic values survive the sweep.
    pairs, fock, tiles = {}, {}, []
    for rows in batches:
        tile = []
        for k, other, p, q, l, i, sign in rows:
            si = pairs.setdefault((p, q), len(pairs))
            fi = fock.setdefault((l, i), len(fock))
            tile.append((positions[k], positions[other], si, fi, sign))
        tiles.append(tile)
    grouped = None
    if (pairs and spin_plan is not None and getattr(state, '_compact_overlap', False)
            and os.environ.get('DLPNO_OPEN_OVERLAP_GROUPS', '0') == '1'):
        from .open_overlap_panels import link_overlaps
        grouped = link_overlaps(state, pairs, spin_plan.devices, stats)
    if grouped is None:
        pack_bars = None
        overlaps = [state.S(p, q) for p, q in pairs]
        matrices = list(map(ad.primal, overlaps))
    else:
        overlaps, matrices, pack_bars = grouped
    inputs = [state.T3[k] for k in keys] + overlaps + [state._fock_oo(l, i) for l, i in fock]
    nt, ns = len(keys), len(overlaps)
    amplitudes = list(map(ad.primal, inputs[:nt]))
    factors = list(map(ad.primal, inputs[nt+ns:]))
    slices = [(slots[p], slots[q]) for p, q in pairs]
    device = state.backend == 'cupy'
    masks = list(masks.values())
    check = None
    if spin_plan is not None:
        from .open_triples_host import host_check
        check = host_check(state, keys, tiles, amplitudes, matrices, factors, stats)

    def apply(blocks, transpose):
        if check is not None:
            return check(blocks, transpose)
        outputs = [np.zeros_like(t) for t in amplitudes]
        for tile in tiles:
            for dst, src, si, fi, sign in tile:
                left, right = slices[si]
                matrix = matrices[si]
                sa, sb = matrix[left[0], right[0]], matrix[left[1], right[1]]
                i, j = dst, src
                if transpose:
                    i, j = j, i
                    left, right = right, left
                    sa, sb = sa.T, sb.T
                spin = (sa, sb)
                weight = sign*factors[fi]
                for a, b, c in sectors[dst]:
                    x = blocks[j][right[a], right[b], right[c]]
                    if x.size:
                        outputs[i][left[a], left[b], left[c]] += weight*_axis_product(
                            spin[a], spin[b], spin[c], x)
        return outputs

    def reverse(seed, needed=None):
        blocks, offset = [], 0
        for mask in masks:
            block = np.zeros(mask.shape)
            end = offset + np.count_nonzero(mask)
            block[mask] = seed[offset:end]
            blocks.append(block)
            offset = end
        dt = apply(blocks, True) if needed is None or any(needed[:nt]) else [None]*nt
        if needed is not None and not any(needed[nt:]):
            return dt + [None]*(ns+len(factors))
        start = time.perf_counter()
        if spin_plan is not None:
            # At a physical T3 root both T and its seed have a fixed total
            # spin. A single off-diagonal spin flip cannot connect the two.
            ds, df = spin_plan.source_bars(amplitudes, blocks, pairs, fock, matrices, stats)
            if pack_bars is not None:
                ds = pack_bars(ds)
            stats['reverse_seconds'] += time.perf_counter()-start
            stats['reverse_links'] += stats['links']
            return [*dt, *ds, *df]
        ds = [np.zeros_like(s) for s in matrices]
        df = np.zeros(len(factors))
        for tile in tiles:
            s = np.stack([matrices[r[2]] for r in tile])
            t = np.stack([amplitudes[r[1]] for r in tile])
            z = np.stack([blocks[r[0]] for r in tile])
            if device:
                import cupy as cp
                u, v = _link_bars(cp.asarray(s), cp.asarray(t), cp.asarray(z))
                u, v = u.get(), v.get()
            else:
                u, v = _link_bars(s, t, z)
            for (_, _, si, fi, sign), du, dv in zip(tile, u, v):
                ds[si] += (sign*factors[fi])*du
                df[fi] += sign*dv
        stats['reverse_seconds'] += time.perf_counter()-start
        stats['reverse_links'] += stats['links']
        return [*dt, *ds, *df]

    value = np.concatenate([x[m] for x, m in zip(apply(amplitudes, False), masks)])
    return ad.operation(value, inputs, reverse, reverse)


def triples_residual(state, numeric, masks, limit=64 << 20, *, spin_plan=None):
    """Grouped overlap part of the spin-resolved residual on the converged T3."""
    stats = state.diagnostics['triples_links'] = dict(
        backend=state.backend, tiles=0, links=0, reverse_links=0, reverse_seconds=0.,
        estimated_peak_bytes=0, scalar_links=0)
    result = {k: state.W3[k] - state.D3[k]*state.T3[k] for k in masks}
    groups = defaultdict(list)
    fock = {}
    packed = os.environ.get('DLPNO_OPEN_TRIPLES_SPIN_BLOCKS', '1') == '1'
    if spin_plan is not None and packed:
        value = ad.concatenate([result[k][mask] for k, mask in masks.items()])
        if not spin_plan.rows:
            return value
        stats.update(links=len(spin_plan.rows), spin_block_links=len(spin_plan.rows),
                     partition='virtual_spin')
        return value + _spin_links(state, masks, [spin_plan.rows], stats, spin_plan)
    batches = []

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
        if packed and count:
            batches.extend(entries[i:i+count] for i in range(0, len(entries), count))
            stats['links'] += len(entries)
            stats['estimated_peak_bytes'] = max(stats['estimated_peak_bytes'],
                                                per_link*min(count, len(entries)))
            continue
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
    value = ad.concatenate([result[k][mask] for k, mask in masks.items()])
    if batches:
        stats['tiles'] = len(batches)
        stats['spin_block_links'] = stats['links']
        value = value + _spin_links(state, masks, batches, stats)
    return value
