"""Bounded, spin-orbital (T0) and iterative triples source pullbacks.

Each tile has one virtual rank. The two spins share half-fitted blocks
within a spatial triplet, but can have different numbers of orbitals.
Only the small occupied, auxiliary and pair dimensions are padded. Rebuild
the local contractions in reverse so the tape needs no cubic intermediates
for a (T0) pass. All physical inputs remain connected to the host graph.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
import os
import time

import numpy as np

from . import reverse as ad
from .fock_frame import off_diagonal, triples_bar


@dataclass
class _Domain:
    t: int
    keys: list
    q: int
    active: list
    occ: list
    pos: dict | None
    ov: object
    vv: object
    oo: object
    pair_rank: int
    alpha: int


def _domains(state, triples):
    # The source contractions use OV only on active rows and OO only
    # on active columns. Avoid constructing a full occupied square,
    # retaining it for reverse and then scattering mostly zero bars.
    compact = (getattr(state, '_fitted', None) is not None and
               os.environ.get('DLPNO_OPEN_TRIPLES_RECTANGULAR', '1') == '1')

    def blocks():
        for t, key in triples:
            if compact:
                yield t, key, (state.tp[t], state._triplet_occupied(t, *key))
            else:
                yield t, key, state._t_spaces_ints(t, *key)

    # Group only identical half-fitted inputs. In particular, an occupied
    # domain augmented by a missing member of the spin triple can differ.
    for _, chunk in groupby(blocks(), key=lambda x: (x[0], x[2][1])):
        members = list(chunk)
        t, _, data = members[0]
        q, occ = data[:2]
        keys = [key for _, key, _ in members]
        active = sorted({i for key in keys for i in key})
        rest = [m for m in occ if m not in active]
        if compact:
            pos = None
            ov = state._B_ov(q, active, q)
            vv = state._B_vv(q, q, q)
            oo = state._fitted.oo(state, q, active+rest, columns=active)
            state.triplet_ri_builds += 1
            state.triplet_ri_hits += len(keys)-1
            stats = state.diagnostics['triples_sources']
            skipped = len(rest)*ov.shape[0]*(ov.shape[2]+len(occ))
            stats['omitted_ri_elements'] = stats.get('omitted_ri_elements', 0)+skipped
        else:
            pos, ov, vv, oo = data[2:]
        pmax = max(state.nv(p) for i in active for m in occ
                   if (p := state._sp((i, m))) >= 0)
        yield _Domain(t, keys, q, active, active+rest, pos, ov, vv, oo, pmax, state.nva(q))


def _dimensions(batch):
    return (len(batch), sum(len(d.keys) for d in batch), batch[0].vv.shape[1],
            max(len(d.active) for d in batch), max(len(d.occ) for d in batch),
            max(d.ov.shape[0] for d in batch), max(d.pair_rank for d in batch))


def _estimate(batch):
    """Conservative array budget for the larger of the two sweeps."""
    g, b, n, a, m, q, p = _dimensions(batch)
    return 8*(g*(8*q*(n*n+a*(n+m)) + 10*a*m*(n*n+p*p+n*p)
                 + 6*a*n**3 + 8*a*a*n*(m+n)) + b*(64*n**3+16*m*n*n+64))


def _batches(state, limit):
    # Bucket only integer labels. Build the half-fitted tensors as each
    # group is consumed, including when oversized domains fall back.
    groups = defaultdict(list)
    for t, key in state.sot:
        groups[state.nv(state.tp[t])].append((t, key))
    for group in groups.values():
        batch = []
        for d in _domains(state, group):
            if batch and (len(batch) == 24 or _estimate(batch+[d]) > limit):
                yield batch
                batch = []
            batch.append(d)
        if batch:
            yield batch


def _pack(state, batch, *, project=False):
    """Expose every projection, Fock and RI operand to the reverse tape."""
    g, b, n, a, m, q, p = _dimensions(batch)
    shapes = dict(ov=(g, q, a, n), vv=(g, q, n, n), oo=(g, q, m, a),
                  f=(g*a, n), e=(g, n, n), diag=(g*a,),
                  s=(g*a, m, n, p), t=(g*a, m, p, p),
                  ss=(g*a, n, p), t1=(g*a, p, 1))
    operands, slots, rows = [], [], []

    def add(name, index, x):
        operands.append(x)
        slots.append((name, index))

    for r, d in enumerate(batch):
        na, no, nq = len(d.active), len(d.occ), d.ov.shape[0]
        if d.pos is None:
            ov, oo = d.ov, d.oo
        else:
            cols = np.asarray([d.pos[h] for h in d.occ])
            ov, oo = d.ov[:, cols[:na]], d.oo[:, cols[:, None], cols[:na]]
        add('ov', (r, slice(nq), slice(na)), ov)
        add('vv', (r, slice(nq)), d.vv)
        add('oo', (r, slice(nq), slice(no), slice(na)), oo)
        add('f', slice(r*a, r*a+na), state._f_ov(d.q, d.active))
        add('e', r, state._virtual_fock(d.q))
        labels = {h: r*a+l for l, h in enumerate(d.active)}
        for i, label in labels.items():
            add('diag', label, state._fdiag(i))
            for j, other in enumerate(d.occ):
                pair = state._sp((i, other))
                if pair < 0:
                    continue
                size = slice(state.nv(pair))
                if i == other:
                    if not project:
                        add('ss', (label, slice(None), size), state.S(d.q, pair))
                    add('t1', (label, size, 0), state.T1[i])
                else:
                    if not project:
                        add('s', (label, j, slice(None), size), state.S(d.q, pair))
                    add('t', (label, j, size, size), state.T2[i, other])
        for key in d.keys:
            i, j, k = (labels[h] for h in key)
            rows.append((i, j, k, r, d.alpha, sum(state.so[h][1] for h in key)))
    return shapes, operands, slots, np.asarray(rows)


def _tr(x):
    return x.swapaxes(-1, -2)


def _anti(x):
    # Antisymmetrization in the remaining virtual index is self-adjoint.
    return x - x.swapaxes(1, 2) - x.swapaxes(1, 3)


def _work(xp, dims, fields, labels, save, seed=None):
    """Run the spin contractions or their complete vector-Jacobian product."""
    g, b, n, a, m, q, p = dims
    r = 3*b
    u, v, w, group, alpha, beta = xp.asarray(labels).T
    i = xp.stack((u, v, w), axis=1).ravel()
    j = xp.stack((v, u, v), axis=1).ravel()
    k = xp.stack((w, w, u), axis=1).ravel()
    jk, kj = j*a + k % a, k*a + j % a
    partners = j*m + k % a
    signs = xp.asarray([1., -1., -1.]).reshape(1, 3, 1, 1, 1)
    virtual = (xp.arange(n)[None] >= alpha[:, None]).astype(xp.int8)
    mask = (virtual[:, :, None, None] + virtual[:, None, :, None]
            + virtual[:, None, None, :] == beta[:, None, None, None])
    e = xp.diagonal(fields['e'], axis1=1, axis2=2)[group]
    fsum = fields['diag'][i].reshape(b, 3).sum(axis=1)
    denom = xp.where(mask, fsum[:, None, None, None]-e[:, :, None, None]
                     -e[:, None, :, None]-e[:, None, None, :], 1.)

    # Fitted products shared by all ordered triples on the same domain.
    ov = fields['ov'].reshape(g, q, a*n)
    vv = fields['vv'].reshape(g, q, n*n)
    oo = fields['oo'].reshape(g, q, m*a)
    g0 = (_tr(vv) @ ov).reshape(g, n, n, a, n).transpose(0, 3, 1, 2, 4)
    h0 = (_tr(ov) @ ov).reshape(g, a, n, a, n).transpose(0, 1, 3, 2, 4)
    l0 = (_tr(oo) @ ov).reshape(g, m, a, a, n).transpose(0, 2, 3, 1, 4)
    ge = g0.reshape(g*a, n, n, n)[i]
    ge = (ge-_tr(ge)).reshape(r, n, n*n)
    h = h0.reshape(g*a*a, n, n)[jk]
    h = (h-_tr(h)).reshape(r, 1, n*n)
    l0 = l0.reshape(g*a*a, m, n)
    l = l0[jk]-l0[kj]

    # U_im = S_im T_im S_im.T. Missing pairs have zero rows and no AD edge.
    s, t = fields['s'], fields['t']
    st = s @ t
    proj = st @ _tr(s)
    tim = proj[i].reshape(r, m, n*n)
    tjk = proj.reshape(-1, n, n)[partners]
    z = (fields['ss'] @ fields['t1'])[i]
    f = fields['f'][i, :, None]

    def combine(x):
        return _anti((x.reshape(b, 3, n, n, n)*signs).sum(axis=1))*mask

    W = combine(tjk @ ge - _tr(l) @ tim)
    V = combine(z @ h + f @ tjk.reshape(r, 1, n*n))
    t0 = W/denom
    if seed is None:
        energy = (t0*(W+V)).reshape(b, -1).sum(axis=1)/6.
        if not save:
            return energy
        return xp.concatenate((energy, W.ravel(), V.ravel(), denom.ravel()))

    # Incoming energy and iterative triples seeds coexist in the final pass.
    weight = seed[:b, None, None, None]/6.
    bv = weight*t0
    rhs = weight*(W+V)/denom
    bw, bd = bv+rhs, -t0*rhs
    if save:
        sw, sv, sd = seed[b:].reshape(3, b, n, n, n)
        bw += sw
        bv += sv
        bd += sd
    bd *= mask

    def expand(bar):
        return (_anti(bar*mask)[:, None]*signs).reshape(r, n, n*n)

    y, yv = expand(bw), expand(bv)
    bars = {name: xp.zeros_like(value) for name, value in fields.items()}
    add = xp.add.at
    add(bars['diag'], i, xp.repeat(bd.sum(axis=(1, 2, 3)), 3))
    # The diagonal includes the seed of the returned denominators. The other
    # elements enter the iterative equations through their residual.
    be = off_diagonal(triples_bar(rhs, t0))
    be[:, range(n), range(n)] = -bd.sum(axis=(2, 3))-bd.sum(axis=(1, 3))-bd.sum(axis=(1, 2))
    add(bars['e'], group, be)
    add(bars['f'], i, (yv @ tjk.reshape(r, n*n, 1))[..., 0])
    bz = xp.zeros((g*a, n, 1))
    add(bz, i, yv @ _tr(h))
    bars['ss'][:] = bz @ _tr(fields['t1'])
    bars['t1'][:] = _tr(fields['ss']) @ bz
    bu = xp.zeros_like(proj)
    add(bu, i, -(l @ y).reshape(r, m, n, n))
    add(bu.reshape(-1, n, n), partners, y @ _tr(ge) + (_tr(f) @ yv).reshape(r, n, n))
    bst = bu @ s
    bars['s'][:] = bst @ _tr(t) + _tr(bu) @ st
    bars['t'][:] = _tr(s) @ bst

    bg = xp.zeros((g*a, n, n, n))
    bh = xp.zeros((g*a*a, n, n))
    bl = xp.zeros((g*a*a, m, n))
    dg = (_tr(tjk) @ y).reshape(r, n, n, n)
    dh = (_tr(z) @ yv).reshape(r, n, n)
    dl = -(tim @ _tr(y))
    add(bg, i, dg-_tr(dg))
    add(bh, jk, dh-_tr(dh))
    add(bl, jk, dl)
    add(bl, kj, -dl)
    bg = bg.reshape(g, a, n, n, n).transpose(0, 2, 3, 1, 4).reshape(g, n*n, a*n)
    bh = bh.reshape(g, a, a, n, n).transpose(0, 1, 3, 2, 4).reshape(g, a*n, a*n)
    bl = bl.reshape(g, a, a, m, n).transpose(0, 3, 1, 2, 4).reshape(g, m*a, a*n)
    bars['ov'][:] = (vv @ bg + oo @ bl + ov @ (bh+_tr(bh))).reshape(fields['ov'].shape)
    bars['vv'][:] = (ov @ _tr(bg)).reshape(fields['vv'].shape)
    bars['oo'][:] = (ov @ _tr(bl)).reshape(fields['oo'].shape)
    return bars


def _source_tile(state, batch, save, stats):
    """Pack once in each direction. Retain references to primal inputs only."""
    xp = np
    if state.backend == 'cupy':
        import cupy as xp
    dims = _dimensions(batch)
    shapes, operands, slots, labels = _pack(state, batch)
    values = [ad.primal(x) for x in operands]
    offsets = np.cumsum([0]+[int(np.prod(s)) for s in shapes.values()])

    def unpack(buffer):
        return {key: buffer[lo:hi].reshape(shape) for (key, shape), lo, hi in
                zip(shapes.items(), offsets, offsets[1:])}

    def evaluate(seed=None):
        packed = np.zeros(offsets[-1])
        host = unpack(packed)
        for value, (name, slot) in zip(values, slots):
            host[name][slot] = value
        fields = host if xp is np else unpack(xp.asarray(packed))
        if seed is None:
            result = _work(xp, dims, fields, labels, save)
            return result if xp is np else result.get()
        bars = _work(xp, dims, fields, labels, save, xp.asarray(seed))
        if xp is not np:
            bars = unpack(xp.concatenate([v.ravel() for v in bars.values()]).get())
        return tuple(bars[name][slot] for name, slot in slots)

    def reverse(seed):
        start = time.perf_counter()
        result = evaluate(seed)
        stats['reverse_tiles'] += 1
        stats['reverse_spin_triples'] += dims[1]
        stats['reverse_seconds'] += time.perf_counter()-start
        return result

    stats['tiles'] += 1
    stats['spin_triples'] += dims[1]
    stats['estimated_peak_tile_bytes'] = max(stats['estimated_peak_tile_bytes'], _estimate(batch))
    start = time.perf_counter()
    result = ad.operation(evaluate(), operands, reverse)
    stats['forward_seconds'] += time.perf_counter()-start
    return result


def _source_tiles(state, save, limit, stats):
    batches = _batches(state, limit)
    if state.backend == 'cupy':
        from .open_source_devices import source_devices
        devices = source_devices('DLPNO_OPEN_TRIPLES_SOURCE_DEVICES')
        if devices:
            from .open_triples_projected import projected_sources
            yield from projected_sources(state, batches, save, limit, stats, devices)
            return
    for batch in batches:
        yield batch, (_source_tile(state, batch, save, stats) if _estimate(batch) <= limit else None)


def triples_sources(state, save, limit=None):
    """Attach a local source pullback. An explicit limit is in bytes.

    Budget one tile, including all spin triples sharing a domain. This
    estimate excludes the persistent graph and the amplitude transpose.
    """
    if limit is None:
        limit = int(os.environ.get('DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB', '128')) << 20
    if limit <= 0:
        raise ValueError('Open-shell triples source workspace must be positive')
    stats = state.diagnostics.setdefault('triples_sources', dict(
        backend=state.backend, tiles=0, reverse_tiles=0, spin_triples=0,
        reverse_spin_triples=0, scalar_spin_triples=0, estimated_peak_tile_bytes=0,
        workspace_limit_bytes=limit, largest_domain_bytes=0,
        forward_seconds=0., reverse_seconds=0.))
    state._last_triplet_ri = None
    terms = {}
    for batch, out in _source_tiles(state, save, limit, stats):
        # Include oversized domains here even when no tile was launched.
        largest = max(_estimate([d]) for d in batch)
        stats['largest_domain_bytes'] = max(stats['largest_domain_bytes'], largest)
        if out is None:
            for d in batch:
                for key in d.keys:
                    w, v, denom = state._wv(d.t, *key)
                    energy = (state._semicanonical_t3(d.t, w, denom)*(w+v)).sum()/6.
                    terms[key] = (energy, w, v, denom) if save else (energy,)
                    stats['scalar_spin_triples'] += 1
            continue
        _, count, n, *_ = _dimensions(batch)
        if save:
            blocks = out[count:].reshape(3, count, n, n, n)
        row = 0
        for d in batch:
            for key in d.keys:
                terms[key] = ((out[row], blocks[0, row], blocks[1, row], blocks[2, row])
                              if save else (out[row],))
                row += 1
    state._last_triplet_ri = None
    if save:
        state.W3, state.V3, state.D3, state.T3 = {}, {}, {}, {}
    total = 0.
    by_triplet = [0.]*len(state.trip)
    # Order also defines the sequential fallback and the TNO sorting tie-break.
    for t, key in state.sot:
        term = terms[key]
        total += term[0]
        by_triplet[t] += term[0]
        if save:
            _, state.W3[key], state.V3[key], state.D3[key] = term
            state.T3[key] = state.W3[key]/state.D3[key]
    # Only discarded triplets contribute this pass to the final energy.
    # A packed vector would connect even an empty discarded spin sector to
    # every retained source tile. The reference filter iterates the entries.
    separate_screen = getattr(state, '_prescreen', False) and getattr(state, '_share_tno', False)
    state.e_ijk = by_triplet if separate_screen else ad.Numpy().array(by_triplet)
    if separate_screen:
        cut = state.opt['T_CUT_TRIPLES_WEAK']
        stats['screened_source_triplets'] = sum(
            isinstance(x, ad.Variable) and bool(abs(ad.primal(x)) < cut) for x in by_triplet)
    state._sot_trip = {key: t for t, key in state.sot}
    return total
