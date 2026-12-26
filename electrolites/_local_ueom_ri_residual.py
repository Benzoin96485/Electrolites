"""Stream both omitted-space residuals of IP and EA spin channels."""
from dataclasses import replace

import numpy as np

from ._local_eom_panels import Panels
from ._local_eom_ri_action import _ranges
from ._local_eom_ri_factors import contract
from ._local_eom_space import _extend
from ._local_ueom_ri_action import ea_labels, ip_index, ip_labels, ladder, links
from ._local_ueom_space import _extend_ea, _pack, _spin, _unpack


def _ip(h, op, space, a, b, tmp, energy, left):
    s = _spin(space.spin)
    labels = ip_labels(space)
    blocks = [(labels[p], q, b[:, sl]) for p, q, sl in _ranges(space)]
    sources = ip_index(s, blocks)
    if not left:
        single = h.ip21_rows(s, a)
    # Group targets by primary hole. Restore one shared-hole strip,
    # contract G and D once, then consume it one target pair at a time.
    for t in (s, 1-s):
        fv = h.fv[t] if left else h.fv[t].T
        for i in range(int(s == t), space.nocc[s]):
            strip = 0.
            for u in (0, 1):
                rows = np.zeros((len(a), space.nocc[u], space.nvir[u]))
                for k in range(space.nocc[u]):
                    entry = sources.get((u, i, k))
                    if entry is not None:
                        q, x, parity = entry
                        rows[:, k] = parity*(x @ q.T)
                strip = strip+h.direct_strip(u, t, rows, left, op.tile)
            if s == t:
                other = [h.link(u, t, i, left=left) for u in (0, 1)]
            else:
                exchange = h.link(s, t, i, exchange=True, left=left)
            for j in range(i if s == t else space.nocc[t]):
                y = strip[:, j]
                if left:
                    y += a @ h.ip12(s, t, i, j) - tmp @ h.g(s, t)[i, j]
                else:
                    y += single(t, i, j) - tmp @ h.d(s, t)[i, j]
                w = h.occupied(s, t, i, j, left)
                for (u, k, j2), q, x in blocks:
                    if u == t:
                        z = x @ q.T
                        y += w[k, j2]*z
                        if (k, j2) == (i, j):
                            y += z @ fv - energy[:, None]*z
                        if s != t and j2 == j:
                            y += z @ exchange[k].T
                    if s == t:
                        if k == j:
                            y -= x @ (other[u][j2] @ q).T
                        if s == u and j2 == j:
                            y += x @ (other[u][k] @ q).T
                yield y


def _ea(h, op, space, a, b, tmp, energy, left):
    s = _spin(space.spin)
    labels = ea_labels(space)
    blocks = []
    for p, frame, sl in _ranges(space):
        q, r = frame[0], frame[-1]
        x = (_unpack(b[:, sl], q.shape[1]) if len(frame) == 1
             else b[:, sl].reshape(len(b), q.shape[1], r.shape[1]))
        blocks.append((*labels[p], q, r, x))
    for t, j in labels:
        d, g = (h.g(s, t), h.d(s, t)) if left else (h.d(s, t), h.g(s, t))
        if left:
            y = h.ea12(s, t, j, m=a.T)
        else:
            y = h.ea21(s, t, j, m=a.T).transpose(2, 0, 1)
        y -= contract('kab,rk->rab', d[:, j], tmp)
        direct, second, fo = links(h, s, t, j, left)
        for u, i, q, r, x in blocks:
            z = q @ x @ (direct[u][i] @ r).T
            if t == u:
                z += (second[i] @ q - fo[i]*q) @ x @ r.T
            elif t == s:
                z -= z.swapaxes(1, 2).copy()
            y += z
            if (u, i) != (t, j):
                continue
            c1, c2 = h.c[s], h.c[t]
            if left:
                c1, c2 = c1.swapaxes(1, 2), c2.swapaxes(1, 2)
            y += ladder(c1 @ q, c2 @ r, x, op.tile, np)
            if isinstance(g, Panels):
                z = contract('klcd,rcd->rkl', g, q @ x @ r.T)
            else:
                z = contract('klcd,rcd->rkl', q.T @ g @ r, x)
            y += (.25 if s == t else 1.)*contract('klab,rkl->rab', d, z)
            y -= energy[:, None, None]*(q @ x @ r.T)
        yield y


def _parts(h, op, space, rows, energy, left):
    a, b = rows[:, :op.ns], rows[:, op.ns:]
    if hasattr(op, 'singles'):
        first, tmp = op.singles(h, space, a, b, left, op.tile)
    else:
        first, tmp = _cached_singles(op, a, b, left)
    stream = _ip if space.sector == 'IP' else _ea
    return first-energy[:, None]*a, stream(h, op, space, a, b, tmp, energy, left)


def _cached_singles(op, a, b, left):
    h1, h12, h21, t, g = op.data[:5]
    if left:
        h1, h12, g = h1.T, h21.T, t.T
    u, v = op.xp.asarray(a), op.xp.asarray(b)
    first, tmp = u @ h1.T + v @ h12.T, v @ g.T
    if op.xp is not np:
        first, tmp = first.get(), tmp.get()
    return first, tmp


def _packed(space, p, z):
    if space.sector == 'EA' and len(space.blocks[p]) == 1:
        return _pack(z)
    return z.reshape(len(z), -1)


def image(h, op, space, rows, left):
    """Compatibility mode for full-vector results and Dyson properties."""
    x = space.compress(rows)
    first, stream = _parts(h, op, space, x, np.zeros(len(x)), left)
    s = _spin(space.spin)
    eye = tuple(map(np.eye, space.nvir))
    if space.sector == 'IP':
        blocks = tuple(eye[t] for t, _, _ in ip_labels(space))
    else:
        blocks = tuple((eye[s],) if s == t else (eye[s], eye[t])
                       for t, _ in ea_labels(space))
    full = replace(space, blocks=blocks)
    y = np.empty((len(rows), full.size))
    y[:, :op.ns] = first
    for p, z in enumerate(stream):
        start, end = full._offset[p:p+2]
        y[:, start:end] = _packed(full, p, z)
    return full.expand(y)


def assess(h, op, roots, add=0, *, observer=None):
    """Accumulate packed norms and optional local singular directions."""
    space = roots.space
    blocks = list(space.blocks)
    streams, norms, errors = [], [], []
    for left, x in ((False, roots.right), (True, roots.left)):
        first, stream = _parts(h, op, space, x, roots.energies, left)
        streams.append(stream)
        norms.append(np.linalg.norm(x, axis=1))
        errors.append(np.sum(first**2, axis=1))
    for p, pair in enumerate(zip(*streams)):
        for err, z in zip(errors, pair):
            err += np.sum(_packed(space, p, z)**2, axis=1)
        if observer is not None:
            if space.sector == 'IP':
                observer.ip((p,), (pair,))
            else:
                observer.ea(p, pair)
        if not add:
            continue
        if space.sector == 'IP':
            q = blocks[p]
            if q.shape[1] < len(q):
                rows = np.vstack([z/n[:, None] for z, n in zip(pair, norms)])
                blocks[p] = _extend(q, rows, add)
        else:
            frame = blocks[p]
            m = np.vstack([z/n[:, None, None] for z, n in zip(pair, norms)])
            blocks[p] = _extend_ea(frame, m, add)
    error = np.maximum(*(np.sqrt(e)/n for e, n in zip(errors, norms)))
    return error, replace(space, blocks=tuple(blocks)) if add else space
