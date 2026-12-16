"""Spin-diagonal RI projection with an optional projected auxiliary fit.

Only the alpha-alpha and beta-beta rectangles enter the fit. Keep all
SOMO derivatives even if both arguments refer to the same spatial pair.
The input and output of each operation remain in the host graph.
"""
from threading import Lock

import numpy as np
from scipy.linalg import solve_triangular

from . import reverse as ad


_counter_lock = Lock()


def occupied_projection(block, pos, col, spin, other):
    """Expand spatial OO factors and gather both spin bars back to each label."""
    from .open_ri import CartesianBar
    x = ad.primal(block)
    mask = spin[:, None] == other
    value = x[:, pos[:, None], col]*mask
    index = np.ix_(np.arange(len(x)), pos, col)

    def reverse(z):
        return (CartesianBar(x.shape, index, z*mask),)

    return ad.operation(value, (block,), reverse)


def antisymmetric_ov(block, i, j):
    """Differentiate the antisymmetrized product of two RI columns."""
    x = ad.primal(block)
    a, b = x[:, i], x[:, j]
    ab = a.T @ b

    def reverse(z):
        h = z-z.T
        return (ad.IndexedCotangent(x.shape, (slice(None), i), b @ h.T),
                ad.IndexedCotangent(x.shape, (slice(None), j), a @ h))

    return ad.operation(ab-ab.T, (block, block), reverse)


def _pack(a, b):
    return np.concatenate((a.reshape(len(a), -1), b.reshape(len(b), -1)), axis=1)


def _fit(l, a, b):
    if l is None:
        return a, b
    y = solve_triangular(l, _pack(a, b), lower=True)
    cut = a.shape[1]*a.shape[2]
    return y[:, :cut].reshape(a.shape), y[:, cut:].reshape(b.shape)


def _fit_reverse(l, a, b, za, zb):
    if l is None:
        return None, za, zb
    y = solve_triangular(l, _pack(za, zb), lower=True, trans='T')
    dl = -y @ _pack(a, b).T
    cut = a.shape[1]*a.shape[2]
    return dl, y[:, :cut].reshape(a.shape), y[:, cut:].reshape(b.shape)


def _pull(x, q, y, z):
    # Contract Q together with the spatial row before reducing into
    # the orbital coefficients. Avoid one new PAO square per auxiliary.
    aux, u, v = q.shape
    n = y.shape[1]
    xz = (x @ z).reshape(aux*u, n)
    q2 = q.reshape(aux*u, v)
    dy = q2.T @ xz
    dq = (xz @ y.T).reshape(q.shape)
    qy = (q2 @ y).reshape(aux, u, n)
    dx = (qy @ z.swapaxes(1, 2)).sum(axis=0)
    return dx, dq, dy


def _device_vv(a, c, b, d, q, za, zb):
    import cupy as cp
    # Upload the common spatial block once. Transfer all outputs in a
    # single synchronization, with no device array retained by the graph.
    u, v = a.shape[0], c.shape[0]
    q = cp.asarray(q)
    da, dvv, dc = _pull(cp.asarray(a), q[:, :u, :v], cp.asarray(c), cp.asarray(za))
    db, dq, dd = _pull(cp.asarray(b), q, cp.asarray(d), cp.asarray(zb))
    dq[:, :u, :v] += dvv
    arrays = (dq, da, dc, db, dd)
    packed = cp.concatenate([x.ravel() for x in arrays]).get()
    start = 0
    for x in arrays:
        yield packed[start:start+x.size].reshape(x.shape)
        start += x.size


def _contract_auxiliary(block, weights):
    """Sum over Q before virtual projection, including both source bars."""
    x, w = ad.primal(block), ad.primal(weights)
    flat = x.reshape(len(x), -1)
    value = (w.T @ flat).reshape(w.shape[1], *x.shape[1:])

    def reverse(seed):
        z = seed.reshape(len(seed), -1)
        return (w @ z).reshape(x.shape), flat @ z.T

    return ad.operation(value, (block, weights), reverse, owns_cotangents=True)


def ring_projection(vv, sv, vs, ss, a, c, b, d, factor, weights, stats, window=None):
    """Contract mixed OO–VV ring terms on the smaller occupied label axis.

    For a raw spatial block, move the fit from Q to the weights using
    W.T L^-1 Q = (L^-T W).T Q. Cached spatial blocks are already fitted.
    Both branches retain the Cholesky response. The beta-only rectangles
    are reduced independently, before adding the SOMO rows and columns.
    """
    if factor is not None:
        from .open_adjoint import _half_solve
        weights = _half_solve(factor.T, weights, lower=False)
    blocks = [_contract_auxiliary(x, weights) if x is not None else None
              for x in (vv, sv, vs, ss)]
    if window is not None and vv.size >= 32768:
        window.register(blocks[0], 16*(vv.size+weights.size+blocks[0].size))
    return vv_projection(*blocks, a, c, b, d, None, device=False, stats=stats)


def vv_projection(vv, sv, vs, ss, a, c, b, d, factor, *, device, stats):
    inputs = (vv, sv, vs, ss, a, c, b, d, factor)
    vv, sv, vs, ss, a, c, b, d, l = map(ad.primal, inputs)
    aux, u, v = vv.shape
    m, n = a.shape[1], c.shape[1]

    def augmented():
        if sv is None and vs is None:
            return vv
        q = np.empty((aux, b.shape[0], d.shape[0]))
        q[:, :u, :v] = vv
        if sv is not None:
            q[:, u:, :v] = sv
        if vs is not None:
            q[:, :u, v:] = vs.swapaxes(1, 2)
        if ss is not None:
            q[:, u:, v:] = ss
        return q

    value = np.zeros((aux, m+b.shape[1], n+d.shape[1]))
    aa, bb = value[:, :m, :n], value[:, m:, n:]
    aa[:], bb[:] = _fit(l, a.T @ vv @ c, b.T @ augmented() @ d)

    def reverse(seed):
        dl, za, zb = _fit_reverse(l, aa, bb, seed[:, :m, :n], seed[:, m:, n:])
        if device:
            dq, da, dc, db, dd = _device_vv(a, c, b, d, augmented(), za, zb)
            stats['gpu_vv'] += 1
        else:
            da, dvv, dc = _pull(a, vv, c, za)
            db, dq, dd = _pull(b, augmented(), d, zb)
            dq[:, :u, :v] += dvv
            # Independent host projections can run in the source pool.
            with _counter_lock:
                stats['host_vv'] += 1
        return (dq[:, :u, :v], dq[:, u:, :v], dq[:, :u, v:].swapaxes(1, 2),
                dq[:, u:, v:], da, dc, db, dd, dl)

    # The four returned q views are disjoint rectangles of a fresh buffer.
    return ad.operation(value, inputs, reverse, owns_cotangents=True)


def ov_projection(ov, occ_somo, a, b, pos, spin, factor):
    inputs = (ov, occ_somo, a, b, factor)
    ov, occ_somo, a, b, l = map(ad.primal, inputs)
    ia, ib = np.flatnonzero(spin == 0), np.flatnonzero(spin == 1)
    n, u = a.shape[1], ov.shape[2]
    value = np.zeros((len(ov), len(pos), n+b.shape[1]))
    aa, bb = ov[:, pos[ia]] @ a, ov[:, pos[ib]] @ b[:u]
    if occ_somo is not None:
        bb += occ_somo @ b[u:]
    value[:, ia, :n], value[:, ib, n:] = _fit(l, aa, bb)

    def reverse(seed):
        za, zb = seed[:, ia, :n], seed[:, ib, n:]
        dl = None
        if l is not None:
            dl, za, zb = _fit_reverse(l, value[:, ia, :n], value[:, ib, n:], za, zb)
        dov, db = np.zeros_like(ov), np.zeros_like(b)

        def pull(rows, coef, z):
            w = z.reshape(len(ov)*len(rows), coef.shape[1])
            # Occupied spin labels are unique within each channel.
            dov[:, pos[rows]] += (w @ coef.T).reshape(len(ov), len(rows), u)
            return ov[:, pos[rows]].reshape(len(w), u).T @ w

        da = pull(ia, a, za)
        db[:u] = pull(ib, b[:u], zb)
        ds = None
        if occ_somo is not None:
            rows = len(ov)*len(ib)
            db[u:] = occ_somo.reshape(rows, len(b)-u).T @ zb.reshape(rows, b.shape[1])
            ds = zb @ b[u:].T
        return dov, ds, da, db, dl

    return ad.operation(value, inputs, reverse, owns_cotangents=True)
