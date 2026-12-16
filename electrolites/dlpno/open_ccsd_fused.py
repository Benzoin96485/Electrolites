"""Local high-spin CCSD contractions with selected analytical pullbacks.

A CCSD amplitude transpose can supply symbolic seeds. Its paths use
slices and linear products so the same equations can build BatchPlan.
The remaining paths only run with numerical seeds in the source sweep.
"""
import numpy as np

from . import reverse as ad


def ring_columns(b, o, positions):
    """All requested Y_KJ = (KJ|LC) - (KC|LJ) on one spatial pair.

    The caller keeps the occupied and virtual labels in their original
    order. Several rows can share K or J, including K == J.
    """
    x = ad.primal(b)
    q, _, n = x.shape
    v = n-o
    k, j = np.asarray(positions, dtype=np.intp).T
    ov = x[:, :o, o:].reshape(q, o*v)
    weights = x[:, k, j]
    y = (weights.T @ ov).reshape(len(k), o, v)
    for row, a, h in zip(y, k, j):
        row -= x[:, :o, h].T @ x[:, a, o:]

    def reverse(z):
        dx = np.zeros_like(x)
        flat = z.reshape(len(k), o*v)
        dx[:, :o, o:] = (weights @ flat).reshape(q, o, v)
        dw = ov @ flat.T
        for i, (a, h) in enumerate(zip(k, j)):
            dx[:, a, h] += dw[:, i]
            dx[:, :o, h] -= x[:, a, o:] @ z[i].T
            dx[:, a, o:] -= x[:, :o, h] @ z[i]
        return (dx,)

    return ad.operation(y, [b], reverse, owns_cotangents=True)


def occupied_term(u, k, l, exchange, projected, t):
    """Contract a local occupied ladder with one gather and its transpose."""
    x, g, p, amp = map(ad.primal, (u, exchange, projected, t))
    weights = x[k, l]-x[l, k]+.5*(g @ amp.ravel())
    value = (weights @ p).reshape(amp.shape)

    def reverse(seed, needed):
        z = seed.reshape(-1, 1)
        dw = p @ z
        return (ad.IndexedCotangent(x.shape, (k, l), dw.reshape(-1)) if needed[0] else None,
                ad.IndexedCotangent(x.shape, (l, k), -dw.reshape(-1)) if needed[1] else None,
                .5*(dw @ amp.reshape(1, -1)) if needed[2] else None,
                weights[:, None] @ z.transpose() if needed[3] else None,
                (.5*(g.T @ dw)).reshape(amp.shape) if needed[4] else None)

    # Treat the two gathers as independent inputs until their signed
    # cotangents reach the common parent. This also handles repeated rows.
    return ad.operation(value, (u, u, exchange, projected, t), None, reverse)


def virtual_ladder(b, t, cut, spin):
    """Four-virtual DF ladder restricted to the allowed spin blocks.

    Both the RI tensor and its allowed perturbations conserve spin.
    The input and residual are restricted to the same pair sector.
    Keep the two opposite-spin orientations independent for arbitrary
    seeds and ordered amplitudes.
    """
    x, amp = ad.primal(b), ad.primal(t)
    s = (slice(0, cut), slice(cut, None))
    blocks = []
    value = np.zeros_like(amp)
    for i in range(2):
        if spin-i not in (0, 1):
            continue
        a, c = s[i], s[spin-i]
        left, right, matrix = x[:, a, a], x[:, c, c], amp[a, c]
        if not matrix.size:
            continue
        value[a, c] = ((left @ matrix) @ right.swapaxes(1, 2)).sum(axis=0)
        blocks.append((a, c, left, right, matrix))

    def reverse(z, needed):
        bars = []
        for h, (a, c, left, right, matrix) in enumerate(blocks):
            seed = z[a, c]
            dl = dr = dt = None
            if isinstance(seed, np.ndarray):
                if needed[3*h] or needed[3*h+2]:
                    tmp = seed @ right
                    if needed[3*h]:
                        dl = tmp @ matrix.T
                    if needed[3*h+2]:
                        dt = (left.swapaxes(1, 2) @ tmp).sum(axis=0)
                if needed[3*h+1]:
                    dr = (seed.T @ left) @ matrix
            else:
                if needed[3*h]:
                    dl = np.einsum('ab,cd,Qbd->Qac', seed, matrix, right)
                if needed[3*h+1]:
                    dr = np.einsum('ab,Qac,cd->Qbd', seed, left, matrix)
                if needed[3*h+2]:
                    dt = np.einsum('ab,Qac,Qbd->cd', seed, left, right)
            bars.extend((ad.IndexedCotangent(x.shape, (slice(None), a, a), dl) if dl is not None else None,
                         ad.IndexedCotangent(x.shape, (slice(None), c, c), dr) if dr is not None else None,
                         ad.IndexedCotangent(amp.shape, (a, c), dt) if dt is not None else None))
        return bars

    return ad.operation(value, (b, b, t)*len(blocks), None, reverse)
