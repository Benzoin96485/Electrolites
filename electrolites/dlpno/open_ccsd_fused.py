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
        # The reshape can copy an entire Q-occupied-virtual block. Keep
        # only the common dressed integrals alive through the solve.
        dw = x[:, :o, o:].reshape(q, o*v) @ flat.T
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


def ring_sum(links):
    """Half the sum of L T A G.T B over a ragged occupied neighborhood.

    Only T is variable in the amplitude solve. Flatten the occupied
    axis and contracted rank to turn the common seed into one GEMM.
    The local rank of G can vary from link to link.
    """
    values = [tuple(map(ad.primal, link)) for link in links]
    left = np.stack([x[0] for x in values])
    amps = np.stack([x[1] for x in values])
    right = np.stack([a @ g.T @ b for _, _, a, g, b in values])
    count, v, n = left.shape
    u = left @ amps
    result = .5*(u @ right).sum(axis=0)
    lt = left.swapaxes(1, 2).reshape(count*n, v)

    def reverse(seed, need):
        q = (lt @ seed).reshape(count, n, v)
        dt = .5*(q @ right.swapaxes(1, 2)) if any(need[1::5]) else None
        dl = dr = None
        if any(need[0::5]):
            dl = .5*((seed @ right.swapaxes(1, 2)) @ amps.swapaxes(1, 2))
        if any(need[2::5]) or any(need[3::5]) or any(need[4::5]):
            dr = .5*(amps.swapaxes(1, 2) @ q)
        bars = []
        for i, (_, _, a, g, b) in enumerate(values):
            l, t, r, h, s = need[5*i:5*i+5]
            da = dg = db = None
            if r or h:
                w = dr[i] @ b.T
                da = w @ g if r else None
                dg = w.T @ a if h else None
            if s:
                db = g @ (a.T @ dr[i])
            bars.extend((dl[i] if l else None, dt[i] if t else None, da, dg, db))
        return bars

    return ad.operation(result, [x for link in links for x in link], None, reverse,
                        owns_cotangents=True)


def fock_pairs(s, g, t):
    """One scalar per row, 1/2 <S.T G S, T>, with independent G and T."""
    x, y, u = map(ad.primal, (s, g, t))
    xt = x.swapaxes(1, 2)
    left = xt @ y
    projected = left @ x
    value = .5*(projected*u).sum(axis=(1, 2))

    def reverse(z, need):
        ds = dg = dt = None
        weight = z.reshape(-1, 1, 1)*.5
        if need[0] or need[1]:
            weighted = weight*u
            if need[0]:
                ds = y @ (x @ weighted.swapaxes(1, 2))
                ds += left.swapaxes(1, 2) @ weighted
            if need[1]:
                dg = (x @ weighted) @ xt
        if need[2]:
            dt = weight*projected
        return ds, dg, dt

    return ad.operation(value, (s, g, t), None, reverse, owns_cotangents=True)
