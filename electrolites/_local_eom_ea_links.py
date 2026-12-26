"""Exact same-shape batches of projected EA hole-to-hole products."""
from math import isqrt

import numpy as np


def pack(keys, links, tile, xp, policy):
    """Replace a full row-major link grid by small Cartesian batches.

    A key is the pair of particle ranks and the wedge flag at one hole.
    No extra coefficient copies or device-side index arrays survive.
    """
    if xp is np or policy == 'local' or tile < 4:
        return False, links
    by_shape = {}
    for i, key in enumerate(keys):
        by_shape.setdefault(key, []).append(i)
    width = isqrt(tile)
    batches = [tuple(group[i:i+width]) for group in by_shape.values()
               for i in range(0, len(group), width)]
    if len(batches) == len(keys):
        return False, links

    def block(rows, cols):
        raw = [links[r*len(keys)+s][2:] for r in rows for s in cols]

        def collect(xs):
            a = xs[0]
            if a is None:
                return None
            if len(xs) == 1:
                return a[None, None]
            return np.stack(xs).reshape(len(rows), len(cols), *a.shape)

        return rows, cols, tuple(collect(xs) for xs in zip(*raw))

    try:
        return True, [block(rows, cols) for rows in batches for cols in batches]
    except MemoryError:
        # A host unable to coalesce arrays can still transfer each as is.
        return False, links


def _transpose(a):
    return a.swapaxes(-1, -2)


def _product(panels, cols, terms, left, spin, wedge, xp):
    """Return all target matrices without writing any partial result."""
    a, m, n, b = terms
    if len(cols) == 1:
        x = panels[cols[0]][:, None, None]
    else:
        x = xp.stack([panels[i] for i in cols], axis=1)[:, None]
    y = (a @ x) @ _transpose(m)
    if not spin:
        y -= (n @ x) @ _transpose(a)
        first, last = (b, a) if left else (a, b)
        y -= (first @ _transpose(x)) @ _transpose(last)
    elif n is not None:
        y += (n @ x) @ _transpose(b)
    elif wedge:
        y -= _transpose(y).copy()
    return y.sum(axis=2)


def _apply(rows, cols, terms, panels, left, spin, wedge, xp):
    """Bisect the longer hole dimension on a workspace allocation failure."""
    try:
        matrices = _product(panels, cols, terms, left, spin, wedge, xp)
    except MemoryError:
        # CuPy OutOfMemoryError inherits MemoryError. Let a single-link
        # failure propagate. Retry outside the except block so the failed
        # product and its temporaries are no longer held by the traceback.
        if len(rows) == len(cols) == 1:
            raise
    else:
        yield rows, matrices
        return
    split_rows = len(rows) >= len(cols)
    size = len(rows) if split_rows else len(cols)
    for sl in (slice(None, size//2), slice(size//2, None)):
        i, j = (sl, slice(None)) if split_rows else (slice(None), sl)
        part = tuple(a[i, j] if a is not None else None for a in terms)
        yield from _apply(rows[i], cols[j], part, panels, left, spin, wedge, xp)


def add(y, panels, layout, batches, left, xp, *, spin):
    """Apply and sum batches in the original spatial or packed spin metric."""
    for rows, cols, terms in batches:
        if left:
            rows, cols = cols, rows
            terms = tuple(a.transpose(1, 0, 3, 2) if a is not None else None for a in terms)
        wedge = layout[rows[0]][1] is not None
        for ids, values in _apply(rows, cols, terms, panels, left, spin, wedge, xp):
            for j, out in enumerate(ids):
                sl, tri = layout[out]
                z = values[:, j]
                y[:, sl] += (z[:, tri[0], tri[1]] if tri is not None else z.reshape(len(y), -1))
            del z, values
