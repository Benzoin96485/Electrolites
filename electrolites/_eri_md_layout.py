"""Index tables for Cartesian four-center McMurchie–Davidson blocks."""
from functools import lru_cache
from math import isqrt

import numpy as np


@lru_cache(maxsize=32)
def powers(l):
    """Cartesian order within one shell, matching the AO order in libcint."""
    return tuple((a, b, l-a-b) for a in range(l, -1, -1) for b in range(l-a, -1, -1))


@lru_cache(maxsize=32)
def hermite(l):
    return tuple(t for n in range(l+1) for t in powers(n))


@lru_cache(maxsize=25)
def expansion(la, lb):
    """Indices into a 3 x (la+1) x (lb+1) x (la+lb+1) coefficient table."""
    a = np.array(powers(la), dtype=np.int32)
    b = np.array(powers(lb), dtype=np.int32)
    h = np.array(hermite(la+lb), dtype=np.int32)
    ix = np.arange(3, dtype=np.int32)*(la+1)+a
    ix = ix[None, :, :]*(lb+1)+b[:, None, :]
    return np.ascontiguousarray(ix.reshape(-1, 1, 3)*(la+lb+1)+h)


@lru_cache(maxsize=17)
def recurrence(order):
    """Parent, grandparent, axis and integer coefficient of each derivative."""
    loc = {x: i for i, x in enumerate(hermite(order))}
    out = np.zeros((len(loc), 4), dtype=np.int32)
    for t, i in loc.items():
        if not i:
            continue
        k = t.index(max(t))
        prev = list(t)
        prev[k] -= 1
        parent = loc[tuple(prev)]
        prev[k] -= 1
        out[i] = parent, loc.get(tuple(prev), 0), k, t[k]-1
    return out


@lru_cache(maxsize=81)
def coupling(a, b):
    """Signed one-based gather map R[p,q] = (-1)^|q| R[p+q]."""
    loc = {x: i+1 for i, x in enumerate(hermite(a+b))}
    return np.asarray([[(-1)**sum(q)*loc[(x+q[0], y+q[1], z+q[2])]
                        for q in hermite(b)] for x, y, z in hermite(a)], dtype=np.int32)


def tiles(shape, limit):
    """Bound the two expansion matrices, Hermite block and intermediate.

    shape contains the two shell-pair counts, numbers of primitive
    products, Hermite indices and Cartesian products. limit is in bytes.
    """
    (nl, pl, hl, cl), (nr, pr, hr, cr) = shape
    # If a single contracted quartet is too large, divide the primitive
    # sums as well. These slices accumulate at the same output offsets.
    n = limit//8
    while True:
        a, b = pl*hl, pr*hr
        x, y = a*cl, b*cr
        z = max(a*b+cl*b, 2*cl*b+cl*cr)
        if n >= x+y+z:
            break
        if pl == pr == 1:
            raise MemoryError('insufficient memory for one primitive Hermite quartet')
        if (a >= b and pl > 1) or pr == 1:
            pl = (pl+1)//2
        else:
            pr = (pr+1)//2
    # Per pair on the left and right, then per quartet. Include a
    # contiguous copy of the first product for the second set of GEMMs.
    left = min(nl, max(1, isqrt(n//z)), (n-y)//(x+z))
    right = min(nr, (n-left*x)//(y+left*z))
    left = min(nl, (n-right*y)//(x+right*z))
    return left, right, pl, pr


def screened(left, right, cutoff):
    """Right pair ranges and matching left prefixes using GINT's log bins."""
    ends, floor = left
    other, bound = right
    n = len(floor)
    for lo, hi, f in zip(other[:-1], other[1:], bound, strict=True):
        while n and floor[n-1]+f < cutoff:
            n -= 1
        if not n or not ends[n]:
            break
        if hi > lo:
            yield int(ends[n]), int(lo), int(hi)
