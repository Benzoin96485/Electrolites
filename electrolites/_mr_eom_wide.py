"""Selected determinant operations beyond one 64-bit word.

A code remains a single integer with alpha modes before beta modes.
Use Python integers for the codes and compact numeric arrays for joins.
Only the requested MR-EOM determinants and their removal strings enter.
"""

from itertools import combinations

import numpy as np
from scipy import sparse

_BATCH = 65536


def strings(widths, occ):
    """Direct product within one spin, without a full-space FCI index."""
    out = np.array([0], dtype=object)
    first = 0
    for width, count in zip(widths, occ):
        if count:
            modes = range(first, first + width)
            bits = np.array(
                [sum(1 << i for i in row) for row in combinations(modes, count)],
                dtype=object,
            )
            out = (out[:, None] | bits).ravel()
        first += width
    return out


def _occupied(codes):
    ne = int(codes[0]).bit_count()
    modes = np.empty((len(codes), ne), dtype=np.int32)
    for i, code in enumerate(codes):
        x = int(code)
        for j in range(ne):
            bit = x & -x
            modes[i, j] = bit.bit_length() - 1
            x ^= bit
    return modes


def _bits(modes):
    top = int(modes.max(initial=0))
    return np.array([1 << i for i in range(top + 1)], dtype=object)[modes]


def annihilate(codes):
    """One-particle removal with the parity of the occupied position."""
    modes = _occupied(codes)
    d, ne = modes.shape
    left = codes[:, None] ^ _bits(modes)
    sign = 1 - 2 * (np.arange(ne) % 2)
    return (np.repeat(np.arange(d), ne), modes.ravel(), left.ravel(), np.tile(sign, d))


def spin_square(codes, n, nelec):
    """Apply S+ to the highest-M candidates, then form S- S+."""
    m = (nelec[0] - nelec[1]) / 2
    i, p, residue, s = annihilate(codes)
    beta = p >= n
    i, residue, s = i[beta], residue[beta], s[beta]
    b = _bits(p[beta] - n)
    keep = (residue & b) == 0
    i, b, residue, s = i[keep], b[keep], residue[keep], s[keep]
    phase = np.fromiter(
        (1 - 2 * (x.bit_count() % 2) for x in (residue & (b - 1))),
        dtype=float,
        count=len(s),
    )
    uniq, row = np.unique(residue | b, return_inverse=True)
    up = sparse.csr_matrix((s * phase, (row, i)), shape=(len(uniq), len(codes)))
    return up.T @ up + m * (m + 1) * sparse.eye(len(codes))


def _joined(residues, batch):
    """Emit equal-key products, splitting even a single large group."""
    order = np.argsort(residues, kind="stable")
    keys = residues[order]
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(keys)])
    ends = np.cumsum(counts**2)
    for start in range(0, int(ends[-1]), batch):
        linear = np.arange(start, min(start + batch, ends[-1]))
        group = np.searchsorted(ends, linear, side="right")
        size = counts[group]
        index = linear - ends[group] + size**2
        lo = starts[group]
        yield order[lo + index // size], order[lo + index % size]


def hamiltonian(codes, n, h, eri, *, batch=_BATCH):
    """Slater–Condon matrix via common one- and two-hole strings."""
    d = len(codes)
    out = np.zeros((d, d))
    i, p, key, s = annihilate(codes)
    for a, b in _joined(key, batch):
        keep = p[a] // n == p[b] // n
        a, b = a[keep], b[keep]
        np.add.at(out, (i[a], i[b]), s[a] * s[b] * h[p[a] % n, p[b] % n])
    modes = p.reshape(d, -1)
    if modes.shape[1] < 2:
        return out
    # Removing positions j < k leaves position k-1 for the second removal.
    j, k = np.triu_indices(modes.shape[1], k=1)
    p, q = modes[:, j].ravel(), modes[:, k].ravel()
    s = np.tile(1 - 2 * ((j + k - 1) % 2), d)
    i = np.repeat(np.arange(d), len(j))
    key = codes[i] ^ _bits(p) ^ _bits(q)
    for a, b in _joined(key, batch):
        u, v, x, y = p[a], q[a], p[b], q[b]
        direct = (u // n == x // n) & (v // n == y // n)
        exchange = (u // n == y // n) & (v // n == x // n)
        u, v, x, y = u % n, v % n, x % n, y % n
        amp = direct * eri[u, x, v, y] - exchange * eri[u, y, v, x]
        np.add.at(out, (i[a], i[b]), s[a] * s[b] * amp)
    return out
