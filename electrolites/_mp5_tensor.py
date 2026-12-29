"""Tensor contractions and their transposes for the MP5 functional.

A scalar has two to five factors. A contraction tree for up to five
factors has at most two disjoint pairs below its central three-way
contraction. Enumerate all such trees, without forming outer products.
"""

from functools import lru_cache
from itertools import combinations
from math import prod


@lru_cache(None)
def _axes(x, y, z):
    """Axes of the matrix product x y and permutation to z order."""
    common = [i for i in x if i in y]
    out = [i for i in x if i not in y] + [i for i in y if i not in x]
    return (
        tuple(map(x.index, common)),
        tuple(map(y.index, common)),
        tuple(map(out.index, z)),
    )


def contract(xp, x, y, i, j, k):
    a, b, perm = _axes(i, j, k)
    return xp.tensordot(x, y, (a, b)).transpose(perm)


@lru_cache(None)
def _trees(indices):
    """Candidate pair contractions for one topology, output order fixed."""
    if len(indices) == 3:
        return ((),)
    edges = []
    for i, j in combinations(range(len(indices)), 2):
        x, y = indices[i], indices[j]
        if not set(x).intersection(y):
            continue
        out = "".join(k for k in x + y if (k in x) != (k in y))
        # A six-leg intermediate can replace v^6 work with a smaller
        # contraction involving occupied indices in large basis sets.
        if len(out) <= 6:
            edges.append((i, j, out))
    if len(indices) == 4:
        return tuple((x,) for x in edges)
    return tuple((x, y) for x, y in combinations(edges, 2) if not set(x[:2]).intersection(y[:2]))


@lru_cache(8192)
def _plan(indices, dimensions, limit):
    """Prefer contractions fitting the storage limit, then minimize work."""
    dims = dict(zip(sorted(set("".join(indices))), dimensions))
    best = None
    n = len(indices)
    for tree in _trees(indices):
        idx = indices + tuple(row[2] for row in tree)
        root = set(range(n + len(tree)))
        cost = peak = 0
        for a, b, out in tree:
            root.remove(a)
            root.remove(b)
            cost += prod(dims[i] for i in set(idx[a] + idx[b]))
            peak = max(peak, prod(dims[i] for i in out))
        cost += prod(dims[i] for i in set("".join(idx[j] for j in root)))
        order = tuple(sorted(root, key=lambda j: prod(dims[i] for i in idx[j])))
        key = (peak > limit, cost, peak)
        if best is None or key < best[0]:
            best = key, idx, tree, order
    return best[1:]


def _label(k):
    return "g" if len(k) == 4 else k[0]


def _sliced(arrays, indices, label, section):
    """Cut the same dummy index on both ends, preserving writable views."""
    out = []
    for x, keys in zip(arrays, indices):
        if x is not None and label in keys:
            x = x[(slice(None),) * keys.index(label) + (section,)]
        out.append(x)
    return out


def _scalar(xp, term, x, bars, energy, limit):
    """Evaluate one contraction and add the requested partial derivatives."""
    factor, indices = term.factor, term.indices
    wanted = [b is not None for b in bars]
    n = len(x)
    value = 0.0
    if n == 2:
        if energy:
            value = factor * xp.vdot(x[0], x[1].transpose(tuple(map(indices[1].index, indices[0]))))
        for i, use in enumerate(wanted):
            if use:
                perm = tuple(map(indices[1 - i].index, indices[i]))
                bars[i] += factor * x[1 - i].transpose(perm)
        return value

    if n == 3:
        order, tree = (0, 1, 2), ()
    else:
        dims = {}
        for idx, a in zip(indices, x):
            dims.update(zip(idx, a.shape))
        indices, tree, order = _plan(indices, tuple(dims[i] for i in sorted(dims)), limit)
        # Some Q–Q terms can produce a four-virtual intermediate
        # even from (ov|ov) integrals. Bound every intermediate,
        # including when two independent index cuts are needed.
        for _, _, out in tree:
            size = prod(dims[i] for i in out)
            if size <= limit:
                continue
            i = max(out, key=dims.get)
            width = max(1, limit // (size // dims[i]))
            for start in range(0, dims[i], width):
                section = slice(start, start + width)
                value += _scalar(
                    xp,
                    term,
                    _sliced(x, indices, i, section),
                    _sliced(bars, indices, i, section),
                    energy,
                    limit,
                )
            return value

    for i, j, out in tree:
        x.append(contract(xp, x[i], x[j], indices[i], indices[j], out))
        wanted.append(wanted[i] or wanted[j])
    # The quadratic SS, DD, TT terms are Hermitian. Within one
    # spin block, both equal projected amplitude derivatives can
    # be accumulated with a single contraction for unsliced tensors.
    quadratic = n == 3 and x[1] is x[2]
    if quadratic:
        wanted[2] = False
    need = energy
    for pos, k in enumerate(order):
        if not (wanted[k] or (need and not any(wanted))):
            continue
        i, j = order[pos - 2], order[pos - 1]
        d = contract(xp, x[i], x[j], indices[i], indices[j], indices[k])
        if need:
            value = factor * xp.vdot(x[k], d)
            need = False
        if not wanted[k]:
            break
        if k < n:
            bars[k] += (2 * factor if quadratic and k == 1 else factor) * d
            continue
        a, b, out = tree[k - n]
        for p, q in ((a, b), (b, a)):
            if wanted[p]:
                bars[p] += factor * contract(xp, d, x[q], out, indices[q], indices[p])
    return value


def evaluate(xp, terms, arrays, bars, wrt="", energy=True, tiles=None):
    """Sum connected diagrams. `wrt` selects amplitudes or `g` (integrals).

    A scalar and one of its adjoints share an intermediate. A linear
    argument can be absent when only its derivative is required. Group
    streamed terms by ERI block so the same tile serves all such terms.
    """

    def arguments(keys):
        return (
            [arrays.get(k) for k in keys],
            [bars[k] if _label(k) in wrt else None for k in keys],
        )

    value = 0.0
    groups = {}
    limit = max((x.size for x in arrays.values()), default=0) if tiles is None else tiles.peak
    for term in terms:
        key = term.blocks[0]
        if key in arrays:
            value += _scalar(xp, term, *arguments(term.blocks), energy, limit)
        else:
            groups.setdefault(key, []).append(term)
    for key, rows in groups.items():
        for section, g, dg in tiles(key, "g" in wrt):
            for term in rows:
                x, b = arguments(term.blocks[1:])
                i = term.indices[0][0]
                keys = term.indices[1:]
                value += _scalar(
                    xp,
                    term,
                    [g, *_sliced(x, keys, i, section)],
                    [dg, *_sliced(b, keys, i, section)],
                    energy,
                    limit,
                )
    return float(value)
