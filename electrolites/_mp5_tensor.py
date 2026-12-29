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
        # Every linked Q diagram admits a path with at most four
        # external indices per intermediate, even the Q–T terms.
        if len(out) <= 4:
            edges.append((i, j, out))
    if len(indices) == 4:
        return tuple((x,) for x in edges)
    return tuple((x, y) for x, y in combinations(edges, 2) if not set(x[:2]).intersection(y[:2]))


@lru_cache(8192)
def _plan(indices, dimensions):
    """Minimize the operation count within the rank-four bound."""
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
        key = (cost, peak)
        if best is None or key < best[0]:
            best = key, idx, tree, order
    return best[1:]


def _label(k):
    return "g" if len(k) == 4 else k[0]


def evaluate(xp, terms, arrays, bars, wrt="", energy=True):
    """Sum a set of connected diagrams and add requested partials to bars.

    wrt contains the amplitude letters and/or g (integrals). The scalar
    and one of the adjoints share an intermediate. If only the derivative
    of a linear functional is needed its argument need not be present.
    """
    value = 0.0
    for term in terms:
        factor, blocks, indices = term.factor, term.blocks, term.indices
        x = [arrays.get(k) for k in blocks]
        wanted = [_label(k) in wrt for k in blocks]
        n = len(x)
        if n == 2:
            if energy:
                value += factor * xp.vdot(
                    x[0], x[1].transpose(tuple(map(indices[1].index, indices[0])))
                )
            for i, use in enumerate(wanted):
                if use:
                    perm = tuple(map(indices[1 - i].index, indices[i]))
                    bars[blocks[i]] += factor * x[1 - i].transpose(perm)
            continue
        if n == 3:
            order, tree = (0, 1, 2), ()
        else:
            dims = {}
            for idx, a in zip(indices, x):
                dims.update(zip(idx, a.shape))
            indices, tree, order = _plan(indices, tuple(dims[i] for i in sorted(dims)))
        for i, j, out in tree:
            x.append(contract(xp, x[i], x[j], indices[i], indices[j], out))
            wanted.append(wanted[i] or wanted[j])
        # The quadratic SS, DD, TT terms are Hermitian. Within one
        # spin block, both equal projected amplitude derivatives can
        # be accumulated with a single contraction.
        quadratic = n == 3 and blocks[1] == blocks[2]
        if quadratic:
            wanted[2] = False
        need = energy
        for pos, k in enumerate(order):
            if not (wanted[k] or need and (not wrt or not any(wanted))):
                continue
            i, j = order[pos - 2], order[pos - 1]
            d = contract(xp, x[i], x[j], indices[i], indices[j], indices[k])
            if need:
                value += factor * xp.vdot(x[k], d)
                need = False
            if not wanted[k]:
                break
            if k < n:
                bars[blocks[k]] += (2 * factor if quadratic and k == 1 else factor) * d
                continue
            a, b, out = tree[k - n]
            for p, q in ((a, b), (b, a)):
                if wanted[p]:
                    bars[blocks[p]] += factor * contract(xp, d, x[q], out, indices[q], indices[p])
    return float(value)
