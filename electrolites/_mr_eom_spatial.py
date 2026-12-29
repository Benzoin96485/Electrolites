"""MR-EOM transforms using spatial tensors instead of particle sectors."""

from functools import lru_cache
from math import prod

import numpy as np

from ._mr_eom_diagrams import ACTIVE, ALL, CORE, OCC, VIRTUAL, expressions


@lru_cache(maxsize=8192)
def _path(labels, shapes, limit):
    """Pick a binary contraction tree with a bound on every intermediate.

    Every label occurs exactly twice including the final output. The boundary
    of a group of operands is therefore the symmetric difference of their
    labels. A subset DP is small here, with at most seven input tensors.
    """
    extent = {i: d for ix, shape in zip(labels, shapes) for i, d in zip(ix, shape)}
    boundary = {1 << i: frozenset(s) for i, s in enumerate(labels)}
    top = sum(boundary)
    best = {k: (0, ()) for k in boundary}

    def size(seq):
        return prod(extent[i] for i in seq)

    for group in range(1, top + 1):
        if group in boundary:
            continue
        bit = group & -group
        rest = group - bit
        boundary[group] = boundary[bit] ^ boundary[rest]
        if size(boundary[group]) > limit:
            continue
        scores = []
        # Visit each unordered partition just once.
        left = rest
        while left:
            right = group - left
            if left in best and right in best:
                a, b = best[left], best[right]
                cost = size(boundary[left] | boundary[right])
                if boundary[left].isdisjoint(boundary[right]):
                    cost *= 3  # discourage outer products
                scores.append((a[0] + b[0] + cost, a[1] + b[1] + ((left, right),)))
            left = (left - 1) & rest
        if scores:
            best[group] = min(scores)
    if top not in best:
        raise MemoryError(
            f"No spatial contraction path fits {limit} elements: {labels}"
        )
    order = [1 << j for j in range(len(labels))]
    route = ["einsum_path"]
    for i, j in best[top][1]:
        route.append((order.index(i), order.index(j)))
        order.remove(i)
        order.remove(j)
        order.append(i + j)
    return route


# During an iterative solve only the residual projections enter the update.
# The one-body T residual also needs W[v,a,a,a] for its cumulant contraction.
_TARGETS = {
    "T": (
        (VIRTUAL, OCC),
        (VIRTUAL, VIRTUAL, OCC, OCC),
        (VIRTUAL, ACTIVE, ACTIVE, ACTIVE),
        (ACTIVE, VIRTUAL, ACTIVE, ACTIVE),
    ),
    "SXD": ((VIRTUAL, ACTIVE, OCC, OCC), (ACTIVE, VIRTUAL, OCC, OCC)),
    "U": ((ACTIVE, ACTIVE, CORE, CORE),),
}


@lru_cache(maxsize=12)
def _plan(name, n, nc, no, partial, alternate=False):
    """Prepare einsum paths and slices without holding any molecular data."""
    if alternate and not partial:
        raise ValueError("Alternative links are defined only for the SXD residual")
    window = {
        CORE: slice(0, nc),
        ACTIVE: slice(nc, no),
        VIRTUAL: slice(no, n),
        OCC: slice(0, no),
        ALL: slice(0, n),
    }
    plan = []
    for weight, args, (out, spaces) in expressions(name, alternate):
        for target in _TARGETS[name] if partial else (spaces,):
            if len(target) != len(spaces):
                continue
            subset = {i: a & b for i, a, b in zip(out, spaces, target)}
            if not all(subset.values()):
                continue
            dest = tuple(window[subset[i]] for i in out)
            if any(x.start == x.stop for x in dest):
                continue
            indices = tuple(labels for _, labels, _ in args)
            operands = []
            shapes = []
            for typ, labels, support in args:
                key = tuple(
                    window[subset.get(i, mask)] for i, mask in zip(labels, support)
                )
                shapes.append(tuple(s.stop - s.start for s in key))
                operands.append(((typ, len(labels) // 2), key))
            if not all(all(d) for d in shapes):
                continue
            spec = ",".join(indices) + "->" + out
            route = _path(indices, tuple(shapes), n**4)
            plan.append((weight, operands, spec, route, dest))
    return plan


class SpatialAlgebra:
    """Retain KM coefficients 0, 1 and 2 in the spatial representation.

    Two-body tensors store the opposite-spin block in creation-first order.
    Only the occupied part of the density and its cumulant is needed.
    """

    partial = True

    def __init__(self, n, dm1, dm2, nc, no):
        self.n, self.nc, self.no = n, nc, no
        self.d = 0.5 * dm1
        o = slice(no)
        pair = dm2[o, o, o, o]
        pair = (2 * pair + pair.swapaxes(2, 3)) / 6.0
        self.gamma = (np.ones(1), self.d, pair)
        d = self.d[o, o]
        self.lambda2 = pair - np.einsum("ik,jl->ijkl", d, d)

    @staticmethod
    def one(h):
        return h

    @staticmethod
    def two(w):
        return w

    @staticmethod
    def spatial_one(h):
        return h

    @staticmethod
    def spatial_two(w, block=Ellipsis):
        return w[block]

    @staticmethod
    def prepare(km):
        return km

    def _fock(self, w):
        o = slice(self.no)
        d = self.d[o, o]
        return 2 * np.einsum("piqj,ij->pq", w[:, o, :, o], d) - np.einsum(
            "pijq,ij->pq", w[:, o, o, :], d
        )

    def _energy(self, h, w):
        o = slice(self.no)
        pair = self.gamma[2]
        return (
            2 * np.sum(h * self.d)
            + 2 * np.einsum("ijkl,ijkl", w[o, o, o, o], pair)
            - np.einsum("ijlk,ijkl", w[o, o, o, o], pair)
        )

    def normal(self, op):
        e, h, w = op
        return [e + self._energy(h, w), h + self._fock(w), w]

    def bare(self, km):
        e, f, w = km
        h = f - self._fock(w)
        return [e - self._energy(h, w), h, w]

    def projected(self, km):
        """One spin component of <E_ia H>."""
        a = slice(self.nc, self.no)
        _, f, w = km
        lam = self.lambda2[a, a, a, a]
        out = f @ self.d.T
        out[:, a] += np.einsum(
            "pjkl,ijkl->pi", w[:, a, a, a], 2 * lam - lam.swapaxes(2, 3)
        )
        return out

    def action(self, km, one, two, name, partial=False):
        ops = {
            ("H", 1): km[1],
            ("H", 2): km[2],
            ("Y", 1): one,
            ("Y", 2): two,
            ("d", 1): self.d,
            ("L", 2): self.lambda2,
        }
        result = [x.copy() for x in km]
        w = np.zeros_like(km[2])
        for weight, args, spec, route, dest in _plan(
            name, self.n, self.nc, self.no, partial
        ):
            arrays = [ops[k][ix] for k, ix in args]
            value = np.einsum(spec, *arrays, optimize=route)
            if len(dest) == 4:
                w[dest] += weight * value
            elif dest:
                result[1][dest] += weight * value
            else:
                result[0] += weight * value
        # A pair of open spin paths contributes to both orientations of
        # a two-body vertex, whose definition includes a factor of 1/2.
        result[2] += w
        result[2] += w.transpose(1, 0, 3, 2)
        return result
