"""Array budget and streamed Coulomb blocks for MP5."""

from dataclasses import dataclass
from math import prod

import numpy as np

from ._population import host


@dataclass(frozen=True)
class Storage:
    estimate: int
    device: int
    width: int | None
    peak: int


def estimate(space, nao, naux, density, width):
    """Estimate the largest of the tensor, AO and derivative stages."""
    h = tile = peak = 0
    for key, shape in space.eri_shapes.items():
        if width is not None and key.lower() == "vvvv":
            tile = max(tile, min(width, shape[0]) * prod(shape[1:]))
        else:
            h += prod(shape)
            peak = max(peak, prod(shape))
    t = sum(map(prod, space.shapes.values()))
    peak = max(peak, tile, max(map(prod, space.shapes.values()), default=0))
    tensor = (2 if density else 1) * (h + t + tile) + 10 * peak
    if naux is None:
        pair = nao * (nao + 1) // 2
        packed = (1 if space.restricted else 3) * pair**2
        ao = (12 if space.restricted else 16) * pair**2 if density else 2 * packed + nao**4
    else:
        packed = (1 if space.restricted else 2) * naux * nao**2
        ao = (10 if density else 4) * packed + 5 * naux**2
    # The streamed transpose accumulates directly into the derivative
    # of the packed ERIs or fitted factors during the tensor stage.
    retained = packed * (2 if density and width is not None else 1)
    device = tensor if naux is None else tensor + (2 if density else 1) * packed
    return Storage(int(8 * max(tensor + retained, ao + h)), int(8 * device), width, peak)


def choose(space, nao, naux, density, width, budget, device):
    """Use dense blocks when possible, then the widest tile that fits."""

    def size(block):
        return estimate(space, nao, naux, density, block)

    def fits(plan):
        return plan.estimate <= budget and plan.device <= device

    largest = max((s[0] for k, s in space.eri_shapes.items() if k.lower() == "vvvv"), default=0)
    dense = size(None)
    if (width is None or width >= largest) and fits(dense):
        return dense
    minimum = size(1) if largest else dense
    if minimum.estimate > budget:
        raise MemoryError(
            f"MP5 minimum estimate {minimum.estimate/1e6:.3g} MB exceeds {budget/1e6:.3g} MB"
        )
    if minimum.device > device:
        raise MemoryError(
            f"MP5 device estimate {minimum.device/1e6:.3g} MB exceeds available memory"
        )
    lo, hi = 1, min(width or largest, largest)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(size(mid)):
            lo = mid
        else:
            hi = mid - 1
    return size(lo)


class Tiles:
    """Generate virtual slices and immediately transform their derivatives."""

    def __init__(self, xp, ints, bar, storage):
        self.xp, self.ints, self.bar = xp, ints, bar
        self.width, self.peak = storage.width, storage.peak

    def __call__(self, key, derivative):
        xp, ints = self.xp, self.ints
        s, u = int(key[0].isupper()), int(key[2].isupper())
        q = slice(ints.nocc[s], ints.nmo[s])
        r = slice(ints.nocc[u], ints.nmo[u])
        for a in range(q.start, q.stop, self.width):
            p = slice(a, min(a + self.width, q.stop))
            if hasattr(ints, "b"):
                # Only form B[p,q,P] B[r,t,P] for the requested tile.
                g = xp.asarray(ints._get(s, p, q, u, r, r))
            else:
                # A single indexed gather avoids a full row intermediate
                # even when the spin pair is stored in transposed order.
                x, y = ints.idx[s][p, q], ints.idx[u][r, r]
                eri = ints.eri[0, 1].T if (s, u) == (1, 0) else ints.eri[s, u]
                g = xp.asarray(eri[np.ix_(x.ravel(), y.ravel())].reshape(x.shape + y.shape))
            dg = xp.zeros_like(g) if derivative else None
            yield slice(a - q.start, p.stop - q.start), g, dg
            if derivative:
                self.bar.add(s, p, q, u, r, r, dg if hasattr(ints, "b") else host(dg))
