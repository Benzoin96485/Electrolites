"""Cost-aware bulk selection of IP and EA virtual directions."""
from dataclasses import replace
from heapq import heappop, heappush

import numpy as np


class _Leg:
    """Leading singular vectors orthogonal to the existing particle frame."""
    def __init__(self, q, z, add):
        self.frame, self.used = q, 0
        self.weights = np.empty(0)
        if q.shape[1] == len(q):
            return
        x = z.reshape(-1, len(q))
        x = x-(x @ q) @ q.T
        _, sigma, vt = np.linalg.svd(x, full_matrices=False)
        r = min(len(q)-q.shape[1], add, np.count_nonzero(sigma > 1e-13))
        self.weights = sigma[:r]**2
        self.rows = vt[:r].copy()

    @property
    def rank(self):
        return self.frame.shape[1]+self.used

    @property
    def weight(self):
        return self.weights[self.used] if self.used < len(self.weights) else 0.

    def result(self):
        if not self.used:
            return self.frame
        x = np.column_stack((self.frame, self.rows[:self.used].T))
        return np.linalg.qr(x)[0]


class _Group:
    """A hole pair in IP or one hole in EA, with one or two independent legs."""
    def __init__(self, slots, legs, kind):
        self.slots, self.legs, self.kind = slots, legs, kind

    def offer(self, tie_tol=None):
        """Next block gain, cost and leg increments. Charge actual new coordinates."""
        x = self.legs[0]
        k = x.rank
        if self.kind == 'ip':
            return x.weight, len(self.slots), (1,)
        if self.kind == 'square':
            return x.weight, 2*k+1, (1,)
        if self.kind == 'wedge':
            if k == 0:
                return (sum(x.weights[:2]) if len(x.weights) >= 2 else 0.), 1, (2,)
            return x.weight, k, (1,)
        y = self.legs[1]
        nr = y.rank
        if k == nr == 0:
            gain = x.weight+y.weight if x.weight and y.weight else 0.
            return gain, 1, (1, 1)
        if tie_tol is not None and k and nr and x.weight and y.weight:
            a, b = x.weight/nr, y.weight/k
            if min(a, b) >= max(a, b)*(1.-tie_tol):
                # Preserve tied marginal directions as one rectangle.
                # Both legs gain the corner determinant only once.
                return x.weight+y.weight, k+nr+1, (1, 1)
        if k == 0 or (nr and x.weight*k >= y.weight*nr):
            return x.weight, nr, (1, 0)
        return y.weight, k, (0, 1)

    def put(self, blocks):
        if not any(x.used for x in self.legs):
            return
        frames = tuple(x.result() for x in self.legs)
        for slot in self.slots:
            blocks[slot] = frames if self.kind in ('wedge', 'mixed') else frames[0]


class Bulk:
    """Select directions by variance per incremental doubles coordinate."""
    def __init__(self, space, add, coverage, tie_tol=None):
        self.tie_tol = tie_tol
        self.space, self.add, self.coverage = space, add, coverage
        self.groups = []

    def ip(self, slots, q, rows):
        # RHF ordered partners share the virtual frame but use separate
        # coefficients. UHF contains only independent spin determinants.
        self.groups.append(_Group(slots, (_Leg(q, np.vstack(rows), self.add),), 'ip'))

    def ea(self, p, frame, rows):
        z = np.vstack(rows)
        if not isinstance(frame, tuple):
            x = _Leg(frame, np.vstack((z, z.swapaxes(1, 2))), self.add)
            item = _Group((p,), (x,), 'square')
        elif len(frame) == 1:
            # Each entry of a skew matrix occurs twice, once on each
            # particle leg. An empty exterior square needs two virtuals.
            q = frame[0]
            count = max(2, self.add) if not q.shape[1] else self.add
            item = _Group((p,), (_Leg(q, z, count),), 'wedge')
        else:
            x = _Leg(frame[0], z.swapaxes(1, 2), self.add)
            y = _Leg(frame[1], z, self.add)
            item = _Group((p,), (x, y), 'mixed')
        self.groups.append(item)

    def finish(self):
        heap = []

        def push(i):
            gain, cost, step = self.groups[i].offer(self.tie_tol)
            if gain:
                heappush(heap, (-gain/cost, i, gain, step))

        total = 0.
        for i, group in enumerate(self.groups):
            total += sum(np.sum(leg.weights) for leg in group.legs)
            push(i)
        selected, cutoff = 0., None
        while heap:
            neg, i, gain, step = heappop(heap)
            if cutoff is not None and -neg < cutoff:
                break
            for leg, delta in zip(self.groups[i].legs, step):
                leg.used += delta
            selected += gain
            if cutoff is None and self.coverage < 1 and selected >= self.coverage*total:
                if self.tie_tol is None:
                    break
                cutoff = -neg*(1.-self.tie_tol)
            # In a rectangular EA domain both marginal costs can change.
            push(i)
        blocks = list(self.space.blocks)
        for group in self.groups:
            group.put(blocks)
        return replace(self.space, blocks=tuple(blocks))
