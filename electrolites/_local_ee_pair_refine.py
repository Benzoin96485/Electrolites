"""Rank selection over all EE pairs from streamed, normalized residuals."""
import numpy as np

from ._local_eom_space import LocalSpace


class Bulk:
    """Choose a global fraction of the residual weight available this step."""
    def __init__(self, space, add, coverage, tie_tol=None):
        self.tie_tol = tie_tol
        self.space, self.add, self.coverage = space, add, coverage
        self.rows, self.candidates = {}, []

    def observe(self, p, samples):
        sp, q = self.space, p.q
        i, j, k = p.i, p.j, q.shape[1]
        if k == sp.nvir:
            return
        # Include both particle legs. For an isometric packing, each
        # off-diagonal ordered pair occurs twice in the squared norm.
        stack = [x for side in samples for x in side if x is not None]
        z = np.vstack(stack)
        z = np.vstack((z, z.swapaxes(1, 2))).reshape(-1, sp.nvir)
        z -= (z @ q) @ q.T
        _, sigma, vt = np.linalg.svd(z, full_matrices=False)
        r = min(self.add, sp.nvir-k, np.count_nonzero(sigma > 1e-13))
        if not r:
            return
        self.rows[i, j] = vt[:r].copy()
        for a in range(r):
            # Delta in independent coordinates on adding one virtual.
            # A triplet ii pair needs two directions before it is active.
            d = k+a
            if i == j:
                cost = max(1, d+int(not sp.triplet))
            else:
                cost = (3 if sp.triplet else 2)*d+1
            w = (1 if i == j else 2)*sigma[a]**2
            self.candidates.append((-w/cost, i, j, a, w))

    def finish(self):
        sp, n = self.space, self.space.nocc
        if not self.candidates:
            return sp
        chosen = {}
        mass = sum(z[-1] for z in self.candidates)
        selected, cutoff = 0., None
        for neg, i, j, a, weight in sorted(self.candidates):
            if cutoff is not None and -neg < cutoff:
                break
            chosen[i, j] = a+1
            selected += weight
            if cutoff is None and self.coverage < 1. and selected >= self.coverage*mass:
                if self.tie_tol is None:
                    break
                cutoff = -neg*(1.-self.tie_tol)
        blocks = list(sp.domains.blocks)
        for (i, j), count in chosen.items():
            q, rows = blocks[i*n+j], self.rows[i, j]
            new = np.linalg.qr(np.column_stack((q, rows[:count].T)))[0]
            blocks[i*n+j] = blocks[j*n+i] = new
        return type(sp)(LocalSpace('IP', sp.occupied, tuple(blocks)), sp.triplet)
