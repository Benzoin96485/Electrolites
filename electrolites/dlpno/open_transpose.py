"""Matrix-free local occupied-Fock products for open shells.

For LMP2 we inject the seed into the allowed upper triangle and extract
the antisymmetric difference. For iterative triples the spin projection
is the same on both sides. Both use one overlap on each virtual axis.
"""
from collections import defaultdict

import numpy as np


class OverlapTranspose:
    """Pack local links by source and target rank. No global Jacobian."""

    def __init__(self, state, entries, diagonal, *, order):
        self.order = order
        self.diagonal = diagonal
        self.groups = defaultdict(list)
        offsets = {}
        indices, transpose_indices = [], []
        offset = 0
        for key, ix in entries.items():
            offsets[key] = offset
            if order == 2:
                n = state.nv(state._sp(key))
                indices.append(offset+ix[0]*n+ix[1])
                transpose_indices.append(offset+ix[1]*n+ix[0])
                offset += n*n
            else:
                indices.append(offset+np.flatnonzero(ix))
                offset += ix.size
        self.size = offset
        self.indices = np.concatenate(indices)
        self.transpose_indices = np.concatenate(transpose_indices) if order == 2 else None
        for key in entries:
            if order == 2:
                p = state._sp(key)
                for (i, j), q, f in state._mp2_links(*key):
                    other = (i, j) if i < j else (j, i)
                    self._link(offsets[key], offsets[other], state.S(p, q), -f if i < j else f)
            else:
                p = state.tp[state._sot_trip[key]]
                for other, f in state._triples_links(key, entries):
                    q = state.tp[state._sot_trip[other]]
                    self._link(offsets[key], offsets[other], state.S(p, q), -f)

    def _link(self, source, target, overlap, weight):
        self.groups[overlap.shape].append((source, target, overlap.T, weight))

    def build(self, xp, *, forward=False):
        if forward and self.order != 3:
            raise ValueError('Forward overlap batches require triples spin masks')
        return _Action(self, xp, forward)

    def solve_triples(self, state, masks, xp):
        """Simultaneous Jacobi steps from the tight T0 guess.

        Only convergence scalars and the final amplitudes leave the device.
        The host tape independently evaluates the residual at the root.
        """
        def pack(blocks):
            return xp.asarray(np.concatenate([blocks[k][m] for k, m in masks.items()]))

        opt = state.opt
        x, w = pack(state.T3), pack(state.W3)
        energy_weights = (w + pack(state.V3)) / 6.
        # Reference RMS includes the spin-forbidden zero entries.
        sizes = xp.asarray([m.size for m in masks.values()])
        groups = xp.asarray(np.repeat(np.arange(len(masks)), [m.sum() for m in masks.values()]))
        previous = 0.
        action = self.build(xp, forward=True)
        try:
            for _ in range(opt['MAXITER']):
                r = w + action.apply(x)
                x = x - r / action.diagonal
                norms = xp.zeros(len(masks))
                xp.add.at(norms, groups, r*r)
                rms = xp.sqrt(xp.max(norms / sizes))
                energy = energy_weights @ x
                done = (rms < opt['R_CONVERGENCE']) & (abs(energy-previous) < opt['E_CONVERGENCE'])
                if bool(done):
                    action.statistics.update(rms=float(rms), energy_change=float(energy-previous))
                    return x if xp is np else x.get(), action.statistics
                previous = energy
        finally:
            action.close()
        # Simultaneous updates need not converge for every Fock coupling.
        # Leave the initial T0 state untouched for the sequential solver.
        return None, action.statistics


class _Action:
    def __init__(self, plan, xp, forward):
        self.xp = xp
        self.order = plan.order
        self.indices = xp.asarray(plan.indices)
        self.reverse_indices = (xp.asarray(plan.transpose_indices)
                                if plan.transpose_indices is not None else None)
        self.diagonal = xp.asarray(plan.diagonal)
        self.source = xp.zeros(plan.size)
        self.target = xp.zeros(plan.size)
        self.batches = []
        for (n, m), group in plan.groups.items():
            # Bound temporary tensors even when many pairs have equal rank.
            batch = max(1, (32 << 20) // (32 * max(n, m)**self.order))
            for begin in range(0, len(group), batch):
                src, dst, matrices, weights = zip(*group[begin:begin+batch])
                if forward:
                    src, dst = dst, src
                    matrices = [s.T for s in matrices]
                self.batches.append((xp.asarray(src), xp.asarray(dst),
                                     xp.asarray(np.stack(matrices)), xp.asarray(weights)))
        kind = 'overlap_forward' if forward else 'overlap_transpose'
        self.statistics = dict(backend=xp.__name__, kind=kind,
                               order=self.order, calls=0, batches=len(self.batches),
                               links=sum(map(len, plan.groups.values())),
                               expanded_size=plan.size)

    def __call__(self, vector):
        result = self.apply(self.xp.asarray(vector))
        return result if self.xp is np else result.get()

    def apply(self, seed):
        xp = self.xp
        self.statistics['calls'] += 1
        # Unselected entries in the source remain zero across calls.
        self.source[self.indices] = seed
        self.target.fill(0.)
        for source, target, s, w in self.batches:
            batch, m, n = s.shape
            value = self.source[source[:, None] + xp.arange(n**self.order)]
            value = value.reshape((batch,) + (n,)*self.order)
            # After each product move the new virtual axis to the end.
            for _ in range(self.order):
                out = s @ value.reshape(batch, n, -1)
                value = xp.moveaxis(out.reshape((batch, m)+value.shape[2:]), 1, -1)
            ix = target[:, None] + xp.arange(m**self.order)
            xp.add.at(self.target, ix, value.reshape(batch, -1)*w[:, None])
        result = self.diagonal*seed + self.target[self.indices]
        if self.reverse_indices is not None:
            result -= self.target[self.reverse_indices]
        return result

    def close(self):
        self.batches.clear()
