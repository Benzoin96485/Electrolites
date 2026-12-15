"""Optional bounded-block preconditioner for the host open-shell CCSD solve."""

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .reverse import primal


def _groups(state, limit):
    """Pack spin-allowed singles in spatial LMO order with a fixed size cap."""
    columns, size = {}, 0
    for x in range(state.n):
        p = state.pl.ij[x, x]
        for spin in (0, 1):
            i = state.so_index.get((x, spin))
            if i is None:
                continue
            virtual = state._vslice(p, spin)
            width = virtual.stop-virtual.start
            if not 0 < width <= limit:
                continue
            if size+width > limit:
                yield columns, size
                columns, size = {}, 0
            columns[i] = p, virtual, slice(size, size+width)
            size += width
    if columns:
        yield columns, size


def _jacobian(state, columns, size):
    """Derivative of the projected dressed F_ai at zero singles."""
    h = np.zeros((size, size))
    for I, (p, active, rows) in columns.items():
        d = state.cc[p]
        i = d['pos'][I]
        b, f, o = primal(d['B']), primal(d['f']), d['o']
        a = slice(o+active.start, o+active.stop)
        for J, j in d['pos'].items():
            if J not in columns:
                continue
            q, source, cols = columns[J]
            # (ai|jc) - (ac|ji) - delta_ac F_ji + delta_ij F_ac,
            # followed by the map from J's singles space into I's.
            v = b[:, a, i].T @ b[:, j, o:] - np.einsum('Qac,Q->ac', b[:, a, o:], b[:, j, i])
            v[np.arange(len(v)), np.arange(active.start, active.stop)] -= f[j, i]
            if I == J:
                v += f[a, o:]
            h[rows, cols] = v @ primal(state.S(p, q))[:, source]
    return h


def _factors(state, limit):
    floor = getattr(state, 'singles_floor', 0.)
    for columns, size in _groups(state, limit):
        h = _jacobian(state, columns, size)
        if floor:
            # Bound the inverse along soft modes without changing the
            # singular vectors or the equations whose root is sought.
            u, s, vt = np.linalg.svd(h, full_matrices=False)
            if s[-1] < floor:
                h = (u*np.maximum(s, floor)) @ vt
        elif np.linalg.cond(h) >= 1.e12:
            continue
        yield columns, lu_factor(h)


def coupled_singles(state, limit=256):
    """Factor once. Oversized and unregularized singular blocks use the diagonal."""
    blocks = list(_factors(state, limit))

    def solve(residuals):
        steps = {}
        for columns, lu in blocks:
            rhs = np.concatenate([residuals[i][a] for i, (_, a, _) in columns.items()])
            delta = lu_solve(lu, rhs)
            for i, (_, active, rows) in columns.items():
                steps[i] = np.zeros_like(residuals[i])
                steps[i][active] = delta[rows]
        return steps

    return solve


def singles_transpose(state, singles, limit=256):
    """Apply the transposed approximate inverse in packed CCSD coordinates."""
    offsets = np.cumsum([0]+[a.stop-a.start for a in singles])
    blocks = []
    for columns, lu in _factors(state, limit):
        indices = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in columns])
        blocks.append((indices, lu))

    def precondition(vector, diagonal):
        result = vector/diagonal
        for indices, lu in blocks:
            result[indices] = lu_solve(lu, vector[indices], trans=1)
        return result

    return precondition
