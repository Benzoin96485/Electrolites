"""Stream omitted double excitations in the spin-conserving determinant metric."""
import numpy as np

from ._local_uee_pair_global import _weights
from ._local_uee_pair_space import Space


def _modes(x, q, limit):
    """Leading directions on one particle leg, orthogonal to its frame."""
    m = x.reshape(-1, len(q))
    m = m - (m @ q) @ q.T
    _, sigma, vt = np.linalg.svd(m, full_matrices=False)
    count = min(limit, len(q)-q.shape[1], np.count_nonzero(sigma > 1e-13))
    return vt[:count].T.copy(), sigma[:count]**2


class Select:
    """Rank residual modes by weight, keeping both legs of a new pair."""
    def __init__(self, space, add, coverage, tie_tol=1e-12):
        self.tie_tol = tie_tol
        self.space, self.add, self.coverage = space, add, coverage
        self.modes, self.candidates = {}, []

    def observe(self, p, error):
        if p.q.shape[0] == p.q.shape[1] and p.r.shape[0] == p.r.shape[1]:
            return
        # The squared norm per independent same-spin pair is half its
        # Frobenius norm. Share the unlike-spin weight between both legs.
        z = np.vstack(error)
        frames = self.space.frames[p.key]
        directions, mass = [], []
        for q, x in zip(frames, (z.swapaxes(1, 2), z)):
            # An empty wedge needs two vectors before it adds a determinant.
            cap = max(self.add, 2) if p.same and not q.shape[1] else self.add
            vecs, weight = _modes(x, q, cap)
            directions.append(vecs)
            mass.append(weight)
        self.modes[p.key] = directions
        # Unite the initial increments of an absent block, otherwise select
        # each leg separately. Within a leg, weights already decrease by rank.
        start = tuple(2-q.shape[1] if p.same else int(q.shape[1] == 0) for q in frames)
        if p.size:
            start = (0,)*len(frames)
        elif any(n > len(w) for n, w in zip(start, mass)):
            return
        else:
            w = sum(a[:n].sum() for n, a in zip(start, mass))
            self.candidates.append((-w, p.key, start))
        for i, (a, offset) in enumerate(zip(mass, start)):
            for k in range(offset, len(a)):
                counts = tuple(k+1 if j == i else start[j] for j in range(len(mass)))
                self.candidates.append((-a[k], p.key, counts))

    def finish(self):
        if not self.candidates:
            return self.space
        goal = self.coverage*sum(-z[0] for z in self.candidates)
        selected, keep, boundary = 0., {}, None
        for neg, key, counts in sorted(self.candidates):
            # A previously empty rectangular block has identical left and
            # right singular values for a single Lambda residual. Cutting
            # between its two legs loses the whole next singular component
            # and can make a roundoff error decide which leg survives.
            if boundary is not None and -neg < boundary*(1.-self.tie_tol):
                break
            last = keep.get(key, (0,)*len(counts))
            keep[key] = tuple(max(i, j) for i, j in zip(counts, last))
            selected -= neg
            if boundary is None and self.coverage < 1 and selected >= goal:
                boundary = -neg
        frames = self.space.frames.copy()
        for key, counts in keep.items():
            frames[key] = tuple(
                np.linalg.qr(np.column_stack((q, x[:, :n])))[0] if n else q
                for q, x, n in zip(frames[key], self.modes[key], counts)
            )
        return Space(self.space.occupied, self.space.nvir, frames)


def assess(op, rows, *, energies=None, offsets=None, add=0, coverage=1., model=None,
           tie_tol=1e-12):
    """Return norms and an optional larger space, at fixed ground amplitudes.

    rows holds (right, left) excitation rows or (None, Lambda). For
    Lambda supply the singles part of the inhomogeneous equation including
    the disconnected transpose product. The doubles source is just G.
    """
    sp = op.space
    select = Select(sp, add, coverage, tie_tol) if add else None
    eyes = tuple(map(np.eye, sp.nvir))
    sides = []
    for left, vectors in enumerate(rows):
        if vectors is None:
            continue
        y, args = op.start(vectors, bool(left))
        scale = np.ones(len(vectors))
        if energies is None:
            for a, x in zip(y, offsets):
                a += x
        else:
            scale = np.linalg.norm(vectors, axis=1)
            for a, x in zip(y, args[0]):
                a -= energies[:, None, None]*x
        total = sum(np.sum(a*a, axis=(1, 2)) for a in y)
        sides.append((bool(left), args, total, scale))
    for index, p in enumerate(sp.pairs):
        s, t, i, j = p.key
        errors = []
        for left, args, total, scale in sides:
            a = op.pair(p.key, eyes[s], eyes[t], args, left)
            if energies is None:
                a += op.h.g(s, t)[i, j]
            elif p.size:
                a -= energies[:, None, None]*(p.q @ args[1][p.key] @ p.r.T)
            total += _weights(p.key)*np.sum(a*a, axis=(1, 2))
            if select or model is not None:
                errors.append(a/scale[:, None, None])
        if model is not None:
            errors = model.observe(index, p, errors)
        if select and errors is not None:
            select.observe(p, errors)
    error = np.maximum.reduce([np.sqrt(t)/s for _, _, t, s in sides])
    return error, select.finish() if select else sp
