"""External Fock increments and retained sources of the spin-pair Lambda equation."""
import numpy as np

from ._local_eom_external import FockFrames
from ._local_eom_ri_factors import contract as ein
from ._local_uee_pair_direct import _ladder, _mixed, _symmetry
from ._local_uee_pair_global import _adjoint_21, _to_singles, _weights
from ._local_uee_pair_projected import _edges
from ._local_uee_pair_space import reverse


class FockModel(FockFrames):
    """One split spin Fock inverse on each pair of omitted virtuals."""

    def __init__(self, ref, min_gap, response=None):
        if (isinstance(min_gap, bool) or not isinstance(min_gap, (int, float, np.number))
                or not np.isrealobj(min_gap) or not np.isfinite(min_gap) or min_gap < 0):
            raise ValueError('min_gap must be finite and nonnegative')
        self.threshold = min_gap
        self.minimum = np.inf
        self.norm2 = 0.
        self.response = response
        self.gaps, self.residuals, self.norms = [], [], []
        super().__init__(ref.occupied, ref._fock)

    def correction(self, p, residual):
        """Omit only the retained rectangle, respecting the spin wedge."""
        s, t, i, j = p.key
        info = self.omitted(s, t, p.q, p.r, p.same, self.holes[s][i]+self.holes[t][j])
        if info is None:
            self.gaps.append(np.inf)
            self.residuals.append(0.)
            self.norms.append(0.)
            return None
        u, v, mask, d = info
        gap = float(d.min())
        if not gap > self.threshold:
            raise RuntimeError(f'Lambda external gap {gap:g} at spin pair {p.key} '
                               'is below the requested separation')
        self.minimum = min(self.minimum, gap)
        delta = np.zeros_like(residual)
        source = (u.T @ residual @ v)[mask]
        first = -source/d
        self.gaps.append(gap)
        self.residuals.append(np.linalg.norm(source))
        self.norms.append(np.linalg.norm(first))
        self.norm2 += first @ first
        delta[mask] = first
        if p.same:
            delta -= delta.T.copy()
        return u @ delta @ v.T

    def observe(self, index, p, errors):
        """Consume the sole unnormalized Lambda residual from assess()."""
        delta = self.correction(p, errors[0][0])
        if delta is None:
            return None
        if self.response is not None:
            self.response.accumulate(p.key, delta)
            self.response.accumulate(reverse(p.key), delta.T)
        return (delta[None],)


class Response:
    """Scatter ordered omitted Lambda blocks to a retained EE transpose row.

    Each input block uses the full virtual basis for both legs. A single
    occupied-column T strip serves the reduced maps and all requested
    properties. No full vector in the omitted determinant space is saved.
    """

    def __init__(self, h, space, singles, tile, properties=()):
        self.h, self.space, self.singles = h, space, singles
        self.tile, self.properties = tile, properties
        self.eye = tuple(map(np.eye, space.nvir))
        self.y = [np.zeros((1, *r.shape)) for r in singles]
        self.u = [np.zeros((n, n)) for n in space.nvir]
        self.w = [np.zeros((n, n)) for n in space.nocc]
        self.parts = {key: np.zeros((q.shape[1], r.shape[1]))
                      for key, (q, r) in space.blocks.items()}

    def accumulate(self, key, delta):
        s, t, i, j = key
        h, sp = self.h, self.space
        weight = _weights(key)
        d = h.d(s, t)[:, j]
        for prop in self.properties:
            prop.accumulate(key, delta, d)

        # Global one-body maps and the disconnected ground residual term.
        _adjoint_21(h, key, self.y, delta[None], self.tile)
        self.y[s][0, i] += delta @ self.singles[t][j]
        self.u[s] += weight*(delta @ d[i].T)
        self.w[s][:, i] -= weight*ein('mab,ab->m', d, delta)

        if not self.parts:
            return
        if key in self.parts:
            q, r = sp.blocks[key]
            self.parts[key] += q.T @ h.fv[s].T @ delta @ r
            self.parts[key] += .5*_ladder(h, key, q, r, self.eye[s], self.eye[t],
                                          delta[None], self.tile, True)[0]
        # The current omitted row is a forward target. Reverse its
        # occupied and particle-hole links to obtain the transpose.
        occ = h.occupied(*key)
        direct, cross = _mixed(h, key, False)
        for dst, q, r, m, occupied, mixed, other in _edges(sp.blocks, key):
            part, a = self.parts[dst], q.T @ delta
            if occupied:
                part += .5*weight*occ[dst[2:]]*(a @ r)
            if mixed:
                z = a @ direct[dst[1]][m] @ r
                part += z
                if dst[0] == dst[1]:
                    part -= z.T
            if other:
                part += q.T @ cross[m].T @ delta @ r

    def finish(self):
        h, sp = self.h, self.space
        out = np.empty((1, sp.size))
        u, w = ([a[None] for a in values] for values in (self.u, self.w))
        z = _to_singles(h, u, w, self.tile)
        sp._put_singles(out, [a+b for a, b in zip(self.y, z)])

        def oriented(key):
            s, t, i, j = key
            q, r = sp.blocks[key]
            g = h.g(s, t)[:, j] @ r
            return (self.parts[key]-q.T @ self.u[s] @ g[i]
                    +ein('m,mab->ab', self.w[s][:, i], q.T @ g))[None]

        for p in sp.pairs:
            if p.size:
                z = _symmetry(oriented(p.key), oriented(reverse(p.key)), p.same)
                sp._put(out, p, z)
        return out[0]
