"""Occupied-strip EE products, their algebraic adjoints and omitted residuals."""
import numpy as np

from ._local_ee_pair_global import from_theta, gamma, gamma_adjoint, to_theta
from ._local_eom_ri_action import ladder
from ._local_eom_ri_factors import contract as ein
from ._local_eom_space import LocalSpace, _extend


def _theta(a, d):
    if d:
        return {p: x+d[p] for p, x in a.items()}
    return {p: 2*x-x.swapaxes(1, 2) for p, x in a.items()}


def _couple(ya, yd, z, src, a, d, theta, s, c, b, left):
    """One Wovvo/Wovov link. z collects the adjoint of theta on the left."""
    x = a[src]
    ya -= s @ x @ b.T+b @ x @ s.T
    if left:
        z += s @ x @ c.T
        if yd is not None:
            z += s @ d[src] @ (c-b).T
            ya -= s @ d[src].swapaxes(1, 2) @ b.T
    else:
        ya += s @ theta[src] @ c.T
        if yd is not None:
            yd += s @ theta[src] @ (c-b).T-b @ x.swapaxes(1, 2) @ s.T


def _finish(ya, yd, z):
    if z is not None:
        if yd is not None:
            ya += z
            yd += z
        else:
            ya += 2*z-z.swapaxes(1, 2)
    return ya, yd


def _symmetry(a, d, b, t, sign, left):
    a = a+sign*b.swapaxes(1, 2)
    if left:
        a *= .5
    if d is not None:
        d = d-t
        d -= d.swapaxes(1, 2).copy()
        if left:
            d *= .25
    return a, d


def _occupied(h, i, j, left):
    if left:
        w = h.z[:, i].T @ h.z[:, j]+ein('mncd,cd->mn', h.d, h.g[i, j])
        w[i] -= 2*h.lo[j]
    else:
        w = h.z[:, :, i].T @ h.z[:, :, j]+ein('mncd,cd->mn', h.g, h.d[i, j])
        w[i] -= 2*h.lo[:, j]
    return .5*w


def _self(h, q, p, x, left):
    """Both particle ladders and one-body particle term at a fixed hole pair."""
    c = q.T @ (h.c.swapaxes(1, 2) if left else h.c) @ p
    y = ladder(c, x, False, h.tile, np)
    g, t = (h.d, h.g) if left else (h.g, h.d)
    for k in range(len(h.t)):
        z = ein('rab,lab->rl', x, p.T @ g[k] @ p)
        y += ein('rl,lab->rab', z, q.T @ t[k] @ q)
    y *= .5
    y += (q.T @ p) @ x @ (p.T @ (h.lv if left else h.lv.T) @ q)
    return y


def _base(h, i, j, q, src, blocks, w, left):
    z = np.zeros((len(next(iter(src.values()))), q.shape[1], q.shape[1]))
    if (i, j) in blocks:
        z += _self(h, q, blocks[i, j], src[i, j], left)
    for (k, l), p in blocks.items():
        overlap = q.T @ p
        z += w[k, l]*(overlap @ src[k, l] @ overlap.T)
    return z


class Direct:
    """One target pair and its reverse at a time, in both spin sectors."""
    def __init__(self, h, space):
        self.h, self.space = h, space
        self.spin = 0 if space.triplet else 2
        self._last = self._column = None

    def _mixed(self, j, left):
        if self._last != (j, left):
            self._column = self.h.row(j) if left else self.h.column(j)
            self._last = j, left
        return self._column

    def _orientation(self, i, j, q, args, left):
        h, sp = self.h, self.space
        x, a, d, theta, u, r = args
        column = self._mixed(j, left)
        if left:
            common = np.zeros((len(x), q.shape[1], q.shape[1]))
            z = to_theta(h, i, j, q, x, u, r)
        else:
            common = gamma(h, i, j, q, x, u, r, column)
            z = None
        ya = common.copy()
        yd = common if sp.triplet else None
        if sp.blocks:
            w = _occupied(h, i, j, left)
            ya += _base(h, i, j, q, a, sp.blocks, w, left)
            if sp.triplet and i != j:
                yd += .5*_base(h, i, j, q, d, sp.blocks, w, left)
        wa, wb = column[-2:]
        for m in range(sp.nocc):
            if (i, m) not in sp.blocks:
                continue
            p = sp.blocks[i, m]
            s = q.T @ p
            c = q.T @ (wa[m].T if left else wa[m]) @ p
            b = q.T @ (wb[m].T if left else wb[m]) @ p
            _couple(ya, yd, z, (i, m), a, d, theta, s, c, b, left)
        return _finish(ya, yd, z)

    def _start(self, rows, left):
        sp, h = self.space, self.h
        x, a, d = sp._split(rows, left)
        if left:
            theta = None
            y, u, r = gamma_adjoint(h, x, a, d, sp.blocks, self.spin)
        else:
            theta = _theta(a, d)
            y, u, r = from_theta(h, x, theta, sp.blocks, self.spin)
        return (h.u @ y).reshape(len(x), -1), (x, a, d, theta, u, r)

    def _pair(self, p, q, args, left):
        i, j, sign = p.i, p.j, self.space.sign
        a, d = self._orientation(i, j, q, args, left)
        b, t = (a, d) if i == j else self._orientation(j, i, q, args, left)
        return _symmetry(a, d, b, t, sign, left)

    def apply(self, rows, left):
        y = np.empty_like(rows)
        y[:, :self.space.ns], args = self._start(rows, left)
        for p in self.space.pairs:
            if p.size:
                self.space._put(y, p, *self._pair(p, p.q, args, left))
        return y

    def assess(self, roots, add=0, *, observers=()):
        """Full norms of right and optional left residuals, without a full vector."""
        sp = self.space
        n, v = sp.nocc, sp.nvir
        blocks = list(sp.domains.blocks)
        modes = [False] if roots.left is None else [False, True]
        stream, errors = [], []
        for left in modes:
            x = roots.left if left else roots.right
            x = x/np.linalg.norm(x, axis=1)[:, None]
            y, args = self._start(x, left)
            errors.append(np.sum((y-roots.energies[:, None]*x[:, :sp.ns])**2, axis=1))
            stream.append(args)
        for p in sp.pairs:
            q, i, j = p.q, p.i, p.j
            new, samples = [], []
            for left, args, err in zip(modes, stream, errors):
                a, d = self._pair(p, np.eye(v), args, left)
                if observers:
                    samples.append((a, d))
                for y, src, scale in ((a, args[1], 2), (d, args[2], 4)):
                    if y is None:
                        continue
                    if p.size:
                        z = q @ src[i, j] @ q.T
                        y -= roots.energies[:, None, None]*z/(scale if left else 1)
                    err += (1 if i == j else 2)*np.sum(y*y, axis=(1, 2))
                    if add:
                        new.extend((y, y.swapaxes(1, 2)))
            for observer in observers:
                observer.observe(p, samples)
            if add:
                z = np.vstack(new).reshape(-1, v)
                blocks[i*n+j] = blocks[j*n+i] = _extend(q, z, add)
        if add:
            sp = type(sp)(LocalSpace('IP', sp.occupied, tuple(blocks)), sp.triplet)
        return np.sqrt(np.max(errors, axis=0)), sp
