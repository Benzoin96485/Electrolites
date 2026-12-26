"""Storage choices for exact projected EA particle ladders."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CacheInfo:
    """Retained ladder payload and the number of shared spin legs by use.

    A repeated particle frame within one square or wedge counts as one
    leg. Factor and rotation bytes count distinct arrays by identity.
    """
    policy: str
    legs: int
    shared: int
    factor_bytes: int
    rotation_bytes: int
    correlation_bytes: int
    links: int
    link_batches: int


class ParticleFactors:
    """Choose local or shared dressed RI factors separately for each spin.

    The values in frames are (frame, compulsory) pairs. A compulsory
    full-space action already pays for the original factor in that spin.
    No nearly-equal frames are merged and no interpolation is involved.
    """

    def __init__(self, policy, factor, frames):
        self.policy, self.factor = policy, factor
        self._cache = {}
        self._shared = set()
        if policy == 'local':
            return
        aux, v, _ = factor.shape
        candidates = {}
        resident = False
        for q, compulsory in frames:
            if compulsory:
                resident = True
                continue
            k = q.shape[1]
            if policy == 'auto' and v**3 > 2*k**3:
                continue
            saving = aux*k*k*factor.itemsize-q.nbytes
            if saving > 0:
                candidates[id(q)] = saving
        if sum(candidates.values()) > (0 if resident else factor.nbytes):
            self._shared.update(candidates)

    def get(self, q):
        """Return factor and optional rotation on the active virtual leg."""
        if id(q) in self._shared:
            return self.factor, q
        if self.policy == 'local':
            return q.T @ self.factor @ q, None
        if id(q) not in self._cache:
            # Repeated frames can share their local factor as well.
            self._cache[id(q)] = q.T @ self.factor @ q
        return self._cache[id(q)], None


def active_rows(d, g, policy):
    """Omit only exactly zero outer products, on both sides of the action."""
    if policy != 'local':
        keep = np.any(d, axis=1) & np.any(g, axis=1)
        if not keep.all():
            return d[keep], g[keep]
    return d, g


def diagonal(c, q, tile, exchange=False):
    """Local diagonals and optional same-spin exchange, tiled when shared."""
    if q is None:
        d = c.diagonal(axis1=1, axis2=2)
        e = np.einsum('Pab,Pba->ab', c, c) if exchange else None
        return d, e
    k = q.shape[1]
    d = np.empty((len(c), k))
    e = np.zeros((k, k)) if exchange else None
    for start in range(0, len(c), tile):
        sl = slice(start, start+tile)
        a = q.T @ c[sl]
        if exchange:
            b = a @ q
            e += np.einsum('Pab,Pba->ab', b, b)
            d[sl] = b.diagonal(axis1=1, axis2=2)
        else:
            d[sl] = np.einsum('Pia,ai->Pi', a, q)
    return d, e


def rotate(x, q, r, *, back=False):
    """Lift either or both particle legs, or project back to local frames."""
    if q is not None:
        x = (q.T if back else q) @ x
    if r is not None:
        x = x @ (r if back else r.T)
    return x


def ladder(c, b, x, tile, xp, *, merge=False):
    """Sum C X B.T over auxiliary tiles, optionally as larger CPU products.

    R is the trial index. In the merged form build (P i, R j) and
    contract (R i, P j) with (k, P j). The auxiliary tile still bounds
    temporary storage. The factors may be rectangular in full checks.
    """
    rows, m, n = x.shape
    i, k = c.shape[1], b.shape[1]
    y = xp.zeros((rows, i, k), dtype=x.dtype)
    merge = merge and xp is np and min(m, n) >= 24
    if merge:
        inputs = x.transpose(1, 0, 2).reshape(m, rows*n)
    for start in range(0, len(c), tile):
        a, w = c[start:start+tile], b[start:start+tile]
        if merge:
            z = a.reshape(-1, m) @ inputs
            t = z.reshape(-1, i, rows, n).transpose(2, 1, 0, 3).reshape(rows*i, -1)
            y += (t @ w.transpose(1, 0, 2).reshape(k, -1).T).reshape(rows, i, k)
        else:
            y += ((a @ x[:, None]) @ w.swapaxes(1, 2)).sum(axis=1)
    return y
