"""CuPy contractions for the neutral pair Hamiltonian and weak MP2 completion."""
import numpy as np

from ._local_eom_pair_reference import PairDressed


class Device:
    """Device-resident RI factors and independent T2 blocks.

    The one-panel weak-pair completion is recomputed from canonical factors.
    Host-side active link construction remains shared between backends.
    """
    _apply_g = PairDressed._apply_g
    ip_correlation = PairDressed.ip_correlation

    def __init__(self, h, xp):
        self.xp, self.tile = xp, h.tile
        for name in ('u', 't', 'lo', 'lv', 'e', 'ov', 'vv', 'z'):
            setattr(self, name, xp.asarray(getattr(h, name)))
        # _mixed detects a pair representation by the panel objects. The
        # device path uses ip_correlation rather than indexing them.
        self.g, self.d = h.g, h.d
        r, n = h.reference, len(h.t)
        self.strong = []
        for i in range(n):
            for j in np.flatnonzero(r.strong[i, i:])+i:
                p = i*n+j
                self.strong.append((int(i), int(j), xp.asarray(r.blocks[p]),
                                    xp.asarray(r.amplitudes[p])))
        self.weak = []
        if r.missing == 'mp2' and not r.strong.all():
            for i in range(n):
                if not r.strong[i].all():
                    self.weak.append((i, xp.asarray(np.flatnonzero(~r.strong[i]))))
            f = r._fock.diagonal()
            self.dx = xp.asarray(f[:n, None]-f[None, n:])
            self.canonical = xp.asarray(r._ov)

    def _mp2(self, i, weak):
        xp = self.xp
        b, dx = self.canonical, self.dx
        n, v = dx.shape
        row = xp.zeros((n, v, v))
        for k in range(n):
            z = b[:, k].T @ b.reshape(len(b), -1)
            z = z.reshape(v, n, v).transpose(1, 0, 2)
            row += self.u[k, i]*z/(dx[k, :, None]+dx[:, None, :])
        return (self.u[:, weak].T @ row.reshape(n, -1)).reshape(-1, v, v)

    def _apply_d(self, x, swap=False):
        y = self.xp.zeros_like(x)
        for i, j, q, t in self.strong:
            y[:, i] += ((x[:, j] @ q) @ (t if swap else t.T)) @ q.T
            if i != j:
                y[:, j] += ((x[:, i] @ q) @ (t.T if swap else t)) @ q.T
        for i, weak in self.weak:
            d = self._mp2(i, weak)
            if swap:
                d = d.swapaxes(1, 2)
            y[:, i] += self.xp.einsum('mad,rmd->ra', d, x[:, weak])
        return y
