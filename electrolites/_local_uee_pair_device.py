"""One-body UCCSD response on host or device without a dense singles block."""
import numpy as np

from ._local_eom_ri_action import _device, _memory
from ._local_uee_pair_space import SPINS


class Factors:
    """T1-dressed matrices, pair amplitudes and optional weak MP2 strips."""
    def __init__(self, h, tile, xp, cache):
        self.tile, self.xp = tile, xp
        names = ('fo', 'fv', 'u', 'ov', 'c', 'z', 'l')
        self.strong, self.weak = [], []
        self._arrays = []
        for name in names:
            value = _device(getattr(h, name), xp, cache)
            setattr(self, name, value)
            self._arrays.append(value)
        ref = h.reference
        for key, amp in ref.amplitudes.items():
            s, t, i, j = key
            q, r = ref.blocks[i, j, s], ref.blocks[i, j, t]
            self.strong.append(_device((key, q, amp, r), xp, cache))
        if ref.missing == 'mp2' and not ref.strong.all():
            for s in SPINS:
                for i in range(len(h.u[s])):
                    for t in SPINS:
                        missing = np.flatnonzero(~ref.strong[i, :len(h.u[t])])
                        if missing.size:
                            self.weak.append((s, t, i, xp.asarray(missing)))
            self.canonical = _device(ref._ov, xp, cache)
            self.dx = []
            for u, f in zip(h.u, ref._fock):
                e, n = f.diagonal(), len(u)
                self.dx.append(xp.asarray(e[:n, None]-e[None, n:]))
            self._arrays.extend((self.canonical, self.dx))
        self._arrays.extend((self.weak, self.strong))
        self.nbytes = _memory(self._arrays)

    def _mp2(self, s, t, i, index):
        a, b = self.canonical[s], self.canonical[t]
        m, w = b.shape[1:]
        v = a.shape[2]
        panel = self.xp.zeros((m, v, w))
        for k in range(len(self.u[s])):
            z = a[:, k].T @ b.reshape(len(b), -1)
            z = z.reshape(v, m, w).transpose(1, 0, 2)
            panel += self.u[s][k, i]*z/(self.dx[s][k, :, None]+self.dx[t][:, None, :])
        if s == t:
            panel -= panel.swapaxes(1, 2).copy()
        return (self.u[t][:, index].T @ panel.reshape(m, -1)).reshape(-1, v, w)

    def _apply_d(self, x):
        """Contract T2 from independent pairs in both orientations."""
        y = [self.xp.zeros_like(a) for a in x]
        for (s, t, i, j), q, d, r in self.strong:
            y[s][:, i] += ((x[t][:, j] @ r) @ d.T) @ q.T
            y[t][:, j] += ((x[s][:, i] @ q) @ d) @ r.T
        for s, t, i, index in self.weak:
            d = self._mp2(s, t, i, index)
            y[s][:, i] += self.xp.einsum('mab,rmb->ra', d, x[t][:, index])
        return y

    def _apply_g(self, x):
        ein = self.xp.einsum
        rho = sum(ein('rme,Pme->rP', a, b) for a, b in zip(x, self.ov))
        y = []
        for a, b in zip(x, self.ov):
            out = ein('rP,Pnf->rnf', rho, b)
            for first in range(0, len(b), self.tile):
                z = b[first:first+self.tile]
                out -= ein('rPnm,Pmf->rnf', ein('rme,Pne->rPnm', a, z), z)
            y.append(out)
        return y

    def bare(self, x, left):
        """Singles to singles including both spin sums of W[m,b,e,j]."""
        ein = self.xp.einsum
        y = (self._apply_g(self._apply_d(x)) if left else
             self._apply_d(self._apply_g(x)))
        ov, vo = (self.l, self.ov) if left else (self.ov, self.l)
        rho = sum(ein('rme,Pme->rP', a, b) for a, b in zip(x, ov))
        for s, (a, b, z, c) in enumerate(zip(x, vo, self.z, self.c)):
            y[s] += ein('rP,Pia->ria', rho, b)
            fo, fv = self.fo[s], self.fv[s]
            y[s] += a @ (fv if left else fv.T)-(fo if left else fo.T) @ a
            if left:
                z, c = z.swapaxes(1, 2), c.swapaxes(1, 2)
            for first in range(0, len(z), self.tile):
                p = slice(first, first+self.tile)
                strip = ein('Pmi,rme->rPie', z[p], a)
                y[s] -= ein('rPie,Pae->ria', strip, c[p])
        return y
