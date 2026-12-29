"""Matrix-free valence singles and static orbital response operators.

Rows of trial vectors are projected to spin-resolved transition densities.
A uses the nonsymmetric AO density. A+B uses its sum with its transpose.
The diagonal is evaluated from orbital products without an MO ERI block.
"""


def _squares(c):
    """Columns of same-atom products of one MO with itself."""
    n, w, m = c.shape
    return (c[:, :, None, :]*c[:, None, :, :]).reshape(n, w*w, m)


def _tiles(xp, size, nvir, width):
    for low in range(0, size, width):
        block = slice(low, min(low+width, size))
        ij = xp.arange(low, block.stop)
        yield block, ij//nvir, ij % nvir


class _MonopoleJK:
    """Gamma monopoles plus the local Slater–Condon blocks of INDO."""

    def __init__(self, mf):
        self.xp = mf._xp
        self.gamma = mf._eri
        self.local = []
        for ids, eri in mf._local:
            w = ids.shape[1]**2
            self.local.append((ids, eri.reshape(w, w), eri.transpose(0, 2, 1, 3).reshape(w, w)))

    def apply(self, d, factor):
        """factor*J(sum of spins) - K per spin for a batch of AO matrices."""
        nvec, ns, n, _ = d.shape
        v = -d*self.gamma
        if factor:
            i = self.xp.arange(n)
            j = d[:, :, i, i].sum(axis=1) @ self.gamma.T
            v[:, :, i, i] += factor*j[:, None]
        for ids, direct, exchange in self.local:
            row, col = ids[:, :, None], ids[:, None, :]
            nsite, width = ids.shape
            f = d[:, :, row, col].reshape(nvec, ns, nsite, width*width)
            y = -(f @ exchange.T)
            if factor:
                y += factor*(f.sum(axis=1) @ direct.T)[:, None]
            v[:, :, row, col] += y.reshape(nvec, ns, nsite, width, width)
        return v

    def diagonal(self, o, v, factor, tile):
        """Return factor*(ia|ia) - (ii|aa) for every rotation ia."""
        diagonal = -((o*o).T @ (self.gamma @ (v*v)))
        if factor:
            for block, i, a in _tiles(self.xp, diagonal.size, v.shape[1], tile):
                p = o[:, i]*v[:, a]
                diagonal.ravel()[block] += factor*(p*(self.gamma @ p)).sum(axis=0)
        for ids, direct, exchange in self.local:
            oo = _squares(o[ids])
            vv = _squares(v[ids])
            w = (factor*exchange-direct) @ vv
            diagonal += oo.reshape(-1, o.shape[1]).T @ w.reshape(-1, v.shape[1])
        return diagonal


class _PairJK:
    """Two atom-pair layouts, shared by MNDO/AM1/PM3 and both ZNDDO models."""

    def __init__(self, mf):
        self.xp, self.indices = mf._xp, mf._active
        self.n, _, self.w = mf._eri.shape[:3]
        n, w2 = self.n, self.w**2
        # Direct products couple all atoms. Exchange acts independently
        # on each ordered interatomic density block, including its transpose.
        self.j = mf._eri.transpose(0, 2, 3, 1, 4, 5).reshape(n*w2, n*w2)
        self.k = mf._eri.transpose(0, 1, 2, 4, 3, 5).reshape(n*n, w2, w2)

    def apply(self, d, factor):
        n, w = self.n, self.w
        nv, ns = d.shape[:2]
        row, col = self.indices[:, None], self.indices
        full = self.xp.zeros((nv, ns, n*w, n*w))
        full[:, :, row, col] = d
        x = full.reshape(nv, ns, n, w, n, w).transpose(2, 4, 3, 5, 0, 1)
        x = x.reshape(n*n, w*w, nv*ns)
        y = -(self.k @ x).reshape(n, n, w*w, nv, ns)
        if factor:
            i = self.xp.arange(n)
            diag = x.reshape(n, n, w*w, nv, ns)[i, i].sum(axis=-1)
            j = (self.j @ diag.reshape(n*w*w, nv)).reshape(n, w*w, nv)
            y[i, i] += factor*j[..., None]
        y = y.reshape(n, n, w, w, nv, ns).transpose(4, 5, 0, 2, 1, 3)
        return y.reshape(nv, ns, n*w, n*w)[:, :, row, col]

    def _pad(self, c):
        x = self.xp.zeros((self.n*self.w, c.shape[1]))
        x[self.indices] = c
        return x.reshape(self.n, self.w, c.shape[1])

    def diagonal(self, o, v, factor, tile):
        o, v = self._pad(o), self._pad(v)
        oo = _squares(o).reshape(-1, o.shape[-1])
        vv = _squares(v).reshape(-1, v.shape[-1])
        diagonal = -(oo.T @ (self.j @ vv))
        if factor:
            for block, i, a in _tiles(self.xp, diagonal.size, v.shape[-1], tile):
                p = o[:, :, None, i]*v[:, None, :, a]
                p = p.reshape(self.n*self.w**2, -1)
                diagonal.ravel()[block] += factor*(p*(self.j @ p)).sum(axis=0)
        return diagonal


class _Action:
    """Apply A or A+B to a row block without materializing the singles matrix."""

    def __init__(self, mf, blocks, mult, *, static=False, block_size=8, tile=256):
        self.xp, self.blocks = mf._xp, blocks
        self.static = static
        self.factor = 0 if mult == 3 else mf._fac
        self.interaction = _MonopoleJK(mf) if mf._eri.ndim == 2 else _PairJK(mf)
        self.block_size, self.tile = block_size, tile
        self.size = sum(gap.size for _, _, gap in blocks)

    def diagonal(self):
        # The extra transposed exchange in A+B contributes -(ia|ia).
        factor = 2*self.factor-1 if self.static else self.factor
        values = []
        for o, v, gap in self.blocks:
            if gap.size:
                term = self.interaction.diagonal(o, v, factor, self.tile)
                values.append((gap+term).ravel())
        return self.xp.concatenate(values)

    def _block(self, rows):
        count = len(rows)
        offset = 0
        trial, density = [], []
        for o, v, gap in self.blocks:
            x = rows[:, offset:offset+gap.size].reshape((count,)+gap.shape)
            t = o @ x @ v.T
            trial.append(x)
            density.append(t+t.swapaxes(-1, -2) if self.static else t)
            offset += gap.size
        f = self.interaction.apply(self.xp.stack(density, axis=1), self.factor)
        result = []
        for s, (o, v, gap) in enumerate(self.blocks):
            y = gap*trial[s]+o.T @ f[:, s] @ v
            result.append(y.reshape(count, gap.size))
        return self.xp.concatenate(result, axis=1)

    def __call__(self, rows):
        if rows.ndim != 2 or rows.shape[1] != self.size:
            raise ValueError('expected one row per trial vector in the valence singles space')
        y = self.xp.empty(rows.shape, dtype=self.xp.float64)
        for start in range(0, len(rows), self.block_size):
            sub = slice(start, start+self.block_size)
            y[sub] = self._block(rows[sub])
        return y
