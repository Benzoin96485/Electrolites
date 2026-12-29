"""Small-space spin-orbital algebra for MR-EOM.

A rank-k coefficient is indexed by two ordered subsets of k distinct
spin orbitals. The row labels creations, the column labels annihilations
in reverse order. Only spin-conserving matrix elements are stored.
"""

from itertools import combinations

import numpy as np
from scipy import sparse


class _Lookup:
    """Index only the represented strings, without a full Fock address table."""

    def __init__(self, codes):
        self.order = np.argsort(codes).astype(np.int32)
        self.codes = codes[self.order]

    def __getitem__(self, key):
        i = np.searchsorted(self.codes, key).clip(max=len(self.codes) - 1)
        return np.where(self.codes[i] == key, self.order[i], -1)


class _Rank:
    """The k-electron space grouped by alpha count, with flattened blocks."""

    def __init__(self, n, k):
        modes = np.array(list(combinations(range(2 * n), k)), dtype=np.int32)
        na = (modes < n).sum(axis=1)
        self.modes = modes[np.argsort(na, kind="stable")]
        self.codes = (np.int64(1) << self.modes.astype(np.int64)).sum(axis=1)
        self.address = _Lookup(self.codes)
        self.blocks = []
        self.pos = np.full((len(modes), len(modes)), -1, dtype=np.int32)
        d = at = 0
        for m in np.bincount(na):
            if not m:
                continue
            self.blocks.append((slice(at, at + m * m), m))
            self.pos[d : d + m, d : d + m] = np.arange(at, at + m * m).reshape(m, m)
            d += m
            at += m * m
        self.row, self.col = (x.astype(np.int32) for x in np.where(self.pos >= 0))
        self.size = at


class Algebra:
    """Translation between vacuum and ensemble normal order through rank 4.

    A spectator adds a fixed occupied subset to the bra and ket. The
    signs are the parities of sorting each union. Identity spectators
    lift operators onto sectors of higher electron count. The transpose
    map with RDM weights contracts operators to lower body ranks.
    """

    partial = False

    def __init__(self, n, dm1, dm2, *, max_rank=4):
        self.n = n
        self.rank = [_Rank(n, k) for k in range(max_rank + 1)]
        self._unions = {}
        self.lift = {
            (i, j): self._transfer(i, j)
            for j in range(2, len(self.rank))
            for i in range(1, j)
        }
        one, two = self.rank[1:3]
        p, q = np.arange(n), np.arange(n, 2 * n)
        a = one.address[1 << p]
        b = two.address[(1 << p[:, None]) | (1 << q)]
        self.ia = one.pos[a[:, None], a]
        self.iab = two.pos[b[:, :, None, None], b]
        self.delta = [np.array([1.0])] + [
            self._identity(i) for i in range(1, len(self.rank))
        ]
        self._rdms(dm1, dm2)

    def _identity(self, k):
        r = self.rank[k]
        return (r.row == r.col).astype(float)

    def _union(self, i, j):
        if (i, j) not in self._unions:
            r, s = self.rank[i], self.rank[j - i]
            x, y = r.codes[None], s.codes[:, None]
            ix = self.rank[j].address[x | y]
            count = np.zeros(ix.shape, dtype=np.int8)
            for a in r.modes.T:
                for b in s.modes.T:
                    count += a[None] > b[:, None]
            sign = np.where(x & y, 0, 1 - 2 * (count % 2))
            self._unions[i, j] = ix, sign
        return self._unions[i, j]

    def _transfer(self, i, j, spectator=None):
        """Exterior product by a given rank-(j-i) tensor or the identity."""
        s = self.rank[j - i]
        if spectator is None:
            spectator = self._identity(j - i)
        if i == 0:
            return sparse.csr_matrix(spectator[:, None])
        r, out = self.rank[i], self.rank[j]
        ix, sign = self._union(i, j)
        rows, cols, values = [], [], []
        for z in np.flatnonzero(spectator):
            a, b = s.row[z], s.col[z]
            phase = sign[a, r.row] * sign[b, r.col]
            sel = np.flatnonzero(phase).astype(np.int32)
            rows.append(out.pos[ix[a, r.row[sel]], ix[b, r.col[sel]]])
            cols.append(sel)
            values.append(phase[sel] * spectator[z])
        shape = (out.size, r.size)
        if not values:
            return sparse.csr_matrix(shape)
        return sparse.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=shape,
        )

    def one(self, h):
        """Lift a spin-free one-body coefficient."""
        r = self.rank[1]
        p = r.modes[:, 0] % self.n
        return h[p[r.row], p[r.col]]

    def spatial_one(self, f):
        return f[self.ia]

    def spatial_two(self, w, block=Ellipsis):
        return w[self.iab[block]]

    def prepare(self, km):
        return self.sectors(self.bare(km))

    def action(self, h, one, two, name, partial=False):
        generator = self.bare([np.zeros(1), self.one(one), self.two(two)])
        return self.transformed(h, generator, normal_exp=name == "SXD")

    def two(self, w):
        """w[p,q,r,s] is (p r|q s). Include exchange for like spins."""
        r = self.rank[2]
        p, q = r.modes[r.row].T
        i, j = r.modes[r.col].T
        same = p // self.n == q // self.n
        p, q, i, j = (x % self.n for x in (p, q, i, j))
        return w[p, q, i, j] - same * w[p, q, j, i]

    def _rdms(self, dm1, dm2):
        """Spin-average the ensemble RDMs. Discard cumulants of order >2."""
        # Spin-summed Gamma[p,q,r,s] = 4 A[p,q,r,s] - 2 A[p,q,s,r],
        # with A the alpha-beta block of the spin-orbital density.
        self.d = dm1 * 0.5
        d1 = self.one(self.d)
        d2 = self.two((2 * dm2 + dm2.swapaxes(2, 3)) / 6.0)
        # The exterior power d1^k/k! is the disconnected determinant.
        det = [np.ones(1), d1]
        self.contract = {}
        for j in range(2, len(self.rank)):
            m = self._transfer(j - 1, j, d1)
            self.contract[j - 1, j] = m.T.tocsr()
            det.append((m @ det[-1]) / j)
        self.lambda2 = lam = d2 - det[2]
        d3 = det[3] + self.contract[2, 3].T @ lam
        self.gamma = [np.ones(1), d1, d2, d3]
        if len(self.rank) > 4:
            d4 = det[4] + self._transfer(2, 4, lam) @ (det[2] + 0.5 * lam)
            self.gamma.append(d4)
        for j in range(2, len(self.rank)):
            for i in range(1, j - 1):
                self.contract[i, j] = self._transfer(i, j, self.gamma[j - i]).T.tocsr()

    def sectors(self, op):
        """Matrices on 0 to 4 electrons from vacuum-normal coefficients."""
        result = []
        for j in range(len(self.rank)):
            v = op[j].copy() if j < len(op) else np.zeros(self.rank[j].size)
            if j:
                v += op[0][0] * self.delta[j]
                for i in range(1, min(j, len(op))):
                    v += self.lift[i, j] @ op[i]
            result.append(v)
        return result

    def vacuum(self, sectors):
        """Extract successively irreducible vacuum coefficients."""
        op = []
        for j, a in enumerate(sectors):
            v = a.copy()
            if j:
                v -= sectors[0][0] * self.delta[j]
                for i in range(1, j):
                    v -= self.lift[i, j] @ op[i]
            op.append(v)
        return op

    def normal(self, op, degree=2):
        """Vacuum to Kutzelnigg-Mukherjee normal order, then truncate."""
        out = [np.array([sum(x @ d for x, d in zip(op, self.gamma))])]
        for i in range(1, degree + 1):
            a = op[i].copy()
            for j in range(i + 1, len(op)):
                a += self.contract[i, j] @ op[j]
            out.append(a)
        return out

    def bare(self, km):
        """Undo ensemble normal ordering for a truncated operator."""
        op = [v.copy() for v in km]
        for j in range(len(km) - 1, 0, -1):
            op[0][0] -= self.gamma[j] @ op[j]
            for i in range(1, j):
                op[i] -= self.contract[i, j] @ op[j]
        return op

    def projected(self, km):
        """Per-spin <E_ia H> with lambda3 = 0, also the EKT-IP numerator.

        For virtual a only the connected contractions gamma_1 K_1 and
        lambda_2 K_2 survive in this approximation.
        """
        k = self.rank[2]

        def ordered(x):
            out = np.zeros((self.n, 2 * self.n, len(k.codes)))
            p, q = k.modes[k.row].T
            take = p < self.n
            out[p[take], q[take], k.col[take]] = x[take]
            take = q < self.n
            out[q[take], p[take], k.col[take]] = -x[take]
            return out.reshape(self.n, -1)

        return km[1][self.ia] @ self.d.T + ordered(km[2]) @ ordered(self.lambda2).T

    def _product(self, a, b, commutator):
        """Block products with a sparse excitation operator b."""
        result = []
        for r, x, y in zip(self.rank, a, b):
            z = np.zeros_like(x)
            for section, m in r.blocks:
                t = y[section].reshape(m, m)
                if not np.any(t):
                    continue
                ts = sparse.csr_matrix(t)
                h = x[section].reshape(m, m)
                v = (ts.T @ h.T).T
                if commutator:
                    v -= ts @ h
                z[section] = v.ravel()
            result.append(z)
        return result

    def transformed(self, h, generator, normal_exp=False):
        """KM coefficients of the similarity transform through quadratic order.

        h is already expanded onto sectors. For W = {exp Y} the extra
        second-order term beyond BCH is [H, {Y^2} - Y^2] / 2. The difference
        equals minus the zero- through three-body parts of Y^2 in KM order
        because Y is a pure two-body KM operator in the SXD step.
        """
        t = self.sectors(generator)
        c = self._product(h, t, True)
        d = self._product(c, t, True)
        if normal_exp:
            square = self.vacuum(self._product(t, t, False))
            contractions = self.sectors(self.bare(self.normal(square, 3)))
            extra = self._product(h, contractions, True)
            d = [x - y for x, y in zip(d, extra)]
        sectors = [x + y + 0.5 * z for x, y, z in zip(h, c, d)]
        return self.normal(self.vacuum(sectors))
