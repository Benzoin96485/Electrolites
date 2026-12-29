"""Contract MR-EOM rank-four terms without building a four-electron sector.

The irreducible rank-four part of a commutator of ranks three and two
has exactly one internal contraction. The highest term in a square of a
two-body generator has none. Trace these two exterior products directly
with occupied density blocks. Lower sectors use the explicit Fock algebra.
"""

from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from math import comb

import numpy as np
from scipy import sparse

from ._mr_eom_algebra import Algebra


def _parity(indices):
    return (-1) ** sum(i > j for i, j in combinations(indices, 2))


def _canonical(labels, spin):
    """Use alpha-major blocks and global spin reversal of scalar operators."""
    k = len(labels) // 2
    na = sum(spin[i] == 0 for i in labels[:k])
    flip = na * 2 < k or (na * 2 == k and spin[labels[0]])
    alpha = k - na if flip else na
    ordered = ""
    phase = 1
    for half in (labels[:k], labels[k:]):
        p = sorted(range(k), key=lambda z: (spin[half[z]] ^ flip, half[z]))
        ordered += "".join(half[j] for j in p)
        phase *= _parity(p)
    return (alpha, ordered), phase


@lru_cache(maxsize=2)
def _diagrams(rank):
    """Antisymmetrize both index sets before tracing out two particles.

    For X3 Y2 the unsorted product is X[pqr,xst] Y[xu,vw].
    For X2 Y2 it is X[pq,st] Y[ru,vw]. The trace over antisymmetric
    spectator pairs is divided by 2! twice. Free output spins are
    alpha-beta on both sides and the internal spin is fixed by Y.
    """
    terms = Counter()
    for right in combinations(range(4), 4 - rank):
        rp = tuple(i for i in range(4) if i not in right) + right
        row = "".join("ijab"[i] for i in rp)
        for holes in combinations(range(4), 2):
            cp = tuple(i for i in range(4) if i not in holes) + holes
            col = "".join("klcd"[i] for i in cp)
            phase = _parity(rp) * _parity(cp)
            x = "x" if rank == 3 else ""
            left = row[:rank] + x + col[:2]
            other = x + row[rank:] + col[2:]
            for a, b, c, d in product(range(2), repeat=4):
                if a + b != c + d:
                    continue
                spin = dict(i=0, j=1, k=0, l=1, a=a, b=b, c=c, d=d)
                sx = sum(spin[i] for i in col[2:]) - sum(spin[i] for i in row[rank:])
                if sx not in range(rank - 1):
                    continue
                spin["x"] = sx
                # Spectator names are dummy indices. Merge equivalent
                # contributions even when the two spectators are swapped.
                possibilities = []
                for r, s in product(("ab", "ba"), ("cd", "dc")):
                    mapping = str.maketrans("abcd", r + s)
                    new = {i.translate(mapping): v for i, v in spin.items()}
                    xx, px = _canonical(left.translate(mapping), new)
                    yy, py = _canonical(other.translate(mapping), new)
                    gg, pg = _canonical((r + s), new)
                    if rank == 2 and yy < xx:
                        xx, yy = yy, xx
                    possibilities.append(((xx, yy, gg), phase * px * py * pg))
                key, sign = min(possibilities)
                terms[key] += sign
    return tuple((key, v * 0.25) for key, v in sorted(terms.items()) if v)


class TracedAlgebra(Algebra):
    """Retain sectors 0 through 3, trace rank four in spin blocks."""

    def __init__(self, n, dm1, dm2, no):
        super().__init__(n, dm1, dm2, max_rank=3)
        self.no = no
        self._triples = {}
        self.pair_det = self.gamma[2] - self.lambda2
        block = np.stack((self.pair_det[self.iab], self.lambda2[self.iab]))
        self._density = self._pairs(block[:, :no, :no, :no, :no])

    @staticmethod
    def _pairs(w):
        return {1: w, 2: w - w.swapaxes(-1, -2)}

    def _triple(self, x, alpha):
        """Expand one spin block to antisymmetric spatial indices."""
        r = self.rank[3]
        if alpha not in self._triples:
            labels = np.indices((self.n,) * 3).reshape(3, -1)
            labels[alpha:] += self.n
            phase = np.ones(labels.shape[1], dtype=np.int8)
            for a, b in combinations(labels, 2):
                phase *= np.sign(b - a).astype(np.int8)
            idx = r.address[np.bitwise_or.reduce(1 << labels, axis=0)]
            offset = sum(comb(self.n, k) * comb(self.n, 3 - k) for k in range(alpha))
            idx -= offset
            idx[phase == 0] = 0
            start = sum(
                (comb(self.n, k) * comb(self.n, 3 - k)) ** 2 for k in range(alpha)
            )
            m = comb(self.n, alpha) * comb(self.n, 3 - alpha)
            self._triples[alpha] = (idx, phase, start, m)
        idx, phase, start, m = self._triples[alpha]
        if not m:
            return np.zeros((self.n,) * 6)
        block = x[start : start + m * m].reshape(m, m)
        t = block[idx][:, idx]
        t *= phase[:, None]
        t *= phase
        return t.reshape((self.n,) * 6)

    @staticmethod
    def _support(w):
        """Exact rectangular bounds of an excitation block. No amplitude cutoff."""
        indices = np.nonzero(w)
        if not indices[0].size:
            return None
        return tuple((int(i.min()), int(i.max()) + 1) for i in indices)

    def _trace(self, x, y, rank):
        """Return the two rank-two traces with d wedge d / 2 and lambda2."""
        yy = self._pairs(y[self.iab])
        support = {spin: self._support(block) for spin, block in yy.items()}
        z = np.zeros((2, self.n, self.n, self.n, self.n))
        current = None
        for ((a, left), (b, right), (c, density)), scale in _diagrams(rank):
            # The right factor is typically an excitation or de-excitation.
            # Restrict both the internal line x and the free result indices.
            # A virtual-only line cannot be a density spectator.
            if support[b] is None:
                continue
            cuts = dict.fromkeys("abcd", slice(self.no))
            for i, (lo, hi) in zip(right, support[b]):
                if i in cuts:
                    hi = min(hi, self.no)
                cuts[i] = slice(lo, hi)
            if any(s.start is not None and s.start >= s.stop for s in cuts.values()):
                continue

            def window(labels):
                return tuple(cuts.get(i, slice(None)) for i in labels)

            if a != current:
                xx = self._triple(x, a) if rank == 3 else yy[a]
                current = a
            p = xx[window(left)]
            q = yy[b][window(right)]
            r = self._density[c][window("z" + density)]
            expression = f"{left},{right},z{density}->zijkl"
            z[window("zijkl")] += scale * np.einsum(expression, p, q, r, optimize=True)
        return z

    def _commutator(self, x, y):
        """[X3, Y2] at rank four, traced down to rank two."""

        def transpose(k, v):
            r = self.rank[k]
            return v[r.pos[r.col, r.row]]

        z = self._trace(x, y, 3)
        reverse = self._trace(transpose(3, x), transpose(2, y), 3)
        return z - reverse.transpose(0, 3, 4, 1, 2)

    def _add_low(self, out, traces):
        """Complete the rank-zero and rank-one contractions from rank two."""
        a, b = map(self.two, traces)
        out[2] += a + b
        out[1] += self.contract[1, 2] @ (a / 3 + b)
        out[0][0] += a @ self.pair_det / 6 + (a + 0.5 * b) @ self.lambda2

    def _square_three(self, y):
        """Contract (Y2 wedge Y2) with d, without constructing the square.

        A spectator on one factor contracts Y2 to rank one. A spectator
        shared by the factors leaves two sparse three-index tensors.
        """
        one, two, three = self.rank[1:]
        d = self.contract[1, 2] @ y
        out = self._transfer(2, 3, d) @ y
        ns, npair = 2 * self.n, len(two.codes)
        rows = two.row[y != 0]
        cols = two.col[y != 0]
        v = y[y != 0]

        def removed(free, other):
            a, b = one.address[1 << two.modes[free].T.astype(np.int64)]
            return sparse.csr_matrix(
                (
                    np.r_[v, -v],
                    (np.r_[a, b], np.r_[b * npair + other, a * npair + other]),
                ),
                shape=(ns, ns * npair),
            )

        left = removed(rows, cols)
        right = removed(cols, rows)
        d1 = sparse.block_diag([self.d, self.d], format="csr")
        cross = (left.T @ (d1 @ right)).tocoo()
        p, q2 = divmod(cross.row, npair)
        q, p2 = divmod(cross.col, npair)
        ix, phase = self._union(1, 3)
        sign = phase[p2, p] * phase[q2, q]
        mask = sign != 0
        target = three.pos[ix[p2[mask], p[mask]], ix[q2[mask], q[mask]]]
        np.add.at(out, target, sign[mask] * cross.data[mask])
        return 2 * out

    def transformed(self, h, generator, normal_exp=False):
        t = self.sectors(generator)
        c = self._product(h, t, True)
        d = self._product(c, t, True)
        trace = self._commutator(self.vacuum(c)[3], generator[2])
        if normal_exp:
            square = self.vacuum(self._product(t, t, False))
            km = self.normal(square, 3)
            self._add_low(km, self._trace(generator[2], generator[2], 2))
            km[3] += self._square_three(generator[2])
            contractions = self.bare(km)
            # Minus [H2, contractions3] equals [contractions3,H2].
            trace += self._commutator(contractions[3], self.vacuum(h[:3])[2])
            extra = self._product(h, self.sectors(contractions), True)
            d = [x - y for x, y in zip(d, extra)]
        result = [x + y + 0.5 * z for x, y, z in zip(h, c, d)]
        out = self.normal(self.vacuum(result))
        self._add_low(out, 0.5 * trace)
        return out
