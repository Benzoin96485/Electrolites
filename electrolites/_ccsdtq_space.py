"""Rank-restricted spin strings, one-spin Hamiltonians and excitation products.

An amplitude is the coefficient of a determinant in T|0>. Only one-spin
tables are stored. The alpha-beta product is traversed in the action.
"""

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np

from ._determinant_bits import _bits, _jit, _pop, _search, _sgn

_LIMIT = 2**31


@dataclass(frozen=True)
class Block:
    """Consecutive beta strings for each alpha string at fixed spin ranks."""

    alpha: int
    beta: int
    start: int
    stop: int
    first_a: int
    first_b: int
    width: int

    @property
    def rank(self):
        return self.alpha + self.beta

    @property
    def size(self):
        return self.stop - self.start


@dataclass(frozen=True)
class Estimate:
    """Exact dimensions and approximate incremental array storage in decimal MB."""

    nocc: tuple
    nmo: tuple
    by_rank: tuple
    amplitudes: int
    ket_size: int
    fci_size: int
    links_mb: float
    host_mb: float
    device_mb: float


class Layout:
    """Only ranks 0 through order+2 can enter the Hamiltonian contraction."""

    def __init__(self, nocc, nmo, order=4):
        self.nocc = tuple(map(int, nocc))
        self.nmo = tuple(map(int, nmo))
        self.order = order
        self.depth = depth = order + 2
        if not 1 <= order <= 4:
            raise ValueError('implemented orders range from one to four')
        if max(self.nmo) > 62:
            raise ValueError('at most 62 active orbitals of each spin fit the string masks')
        if any(not 0 <= o <= n for o, n in zip(self.nocc, self.nmo)):
            raise ValueError('inconsistent active orbital counts')
        self.counts = [
            tuple(comb(o, k) * comb(n - o, k) for k in range(depth + 1))
            for o, n in zip(self.nocc, self.nmo)
        ]
        na, nb = self.counts
        self.by_rank = tuple(sum(na[k] * nb[d - k] for k in range(d + 1)) for d in range(depth + 1))
        self.rows = sum(self.by_rank[: order + 1])
        self.size = sum(self.by_rank)
        if self.rows < 2:
            raise ValueError('no possible active excitations')
        if self.size >= _LIMIT:
            raise MemoryError(f'{self.size:,} ket entries exceed signed 32-bit indexing')
        self.nlinks = []
        for counts, o, n in zip(self.counts, self.nocc, self.nmo):
            v = n - o
            nh = sum(counts[: order + 1]) * (1 + o * v + comb(o, 2) * comb(v, 2))
            ne = sum(c * (o * v + 2 * k) for k, c in enumerate(counts[: order + 1]))
            nt = sum(
                c * sum(comb(k, r) ** 2 for r in range(min(k, order) + 1))
                for k, c in enumerate(counts)
            )
            if max(ne, nt, nh) >= _LIMIT:
                raise MemoryError(f'{max(ne,nt,nh):,} one-spin links exceed signed 32-bit indexing')
            self.nlinks.append((nh, ne, nt))
        self.ptr = [np.cumsum((0, *counts), dtype=np.int32) for counts in self.counts]
        pa, pb = self.ptr
        self.blocks = []
        # Global string IDs include all lower ranks. Subtract their contribution
        # here so that each product address is offset[k,l] + i * width[l] + j.
        self.width = np.array(nb, np.int32)
        self.offset = np.zeros((depth + 1, depth + 1), np.int64)
        start = 0
        for d in range(depth + 1):
            for a in range(d, -1, -1):
                b = d - a
                size = na[a] * nb[b]
                if not size:
                    continue
                self.blocks.append(Block(a, b, start, start + size, int(pa[a]), int(pb[b]), nb[b]))
                self.offset[a, b] = start - int(pa[a]) * nb[b] - int(pb[b])
                start += size
        assert start == self.size

    def estimate(self, nao, naux, diis_space, newton_space, gpu, shared=False):
        """Include build temporaries, packed iterates, DIIS and Krylov vectors."""
        na, nb = self.nmo
        spins = 1 if shared else 2
        h, e, t = map(sum, zip(*self.nlinks[:spins]))
        strings = sum(map(sum, self.counts[:spins]))
        links = 12 * h + 8 * (e + t) + 32 * strings + 8 * (na * nb) ** 2
        if not gpu:
            links += 4 * (2 * self.order + 5) * sum(self.counts[1])
        # In addition to T and the residual, hold trial vectors and the
        # reference Jacobian action during a restarted Newton solve.
        solve = 8 * ((16 + max(2 * diis_space, newton_space)) * self.rows + 2 * self.size)
        subspaces = 8 * 6 * ((diis_space + 1) ** 2 + (newton_space + 1) ** 2)
        if naux is None:
            pairs = nao * (nao + 1) // 2
            integral = 32 * pairs**2 + 16 * pairs * (nao**2 + na**2 + nb**2)
        else:
            integral = 24 * naux * (naux + nao**2 + na**2 + nb**2)
        integral += 16 * (na**4 + nb**4 + (na * nb) ** 2)
        host = links + integral + 8 * self.rows * 3 + subspaces + (0 if gpu else solve)
        device = links + solve if gpu else 0
        return Estimate(
            self.nocc,
            self.nmo,
            self.by_rank,
            self.rows - 1,
            self.size,
            comb(na, self.nocc[0]) * comb(nb, self.nocc[1]),
            links * 1e-6,
            host * 1e-6,
            device * 1e-6,
        )


def _masks(n, k):
    """k set bits in n sites, sorted by the integer value of the mask."""
    iterable = (sum(1 << i for i in group) for group in combinations(range(n), k))
    return np.sort(np.fromiter(iterable, dtype=np.int64, count=comb(n, k)))


def strings(layout, s):
    """The reference, then each excitation rank in increasing mask order."""
    o, n = layout.nocc[s], layout.nmo[s]
    out = np.empty(sum(layout.counts[s]), np.int64)
    ptr = layout.ptr[s]
    for k, c in enumerate(layout.counts[s]):
        if c:
            occ = ((1 << o) - 1) ^ _masks(o, k)[::-1]
            part = _masks(n - o, k) << o
            view = out[ptr[k] : ptr[k + 1]].reshape(-1, len(occ))
            np.bitwise_or(part[:, None], occ, out=view)
    return out


@_jit
def _locate(bits, ptr, mask):
    k = _pop(bits[0] & ~mask)
    i = _search(bits, ptr[k], ptr[k + 1], mask)
    if i < 0:
        raise RuntimeError('unreachable determinant in a CCSDTQ connection')
    return i


@_jit
def _excitation_links(bits, ptr, order, count):
    """All splittings D <- X S retaining excitation rank(X) <= order.

    Acting with X on |0> defines the positive amplitude convention. In
    X|S> its phase relative to X|0> counts occupied sites preceding each
    operator index that differ between S and 0. Their difference is
    unchanged by each creation or annihilation common to both products.
    """
    ref = bits[0]
    start = np.zeros(len(bits) + 1, np.int32)
    out = np.empty((count, 2), np.int32)
    pos = 0
    for i in range(len(bits)):
        d = bits[i]
        holes, parts = ref & ~d, d & ~ref
        h = holes
        while True:
            r = _pop(h)
            if r <= order:
                p = parts
                while True:
                    if _pop(p) == r:
                        x = h | p
                        src = d ^ x
                        diff = src ^ ref
                        parity = 0
                        v = x
                        while v:
                            parity += _pop(diff & ((v & -v) - 1))
                            v &= v - 1
                        out[pos, 0] = (1 - 2 * (parity & 1)) * (_locate(bits, ptr, ref ^ x) + 1)
                        out[pos, 1] = _locate(bits, ptr, src)
                        pos += 1
                    if p == 0:
                        break
                    p = (p - 1) & parts
            if h == 0:
                break
            h = (h - 1) & holes
        start[i + 1] = pos
    assert pos == count
    return start, out


@_jit
def _hamiltonian_links(bits, ptr, order, fock, eri, nh, ne):
    """One-spin H_N and the normal-ordered one-body links for alpha-beta H.

    H_N uses the full HF Fock matrix for its one-body part. The bare
    differences from the reference are the holes (-1) and particles (+1).
    """
    n = len(fock)
    ref = bits[0]
    nd = ptr[order + 1]
    width = nh // nd
    col = np.empty((nd, width), np.int32)
    val = np.empty((nd, width), np.float64)
    gap = np.empty(nd, np.float64)
    start = np.zeros(nd + 1, np.int32)
    links = np.empty((ne, 2), np.int32)
    occ = np.empty(n, np.int64)
    vir = np.empty(n, np.int64)
    change = np.empty(n, np.int64)
    sign = np.empty(n, np.int64)
    pos = 0
    for row in range(nd):
        d = bits[row]
        no = _bits(d, occ)
        nv = _bits(((1 << n) - 1) ^ d, vir)
        nc = _bits(d ^ ref, change)
        diag = 0.0
        for b in range(nc):
            p = change[b]
            sign[b] = 1 - 2 * ((ref >> p) & 1)
            diag += sign[b] * fock[p, p]
            links[pos, 0] = sign[b] * (p * n + p + 1)
            links[pos, 1] = row
            pos += 1
        gap[row] = diag
        for b in range(nc):
            p = change[b]
            for c in range(b):
                q = change[c]
                diag += sign[b] * sign[c] * (eri[p, p, q, q] - eri[p, q, q, p])
        col[row, 0] = row
        val[row, 0] = diag
        k = 1
        for ii in range(no):
            i = occ[ii]
            for aa in range(nv):
                a = vir[aa]
                single = d ^ (1 << i) ^ (1 << a)
                phase = _sgn(d, i, a)
                v = fock[a, i]
                for b in range(nc):
                    p = change[b]
                    v += sign[b] * (eri[a, i, p, p] - eri[a, p, p, i])
                col[row, k] = _locate(bits, ptr, single)
                val[row, k] = phase * v
                links[pos, 0] = int(phase) * (a * n + i + 1)
                links[pos, 1] = col[row, k]
                pos += 1
                k += 1
                for jj in range(ii):
                    j = occ[jj]
                    for bb in range(aa):
                        b = vir[bb]
                        double = single ^ (1 << j) ^ (1 << b)
                        col[row, k] = _locate(bits, ptr, double)
                        val[row, k] = (
                            phase * _sgn(single, j, b) * (eri[a, i, b, j] - eri[a, j, b, i])
                        )
                        k += 1
        assert k == width
        start[row + 1] = pos
    assert pos == ne
    return gap, col, val, start, links


def spin_tables(layout, s, bits, fock, eri):
    """Pack one spin's rows. Only excitation products need ranks above order."""
    nh, ne, nt = layout.nlinks[s]
    ptr = layout.ptr[s]
    rank = np.repeat(np.arange(layout.depth + 1, dtype=np.int32), layout.counts[s])
    gap, *h = _hamiltonian_links(bits, ptr, layout.order, fock, eri, nh, ne)
    t = _excitation_links(bits, ptr, layout.order, nt)
    return gap, (rank, *h, *t)
