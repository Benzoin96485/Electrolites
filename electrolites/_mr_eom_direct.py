"""Factorized selected-CI action for the final MR-EOM diagonalization.

The Hamiltonian is a sum over common N-2 residues. For each residue
population the pair matrix is shared by every surviving string. No
determinant-by-determinant matrix or full-space FCI vector is needed.
"""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import comb, prod
from numbers import Integral, Real

import numpy as np
from scipy import sparse

from ._mr_eom_wide import _occupied
from .mrci import _internal_matrix


def _count(widths, count):
    return prod(comb(w, j) for w, j in zip(widths, count))


def _layout(widths, populations):
    """Map each residue type to its allowed parent sectors and pair types."""
    groups = {}
    for sector in populations:
        for i, j in combinations_with_replacement(range(6), 2):
            residue = list(sector)
            residue[i] -= 1
            residue[j] -= 1
            if min(residue) >= 0:
                groups.setdefault(tuple(residue), []).append((sector, i, j))
    for key, entries in groups.items():
        rows = _count(widths, key)
        columns = sum(
            comb(widths[i], 2) if i == j else widths[i] * widths[j]
            for _, i, j in entries
        )
        yield rows, columns, entries


def _subspace(dim, roots):
    width = min(dim, max(4, roots + 2))
    capacity = min(dim, max(48, 9 * width))
    return width, capacity


def storage(widths, sectors, ne, roots):
    """Conservative array budget, including padded residue slabs and spin maps."""
    dim = sum(size for _, _, _, size in sectors)
    width, space = _subspace(dim, roots)
    pairs = dim * comb(ne, 2)
    slots = matrices = largest = 0
    if ne == 1:
        matrices = dim**2
    for rows, cols, _ in _layout(widths * 2, [a + b for _, a, b, _ in sectors]):
        slots += rows * cols
        matrices += cols**2
        largest = max(largest, cols**2)
    # In each connected S² block only singly occupied orbitals change spin.
    spin = 0
    max_block = 0
    for _, a, b, size in sectors:
        singles = sum(min(x + y, 2 * w - x - y) for w, x, y in zip(widths, a, b))
        block = comb(singles, singles // 2)
        spin += size * block
        max_block = max(max_block, block)
    cas = sum(size for label, _, _, size in sectors if not label)
    # Temporary arrays include the per-residue string sort, transformation
    # of a trial block, projected eigensolve and all reference eigenpairs.
    return (
        8 * matrices
        + 96 * largest
        + 192 * pairs
        + 16 * slots * width
        + 64 * spin
        + 48 * max_block**2
        + 8 * (dim * (2 * space + 14 * width + 3 * ne + 40) + 8 * space**2)
        + 96 * cas**2
    )


def _pair_indices(labels, first, second):
    a, b = labels[first], labels[second]
    if first == second:
        i, j = np.triu_indices(len(a), 1)
        return a[i], a[j]
    return np.repeat(a, len(b)), np.tile(b, len(a))


def _domains(counts):
    ends = np.cumsum(counts)
    return [np.arange(stop - k, stop) for stop, k in zip(ends, counts)]


def _kernel(p, q, n, ne, h, eri):
    """Antisymmetrized pair matrix with h shared over N-1 spectators."""
    u, v = p[:, None], q[:, None]
    direct = (u // n == p // n) & (v // n == q // n)
    exchange = (u // n == q // n) & (v // n == p // n)
    a, b = p % n, q % n
    i, j = a[:, None], b[:, None]
    # A transformed Hamiltonian need not have the extra within-pair
    # permutation symmetries of bare Coulomb integrals.
    out = direct * eri[i, a, j, b] - exchange * eri[i, b, j, a]
    out += direct * ((v == q) * h[i, a] + (u == p) * h[j, b]) / (ne - 1)
    out -= exchange * ((v == p) * h[i, b] + (u == q) * h[j, a]) / (ne - 1)
    return out


def _separate(occ, widths):
    """Positions in the public determinant order, grouped by six populations."""
    edges = np.cumsum(widths)
    count = np.stack([(occ < stop).sum(axis=1) for stop in edges], axis=1)
    count[:, 1:] -= count[:, :-1]
    types, index = np.unique(count, axis=0, return_inverse=True)
    return {
        tuple(key.tolist()): np.flatnonzero(index == j) for j, key in enumerate(types)
    }


class PairHamiltonian:
    """H = L (direct sum of pair matrices) L.T, in determinant order."""

    def __init__(self, codes, nc, no, h, eri):
        self.size = len(codes)
        occ = _occupied(codes)
        d, ne = occ.shape
        n = len(h)
        if ne == 1:
            orbitals = occ[:, 0] % n
            self.one = h[np.ix_(orbitals, orbitals)]
            self.diagonal = np.diag(self.one)
            self.links = None
            self.blocks = []
            return
        widths = (nc, no - nc, n - no) * 2
        rows = _separate(occ, widths)
        first, second = np.triu_indices(ne, 1)
        pair_id = np.empty((ne, ne), dtype=np.int64)
        pair_id[first, second] = np.arange(len(first))
        signs = np.tile(1 - 2 * ((first + second - 1) % 2), d)
        idx = np.full((d, len(first)), -1, dtype=np.int64)
        orbitals = _domains(widths)
        positions = {counts: _domains(counts) for counts in rows}
        mask = np.array([1 << t for t in range(2 * n)], dtype=codes.dtype)
        lookup = np.empty((2 * n, 2 * n), dtype=np.int64)
        self.diagonal = np.zeros(d)
        self.blocks = []
        offset = 0
        for count, length, entries in _layout(widths, rows):
            pq = [_pair_indices(orbitals, i, j) for _, i, j in entries]
            p, q = (np.concatenate(x) for x in zip(*pq))
            block = _kernel(p, q, n, ne, h, eri)
            self.blocks.append((offset, count, block))
            lookup[p, q] = np.arange(length)
            keys, parts = [], []
            for parent, i, j in entries:
                a, b = _pair_indices(positions[parent], i, j)
                where = rows[parent][:, None]
                u, v = occ[where, a], occ[where, b]
                keys.append((codes[where] ^ mask[u] ^ mask[v]).ravel())
                slot = lookup[u, v]
                parts.append((where, pair_id[a, b], slot))
                self.diagonal[where[:, 0]] += block[slot, slot].sum(axis=1)
            unique, group = np.unique(np.concatenate(keys), return_inverse=True)
            if len(unique) != count:
                raise RuntimeError("Incomplete MR-EOM residue space")
            start = 0
            for where, ij, slot in parts:
                residue = group[start : start + slot.size].reshape(slot.shape)
                idx[where, ij] = offset + count * slot + residue
                start += slot.size
            offset += length * count
        if np.any(idx < 0):
            raise RuntimeError("Missing MR-EOM pair removal")
        self.links = sparse.csr_matrix(
            (signs.astype(float), idx.ravel(), np.arange(d + 1) * len(first)),
            shape=(d, offset),
        )

    def apply(self, x):
        """Apply to a block of real trial vectors in the determinant basis."""
        if self.links is None:
            return self.one @ x
        work = self.links.T @ x
        for offset, count, block in self.blocks:
            size = len(block)
            slab = work[offset : offset + size * count].reshape(size, -1)
            slab[:] = block @ slab
        return self.links @ work

    @property
    def nbytes(self):
        if self.links is None:
            return self.one.nbytes
        return (
            self.links.data.nbytes
            + self.links.indices.nbytes
            + self.links.indptr.nbytes
            + self.diagonal.nbytes
            + sum(k.nbytes for _, _, k in self.blocks)
        )


@dataclass(frozen=True)
class CIInfo:
    """Diagnostics of one spin block in the direct MR-EOM solve."""

    iterations: int
    trial_vectors: int
    residuals: np.ndarray
    operator_bytes: int
    determinant_count: int


def _orthogonal(q, z, xp):
    """Orthonormalize new directions and discard dependent columns."""
    for _ in range(2):
        z -= q @ (q.T @ z)
    u, s, _ = xp.linalg.svd(z, full_matrices=False)
    return u[:, s > 1e-10]


def _davidson(action, diagonal, roots, tol, max_cycle, *, xp=np):
    """Block Davidson in the exact spin space, with thick restarts."""
    n = len(diagonal)
    width, capacity = _subspace(n, roots)
    q = xp.empty((n, 0))
    y = xp.empty_like(q)
    host = np.asarray if xp is np else xp.asnumpy
    if width == n:
        trial = np.eye(n)
    else:
        # Every spatial irrep must have a chance to enter the spectrum.
        # Pure occupation seeds can miss lower roots in a disconnected block.
        rng = np.random.default_rng(322729)
        trial = rng.standard_normal((n, width)) / np.sqrt(n)
        trial[np.argsort(diagonal)[:width], np.arange(width)] += 1
        trial = np.linalg.qr(trial)[0]
    trial = xp.asarray(trial)
    diagonal = xp.asarray(diagonal)
    vectors = 0
    for step in range(1, max_cycle + 1):
        vectors += trial.shape[1]
        q = xp.column_stack((q, trial))
        y = xp.column_stack((y, action(trial)))
        projected = host(q.T @ y)
        e, z = np.linalg.eigh(0.5 * (projected + projected.T))
        e, z = e[:width], xp.asarray(z[:, :width])
        x, ax = q @ z, y @ z
        r = ax - x * xp.asarray(e)
        errors = host(xp.linalg.norm(r, axis=0))
        if np.max(errors[:roots]) <= 0.8 * tol:
            return e[:roots], host(x[:, :roots]), step, vectors
        if step == max_cycle:
            break
        active = errors > 0.8 * tol
        if q.shape[1] + active.sum() > capacity and capacity < n:
            q, y = x, ax
        # A positive floor prevents both zero denominators and sign
        # changes near the current Ritz values.
        delta = xp.maximum(diagonal[:, None] - xp.asarray(e[active]), 0.1)
        z = r[:, xp.asarray(np.flatnonzero(active))] / delta
        z /= xp.linalg.norm(z, axis=0)
        trial = _orthogonal(q, z, xp)
        if not trial.shape[1]:
            raise RuntimeError("MR-EOM direct CI subspace stopped growing")
    raise RuntimeError(
        f"MR-EOM direct CI did not converge in {max_cycle} iterations "
        f"(residual {np.max(errors[:roots]):.3g} Eh)"
    )


def _cas(nc, no, h, eri, det, u):
    """All eigenvalues of the CAS principal block, folding its fixed closed shell."""
    if u.shape[1] == 0:
        return np.empty(0)
    na = no - nc
    c, a = slice(nc), slice(nc, no)
    shift = 2 * np.trace(h[c, c])
    shift += 2 * np.einsum("iijj", eri[c, c, c, c])
    shift -= np.einsum("ijji", eri[c, c, c, c])
    eff = h[a, a] + 2 * np.einsum("pqii->pq", eri[a, a, c, c])
    eff -= np.einsum("piiq->pq", eri[a, c, c, a])
    mask = (1 << na) - 1
    bits = np.fromiter(
        (
            ((int(d) >> nc) & mask) | (((int(d) >> (len(h) + nc)) & mask) << na)
            for d in det
        ),
        dtype=np.uint64 if na <= 31 else object,
        count=len(det),
    )
    if na > 31:
        from ._mr_eom_wide import hamiltonian

        mat = hamiltonian(bits, na, eff, eri[a, a, a, a])
        return np.linalg.eigvalsh(u.T @ (mat @ u)) + shift
    mat = _internal_matrix(bits, na, eff, eri[a, a, a, a])
    return np.linalg.eigvalsh((u.T @ (mat @ u)).toarray()) + shift


class DirectCI:
    def __init__(self, nc, no, tol, max_cycle, *, gpu=False):
        if (
            not isinstance(tol, Real)
            or isinstance(tol, bool)
            or not np.isfinite(tol)
            or tol <= 0
        ):
            raise ValueError("ci_tol must be positive and finite")
        if (
            not isinstance(max_cycle, Integral)
            or isinstance(max_cycle, bool)
            or max_cycle <= 0
        ):
            raise ValueError("ci_max_cycle must be a positive integer")
        self.nc, self.no = nc, no
        self.tol, self.max_cycle = tol, max_cycle
        self.gpu = gpu
        self.info = {}

    def solve(self, spin, roots, det, masks, u, ref, h, eri):
        op = PairHamiltonian(det, self.nc, self.no, h, eri)
        keep = masks[0, 0]
        cas = _cas(self.nc, self.no, h, eri, det[keep], u[keep, :ref])
        approximate = u.power(2).T @ op.diagonal

        def action(x):
            return u.T @ op.apply(u @ x)

        if self.gpu:
            from ._mr_eom_direct_cuda import solve

            values, v, iterations, vectors = solve(
                op, u, approximate, roots, self.tol, self.max_cycle
            )
        else:
            values, v, iterations, vectors = _davidson(
                action, approximate, roots, self.tol, self.max_cycle
            )
        coeff = u @ v
        residuals = np.linalg.norm(op.apply(coeff) - coeff * values, axis=0)
        if not np.all(residuals <= self.tol) or not np.allclose(
            coeff.T @ coeff, np.eye(roots), rtol=0, atol=1e-9
        ):
            raise RuntimeError(
                "MR-EOM direct CI determinant residual or orthogonality failed"
            )
        self.info[spin] = CIInfo(iterations, vectors, residuals, op.nbytes, len(det))
        return values, coeff, cas
