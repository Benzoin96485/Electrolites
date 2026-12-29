"""Enumerate only the requested MR-EOM determinant classes and total spin."""

from math import comb

import numpy as np
from pyscf import fci
from scipy import sparse

from . import _mr_eom_wide as wide
from .mrci import _pairs, _spin_square


def _sectors(widths, classes, na, nb):
    """Population triples (core, active, virtual), per spin and per class."""
    core = widths[0]
    for label, (holes, particles) in enumerate(classes):
        for ha in range(holes + 1):
            for pa in range(particles + 1):
                hb, pb = holes - ha, particles - pa
                a = (core - ha, na - core + ha - pa, pa)
                b = (core - hb, nb - core + hb - pb, pb)
                size = 1
                for k, x, y in zip(widths, a, b):
                    if not (0 <= x <= k and 0 <= y <= k):
                        size = 0
                        break
                    size *= comb(k, x) * comb(k, y)
                if size:
                    yield label, a, b, size


def _strings(widths, occ):
    out = np.zeros(1, dtype=np.uint64)
    start = 0
    for k, count in zip(widths, occ):
        if count:
            modes = range(start, start + k)
            bits = fci.cistring.make_strings(modes, count).astype(np.uint64)
            out = (out[:, None] | bits).ravel()
        start += k
    return out


def _guard(nbytes, max_memory):
    if not nbytes <= max_memory * 1e6:
        raise MemoryError(
            f"MR-EOM CI array budget is {nbytes/1e6:.2f} MB, max_memory is {max_memory} MB"
        )


def _determinants(n, nc, no, na, nb, classes, max_memory, direct_roots=None):
    widths = nc, no - nc, n - no
    sectors = list(_sectors(widths, classes, na, nb))
    nd = sum(x[-1] for x in sectors)
    if not nd:
        raise ValueError(f"No determinants for spin {(na-nb)/2} in this EOM space")
    # Budget for the spin projector, projected Hamiltonian, eigensolver,
    # and one- and two-electron removal strings before constructing arrays.
    if direct_roots is not None:
        from ._mr_eom_direct import storage

        budget = storage(widths, sectors, na + nb, direct_roots)
    else:
        budget = 96 * nd**2 + 256 * nd * (na + nb) ** 2
    _guard(budget, max_memory)
    make = wide.strings if n > 31 else _strings
    det = np.empty(nd, dtype=object if n > 31 else np.uint64)
    labels = np.empty(nd, dtype=np.int8)
    start = 0
    for label, a, b, size in sectors:
        alpha = make(widths, a)
        beta = make(widths, b)
        det[start : start + size] = (alpha[:, None] | (beta << n)).ravel()
        labels[start : start + size] = label
        start += size
    # Keep the public state ordering of a restricted PySCF FCI vector.
    order = np.lexsort((det >> n, det % (1 << n)))
    det, labels = det[order], labels[order]
    if direct_roots is not None:
        return det, labels
    if n > 31:
        # The wide join also splits large groups of equal residues.
        npair = nd * comb(na + nb, 2)
        _guard(budget + 192 * min(wide._BATCH, max(nd, npair) ** 2), max_memory)
        return det, labels
    # The Slater-Condon join can exceed Ndet**2 due to repeated residues.
    # Count the actual links without forming the Cartesian products.
    residues = _pairs(det, range(2 * n))[3]
    sizes = np.unique(residues, return_counts=True)[1]
    _guard(budget + 160 * int(sizes @ sizes), max_memory)
    return det, labels


def _repeated_blocks(det, labels, n, na, nb):
    """Reuse S² diagonalizations for equal numbers of open sites.

    The determinants of any spatial occupation are already in increasing
    alpha-string order. Closed sites do not affect relative spin-exchange
    signs. With fixed M_S, block size determines the number of open sites.
    Preserve the class and first-determinant order of the general projector.
    """
    alpha = det % (1 << n)
    beta = det >> n
    signature = ((alpha & beta) << n) | (alpha ^ beta)
    order = np.argsort(signature, kind="stable")
    keys = signature[order]
    start = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    counts = np.diff(np.r_[start, len(det)])
    first = order[start]
    rank = np.empty(len(first), dtype=int)
    blocks, rows, groups = [], [], []
    square = wide.spin_square if n > 31 else _spin_square
    s = (na - nb) * 0.5
    for size in np.unique(counts):
        where = np.flatnonzero(counts == size)
        idx = order[start[where, None] + np.arange(size)]
        if size == 1:
            block = np.ones((1, 1))
        else:
            ss = square(det[idx[0]], n, (na, nb)).toarray()
            e, v = np.linalg.eigh(ss)
            block = v[:, abs(e - s * (s + 1)) < 1e-8]
        rank[where] = block.shape[1]
        rows.append(idx.ravel())
        groups.append(where)
        blocks.append(
            sparse.kron(sparse.eye(len(where)), sparse.csr_matrix(block), format="csr")
        )
    classes = labels[first]
    sequence = np.lexsort((first, classes))
    base = np.empty_like(rank)
    base[sequence] = np.cumsum(rank[sequence]) - rank[sequence]
    cols = np.concatenate(
        [(base[g, None] + np.arange(rank[g[0]])).ravel() for g in groups]
    )
    u = sparse.block_diag(blocks, format="csr")
    return u[np.argsort(np.concatenate(rows))][:, np.argsort(cols)], int(
        rank[classes == 0].sum()
    )


def project(n, nc, no, na, nb, classes, max_memory, *, direct_roots=None):
    """S^2 never mixes spatial occupations. Solve one connected block at a time."""
    det, labels = _determinants(n, nc, no, na, nb, classes, max_memory, direct_roots)
    masks = {key: labels == j for j, key in enumerate(classes)}
    if direct_roots is not None:
        u, reference_dim = _repeated_blocks(det, labels, n, na, nb)
        return det, masks, u, reference_dim
    s = (na - nb) * 0.5
    spin_square = wide.spin_square if n > 31 else _spin_square
    ss = spin_square(det, n, (na, nb)).tocsr()
    _, component = sparse.csgraph.connected_components(ss, directed=False)
    # Order classes first to preserve the CAS principal submatrix.
    order = np.lexsort((component, labels))
    groups = np.split(order, np.flatnonzero(np.diff(component[order])) + 1)
    blocks = []
    reference_dim = 0
    for idx in groups:
        if len(idx) == 1:
            block = np.ones((1, 1))
        else:
            e, v = np.linalg.eigh(ss[idx][:, idx].toarray())
            block = v[:, abs(e - s * (s + 1)) < 1e-8]
        blocks.append(block)
        if labels[idx[0]] == 0:
            reference_dim += block.shape[1]
    u = sparse.block_diag(blocks, format="csr")[np.argsort(order)]
    return det, masks, u, reference_dim
