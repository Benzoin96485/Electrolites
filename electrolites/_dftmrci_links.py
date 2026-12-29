"""Spin-complete, blocked R2016 Hamiltonian for the optional selected-ci extra.

The strings used for connection lookup are in lexical order. Determinant
rows of the spin projector, the sparse H slabs and the transition lists
share configuration order (then increasing alpha mask).
"""
from itertools import combinations
from math import comb

import numpy as np
from scipy import sparse

from . import _determinant_bits as sci


def _spin_strings(k, spin):
    if k == 2*spin:
        return np.ones((1, k), dtype=np.int8)
    # Python integers also cover high-spin cases with more than 64 sites.
    alpha = sorted(combinations(range(k), k//2+spin), key=lambda up: sum(1 << p for p in up))
    out = np.zeros((len(alpha), k), dtype=np.int8)
    for row, up in enumerate(alpha):
        out[row, list(up)] = 1
    return out


def _couplings(k, spin, order=None):
    """Sequential spin-1/2 coupling to S=M=spin on k unpaired sites.

    Paths record *twice* the partial S. The sign on each determinant
    orders its open-shell creators as alpha followed by beta. The omitted
    closed-shell factors are a common phase within each occupation.
    """
    if k == 2*spin:
        return np.ones((1, 1))
    # Prevent accidentally building a huge dense spin block for a single
    # high-seniority configuration, even when its determinant count fits.
    m = comb(k, k//2+spin)
    n = m - comb(k, k//2+spin+1)
    if m*n > 8_000_000:
        raise ValueError(f'open-shell spin projector too large ({m} by {n})')
    bits = _spin_strings(k, spin)
    paths = [(0,)]
    for p in range(k):
        paths = [path+(j,) for path in paths for j in (path[-1]+1, path[-1]-1)
                 if j >= 0 and abs(j-2*spin) <= k-p-1]
    tree = np.asarray(paths)
    coeff = np.ones((m, n))
    z = np.zeros((m, 1))
    for p in range(k):
        sj = tree[:, p]
        site = p if order is None else order[p]
        sigma = 2*bits[:, site, None]-1
        raising = sj < tree[:, p+1]
        c2 = np.where(raising, sj+2+sigma*z, sj-sigma*z) / (2*(sj+1))
        # A path that violates |M| <= S already has a zero amplitude.
        coeff *= np.sqrt(np.maximum(c2, 0)) * np.where(raising, 1, -sigma)
        z += sigma
    # Determinant signs and bit strings stay in canonical MO order even
    # if the spin tree couples the reference orbitals first.
    swaps = ((1-bits).cumsum(axis=1)*bits).sum(axis=1)
    coeff *= (1-2*(swaps % 2))[:, None]
    return coeff


def _projector(occ, spin, internal=None):
    """Share spin trees across configurations with the same coupling order."""
    nopen = np.count_nonzero(occ == 1, axis=1)
    forms = {k: _couplings(int(k), spin) for k in np.unique(nopen)}
    blocks = [forms[k] for k in nopen]
    nd = np.array([m.shape[0] for m in blocks])
    nc = np.array([m.shape[1] for m in blocks])
    up = np.repeat(occ == 2, nd, axis=0)
    start = np.cumsum(nd) - nd
    for k, block in forms.items():
        if not k:
            continue
        group = np.flatnonzero(nopen == k)
        sites = np.nonzero(occ[group] == 1)[1].reshape(len(group), k)
        if internal is not None and k > 2*spin:
            order = np.argsort(~internal[sites], axis=1, kind='stable')
            unique, labels = np.unique(order, axis=0, return_inverse=True)
            forms_k = [block if np.all(z == np.arange(k)) else _couplings(int(k), spin, z)
                       for z in unique]
            for g, label in zip(group, labels.ravel()):
                blocks[g] = forms_k[label]
        rows = start[group, None]+np.arange(len(block))
        up[rows[:, :, None], sites[:, None, :]] = _spin_strings(int(k), spin)
    u = sparse.block_diag(blocks, format='csr')
    u.eliminate_zeros()
    return up, u, nd, nc


@sci._jit
def _distance(words, i, j):
    count = 0
    for w in range(words.shape[1]):
        count += sci._pop(words[i, w] ^ words[j, w])
    return count


@sci._jit
def _difference(words, i, j):
    """One or two occupied indices present in i and absent in j."""
    p, r = -1, -1
    for w in range(words.shape[1]):
        mask = words[i, w] & ~words[j, w]
        while mask:
            if p < 0:
                p = 64*w+sci._ctz(mask)
            else:
                r = 64*w+sci._ctz(mask)
            mask &= mask-1
    return p, r


@sci._jit
def _singles(words, phase):
    """Unique string pairs differing by one replacement."""
    ptr = np.zeros(len(words)+1, np.int64)
    table = np.empty((1024, 2), np.int32)
    size = 0
    for i in range(len(words)):
        for j in range(len(words)):
            if _distance(words, i, j) != 2:
                continue
            p, _ = _difference(words, i, j)
            q, _ = _difference(words, j, i)
            if size == len(table):
                table = np.concatenate((table, np.empty_like(table)))
            table[size, 0] = j
            table[size, 1] = phase[i, p]*phase[j, q]*(1+p*phase.shape[1]+q)
            size += 1
        ptr[i+1] = size
    return ptr, table[:size].copy()


def _strings(bits):
    """Group determinants by exact multiword alpha or beta string."""
    n = bits.shape[1]
    packed = np.packbits(np.pad(bits, ((0, 0), (0, -n % 64))), axis=1, bitorder='little')
    words, idx, ids, count = np.unique(packed.view('<i8'), axis=0, return_index=True,
                                       return_inverse=True, return_counts=True)
    unique = bits[idx]
    phase = (1-2*((np.cumsum(unique, axis=1)-unique) % 2)).astype(np.int8)
    occ = np.nonzero(unique)[1].reshape(len(unique), -1)
    ptr = np.append(0, np.cumsum(count))
    return (ids.ravel(), ptr, np.argsort(ids.ravel()), words, phase, occ,
            *_singles(words, phase))


@sci._jit
def _one_spin(i, same, other, h, eri, pair, size, target, value, single):
    """Hold the other string fixed, including its Coulomb spectators."""
    ids, _, _, words, phase, occ, _, _ = same
    j, spectator = ids[i], other[0][i]
    for pos in range(other[1][spectator], other[1][spectator+1]):
        row = other[2][pos]
        k = ids[row]
        d = _distance(words, j, k)
        if d != 2 and d != 4:
            continue
        p, r = _difference(words, j, k)
        q, s = _difference(words, k, j)
        sign = phase[j, p]*phase[k, q]
        pq = pair[p, q]
        target[size] = row
        if d == 4:
            sign *= phase[j, r]*phase[k, s]
            v = eri[pq, pair[r, s]]-eri[pair[p, s], pair[r, q]]
            single[size] = 0
        else:
            v = h[p, q]
            for m in occ[j]:
                if m != p:
                    v += eri[pq, pair[m, m]]-eri[pair[p, m], pair[q, m]]
            for m in other[5][spectator]:
                v += eri[pq, pair[m, m]]
            single[size] = sign*(1+p*len(h)+q)
        value[size] = sign*v
        size += 1
    return size


@sci._jit
def _rows(lo, hi, old_det, a, b, det_id, diagonal, pf, h, eri, pair):
    """Exact row slabs. Alpha and beta replacements give the mixed doubles."""
    n = len(h)
    target, value = np.empty(len(det_id), np.int32), np.empty(len(det_id))
    single = np.empty(len(det_id), np.int32)
    alpha, ptr, rows, _, _, _, aptr, alinks = a
    beta, _, _, words, _, _, bptr, blinks = b
    marked = np.zeros(len(words), np.int32)
    count = np.zeros(hi-lo, np.int64)
    idx, vals = np.empty(8192, np.int32), np.empty(8192)
    links = np.empty((1024, 3), np.int32)
    nnz = ns = 0
    for i in range(lo, hi):
        target[0], value[0], single[0] = i, diagonal[i], 0
        size = _one_spin(i, a, b, h, eri, pair, 1, target, value, single)
        size = _one_spin(i, b, a, h, eri, pair, size, target, value, single)
        ia, ib = alpha[i], beta[i]
        for t in range(bptr[ib], bptr[ib+1]):
            marked[blinks[t, 0]] = blinks[t, 1]
        for t in range(aptr[ia], aptr[ia+1]):
            ja, sa = alinks[t, 0], alinks[t, 1]
            pq = pair[(abs(sa)-1)//n, (abs(sa)-1) % n]
            for pos in range(ptr[ja], ptr[ja+1]):
                row = rows[pos]
                sb = marked[beta[row]]
                if not sb:
                    continue
                rs = pair[(abs(sb)-1)//n, (abs(sb)-1) % n]
                v = eri[pq, rs] if (sa < 0) == (sb < 0) else -eri[pq, rs]
                if det_id[i] == det_id[row]:
                    v *= 1-pf
                target[size], value[size], single[size] = row, v, 0
                size += 1
        for t in range(bptr[ib], bptr[ib+1]):
            marked[blinks[t, 0]] = 0
        while nnz+size > len(idx):
            idx = np.concatenate((idx, np.empty_like(idx)))
            vals = np.concatenate((vals, np.empty_like(vals)))
        start = nnz
        for t in range(size):
            if value[t] != 0:
                vals[nnz], idx[nnz] = value[t], target[t]
                nnz += 1
            # A transition can contribute even when its H element vanishes.
            if single[t] and (i < target[t] or target[t] < old_det):
                if ns == len(links):
                    links = np.concatenate((links, np.empty_like(links)))
                links[ns, 0], links[ns, 1], links[ns, 2] = i, target[t], single[t]
                ns += 1
        count[i-lo] = nnz-start
    return count, idx[:nnz].copy(), vals[:nnz].copy(), links[:ns].copy()


@sci._jit
def _damp(ptr, indices, values, csf_id, mean, p1, p2, first):
    for i in range(len(ptr)-1):
        left = csf_id[i+first]
        for k in range(ptr[i], ptr[i+1]):
            right = csf_id[indices[k]]
            if left != right:
                x = (p2*(mean[left]-mean[right]))**5
                values[k] *= p1 / (1+x*np.arctan(x))


def _blocks(nd, rows=256):
    """Split only at configuration boundaries, to keep both projectors local."""
    start = 0
    size = 0
    for i, n in enumerate(nd):
        if size and size+n > rows:
            yield start, i
            start, size = i, 0
        size += n
    yield start, len(nd)


def _parity(ref, active, occ, base):
    """Embed the earlier reference orbitals in a larger MO set.

    Inserting a new doubly occupied site crosses all earlier open-shell
    creators. Every determinant in the same configuration has the same
    parity, which can also be applied after the spin projection.
    """
    nref = ref.csf_id[-1]+1
    idx = np.searchsorted(active, ref.active)
    extra = np.setdiff1d(np.flatnonzero(base), idx)
    later = len(extra)-np.searchsorted(extra, idx)
    phase = 1-2*((occ[:nref, idx] @ later) % 2)
    return phase, idx


def _embed(ref, active, occ, base, det_id):
    """Embed the earlier reference block and its transition lists."""
    phase, idx = _parity(ref, active, occ, base)
    nref = len(phase)
    block = ref.matrix
    if np.any(phase != phase[0]):
        sign = sparse.diags(phase[ref.csf_id].astype(float))
        block = (sign @ block @ sign).tocsr()
    i, j, signed = ref.singles.T
    p, q = divmod(abs(signed)-1, len(idx))
    oriented = np.sign(signed)*phase[det_id[i]]*phase[det_id[j]]
    moved = oriented*(1+idx[p]*len(active)+idx[q])
    links = np.column_stack((i, j, moved)).astype(np.int32)
    return block, links, nref


def _prepare(occ, base, eps, eri, spin, param, correction, internal=None):
    """Shared determinant data for variational and perturbative solvers."""
    n = len(base)
    up, u, nd, nc = _projector(occ, spin, internal)
    det_id = np.repeat(np.arange(len(occ)), nd)
    csf_id = np.repeat(np.arange(len(occ)), nc)
    p, q = np.indices((n, n))
    high = np.maximum(p, q)
    pair = high*(high+1)//2 + np.minimum(p, q)
    diag = pair.diagonal()
    j, k = eri[np.ix_(diag, diag)], eri.diagonal()[pair]
    hf = np.zeros((n, n))
    for i in np.flatnonzero(base):
        hf += 2*eri[pair, diag[i]] - eri[np.ix_(pair[i], pair[i])]
    h = np.diag(eps) - hf
    offset = base @ (eps - .5*np.diag(hf))
    down = (occ[det_id] - up).astype(bool)
    diag = occ @ np.diag(h) - offset + .5*np.sum((occ@j)*occ, axis=1)
    diagonal = diag[det_id] - .5*np.sum((up@k)*up + (down@k)*down, axis=1)
    diagonal += correction(occ, base, j, k, det_id, up, param)
    a, b = _strings(up), _strings(down)
    return u, nd, nc, det_id, csf_id, a, b, diagonal, h, pair


def build(occ, base, eps, eri, spin, param, correction, reuse=None):
    """Assemble the selected CSF matrix with a triangular orbital-pair Gram matrix."""
    u, nd, nc, det_id, csf_id, a, b, diagonal, h, pair = _prepare(
        occ, base, eps, eri, spin, param, correction)
    d, c = np.append(0, np.cumsum(nd)), np.append(0, np.cumsum(nc))
    nref = 0
    if reuse is not None:
        block, saved, nref = _embed(*reuse, occ, base, det_id)
    args = d[nref], a, b, det_id, diagonal, param.p_f, h, eri, pair

    def project(lo, hi):
        count, idx, values, singles = _rows(d[lo], d[hi], *args)
        shape = (d[hi]-d[lo], len(det_id))
        slab = sparse.csr_matrix((values, idx, np.append(0, np.cumsum(count))), shape=shape)
        proj = u[d[lo]:d[hi], c[lo]:c[hi]]
        return (proj.T.tocsr() @ slab @ u), singles

    jobs = ((lo+nref, hi+nref) for lo, hi in _blocks(nd[nref:]))
    slabs = sci._threads(project, jobs)
    matrix = sparse.vstack([block for block, _ in slabs], format='csr')
    singles = np.concatenate([pairs for _, pairs in slabs])
    del slabs
    diag = matrix.diagonal(c[nref])
    if nref:
        diag = np.concatenate((block.diagonal(), diag))
    mean = np.bincount(csf_id, diag) / nc
    _damp(matrix.indptr, matrix.indices, matrix.data, csf_id, mean, param.p1, param.p2, c[nref])
    matrix.eliminate_zeros()
    if nref:
        upper = sparse.hstack((block, matrix[:, :c[nref]].T), format='csr')
        matrix = sparse.vstack((upper, matrix), format='csr')
        singles = np.vstack((saved, singles))
    return matrix, np.column_stack((a[0], b[0])), u, csf_id, singles


@sci._jit
def _one_body(same, other, n):
    """Single replacements for properties, even if their energy coupling is zero."""
    ids, _, _, words, phase, _, _, _ = same
    links = np.empty((1024, 3), np.int32)
    count = 0
    for i in range(len(ids)):
        spectator, j = other[0][i], ids[i]
        for pos in range(other[1][spectator], other[1][spectator+1]):
            row = other[2][pos]
            if row <= i:
                continue
            k = ids[row]
            if _distance(words, j, k) != 2:
                continue
            p, _ = _difference(words, j, k)
            q, _ = _difference(words, k, j)
            signed = phase[j, p]*phase[k, q]*(1+p*n+q)
            if count == len(links):
                links = np.concatenate((links, np.empty_like(links)))
            links[count, 0], links[count, 1], links[count, 2] = i, row, signed
            count += 1
    return links[:count].copy()


def _spin_diagonal(occ, spin, k, pf, u, diagonal, nc, internal):
    """CSF diagonal including off-diagonal spin exchanges within an occupation.

    An opposite-spin swap has fermion sign (-1)^m for m intervening open
    sites. Closed sites contribute two sign changes. Contract each pair
    with the common spin tree once per seniority, then use its exchange
    integrals for all configurations in that group.
    """
    energy = u.power(2).T @ diagonal
    start = np.cumsum(nc) - nc
    nopen = np.count_nonzero(occ == 1, axis=1)
    for m in np.unique(nopen):
        if m == 2 * spin:
            continue
        m = int(m)
        which = np.flatnonzero(nopen == m)
        sites = np.nonzero(occ[which] == 1)[1].reshape(len(which), m)
        if internal is not None:
            order = np.argsort(~internal[sites], axis=1, kind='stable')
            sites = np.take_along_axis(sites, order, axis=1)
        alpha = _spin_strings(m, spin)
        csf = _couplings(m, spin)
        index = {s.tobytes(): i for i, s in enumerate(alpha)}
        p, q = np.triu_indices(m, 1)
        factors = np.zeros((len(p), csf.shape[1]))
        for i, (a, b) in enumerate(zip(p, q)):
            first = np.flatnonzero((alpha[:, a] == 1) & (alpha[:, b] == 0))
            swapped = alpha[first].copy()
            swapped[:, a], swapped[:, b] = 0, 1
            second = [index[s.tobytes()] for s in swapped]
            sign = 1 if (b-a) % 2 else -1
            factors[i] = 2*sign*(1-pf)*np.sum(csf[first]*csf[second], axis=0)
        slots = start[which, None] + np.arange(csf.shape[1])
        energy[slots] += k[sites[:, p], sites[:, q]] @ factors
    return energy


def perturbative(occ, base, eps, eri, spin, param, correction, ref, active, *, densities=True):
    """Return Q diagonals and Q-to-reference couplings in matching CSF order."""
    phase, _ = _parity(ref, active, occ, base)
    nref = len(phase)
    # An EN diagonal depends on the CSF basis. Couple orbitals occupied
    # in any reference first, then the remaining orbitals. The groups
    # can interleave after a reference update. No reference CSF changes.
    internal = np.any(occ[:nref], axis=0)
    if not np.any(internal[1:] & ~internal[:-1]):
        internal = None
    u, nd, nc, det_id, csf_id, a, b, diagonal, h, pair = _prepare(
        occ, base, eps, eri, spin, param, correction, internal)
    d, c = np.append(0, np.cumsum(nd)), np.append(0, np.cumsum(nc))
    nr = c[nref]
    diag = _spin_diagonal(occ, spin, eri.diagonal()[pair], param.p_f, u, diagonal, nc, internal)
    mean = np.bincount(csf_id, diag) / nc
    q = u[d[nref]:, nr:]
    args = 0, a, b, det_id, diagonal, param.p_f, h, eri, pair

    def project(lo, hi):
        count, indices, values, _ = _rows(d[lo], d[hi], *args)
        shape = (d[hi]-d[lo], len(det_id))
        slab = sparse.csr_matrix((values, indices, np.append(0, np.cumsum(count))), shape=shape)
        left = u[d[lo]:d[hi], c[lo]:c[hi]]
        return left.T.tocsr() @ slab[:, d[nref]:] @ q

    # Only reference rows are evaluated. No external-external Hamiltonian.
    slabs = sci._threads(project, _blocks(nd[:nref]))
    qr = sparse.vstack(slabs, format='csr').T.tocsr()
    _damp(qr.indptr, qr.indices, qr.data, csf_id, mean, param.p1, param.p2, nr)
    qr.eliminate_zeros()
    singles = None
    if densities:
        singles = np.vstack((_one_body(a, b, len(base)), _one_body(b, a, len(base))))
    return (diag[nr:], qr, phase[ref.csf_id], np.column_stack((a[0], b[0])),
            u, csf_id, singles)
