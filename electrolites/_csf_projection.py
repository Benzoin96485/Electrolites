"""Sparse spin-free excitations and active Hamiltonian projections for CSF-ROPT2.

Occupation is a block label for the *overlap*. The Hamiltonian still connects
different spatial occupations. Only spectator spin strings are conserved by H_act.
"""
from collections import defaultdict
from itertools import product
from math import comb

import numpy as np
from pyscf.fci import cistring, direct_spin1
from scipy import sparse

from .mrpt2_ref import FullSpace

_MAX_LINKS = 400_000


def _strings(n, nelec):
    return tuple(cistring.make_strings(range(n), k) for k in nelec)


def _columns(space, ci, n, nc, nelec, strings, terms):
    """Sparse E_pq and E_pq E_rs on |closed, ci, empty>, including signs.

    Keep coincident contributions separate until a local overlap block is
    assembled. In particular an intermediate with exact cancellation need
    not be recognized as zero here.
    """
    core = (1 << nc)-1
    aa, bb = np.nonzero(ci)
    ia, ib = (np.searchsorted(full, (active[idx] << nc) | core)
              for full, active, idx in zip(strings, _strings(n, nelec), (aa, bb)))
    ref = ia*space.nb+ib, ci[aa, bb]
    jumps, singles = {}, {}

    def apply(op, vec):
        if op not in jumps:
            jumps[op] = []
            for dim, links in ((space.na, space.la), (space.nb, space.lb)):
                src, dst, sign = links[op]
                target = np.zeros(dim, dtype=int)
                phase = np.zeros(dim)
                target[src], phase[src] = dst, sign
                jumps[op].append((target, phase))
        rows, values = vec
        a, b = divmod(rows, space.nb)
        (ta, pa), (tb, pb) = jumps[op]
        i, j = pa[a] != 0, pb[b] != 0
        return (np.concatenate((ta[a[i]]*space.nb+b[i], a[j]*space.nb+tb[b[j]])),
                np.concatenate((values[i]*pa[a[i]], values[j]*pb[b[j]])))

    for term in terms:
        if not term:
            yield ref
            continue
        op = term[-2:]
        if op not in singles:
            singles[op] = apply(op, ref)
        yield singles[op] if len(term) == 2 else apply(term[:2], singles[op])


def basis(ci, n, nelec, nc, nv, terms, thresh, *, complement=False, coupling=False):
    """Orthonormalize single-CSF excitations by occupation, with optional Q.T raw.

    Every ordered product of spin-free E operators has a definite change in
    spatial occupations. A single CSF therefore yields one occupation per
    column. An ordered pair of masks (double, nonempty) identifies that block.
    The first term is the reference if its complement is requested.
    """
    m = nc+n+nv
    electrons = tuple(nc+k for k in nelec)
    strings = _strings(m, electrons)
    space = FullSpace(m, electrons)
    groups = defaultdict(list)
    for col, (rows, values) in enumerate(_columns(space, ci, n, nc, nelec, strings, terms)):
        if not len(rows):
            continue
        a, b = divmod(rows[0], space.nb)
        sa, sb = strings[0][a], strings[1][b]
        groups[sa & sb, sa | sb].append((col, rows, values))

    blocks, w, rank = [], [], 0
    for entries in groups.values():
        cols, rows, values = zip(*entries)
        addresses, inv = np.unique(np.concatenate(rows), return_inverse=True)
        mat = np.zeros((len(addresses), len(cols)))
        local_col = np.repeat(np.arange(len(cols)), list(map(len, rows)))
        np.add.at(mat, (inv, local_col), np.concatenate(values))
        if complement and cols[0] == 0:
            ref = mat[:, 0].copy()
            mat -= ref[:, None]*(ref @ mat)
        q, s, _ = np.linalg.svd(mat, full_matrices=False)
        q = q[:, s*s > thresh]
        if not q.shape[1]:
            continue
        new = np.arange(rank, rank+q.shape[1])
        blocks.append((np.tile(addresses, len(new)), np.repeat(new, len(addresses)),
                       q.T.ravel()))
        if coupling:
            w.append((new, cols, q.T @ mat))
        rank += len(new)

    shape = (space.na*space.nb, rank)
    if not rank:
        return sparse.csc_matrix(shape), None
    rows, cols, values = (np.concatenate(x) for x in zip(*blocks))
    q = sparse.csc_matrix((values, (rows, cols)), shape=shape)
    q.eliminate_zeros()
    if not coupling:
        return q, None
    coeff = np.zeros((rank, len(terms)))
    for local, raw, block in w:
        coeff[np.ix_(local, raw)] = block
    return q, coeff


def _hamiltonian(h, g, n, nelec, rows):
    """Yield rows of H in blocks with a bounded number of links.

    H = H_alpha + H_beta + sum_pqrs (pq|rs) E^alpha_pq E^beta_rs.
    The like-spin Hamiltonians include the one-body terms. Each acts on
    just one spin string, with the other one unchanged. The mixed-spin
    part has no factor 1/2 because the two spin orderings coincide.
    """
    la, lb = (cistring.gen_linkstr_index(range(n), k) for k in nelec)
    na, nb = len(la), len(lb)
    ha = direct_spin1.pspace(h, g, n, (nelec[0], 0), np=na)[1]
    hb = direct_spin1.pspace(h, g, n, (nelec[1], 0), np=nb)[1]
    width = na+nb+la.shape[1]*lb.shape[1]
    step = max(1, _MAX_LINKS//width)
    for start in range(0, len(rows), step):
        row = rows[start:start+step]
        a, b = divmod(row, nb)
        # (created orbital, destroyed orbital, destination string, sign)
        aa, bb = la[a, :, None, :], lb[b, None, :, :]
        mixed = g[aa[..., 0], aa[..., 1], bb[..., 0], bb[..., 1]]
        mixed *= aa[..., 3]
        mixed *= bb[..., 3]
        dest = (aa[..., 2]*nb+bb[..., 2]).reshape(len(row), -1)
        indices = np.concatenate((np.arange(na)[None, :]*nb+b[:, None],
                                  a[:, None]*nb+np.arange(nb)[None, :], dest), axis=1)
        values = np.concatenate((ha[a], hb[b], mixed.reshape(len(row), -1)), axis=1)
        # Repeated destinations in each row contribute additively in CSR.
        block = sparse.csr_matrix((values.ravel(), indices.ravel(), np.arange(len(row)+1)*width),
                                  shape=(len(row), na*nb))
        block.eliminate_zeros()
        yield row, block


def _sandwich(h, g, n, nelec, q, result):
    """Accumulate Q.T H Q over rows ordered by first occupied column."""
    rows, first = np.unique(q.indices, return_index=True)
    rows = rows[np.argsort(first)]
    q = q.tocsr()
    for row, block in _hamiltonian(h, g, n, nelec, rows):
        lhs = q[row]
        cols = np.unique(lhs.indices)
        result[cols] += (lhs[:, cols].T @ (block @ q)).toarray()


def project(h, g, n, nelec, q, nc=0, nv=0):
    """Project H_act, resolving spectator occupations without zero padding."""
    out = np.zeros((q.shape[1],)*2)
    if not (nc or nv):
        _sandwich(h, g, n, nelec, q, out)
        return out
    m = nc+n+nv
    mask = ((1 << n)-1) << nc
    electrons = tuple(nc+k for k in nelec)
    alpha, beta = _strings(m, electrons)
    coo = q.tocoo(copy=False)
    ia, ib = divmod(coo.row, len(beta))
    sa, sb = alpha[ia], beta[ib]
    ea, eb = sa & ~mask, sb & ~mask
    for a in np.unique(ea):
        for b in np.unique(eb[ea == a]):
            take = (ea == a) & (eb == b)
            ne = (electrons[0]-int(a).bit_count(), electrons[1]-int(b).bit_count())
            aa, bb = _strings(n, ne)
            rows = (np.searchsorted(aa, (sa[take] & mask) >> nc)*len(bb)
                    + np.searchsorted(bb, (sb[take] & mask) >> nc))
            block = sparse.csc_matrix((coo.data[take], (rows, coo.col[take])),
                                      shape=(len(aa)*len(bb), q.shape[1]))
            _sandwich(h, g, n, ne, block, out)
    return out


def raw_columns(ci, n, nelec, nc, nv, terms):
    """Excitation columns grouped into allowed spectator spin sectors.

    The spectator occupations are still fixed by the class. Stack the
    allowed spectator spin sectors in active determinant order before one
    joint SVD, retaining coherent couplings between the sectors.
    """
    m = nc+n+nv
    electrons = tuple(nc+k for k in nelec)
    strings = _strings(m, electrons)
    space = FullSpace(m, electrons)
    occ = {i: 2 for i in range(nc)}
    occ.update({a: 0 for a in range(nc+n, m)})
    for j, orbital in enumerate(terms[0]):
        if orbital in occ:
            occ[orbital] += 1 if j % 2 == 0 else -1
    both = sum(1 << p for p, value in occ.items() if value == 2)
    single = [p for p, value in occ.items() if value == 1]
    mask = ((1 << n)-1) << nc
    blocks, addresses = [], []
    for spins in product((0, 1), repeat=len(single)):
        ea, eb = (both + sum(1 << p for p, t in zip(single, spins) if t == sigma)
                  for sigma in (0, 1))
        ia = np.flatnonzero((strings[0] & ~mask) == ea)
        ib = np.flatnonzero((strings[1] & ~mask) == eb)
        if not len(ia) or not len(ib):
            continue
        ne = (electrons[0]-int(ea).bit_count(), electrons[1]-int(eb).bit_count())
        addresses.append((ia[:, None]*space.nb+ib).ravel())
        blocks.append((ne, len(ia)*len(ib)))
    if not blocks:
        return None
    ids = np.concatenate(addresses)
    order = np.argsort(ids)
    ids = ids[order]
    raw = np.zeros((len(ids), len(terms)))
    for col, (rows, values) in enumerate(_columns(space, ci, n, nc, nelec, strings, terms)):
        np.add.at(raw[:, col], order[np.searchsorted(ids, rows)], values)
    return raw, blocks


def correlated(h, g, ci, n, nelec, nc, nv, terms, thresh):
    """Reduced H and Q.T raw for a CISD density with many occupations."""
    result = raw_columns(ci, n, nelec, nc, nv, terms)
    if result is None:
        return None
    raw, blocks = result
    u, s, vt = np.linalg.svd(raw, full_matrices=False)
    keep = s*s > thresh
    if not np.any(keep):
        return None
    q = np.ascontiguousarray(u[:, keep])
    del raw, u
    w = s[keep, None]*vt[keep]
    projected = np.zeros((len(w), len(w)))
    start = 0
    for ne, size in blocks:
        v = q[start:start+size]
        for row, block in _hamiltonian(h, g, n, ne, np.arange(size)):
            projected += v[row].T @ (block @ v)
        start += size
    return projected, w


def memory(pattern, nc, nv, batch_size, cisd_density=False):
    """Estimate workspace in MB for sparse Hamiltonian projections."""
    n, nb = len(pattern), pattern.count('-')
    support = comb(n, nb)
    rank = 0
    # k doubly occupied and k empty orbitals. At most identity and pair
    # exchanges, E_pq and n-2 spectators, or two different pairings.
    for k in range(min(2, nb)+1):
        spin = comb(n-2*k, nb-k)-(comb(n-2*k, nb-k-1) if nb > k else 0)
        rank += comb(n, k)*comb(n-k, k)*min(spin, (1+comb(n, 2), n-1, 2)[k])
    raw = (1+n*n+n**4)*support
    ext = (n+n**3) if nc or nv else 0
    strings = max(comb(n, k) for k in range(max(0, nb-2), min(n, nb+2)+1))
    det = strings**2
    links = min(_MAX_LINKS, det*(2*strings+n**4))
    projected = 7*max(rank, ext)**2
    if cisd_density and ext:
        # At most 2^s spectator sectors for s different external labels.
        sectors = max(2*ext, 4*(1+2*n*n), 8*2*n)
        projected = max(projected, 5*sectors*det)
    batch = max(nc*nc*nv, min(batch_size, (nc*nv)**2),
                min(batch_size, max(nc, nv))*ext,
                min(batch_size, max(nc, nv)**2)*n*n,
                min(batch_size, nc*nv)*(1+2*n*n),
                min(batch_size, nc*nv*max(nc, nv))*2*n)
    return 8.e-6*(2*((nc+n)*(nv+n))**2+6*batch+8*det
                  + max(16*raw, projected+12*links))
