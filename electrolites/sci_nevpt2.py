"""NEVPT2 on selected-CI references (`docs/M4_SCI_NEVPT2.md`, roadmap H02).

    mc.fcisolver = SelectedCI(mol, tgen=1e-4, tvar=1e-7)
    mc.kernel()
    pt = SCINEVPT2(mc)                    # gpu=True: linear algebra on the GPU
    pt.kernel()
    pt.e_tot, pt.e_tot_sc                 # FIC-NEVPT2, SC-NEVPT2

``fic_nevpt2_gpu`` needs the CI vector only through expectation values with
at most six free active indices.  ``dyall_strings`` computes them for a vector
on a list of determinants.  It runs over the determinants J of the interacting
space (those reached by E_rs E_pq |0>), one alpha string at a time:

    W_J[rs, pq] = <J| E_rs E_pq |0>,  T_J = <J| E_kl |0>,  Z_J = <J| H |0>
    <J| H E_kl |0> = sum_K <J| E_kl |K> Z_K + <J| [H, E_kl] |0>
    R_V[rs, pq, kl] = sum_J W_J[rs, pq] V_J[kl],  V = T, H T, Y (, E_kl H |0>)

The commutator and Y are contractions of W_J with the integrals.  Only Z is
kept for all J.  No sum is truncated and H|0> = E|0> is not used, so that the
result is the full-rank NEVPT2 of the vector.  ``rank='reduced'`` removes the
residual <0| P+ Q (H - E0) |0> and gives the conventional commutator form.
"""
import functools
import threading

import numpy as np

from pyscf import lib
from pyscf.fci.direct_spin1 import _unpack_nelec
from pyscf.lib import logger

from electrolites import caspt2_gpu as C
from electrolites import mrpt2_sym as M
from electrolites._population import host
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.mrpt2_multistate import QDNEVPT2
from electrolites.selected_ci import (Dets, SCIvector, _bits, _ctz, _dets, _Integrals, _jit,
                                      _pair, _pop, _search, _sgn, _slot, _targets, _threads)

cp = C.cp   # respect the shared engine's optional device dependency


# ------------------------------------------------- <J| E_rs E_pq |I>, <J| E_pq |I>
@_jit
def _add(m, z, x, w, jb, jx, jw):
    jb[m], jx[m], jw[m] = z, x, w
    return m+1


@_jit
def _one(m, n, p, q, s, z, y, y1, other, jb, jx, jw):
    """All products that move one electron q -> p (sign s) in the string y,
    y1 the result, ``other`` the string of the other spin; z: beta of J."""
    n2 = n*n
    pq = p*n+q
    m = _add(m, z, n2*n2+pq, s, jb, jx, jw)
    for o in range(n):
        oo, bit = o*n+o, 1 << o
        if other & bit:
            m = _add(m, z, oo*n2+pq, s, jb, jx, jw)
            m = _add(m, z, pq*n2+oo, s, jb, jx, jw)
        if y1 & bit:
            m = _add(m, z, oo*n2+pq, s, jb, jx, jw)
        if y & bit:
            m = _add(m, z, pq*n2+oo, s, jb, jx, jw)
            if o != q:
                m = _add(m, z, (o*n+q)*n2+p*n+o, -s, jb, jx, jw)
        elif o != p:
            m = _add(m, z, (p*n+o)*n2+o*n+q, s, jb, jx, jw)
    return m


@_jit
def _two(m, n, p, q, r, s, g, z, jb, jx, jw):
    """Two electrons of one spin, q -> p and s -> r."""
    n2 = n*n
    m = _add(m, z, (p*n+q)*n2+r*n+s, g, jb, jx, jw)
    m = _add(m, z, (r*n+s)*n2+p*n+q, g, jb, jx, jw)
    m = _add(m, z, (p*n+s)*n2+r*n+q, -g, jb, jx, jw)
    return _add(m, z, (r*n+q)*n2+p*n+s, -g, jb, jx, jw)


@_jit
def _room(n, nb):
    nv = n-nb
    return nb*(nb-1)*nv*(nv-1)+(nb*nv+1)*(5*n+4)+4*n*n+2*n


@_jit
def _products(x, y, z, n, occ, vir, jb, jx, jw):
    """Elements of E_rs E_pq (index rs n^2 + pq) and E_pq (index n^4 + pq)
    between the determinant (y, z) and all with the alpha string x: number of
    entries (beta string, index, value) written to jb, jx, jw."""
    d = _pop(x ^ y)
    n2 = n*n
    if d == 4:
        p, q, r, s, g = _pair(x, y)
        return _two(0, n, p, q, r, s, g, z, jb, jx, jw)
    no, nv = _bits(z, occ), _bits(((1 << n)-1) & ~z, vir)
    m = 0
    if d == 2:
        p, q = _ctz(x & ~y), _ctz(y & ~x)
        g = _sgn(y, p, q)
        m = _one(m, n, p, q, g, z, y, x, z, jb, jx, jw)
        pq = p*n+q
        for i in range(no):
            for k in range(nv):
                r, s = vir[k], occ[i]
                z1 = z ^ (1 << r) ^ (1 << s)
                v, rs = g*_sgn(z, r, s), r*n+s
                m = _add(m, z1, pq*n2+rs, v, jb, jx, jw)
                m = _add(m, z1, rs*n2+pq, v, jb, jx, jw)
        return m
    for o in range(n):                             # diagonal
        no1 = ((y >> o) & 1)+((z >> o) & 1)
        if no1 == 0:
            continue
        m = _add(m, z, n2*n2+o*n+o, no1, jb, jx, jw)
        for k in range(n):
            no2 = ((y >> k) & 1)+((z >> k) & 1)
            if no2:
                m = _add(m, z, (o*n+o)*n2+k*n+k, no1*no2, jb, jx, jw)
            back = ((y >> o) & ~(y >> k) & 1)+((z >> o) & ~(z >> k) & 1)
            if back:
                m = _add(m, z, (o*n+k)*n2+k*n+o, back, jb, jx, jw)
    for i in range(no):
        for k in range(nv):
            p, q = vir[k], occ[i]
            z1 = z ^ (1 << p) ^ (1 << q)
            g = _sgn(z, p, q)
            m = _one(m, n, p, q, g, z1, z, z1, y, jb, jx, jw)
            for j in range(i):
                for o in range(k):
                    r, s = vir[o], occ[j]
                    v = g*_sgn(z1, r, s)
                    m = _two(m, n, p, q, r, s, v, z1 ^ (1 << r) ^ (1 << s), jb, jx, jw)
    return m


# --------------------------------------------------------- the interacting space
@_jit
def _h_vector(targets, A, ptr, b, c, n, wh):
    """All determinants reached from the vector c with the alpha strings
    ``targets``, and <J|H|0>; wh: H as weights of the products above."""
    cap = 1 << 12
    keys, vals = np.full(cap, -1), np.zeros(cap)
    used = np.empty(cap//2, np.int64)
    out_b, out_z = np.empty(4096, np.int64), np.empty(4096)
    count = np.zeros(len(targets), np.int64)
    nb = _pop(b[0])
    size = _room(n, nb)
    jb, jx, jw = np.empty(size, np.int64), np.empty(size, np.int64), np.empty(size)
    occ, vir = np.empty(64, np.int64), np.empty(64, np.int64)
    work = np.zeros(len(targets), np.int64)
    m = 0
    for it in range(len(targets)):
        x = targets[it]
        k = 0
        for g in range(len(A)):
            if _pop(x ^ A[g]) > 4:
                continue
            for i in range(ptr[g], ptr[g+1]):
                e = _products(x, A[g], b[i], n, occ, vir, jb, jx, jw)
                work[it] += e
                if k+e > len(used):
                    old = used[:k].copy()
                    val = np.empty(k)
                    for j in range(k):
                        val[j] = vals[_slot(keys, old[j])]
                    while k+e > cap//2:
                        cap *= 2
                    keys, vals = np.full(cap, -1), np.zeros(cap)
                    used = np.empty(cap//2, np.int64)
                    for j in range(k):
                        at = _slot(keys, old[j])
                        keys[at] = used[j] = old[j]
                        vals[at] = val[j]
                for j in range(e):
                    at = _slot(keys, jb[j])
                    if keys[at] == -1:
                        keys[at] = used[k] = jb[j]
                        k += 1
                    vals[at] += jw[j]*wh[jx[j]]*c[i]
        while m+k > len(out_b):
            out_b = np.concatenate((out_b, np.empty_like(out_b)))
            out_z = np.concatenate((out_z, np.empty_like(out_z)))
        order = np.sort(used[:k])
        for j in range(k):
            out_b[m+j] = order[j]
            out_z[m+j] = vals[_slot(keys, order[j])]
        for j in range(k):
            used[j] = _slot(keys, order[j])
        for j in range(k):
            keys[used[j]] = -1
            vals[used[j]] = 0.
        count[it] = k
        m += k
    return count, out_b[:m].copy(), out_z[:m].copy(), work


@_jit
def _vectors(n, x, z, i, row, touched, nt, keys, slot, base, JA, jptr, JB, Z, near, h, g,
             v):
    """V_J for the determinant J = (x, z): v[0] = <J|E_kl|0>, v[1] = <J|H E_kl|0>,
    v[2] = <J|Y_kl|0>, v[3] = <J|E_kl H|0>."""
    n2 = n*n
    n4 = n2*n2
    v[:] = 0.
    for k in range(n2):
        v[0, k] = row[n4+k]
    u = v[3]
    # E_kl H|0>: the values of Z one replacement away
    zj = Z[base+i]
    for k in range(n):
        ka, kb = (x >> k) & 1, (z >> k) & 1
        u[k*n+k] += (ka+kb)*zj
        if ka+kb == 0:
            continue
        for o in range(n):
            f = (1 << k) | (1 << o)
            if ka and not (x >> o) & 1:
                t = near[k, o]
                if t >= 0:
                    j = _search(JB, jptr[t], jptr[t+1], z)
                    if j >= 0:
                        u[k*n+o] += _sgn(x, k, o)*Z[j]
            if kb and not (z >> o) & 1:
                at = _slot(keys, z ^ f)
                if keys[at] != -1:
                    u[k*n+o] += _sgn(z, k, o)*Z[base+slot[at]]
    ht, y = v[1], v[2]
    ht[:] = u
    # [H, E_kl]|0> and Y
    for k in range(n):
        for o in range(n):
            t = 0.
            for p in range(n):
                t += h[p, k]*v[0, p*n+o]-h[o, p]*v[0, k*n+p]
            ht[k*n+o] += t
    for t in range(nt):
        q = touched[t]
        w = row[q]
        cd, ab = q % n2, q//n2
        a, b, c, d = ab//n, ab % n, cd//n, cd % n
        w2 = .5*w
        for k in range(n):
            ht[k*n+d] += w2*g[a, b, c, k]
            ht[c*n+k] -= w2*g[a, b, d, k]
            ht[k*n+b] += w2*g[c, d, a, k]
            ht[a*n+k] -= w2*g[c, d, b, k]
            y[k*n+a] += w*g[c, d, b, k]


@_jit
def _strings_kernel(it, A, ptr, b, c, n, JA, jptr, JB, Z, h, g, nfam, part, parts,
                    R, tv, td, cz, store):
    """Add the determinants J with alpha string JA[it] to the sums

        R[rs n^2 + pq, V, kl]  (rs >= pq),  tv[pq, V, kl],  td[0/1, pq]

    of the first ``nfam`` vectors V (R) or all four (tv), or, with ``store``, return their W and V instead of adding to R.  Beta
    strings are treated in ``parts`` passes, of which this is ``part``."""
    n2 = n*n
    n4 = n2*n2
    x, base = JA[it], jptr[it]
    nj = jptr[it+1]-base
    cap = 16
    while cap < 2*nj+2:
        cap *= 2
    keys, slot = np.full(cap, -1), np.empty(cap, np.int64)
    for j in range(nj):
        at = _slot(keys, JB[base+j])
        keys[at], slot[at] = JB[base+j], j
    near = np.full((n, n), -1)
    for k in range(n):
        for o in range(n):
            if (x >> k) & 1 and not (x >> o) & 1:
                near[k, o] = _search(JA, 0, len(JA), x ^ (1 << k) ^ (1 << o))
    size = _room(n, _pop(b[0]))
    jb, jx, jw = np.empty(size, np.int64), np.empty(size, np.int64), np.empty(size)
    occ, vir = np.empty(64, np.int64), np.empty(64, np.int64)
    # entries of W and T, sorted by J
    lo, hi = part*nj//parts, (part+1)*nj//parts
    ej, ex, ew = np.empty(size, np.int32), np.empty(size, np.int32), np.empty(size)
    start = np.zeros(hi-lo+1, np.int64)
    m = 0
    for ia in range(len(A)):
        if _pop(x ^ A[ia]) > 4:
            continue
        for i in range(ptr[ia], ptr[ia+1]):
            e = _products(x, A[ia], b[i], n, occ, vir, jb, jx, jw)
            while m+e > len(ej):
                ej = np.concatenate((ej, np.empty_like(ej)))
                ex = np.concatenate((ex, np.empty_like(ex)))
                ew = np.concatenate((ew, np.empty_like(ew)))
            for j in range(e):
                s = slot[_slot(keys, jb[j])]
                if lo <= s < hi:
                    ej[m], ex[m], ew[m] = s-lo, jx[j], jw[j]*c[i]
                    start[s-lo+1] += 1
                    m += 1
    start = np.cumsum(start)
    fill = start.copy()
    order = np.empty(m, np.int64)
    for k in range(m):
        order[fill[ej[k]]] = k
        fill[ej[k]] += 1
    row = np.zeros(n4+n2)
    mark = np.zeros(n4, np.bool_)
    touched = np.empty(n4, np.int64)
    v = np.zeros((4, n2))
    vf = v.ravel()
    wide = nfam*n2
    ns = hi-lo if store else 0
    sp, sv = np.zeros(ns+1, np.int64), np.empty((ns, wide))
    sx, sw = np.empty(m if store else 0, np.int32), np.empty(m if store else 0)
    mm = 0
    for i in range(hi-lo):
        nt = 0
        for k in range(start[i], start[i+1]):
            q = ex[order[k]]
            row[q] += ew[order[k]]
            if q < n4 and not mark[q]:
                mark[q] = True
                touched[nt] = q
                nt += 1
        z = JB[base+lo+i]
        _vectors(n, x, z, lo+i, row, touched, nt, keys, slot, base, JA, jptr, JB, Z, near,
                 h, g, v)
        zj, cj = Z[base+lo+i], cz[base+lo+i]
        for k in range(n2):
            t = row[n4+k]
            if t != 0:
                td[0, k] += t*cj
                td[1, k] += t*zj
                for f in range(4):
                    for o in range(n2):
                        tv[k, f, o] += t*v[f, o]
        for k in range(nt):
            q = touched[k]
            w = row[q]
            row[q] = 0.
            mark[q] = False
            if q//n2 < q % n2 or w == 0:
                continue
            if store:
                sx[mm], sw[mm] = q, w
                mm += 1
            else:
                r = R[q]
                for o in range(wide):
                    r[o] += w*vf[o]
        row[n4:] = 0.
        if store:
            sp[i+1] = mm
            sv[i] = vf[:wide]
    return sp, sx[:mm].copy(), sw[:mm].copy(), sv


@_jit
def _transition_kernel(x, A, ptr, b, bra, ket, n, R, tv):
    """Add the determinants J with the alpha string x to

        R[rs n^2 + pq, kl] = sum_J <J|E_rs E_pq|bra> <J|E_kl|ket>  (rs >= pq)
        tv[pq, kl]         = sum_J <J|E_pq|bra> <J|E_kl|ket>

    ``bra`` and ``ket`` belong to one list of determinants."""
    n2 = n*n
    n4 = n2*n2
    size = _room(n, _pop(b[0]))
    jb, jx, jw = np.empty(size, np.int64), np.empty(size, np.int64), np.empty(size)
    occ, vir = np.empty(64, np.int64), np.empty(64, np.int64)
    bound = 0
    for ia in range(len(A)):
        if _pop(x ^ A[ia]) <= 2:
            bound += (ptr[ia+1]-ptr[ia])*(_pop(b[0])*(n-_pop(b[0]))+1)
    cap = 16
    while cap < 2*bound+2:
        cap *= 2
    keys, slot = np.full(cap, -1), np.empty(cap, np.int64)
    T = np.zeros((64, n2))
    m = 0
    for step in range(2):                          # <J|E_kl|ket>, then the sums
        if step and m == 0:
            return
        for ia in range(len(A)):
            if _pop(x ^ A[ia]) > (4 if step else 2):
                continue
            for i in range(ptr[ia], ptr[ia+1]):
                c = bra[i] if step else ket[i]
                if c == 0:
                    continue
                e = _products(x, A[ia], b[i], n, occ, vir, jb, jx, jw)
                for j in range(e):
                    q = jx[j]
                    if step == 0:
                        if q < n4:
                            continue
                        at = _slot(keys, jb[j])
                        if keys[at] == -1:
                            if m == len(T):
                                T = np.concatenate((T, np.zeros_like(T)))
                            keys[at], slot[at] = jb[j], m
                            m += 1
                        T[slot[at], q-n4] += jw[j]*c
                        continue
                    if q < n4 and q//n2 < q % n2:
                        continue
                    at = _slot(keys, jb[j])
                    if keys[at] == -1:
                        continue
                    t, w = T[slot[at]], jw[j]*c
                    out = R[q] if q < n4 else tv[q-n4]
                    for o in range(n2):
                        out[o] += w*t[o]


# ------------------------------------------------------------------ Python layer
def _products_weights(h, g):
    """H = sum of these weights times E_rs E_pq and E_pq; the one-electron part."""
    n = len(h)
    h1 = np.ascontiguousarray(h-.5*np.einsum('pqqs->ps', g))
    return np.concatenate((.5*g.reshape(n**4), h1.ravel())), h1


def interacting_space(ci, h, g, norb):
    """(alpha strings, pointers, beta strings, Z = <J|H|0>, entries per alpha
    string) of the determinants reached by up to two excitations."""
    dets = _dets(ci)
    if not 1 <= norb <= 62 or max(dets.a.max(), dets.b.max()) >= (1 << norb):
        raise ValueError('occupation mask outside the active orbitals')
    if not (dets.a[0] or dets.b[0]):
        raise ValueError('the interacting space needs at least one active electron')
    n = max(1, len(dets.A)//2000)
    targets = np.unique(np.concatenate(_threads(
        _targets, [(p, norb) for p in np.array_split(dets.A, n)])))
    wh, _ = _products_weights(h, g)
    nt = 8*lib.num_threads()
    parts = [targets[k::nt] for k in range(min(nt, len(targets)))]
    out = _threads(_h_vector, [(p, dets.A, dets.ptr, dets.b, np.asarray(ci), norb, wh)
                               for p in parts])
    rows, work = [None]*len(targets), np.empty(len(targets), np.int64)
    for k, (count, b, z, w) in enumerate(out):
        cut = np.cumsum(count)[:-1]
        rows[k::nt] = list(zip(np.split(b, cut), np.split(z, cut)))
        work[k::nt] = w
    size = np.array([len(r[0]) for r in rows])
    keep = size > 0
    jptr = np.append(0, np.cumsum(size[keep])).astype(np.int64)
    return (targets[keep], jptr, np.concatenate([r[0] for r in rows]),
            np.concatenate([r[1] for r in rows]), work[keep])


def _jobs(work, limit):
    """(alpha string, part, parts), largest first, with at most ``limit``
    entries each on average."""
    out = []
    for it in np.argsort(-work, kind='stable'):
        parts = int(work[it]//limit)+1
        out += [(int(it), p, parts) for p in range(parts)]
    return out


def _accumulate(ci, h, g, norb, reduced, gpu, max_memory, log):
    """Run ``_strings_kernel`` over the interacting space."""
    dets, c = _dets(ci), np.asarray(ci)
    ints = _Integrals(h, g, norb, symmetrize=True)
    h, g = ints.h, ints.args[1]
    JA, jptr, JB, Z, work = interacting_space(ci, h, g, norb)
    cz = np.zeros(len(JB))
    space = Dets.__new__(Dets)
    space.A, space.ptr, space.b = JA, jptr, JB
    at = space.find(dets.a, dets.b)
    cz[at] = c
    e0 = float(c @ Z[at])
    log.info('selected-CI strings: %d determinants, %d in the interacting space, '
             '%.3g products', len(dets), len(JB), work.sum())
    nfam, n2 = 4 if reduced else 3, norb*norb
    _, h1 = _products_weights(h, g)
    size = 8e-6*n2**3*nfam                              # MB of one copy of R
    # For small contractions, extra O(n**6) workspaces and an unordered
    # reduction cost more than the strings. Keep small jobs in a fixed
    # order, especially for nearly dependent first-order functions.
    nt = nwork = min(lib.num_threads(), 1 + int(work.sum()) // 100_000)
    if not gpu:
        nt = max(1, min(nt, int(.7*max_memory//size)-1))
        if nt < nwork:
            log.info('max_memory allows %d threads for the strings', nt)
    jobs = _jobs(work, 5_000_000 if gpu else 20_000_000)
    lock, device = threading.Lock(), threading.Lock()
    todo = iter(jobs)
    R_dev = cp.zeros((n2*n2, nfam*n2)) if gpu else None

    def run(_):
        R = np.zeros((1 if gpu else n2*n2, nfam*n2))
        tv, td = np.zeros((n2, 4, n2)), np.zeros((2, n2))
        batch, held = [], 0
        while True:
            with lock:
                job = next(todo, None)
            if job is None:
                break
            it, part, parts = job
            out = _strings_kernel(it, dets.A, dets.ptr, dets.b, c, norb, JA, jptr, JB, Z,
                                  h1, g, nfam, part, parts, R, tv, td, cz, gpu)
            if gpu:
                batch.append(out)
                held += len(out[1])+out[3].size
                if held > 30_000_000:
                    _to_device(batch, R_dev, n2, device)
                    batch, held = [], 0
        if batch:
            _to_device(batch, R_dev, n2, device)
        return R, tv, td
    parts = _threads(run, [(k,) for k in range(nt)])
    if gpu:
        R = R_dev
    else:
        R = parts[0][0]
        for p in parts[1:]:
            R += p[0]
    return (R.reshape(n2*n2, nfam, n2), sum(p[1] for p in parts), sum(p[2] for p in parts),
            e0, len(JB))


def _to_device(batch, R, n2, lock):
    """R += W^T V for stored rows of determinants."""
    from cupyx.scipy.sparse import csr_matrix
    ptr = np.append(0, np.cumsum(np.concatenate([np.diff(b[0]) for b in batch])))
    idx, val, v = (np.concatenate([b[k] for b in batch]) for k in (1, 2, 3))
    if not len(idx):
        return
    from scipy.sparse import csr_matrix as host_csr
    w = host_csr((val, idx, ptr), shape=(len(v), n2*n2)).T.tocsr()
    rows = np.flatnonzero(np.diff(w.indptr))
    w = w[rows]
    with lock:
        R[cp.asarray(rows)] += csr_matrix(
            (cp.asarray(w.data), cp.asarray(w.indices), cp.asarray(w.indptr)),
            shape=w.shape) @ cp.asarray(v)
        cp.cuda.get_current_stream().synchronize()


def _complete(R, tv, n, xp):
    """The rows rs < pq from [E_rs, E_pq] = d_sp E_rq - d_rq E_ps."""
    n2 = n*n
    R = R.reshape(n2, n2, -1)
    t = xp.asarray(tv).reshape(n2, -1)[:, :R.shape[2]]
    low, high = np.triu_indices(n2, 1)                  # low < high
    for a in range(n2-1):
        R[a, a+1:] = R[a+1:, a]
    r, s, p, q = low//n, low % n, high//n, high % n
    for mask, k, sign in ((s == p, r*n+q, 1.), (r == q, p*n+s, -1.)):
        i, j, k = low[mask], high[mask], k[mask]
        R[xp.asarray(i), xp.asarray(j)] += sign*t[xp.asarray(k)]
    return R


def dyall_strings(ci, h, g, norb, nelec, reduced=False, gpu=False, max_memory=None,
                  log=None):
    """The active strings of ``caspt2_gpu.dyall_strings`` for a selected-CI
    vector: ({operator kinds: array}, <H>, size of the interacting space).

    ``reduced`` adds the strings with H on the right, <E H>, <E E H> and
    <E E E H>, that the rank-reduced form needs."""
    _dets(ci).validate(norb, _unpack_nelec(nelec))
    if gpu and cp is None:
        raise ImportError('GPU SCI-NEVPT2 needs CuPy')
    if np.iscomplexobj(ci) or not np.isfinite(ci).all():
        raise ValueError('finite real CI coefficients are needed')
    if norb**4+norb**2 > np.iinfo(np.int32).max:
        raise ValueError('too many active orbitals')
    log = log or logger.new_logger(None, 0)
    if max_memory is None:
        max_memory = lib.param.MAX_MEMORY
    n = norb
    R, tv, td, e0, nri = _accumulate(ci, h, g, n, reduced, gpu, max_memory, log)
    xp = cp if gpu else np
    R = _complete(R, tv, n, xp)
    nfam = R.shape[-1]//n**2
    # <T_pq| E_rs |V_kl> = R[sr, pq, V, kl]
    r = R.reshape(n, n, n, n, nfam, n, n)
    tv, td = xp.asarray(tv), xp.asarray(td)
    tv = [tv[:, k] for k in range(4)]
    tu = tv[3]

    def three(k):                       # <0| E_ab E_cd |V_ef>
        return xp.ascontiguousarray(r[:, :, :, :, k].transpose(3, 2, 1, 0, 4, 5))
    s = {('E',): td[0].reshape(n, n), ('E', 'E'): C._pair(tv[0], n),
         ('E', 'H', 'E'): C._pair(tv[1], n), ('H',): e0, ('H', 'E'): td[1].reshape(n, n),
         ('H', 'E', 'E'): C._pair(tu.T, n), ('E', 'E', 'E'): three(0),
         ('E', 'E', 'Y'): three(2)}
    # <E_ab H E_cd E_ef> = <T_ef| E_dc |H T_ba> = R[cd, ef, 1, ba]
    s['E', 'H', 'E', 'E'] = xp.ascontiguousarray(
        r[:, :, :, :, 1].transpose(5, 4, 0, 1, 2, 3))
    if reduced:
        s['E', 'H'] = s['H', 'E'].T
        s['E', 'E', 'H'] = C._pair(tu, n)
        s['E', 'E', 'E', 'H'] = three(3)
    return s, e0, nri


def transition_strings(bra, ket, norb, nelec, gpu=False, max_memory=None):
    """The strings <bra| E..E |ket> of ``caspt2_gpu.transition_strings`` for two
    selected-CI vectors."""
    n, n2 = norb, norb**2
    p, q = _dets(bra), _dets(ket)
    na, nb = _unpack_nelec(nelec)
    for c, d in ((bra, p), (ket, q)):
        d.validate(norb, (na, nb))
        if c.shape != (len(d),) or np.iscomplexobj(c) or not np.isfinite(c).all():
            raise ValueError('one finite real CI coefficient per determinant is needed')
    if gpu and cp is None:
        raise ImportError('GPU SCI-NEVPT2 needs CuPy')
    if p == q:
        dets, cb, ck = p, np.asarray(bra), np.asarray(ket)
    else:
        dets = p.union(q.a, q.b)
        cb, ck = np.zeros((2, len(dets)))
        cb[dets.find(p.a, p.b)], ck[dets.find(q.a, q.b)] = bra, ket
    targets = _targets(dets.A, n)
    nt = min(lib.num_threads(), len(targets), 1 + len(dets)*n2**2 // 100_000)
    memory = lib.param.MAX_MEMORY if max_memory is None else max_memory
    nt = max(1, min(nt, int(.7*memory//(8e-6*n2**3))-1))

    def run(k):
        R, tv = np.zeros((n2*n2, n2)), np.zeros((n2, n2))
        for x in targets[k::nt]:
            _transition_kernel(x, dets.A, dets.ptr, dets.b, cb, ck, n, R, tv)
        return R, tv
    R, tv = (sum(x) for x in zip(*_threads(run, [(k,) for k in range(nt)])))
    xp = cp if gpu else np
    R = _complete(xp.asarray(R), tv, n, xp).reshape((n,)*6)
    # sum_k <E_pq bra|E_kk ket> = N <bra|E_qp|ket>
    one = tv[:, ::n+1].sum(axis=1).reshape(n, n).T/max(1, na+nb)
    return {(): float(cb @ ck), ('E',): xp.asarray(one),
            ('E', 'E'): C._pair(xp.asarray(tv), n),
            ('E', 'E', 'E'): xp.ascontiguousarray(R.transpose(3, 2, 1, 0, 4, 5))}


def truncate(ci, cut):
    """The normalized vector without the configurations of weight <= cut."""
    if not np.isfinite(cut) or cut < 0:
        raise ValueError('configuration weight cutoff must be finite and non-negative')
    dets, c = _dets(ci), np.asarray(ci)
    norm = np.linalg.norm(c)
    if np.iscomplexobj(c) or not np.isfinite(norm) or norm == 0:
        raise ValueError('a finite real nonzero CI vector is needed')
    c = c/norm
    order, start, _, _ = dets.configurations()
    weight = np.add.reduceat(c[order]**2, start)
    size = np.diff(np.append(start, len(c)))
    keep = np.empty(len(c), bool)
    keep[order] = np.repeat(weight > cut, size)
    if not keep.any():
        raise ValueError('no configuration has a weight above %g' % cut)
    new = Dets(dets.a[keep], dets.b[keep])
    out = c[keep]                                       # the order is kept
    return SCIvector(out/np.linalg.norm(out), new)


@functools.lru_cache(maxsize=None)
def _residual_terms(P, Q):
    """<P|Q H>: H acts on |0> behind the reduced overlap."""
    out = []
    for t in M.overlap_terms(P, Q):
        t = t.copy()
        t.ops = list(t.ops)+[('H',)]
        out.append(t)
    return out


def determinant_vector(mc, ci):
    """``ci`` as a ``SCIvector``; a vector of ``ormas.ORMASSolver`` gets the
    determinants of its space."""
    if getattr(ci, 'dets', None) is None and hasattr(mc.fcisolver, 'space'):
        space = mc.fcisolver.space(mc.ncas, mc.nelecas)
        c = np.ravel(ci)
        if np.iscomplexobj(c) or not np.isfinite(c).all():
            raise ValueError('finite real CI coefficients are needed')
        if len(c) != space.ndet:
            raise ValueError(f'CI vector of length {len(c)}, not {space.ndet}')
        a, b = space.strs(np.arange(len(c)))
        dets = Dets(a, b)
        if len(dets) != len(c):
            raise ValueError('each determinant must occur exactly once')
        out = np.empty(len(c))
        out[dets.find(a, b)] = c
        return SCIvector(out, dets)
    return SCIvector(ci, _dets(ci))


class SCINEVPT2(FICNEVPT2):
    """FIC- and SC-NEVPT2 on a CASCI or CASSCF object with ``SelectedCI`` or
    ``ormas.ORMASSolver``, for the state ``root`` if there are several.

    rank   'full' (default): <P|H - E0|Q>, valid for any vector;
           'reduced': <P|[H, Q]> as in conventional NEVPT2, made symmetric.
           It is wrong for a vector that is not an eigenfunction, and is
           meant for comparison
    tcut   drop configurations up to this weight; E0 and the reference
           energy are then those of the shortened vector
    gpu    contractions and linear algebra on the GPU
    pair_basis  'ordered' (default) or 'spin' for the B and F pair metrics
    e0     replace <0|H|0> of the active space in the denominators
           (for comparison)

    Other attributes and results as in ``fic_nevpt2_gpu.FICNEVPT2``.  After
    ``kernel``: ``ndet`` and ``n_interacting`` determinants,
    ``lowest`` {class: smallest eigenvalue of H_act - E0}.
    """

    def __init__(self, mc, nfrozen=0, root=0, density_fit=None, auxbasis=None,
                 rank='full', tcut=0., gpu=False, pair_basis='ordered'):
        FICNEVPT2.__init__(self, mc, nfrozen, root, density_fit, auxbasis,
                           backend='gpu' if gpu else 'cpu')
        self.spin_project = False       # the determinant list is spin complete
        self.canonical_active = False   # a selected CI is tied to its orbitals
        self.rank, self.tcut, self.e0 = rank, tcut, None
        self.pair_basis = pair_basis
        self.max_memory = mc.max_memory
        self.ndet = self.n_interacting = None

    def _reference(self, mo_coeff=None, ci=None):
        mc = self.mc
        if self.pair_basis not in ('ordered', 'spin'):
            raise ValueError("pair_basis must be 'ordered' or 'spin'")
        mo = np.asarray(host(mc.mo_coeff if mo_coeff is None else mo_coeff))
        if (np.iscomplexobj(mo) or mo.ndim != 2 or mo.shape[0] != self.mol.nao_nr()
                or mo.shape[1] < mc.ncore + mc.ncas or not np.isfinite(mo).all()):
            raise ValueError('finite real spin-restricted orbitals are needed')
        if self.spin_project or self.canonical_active:
            raise ValueError('the selected CI must keep its determinant basis and active orbitals')
        if (not isinstance(self.nfrozen, (int, np.integer)) or isinstance(self.nfrozen, bool)
                or not 0 <= self.nfrozen <= mc.ncore):
            raise ValueError('nfrozen exceeds the inactive space')
        if not np.isfinite(self.tcut) or self.tcut < 0:
            raise ValueError('configuration weight cutoff must be finite and non-negative')
        ci = mc.ci if ci is None else ci
        nr = len(ci) if isinstance(ci, (list, tuple)) else 1
        if (not isinstance(self.root, (int, np.integer)) or isinstance(self.root, bool)
                or not 0 <= self.root < nr):
            raise ValueError('root is outside the supplied CI vectors')
        if isinstance(ci, (list, tuple)):
            ci = ci[self.root]
        ci = determinant_vector(mc, ci)
        dets = _dets(ci)
        dets.validate(mc.ncas, mc.nelecas)
        if len(dets.spin_complete()) != len(dets):
            raise ValueError('the determinant list lacks spin partners')
        norm = np.linalg.norm(ci)
        if np.iscomplexobj(ci) or not np.isfinite(norm) or norm == 0:
            raise ValueError('a finite real nonzero CI vector is needed')
        ci = SCIvector(np.asarray(ci)/norm, dets)
        if self.tcut:
            ci = truncate(ci, self.tcut)
        self.ndet = len(ci)
        return mo, ci, None

    def _fock_dm1(self, mo, ci):
        if self.fock_dm_ao is not None:
            return FICNEVPT2._fock_dm1(self, mo, ci)
        from electrolites.selected_ci import SelectedCI
        return SelectedCI().make_rdm1(ci, self.mc.ncas, self.mc.nelecas)

    def transition_strings(self, ci_ket):
        return transition_strings(self.ci, ci_ket, self.mc.ncas, self.mc.nelecas,
                                  self.backend == 'gpu', self.max_memory)

    def _strings(self, ci, n, nelec):
        if self.rank not in ('full', 'reduced'):
            raise ValueError("rank must be 'full' or 'reduced'")
        h, g, _ = self._active_hamiltonian(ci)
        st, eh, self.n_interacting = dyall_strings(
            ci, h, g, n, nelec, self.rank == 'reduced', self.backend == 'gpu',
            self.max_memory, logger.new_logger(self))
        self._hact, self._gact, self._eh = h, g, eh
        # Use the same exact or fitted integrals for the core and active
        # contributions, including when the user overrides the MC's DF.
        core = self.mo_coeff[:, :self.mc.ncore]
        ecore = self.mc.energy_nuc()
        if core.size:
            dm = 2 * core @ core.T
            j, k = self._jk(dm[None])
            h0 = self.mc.get_hcore() + .5 * host(j)[0] - .25 * host(k)[0]
            ecore += np.einsum('pq,qp->', dm, h0)
        self.e_ref = float(ecore)+eh
        return st

    def _raw_transform(self, sub, n):
        """Symmetric and antisymmetric active pairs for distinct externals.

        The plus combination at t=u is sqrt(2) times the ordered function.
        With this convention the symmetric block has the same metric as
        the independent same-external functions. Finite absolute cutoffs
        can thus change the retained subspace. No empirical rescaling.
        """
        if self.pair_basis != 'spin' or sub.name not in ('B pair', 'F pair'):
            return super()._raw_transform(sub, n)
        t, u = np.indices((n, n)).reshape(2, -1)
        plus = np.flatnonzero(t >= u)
        minus = np.flatnonzero(t > u)
        lead = np.concatenate((plus, minus))
        tr = np.zeros((n*n, n*n))
        rows = np.arange(n*n)
        tr[rows, lead] = 1.
        tr[rows, u[lead]*n+t[lead]] += np.where(rows < len(plus), 1., -1.)
        return tr/np.sqrt(2.), lead

    def _model_blocks(self, cls):
        S, B = FICNEVPT2._model_blocks(self, cls)
        if self.rank == 'reduced':
            data = C._model_data(cls, self.mc.ncas, self._data.strings, h_act=self._hact,
                                 g_act=self._gact, eh=self._eh, xp=self.xp)
            _, res = C._model_blocks(cls, data, _residual_terms, self._eh)
            for k in B:
                B[k] = B[k]-res[k]
        if self.e0 is not None:
            for k in B:
                B[k] = B[k]+(self._eh-self.e0)*S[k]
        return S, B

    def kernel(self, mo_coeff=None, ci=None):
        e = FICNEVPT2.kernel(self, mo_coeff, ci)
        self.lowest = {}
        for s in self._subs:
            if len(s.b):
                self.lowest[s.cls] = min(self.lowest.get(s.cls, np.inf), float(s.b.min()))
        return e


class SCIQDNEVPT2(QDNEVPT2):
    """QD-NEVPT2 (``mrpt2_multistate.QDNEVPT2``) on several roots of a selected
    CI or ORMAS reference.  Further options are those of ``SCINEVPT2``."""
    _single_state = SCINEVPT2

    def __init__(self, mc, states=None, nfrozen=0, contraction='sc', *, gpu=None, **options):
        if gpu is not None:
            backend = 'gpu' if gpu else 'cpu'
            if options.get('backend', backend) != backend:
                raise ValueError('gpu and backend settings disagree')
            options['backend'] = backend
        super().__init__(mc, states, nfrozen, contraction, **options)

    def _project(self, cis):
        if self.options.get('tcut'):
            raise ValueError('shortened vectors do not diagonalize H: no tcut')
        cis = [determinant_vector(self.mc, c) for c in cis]
        s = np.array([[np.asarray(x) @ np.asarray(y) if x.dets == y.dets
                       else np.nan for y in cis] for x in cis])
        if not np.allclose(s, np.eye(len(cis)), atol=1e-6, rtol=0.):
            raise ValueError('the states must be orthonormal roots of one determinant space')
        return cis
