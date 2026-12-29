"""Iterative selected CI (CIPSI / configuration-expansion style) as a PySCF
``fcisolver`` (`docs/M4_SELECTED_CI.md`).

The wavefunction lives on an arbitrary list of determinants, not on the
product of alpha and beta strings of ``pyscf.fci.selected_ci``.  One
iteration takes the *generators* (weight above ``tgen``), forms their single
and double excitations, keeps those whose Epstein-Nesbet contribution reaches
``tvar``, and diagonalizes H again.  By default weights and contributions are
summed over a spatial configuration, and a configuration enters with all of
its determinants, so the space is invariant under S^2. With
``contracted=True``, score the initial perturbations separately for each
reference, then rediagonalize the generator Hamiltonian at each iteration.
The original default projects the variational coefficients instead.

    from electrolites.selected_ci import SelectedCI, pt2, extrapolate
    mc = mcscf.CASCI(mf, 16, 16)
    mc.fcisolver = SelectedCI(mol, tgen=1e-4)
    mc.kernel()
    e2 = pt2(mc)                 # Epstein-Nesbet correction
    x = extrapolate(mc)          # E(var) against E(PT2), to E(PT2) = 0

The kernels are compiled by numba (required) and run in
``lib.num_threads()`` threads without the GIL.  Occupation strings are int64
bit masks, so at most 62 active orbitals.
"""
from concurrent.futures import ThreadPoolExecutor
from math import comb

import numpy as np
from pyscf import ao2mo, lib
from pyscf.fci import cistring
from pyscf.fci.direct_spin1 import _unpack_nelec
from pyscf.lib import logger

try:
    from numba import njit, types
    from numba.extending import intrinsic
except ImportError as err:
    raise ImportError('electrolites.selected_ci needs numba') from err

DENSE = 600          # below this dimension the CI matrix is diagonalized directly
_jit = njit(nogil=True, cache=True)


# ----------------------------------------------------------------- bit strings
@intrinsic
def _pop(typingctx, x):
    def gen(context, builder, sig, args):
        return builder.ctpop(args[0])
    return types.int64(types.int64), gen


@intrinsic
def _ctz(typingctx, x):
    def gen(context, builder, sig, args):
        from llvmlite import ir
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))
    return types.int64(types.int64), gen


@_jit
def _bits(s, out):
    n = 0
    while s:
        out[n] = _ctz(s)
        s &= s-1
        n += 1
    return n


@_jit
def _sgn(s, p, q):
    """Sign of p+ q on the string s (p and q differ)."""
    lo, hi = min(p, q), max(p, q)
    return 1.-2.*(_pop(s & ((1 << hi)-(1 << (lo+1)))) & 1)


@_jit
def _search(x, lo, hi, v):
    """Index of v in the sorted x[lo:hi], or -1."""
    end = hi
    while lo < hi:
        m = (lo+hi) >> 1
        if x[m] < v:
            lo = m+1
        else:
            hi = m
    return lo if lo < end and x[lo] == v else -1


@_jit
def _find(A, ptr, b, qa, qb):
    out = np.empty(len(qa), np.int64)
    for i in range(len(qa)):
        k = _search(A, 0, len(A), qa[i])
        out[i] = -1 if k < 0 else _search(b, ptr[k], ptr[k+1], qb[i])
    return out


@_jit
def _expand(d, s, na):
    """All determinants with na alpha electrons of the configurations given by
    the doubly (d) and singly (s) occupied orbital masks."""
    total = 0
    count = np.empty(len(d), np.int64)
    for i in range(len(d)):
        n, k = _pop(s[i]), na-_pop(d[i])
        c = 1
        for j in range(k):
            c = c*(n-j)//(j+1)
        count[i] = c
        total += c
    a, b = np.empty(total, np.int64), np.empty(total, np.int64)
    orb = np.empty(64, np.int64)
    m = 0
    for i in range(len(d)):
        n, k = _bits(s[i], orb), na-_pop(d[i])
        w = (1 << k)-1
        for _ in range(count[i]):
            t = 0
            for j in range(n):
                if (w >> j) & 1:
                    t |= 1 << orb[j]
            a[m], b[m] = d[i] | t, d[i] | (s[i] ^ t)
            m += 1
            if w:                       # next k-subset in increasing order
                low = w & -w
                r = w+low
                w = r | (((w ^ r) >> 2)//low)
    return a, b


@_jit
def _links(t, nt, u):
    """Strings of u one and two replacements away from u[t::nt]."""
    rows = np.arange(t, len(u), nt)
    ns, nd = np.zeros(len(rows), np.int64), np.zeros(len(rows), np.int64)
    s, d = np.empty(1024, np.int64), np.empty(1024, np.int64)
    ks = kd = 0
    for r in range(len(rows)):
        x = u[rows[r]]
        for j in range(len(u)):
            k = _pop(x ^ u[j])
            if k == 2:
                if ks == len(s):
                    s = np.concatenate((s, np.empty_like(s)))
                s[ks] = j
                ks += 1
                ns[r] += 1
            elif k == 4:
                if kd == len(d):
                    d = np.concatenate((d, np.empty_like(d)))
                d[kd] = j
                kd += 1
                nd[r] += 1
    return ns, s[:ks].copy(), nd, d[:kd].copy()


# ------------------------------------------------------------- matrix elements
@_jit
def _diag(a, b, h, J, K):
    e = 0.
    n = h.shape[0]
    for p in range(n):
        pa, pb = (a >> p) & 1, (b >> p) & 1
        if pa+pb == 0:
            continue
        e += (pa+pb)*h[p, p]+(J[p, p] if pa+pb == 2 else 0.)
        for q in range(p):
            qa, qb = (a >> q) & 1, (b >> q) & 1
            e += (pa+pb)*(qa+qb)*J[p, q]-(pa*qa+pb*qb)*K[p, q]
    return e


@_jit
def _single(p, q, same, other, h, eri):
    """<p+ q> element without its sign: spectators of the same and other spin."""
    v = h[p, q]
    while same:
        k = _ctz(same)
        same &= same-1
        v += eri[p, q, k, k]-eri[p, k, k, q]
    while other:
        k = _ctz(other)
        other &= other-1
        v += eri[p, q, k, k]
    return v


@_jit
def _pair(x, y):
    """Holes q1<q2, particles p1<p2 and the sign of p1+ q1 p2+ q2 |y> = |x>."""
    d = x ^ y
    q, p = d & y, d & x
    q1, p1 = _ctz(q), _ctz(p)
    q2, p2 = _ctz(q & (q-1)), _ctz(p & (p-1))
    s = _sgn(y, q2, p2)
    y ^= (1 << q2) | (1 << p2)
    return p1, q1, p2, q2, s*_sgn(y, q1, p1)


@_jit
def _elem(a1, b1, a2, b2, h, eri, J, K):
    """<1|H|2> for determinants at most two replacements apart."""
    da, db = a1 ^ a2, b1 ^ b2
    na, nb = _pop(da), _pop(db)
    if na+nb == 0:
        return _diag(a1, b1, h, J, K)
    if na == 2 and nb == 2:
        p, q, r, s = _ctz(da & a1), _ctz(da & a2), _ctz(db & b1), _ctz(db & b2)
        return _sgn(a2, p, q)*_sgn(b2, r, s)*eri[p, q, r, s]
    if na == 0:
        a1, a2, b1, b2 = b1, b2, a1, a2
        da, na = db, nb
    if na == 2:
        p, q = _ctz(da & a1), _ctz(da & a2)
        return _sgn(a2, p, q)*_single(p, q, a2 & a1, b2, h, eri)
    p, q, r, s, g = _pair(a1, a2)
    return g*(eri[p, q, r, s]-eri[p, s, r, q])


# -------------------------------------------------------- inside the CI space
@_jit
def _conn(i, A, ptr, b, ia, ib, B, sp, sj, dp, dj, bp, bj, buf):
    """Determinants of the space at most two replacements from i (i included)."""
    n, k, x = 0, ia[i], b[i]
    for j in range(ptr[k], ptr[k+1]):
        if _pop(b[j] ^ x) <= 4:
            buf[n] = j
            n += 1
    l0, l1 = bp[ib[i]], bp[ib[i]+1]
    for m in range(sp[k], sp[k+1]):
        lo, hi = ptr[sj[m]], ptr[sj[m]+1]
        if hi-lo <= 8*(l1-l0+1):
            for j in range(lo, hi):
                if _pop(b[j] ^ x) <= 2:
                    buf[n] = j
                    n += 1
        else:
            j = _search(b, lo, hi, x)
            if j >= 0:
                buf[n] = j
                n += 1
            for m2 in range(l0, l1):
                j = _search(b, lo, hi, B[bj[m2]])
                if j >= 0:
                    buf[n] = j
                    n += 1
    for m in range(dp[k], dp[k+1]):
        j = _search(b, ptr[dj[m]], ptr[dj[m]+1], x)
        if j >= 0:
            buf[n] = j
            n += 1
    return n


@_jit
def _h_block(lo, hi, sp, a, h, eri, J, K, buf):
    """CSR rows lo:hi of H."""
    b = sp[2]
    count = np.zeros(hi-lo, np.int64)
    idx, val = np.empty(4096, np.int32), np.empty(4096)
    m = 0
    for i in range(lo, hi):
        n = _conn(i, *sp, buf)
        while m+n > len(idx):
            idx = np.concatenate((idx, np.empty_like(idx)))
            val = np.concatenate((val, np.empty_like(val)))
        m0 = m
        for k in range(n):
            j = buf[k]
            v = _elem(a[i], b[i], a[j], b[j], h, eri, J, K)
            if abs(v) > 1e-15:
                idx[m], val[m] = j, v
                m += 1
        count[i-lo] = m-m0
    return count, idx[:m].copy(), val[:m].copy()


@_jit
def _h_direct(t, nt, sp, a, h, eri, J, K, x, y):
    """Rows t::nt of H x without a stored matrix."""
    b = sp[2]
    buf = np.empty(len(a), np.int64)
    for i in range(t, len(a), nt):
        v = 0.
        for k in range(_conn(i, *sp, buf)):
            j = buf[k]
            v += _elem(a[i], b[i], a[j], b[j], h, eri, J, K)*x[j]
        y[i] = v


@_jit
def _count(rows, sp, n):
    buf = np.empty(n, np.int64)
    m = 0
    for i in rows:
        m += _conn(i, *sp, buf)
    return m


@_jit
def _csr_mul(lo, hi, ptr, idx, val, x, y):
    for i in range(lo, hi):
        v = 0.
        for k in range(ptr[i], ptr[i+1]):
            v += val[k]*x[idx[k]]
        y[i] = v


@_jit
def _s2_block(lo, hi, A, ptr, a, b):
    """CSR rows of S^2 = Sz(Sz+1) + S- S+ projected on the space."""
    count = np.zeros(hi-lo, np.int64)
    idx, val = np.empty(4096, np.int32), np.empty(4096)
    m = 0
    for i in range(lo, hi):
        if m+1025 > len(idx):
            idx = np.concatenate((idx, np.empty_like(idx)))
            val = np.concatenate((val, np.empty_like(val)))
        sz = .5*(_pop(a[i])-_pop(b[i]))
        ups, downs = a[i] & ~b[i], b[i] & ~a[i]
        idx[m], val[m] = i, sz*(sz+1)+_pop(downs)
        m0 = m
        m += 1
        while downs:
            p = _ctz(downs)
            downs &= downs-1
            u = ups
            while u:
                q = _ctz(u)
                u &= u-1
                f = (1 << p) | (1 << q)
                k = _search(A, 0, len(A), a[i] ^ f)
                j = -1 if k < 0 else _search(b, ptr[k], ptr[k+1], b[i] ^ f)
                if j >= 0:
                    idx[m], val[m] = j, -_sgn(a[i], p, q)*_sgn(b[i], p, q)
                    m += 1
        count[i-lo] = m-m0
    return count, idx[:m].copy(), val[:m].copy()


@_jit
def _rdm(t, nt, sp, a, bra, ket, n, two):
    """Spin blocks <p+ q> and <p+ r+ s q> (index order p, q, r, s)."""
    b = sp[2]
    m = n if two else 0
    d1 = np.zeros((2, n, n))
    d2 = np.zeros((3, m, m, m, m))              # aa, ab, bb
    buf = np.empty(len(a), np.int64)
    oa, ob = np.empty(64, np.int64), np.empty(64, np.int64)
    for i in range(t, len(a), nt):
        if bra[i] == 0:
            continue
        for k in range(_conn(i, *sp, buf)):
            j = buf[k]
            w = bra[i]*ket[j]
            da, db = a[i] ^ a[j], b[i] ^ b[j]
            ka, kb = _pop(da), _pop(db)
            if w == 0:
                continue
            if ka == 2 and kb == 2:
                if two:
                    p, q = _ctz(da & a[i]), _ctz(da & a[j])
                    r, s = _ctz(db & b[i]), _ctz(db & b[j])
                    d2[1, p, q, r, s] += w*_sgn(a[j], p, q)*_sgn(b[j], r, s)
                continue
            if ka+kb == 4:
                if two:
                    c = 0 if ka else 2
                    p, q, r, s, g = _pair(a[i], a[j]) if ka else _pair(b[i], b[j])
                    g *= w
                    d2[c, p, q, r, s] += g
                    d2[c, r, s, p, q] += g
                    d2[c, p, s, r, q] -= g
                    d2[c, r, q, p, s] -= g
                continue
            na, nb = _bits(a[i] & a[j], oa), _bits(b[i] & b[j], ob)
            if ka+kb == 0:
                for x in range(na):
                    d1[0, oa[x], oa[x]] += w
                for x in range(nb):
                    d1[1, ob[x], ob[x]] += w
                if two:
                    for x in range(na):
                        p = oa[x]
                        for y in range(na):
                            d2[0, p, p, oa[y], oa[y]] += w
                            d2[0, p, oa[y], oa[y], p] -= w
                        for y in range(nb):
                            d2[1, p, p, ob[y], ob[y]] += w
                    for x in range(nb):
                        for y in range(nb):
                            d2[2, ob[x], ob[x], ob[y], ob[y]] += w
                            d2[2, ob[x], ob[y], ob[y], ob[x]] -= w
                continue
            if ka:
                p, q = _ctz(da & a[i]), _ctz(da & a[j])
                w *= _sgn(a[j], p, q)
                d1[0, p, q] += w
            else:
                p, q = _ctz(db & b[i]), _ctz(db & b[j])
                w *= _sgn(b[j], p, q)
                d1[1, p, q] += w
            if two:
                same, c, ns = (oa, 0, na) if ka else (ob, 2, nb)
                for x in range(ns):
                    o = same[x]
                    d2[c, p, q, o, o] += w
                    d2[c, o, o, p, q] += w
                    d2[c, p, o, o, q] -= w
                    d2[c, o, q, p, o] -= w
                if ka:
                    for x in range(nb):
                        d2[1, p, q, ob[x], ob[x]] += w
                else:
                    for x in range(na):
                        d2[1, oa[x], oa[x], p, q] += w
    return d1, d2


# ------------------------------------------------------- outside the CI space
@_jit
def _targets(u, norb):
    """The strings u and all their single and double replacements."""
    occ, vir = np.empty(64, np.int64), np.empty(64, np.int64)
    full = (1 << norb)-1
    if len(u) == 0:
        return u
    no = _pop(u[0])
    nv = norb-no
    size = 1+no*nv+no*(no-1)//2*(nv*(nv-1)//2)
    out = np.empty(len(u)*size, np.int64)
    m = 0
    for x in u:
        _bits(x, occ)
        _bits(full & ~x, vir)
        out[m] = x
        m += 1
        for i in range(no):
            for p in range(nv):
                y = x ^ (1 << occ[i]) ^ (1 << vir[p])
                out[m] = y
                m += 1
                for j in range(i):
                    for q in range(p):
                        out[m] = y ^ (1 << occ[j]) ^ (1 << vir[q])
                        m += 1
    return np.unique(out[:m])


@_jit
def _cfg_diag(a, b, h, J, K):
    """Mean diagonal of H over the determinants of a configuration, and their
    number."""
    s = a ^ b
    n, na, nb = _pop(s), _pop(a & ~b), _pop(b & ~a)
    par = (na*(na-1)+nb*(nb-1))/(n*(n-1)) if n > 1 else 0.
    e = 0.
    for p in range(h.shape[0]):
        op = ((a >> p) & 1)+((b >> p) & 1)
        if op == 0:
            continue
        e += op*h[p, p]+(J[p, p] if op == 2 else 0.)
        for q in range(p):
            oq = ((a >> q) & 1)+((b >> q) & 1)
            if oq:
                x = par if op*oq == 1 else .5*op*oq
                e += op*oq*J[p, q]-x*K[p, q]
    c = 1.
    for j in range(na):
        c = c*(n-j)/(j+1)
    return e, c


@_jit
def _slot(keys, x):
    """Open addressing in a power-of-two table; empty slots hold -1."""
    m = len(keys)-1
    k = ((x*-7046029254386353131) >> 20) & m
    while keys[k] != x and keys[k] != -1:
        k = (k+1) & m
    return k


@_jit
def _external(t, nt, targets, A, ptr, b, c, e, VA, Vptr, Vb, norb, h, eri, J, K,
              weights, cut, cfg, signed):
    """Determinants outside V coupled to sum_I c_I |I>, one alpha string of
    targets[t::nt] at a time.

    Returns the determinants whose weighted contribution
    sum_k w_k |<D|H|k>|^2 / |E_k - H_DD| may matter for the threshold ``cut``
    (cut < 0: none), the Epstein-Nesbet sums, sum |<D|H|k>|^2/(E_k-H_DD)^2 and
    the number of determinants with H_DD <= E_k.  With ``cfg`` H_DD in the
    selection measure is the configuration mean. With signed contributions,
    postpone taking the absolute value until *after* all state and spin
    sums. Do not screen individual spin partners in that case.
    """
    nr = c.shape[1]
    e2, norm, below = np.zeros(nr), np.zeros(nr), np.zeros(nr, np.int64)
    ka, kb, kv = np.empty(1024, np.int64), np.empty(1024, np.int64), np.empty(1024)
    kept = 0
    keys = np.full(1 << 12, -1)
    vals = np.zeros((1 << 12, nr))
    used = np.empty(1 << 11, np.int64)
    occ, vir = np.empty(64, np.int64), np.empty(64, np.int64)
    ja = np.empty(norb)
    full = (1 << norb)-1
    for it in range(t, len(targets), nt):
        x = targets[it]
        n = 0
        for g in range(len(A)):
            y = A[g]
            dist = _pop(x ^ y)
            if dist > 4:
                continue
            p = q = r = s = 0
            va = 0.
            if dist == 2:
                p, q = _ctz(x & ~y), _ctz(y & ~x)
                va = _sgn(y, p, q)
            elif dist == 4:
                p, q, r, s, va = _pair(x, y)
                va *= eri[p, q, r, s]-eri[p, s, r, q]
            for i in range(ptr[g], ptr[g+1]):
                z = b[i]
                no = _bits(z, occ)
                nv = _bits(full & ~z, vir)
                # Room for everything this determinant can add.
                size = 1
                if dist == 2:
                    size += no*nv
                elif dist == 0:
                    size += no*nv+no*(no-1)//2*(nv*(nv-1)//2)
                if n+size > len(used):
                    old, oldv = used[:n].copy(), np.empty((n, nr))
                    for k in range(n):
                        oldv[k] = vals[_slot(keys, old[k])]
                    m = len(keys)
                    while n+size > m//2:
                        m *= 2
                    keys = np.full(m, -1)
                    vals = np.zeros((m, nr))
                    used = np.empty(m//2, np.int64)
                    for k in range(n):
                        at = _slot(keys, old[k])
                        keys[at] = used[k] = old[k]
                        vals[at] = oldv[k]
                if dist > 0:
                    v = va if dist == 4 else va*_single(p, q, x & y, z, h, eri)
                    at = _slot(keys, z)
                    if keys[at] == -1:
                        keys[at] = used[n] = z
                        n += 1
                    for k in range(nr):
                        vals[at, k] += v*c[i, k]
                if dist == 4:
                    continue
                for i1 in range(no):
                    q1 = occ[i1]
                    for p1i in range(nv):
                        p1 = vir[p1i]
                        z1 = z ^ (1 << q1) ^ (1 << p1)
                        s1 = _sgn(z, q1, p1)
                        if dist == 2:
                            v = va*s1*eri[p, q, p1, q1]
                        else:
                            v = s1*_single(p1, q1, z & z1, x, h, eri)
                        at = _slot(keys, z1)
                        if keys[at] == -1:
                            keys[at] = used[n] = z1
                            n += 1
                        for k in range(nr):
                            vals[at, k] += v*c[i, k]
                        if dist == 2:
                            continue
                        for i2 in range(i1):
                            q2 = occ[i2]
                            for p2i in range(p1i):
                                p2 = vir[p2i]
                                v = s1*_sgn(z1, q2, p2)*(
                                    eri[p1, q1, p2, q2]-eri[p1, q2, p2, q1])
                                z2 = z1 ^ (1 << q2) ^ (1 << p2)
                                at = _slot(keys, z2)
                                if keys[at] == -1:
                                    keys[at] = used[n] = z2
                                    n += 1
                                for k in range(nr):
                                    vals[at, k] += v*c[i, k]
        # H_DD = E(alpha) + E(beta) + sum J.
        ea = _diag(x, 0, h, J, K)
        for o in range(norb):
            ja[o] = h[o, o]
            for p in range(norb):
                if (x >> p) & 1:
                    ja[o] += J[p, o]
        iv = _search(VA, 0, len(VA), x)
        for m in range(n):
            z = used[m]
            at = _slot(keys, z)
            if iv < 0 or _search(Vb, Vptr[iv], Vptr[iv+1], z) < 0:
                hd = ea
                no = _bits(z, occ)
                for i in range(no):
                    hd += ja[occ[i]]
                    for j in range(i):
                        hd += J[occ[i], occ[j]]-K[occ[i], occ[j]]
                for k in range(nr):
                    d = e[k]-hd
                    v = vals[at, k]
                    if d >= 0:
                        below[k] += 1
                    if v != 0:
                        if abs(d) < 1e-16:
                            if cut < 0:
                                raise ValueError('singular external PT2 denominator. '
                                                 'Enlarge the variational space')
                            continue
                        e2[k] += v*(v/d)
                        norm[k] += (v/d)**2
                if cut >= 0:
                    size = 1.
                    if cfg:
                        hd, size = _cfg_diag(x, z, h, J, K)
                    f = 0.
                    for k in range(nr):
                        d = e[k]-hd
                        y = weights[k]*vals[at, k]**2
                        if signed:
                            if weights[k] != 0 and vals[at, k] != 0:
                                if abs(d) < 1e-16:
                                    # A coupled singular channel enters directly.
                                    f = np.inf
                                    break
                                f += y/d
                        else:
                            f += y/max(abs(d), 1e-6)
                    if ((signed and (f != 0 or cut == 0)) or
                            (not signed and f*size*(1e3 if cfg else 1.) >= cut)):
                        if kept == len(ka):
                            ka = np.concatenate((ka, np.empty_like(ka)))
                            kb = np.concatenate((kb, np.empty_like(kb)))
                            kv = np.concatenate((kv, np.empty_like(kv)))
                        ka[kept], kb[kept], kv[kept] = x, z, f
                        kept += 1
            vals[at] = 0.
        for m in range(n):
            # All slots are looked up before any is freed: probing needs them.
            used[m] = _slot(keys, used[m])
        for m in range(n):
            keys[used[m]] = -1
    return ka[:kept].copy(), kb[:kept].copy(), kv[:kept].copy(), e2, norm, below


# ---------------------------------------------------------------- Python layer
def _threads(fn, jobs):
    """fn(*job) for all jobs in lib.num_threads() threads (GIL-free kernels)."""
    jobs = list(jobs)
    if len(jobs) == 1 or lib.num_threads() == 1:
        return [fn(*j) for j in jobs]
    with ThreadPoolExecutor(min(len(jobs), lib.num_threads())) as pool:
        return list(pool.map(lambda j: fn(*j), jobs))


def _strided(fn, *args):
    nt = lib.num_threads()
    return _threads(fn, [(t, nt, *args) for t in range(nt)])


def _groups(d, s):
    """Sorting order of the pairs (d, s) and the start of each distinct pair."""
    order = np.lexsort((s, d))
    x, y = d[order], s[order]
    new = np.ones(len(d), bool)
    new[1:] = (x[1:] != x[:-1]) | (y[1:] != y[:-1])
    return order, np.flatnonzero(new)


@_jit
def _one_sector(a, b):
    na, nb = _pop(a[0]), _pop(b[0])
    for i in range(len(a)):
        if a[i] < 0 or b[i] < 0 or _pop(a[i]) != na or _pop(b[i]) != nb:
            return False
    return True


class Dets:
    """A sorted set of determinants (alpha and beta occupation masks)."""

    def __init__(self, a, b):
        a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
        if a.shape != b.shape or not len(a):
            raise ValueError('need equally many alpha and beta strings, at least one')
        if a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu':
            raise ValueError('occupation masks must be integers')
        a, b = a.astype(np.int64, copy=False), b.astype(np.int64, copy=False)
        if not _one_sector(a, b):
            raise ValueError('all masks must be non-negative and have the same electron numbers')
        order, first = _groups(a, b)
        self.a, self.b = a[order][first], b[order][first]
        self.A, start = np.unique(self.a, return_index=True)
        self.ptr = np.append(start, len(self.a)).astype(np.int64)
        self._sp = None

    def validate(self, norb, nelec):
        """Reject malformed sectors before any unchecked compiled indexing."""
        if not 1 <= norb <= 62 or max(self.a.max(), self.b.max()) >= (1 << int(norb)):
            raise ValueError('occupation mask outside the active orbitals')
        if (int(self.a[0]).bit_count(), int(self.b[0]).bit_count()) != tuple(nelec):
            raise ValueError('the determinants have other electron numbers')

    def __len__(self):
        return len(self.a)

    def __eq__(self, other):
        return (isinstance(other, Dets) and np.array_equal(self.a, other.a)
                and np.array_equal(self.b, other.b))

    __hash__ = None

    def find(self, a, b):
        """Positions of determinants, -1 if absent."""
        return _find(self.A, self.ptr, self.b, np.asarray(a, np.int64),
                     np.asarray(b, np.int64))

    def configurations(self):
        """(order, starts, d, s): determinants grouped by configuration."""
        d, s = self.a & self.b, self.a ^ self.b
        order, first = _groups(d, s)
        return order, first, d[order][first], s[order][first]

    def spin_complete(self):
        """Add all spin partners of each configuration."""
        _, _, d, s = self.configurations()
        return Dets(*_expand(d, s, int(self.a[0]).bit_count()))

    def union(self, a, b):
        return Dets(np.append(self.a, a), np.append(self.b, b))

    def connections(self):
        """Tables for ``_conn``."""
        if self._sp is None:
            B, ib = np.unique(self.b, return_inverse=True)
            ia = np.repeat(np.arange(len(self.A)), np.diff(self.ptr))
            alpha, beta = self._link(self.A), self._link(B)
            self._sp = (self.A, self.ptr, self.b, ia, ib.astype(np.int64), B,
                        *alpha, *beta[:2])
        return self._sp

    @staticmethod
    def _link(u):
        parts = _strided(_links, u)
        nt = len(parts)
        out = []
        for k in (0, 2):
            count = np.zeros(len(u), np.int64)
            rows = [None]*len(u)
            for t, part in enumerate(parts):
                count[t::nt] = part[k]
                rows[t::nt] = np.split(part[k+1], np.cumsum(part[k])[:-1]) if len(
                    part[k]) else []
            out += [np.append(0, np.cumsum(count)), np.concatenate(rows)]
        return out


class SCIvector(np.ndarray):
    """CI coefficients with their determinants in ``.dets``."""

    def __new__(cls, c, dets):
        if np.iscomplexobj(c) or not np.isfinite(c).all():
            raise ValueError('finite real CI coefficients are needed')
        out = np.array(c, float).ravel().view(cls)
        if len(out) != len(dets):
            raise ValueError('one coefficient per determinant is needed')
        out.dets = dets
        return out

    def __array_finalize__(self, obj):
        dets = getattr(obj, 'dets', None)
        self.dets = dets if dets is not None and self.shape == (len(dets),) else None

    def __array_wrap__(self, out, context=None, return_scalar=False):
        if out.shape == self.shape:
            return super().__array_wrap__(out, context, return_scalar)
        return out[()] if out.ndim == 0 else np.asarray(out)


def _dets(c):
    dets = getattr(c, 'dets', None)
    if dets is None:
        raise ValueError('not a selected-CI vector: its determinants are missing')
    return dets


def to_fci(c, norb, nelec):
    """The dense PySCF FCI array of a selected-CI vector."""
    dets = _dets(c)
    na, nb = _unpack_nelec(nelec)
    dets.validate(norb, (na, nb))
    out = np.zeros((cistring.num_strings(norb, na), cistring.num_strings(norb, nb)))
    out[cistring.strs2addr(norb, na, dets.a), cistring.strs2addr(norb, nb, dets.b)] = c
    return out


def from_fci(fcivec, norb, nelec, tol=0.):
    """A selected-CI vector with the elements |c| > tol of a dense FCI array."""
    na, nb = _unpack_nelec(nelec)
    if not 1 <= norb <= 62 or not 0 <= min(na, nb) <= max(na, nb) <= norb:
        raise ValueError('invalid FCI space')
    if (np.shape(fcivec) != (comb(norb, na), comb(norb, nb))
            or np.iscomplexobj(fcivec) or not np.isfinite(fcivec).all()):
        raise ValueError('a finite real FCI matrix of the specified shape is needed')
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol must be finite and non-negative')
    ia, ib = np.nonzero(abs(np.asarray(fcivec)) > tol)
    a = np.asarray(cistring.make_strings(range(norb), na), np.int64)[ia]
    b = np.asarray(cistring.make_strings(range(norb), nb), np.int64)[ib]
    dets = Dets(a, b)
    c = np.empty(len(dets))
    c[dets.find(a, b)] = np.asarray(fcivec)[ia, ib]
    return SCIvector(c, dets)


def _project(c, dets):
    """The coefficients of c on another determinant set."""
    old = _dets(c)
    if old is dets:
        return np.asarray(c)
    k = dets.find(old.a, old.b)
    out = np.zeros(len(dets))
    out[k[k >= 0]] = np.asarray(c)[k >= 0]
    return out


class _Integrals:
    def __init__(self, h1e, eri, norb, symmetrize=False):
        if not 1 <= norb <= 62:
            raise ValueError('between 1 and 62 active orbitals are needed')
        h1e = np.asarray(h1e)
        if h1e.shape != (norb, norb) or np.iscomplexobj(h1e) or np.iscomplexobj(eri):
            raise ValueError('real spin-restricted integrals are needed')
        g = np.asarray(ao2mo.restore(1, np.asarray(eri), norb), float)
        if not np.isfinite(h1e).all() or not np.isfinite(g).all():
            raise ValueError('finite integrals are needed')
        g = np.ascontiguousarray(g).reshape((norb,)*4)
        if symmetrize:
            g = .5*(g+g.transpose(2, 3, 0, 1))
        elif max(abs(g-g.transpose(2, 3, 0, 1)).max(), abs(h1e-h1e.T).max()) > 1e-6:
            raise ValueError('the integrals are not symmetric')
        self.h = np.ascontiguousarray(.5*(h1e+h1e.T), float)
        self.args = (self.h, np.ascontiguousarray(g),
                     np.einsum('iijj->ij', g).copy(), np.einsum('ijji->ij', g).copy())


class _CSR:
    """Row blocks of a symmetric sparse matrix, multiplied in threads."""

    def __init__(self, blocks):
        self.ptr = np.append(0, np.cumsum(np.concatenate([x[0] for x in blocks])))
        self.idx = np.concatenate([x[1] for x in blocks])
        self.val = np.concatenate([x[2] for x in blocks])
        nt = lib.num_threads()
        cuts = np.searchsorted(self.ptr, np.linspace(0, self.ptr[-1], nt+1))
        cuts[0], cuts[-1] = 0, len(self.ptr)-1
        self.jobs = [(i, j) for i, j in zip(cuts, cuts[1:]) if j > i]

    def __call__(self, x):
        y = np.empty(len(self.ptr)-1)
        x = np.ascontiguousarray(x)
        _threads(_csr_mul, [(i, j, self.ptr, self.idx, self.val, x, y)
                            for i, j in self.jobs])
        return y

    def scipy(self):
        from scipy.sparse import csr_matrix
        n = len(self.ptr)-1
        return csr_matrix((self.val, self.idx, self.ptr), shape=(n, n))


def _blocks(n):
    cuts = np.linspace(0, n, min(n, 8*lib.num_threads())+1).astype(int)
    return list(zip(cuts, cuts[1:]))


def _h_operator(dets, ints, max_memory):
    """x -> H x; stored when the estimated size fits ``max_memory`` (MB)."""
    sp, n = dets.connections(), len(dets)
    rows = np.unique(np.linspace(0, n-1, 256).astype(np.int64))
    size = _count(rows, sp, n)/len(rows)*n*12/1e6
    if size < .6*max_memory:                # two copies exist while joining blocks
        return _CSR(_threads(
            lambda i, j: _h_block(i, j, sp, dets.a, *ints.args, np.empty(n, np.int64)),
            _blocks(n)))

    def hop(x):
        y = np.empty(n)
        _strided(_h_direct, sp, dets.a, *ints.args, np.ascontiguousarray(x), y)
        return y
    return hop


def _s2_operator(dets):
    return _CSR(_threads(_s2_block, [(i, j, dets.A, dets.ptr, dets.a, dets.b)
                                    for i, j in _blocks(len(dets))]))


def _hdiag(dets, ints):
    h, _, J, K = ints.args
    n = len(h)
    oa = ((dets.a[:, None] >> np.arange(n)) & 1).astype(float)
    ob = ((dets.b[:, None] >> np.arange(n)) & 1).astype(float)
    jk = .5*(J-K)
    return ((oa+ob) @ h.diagonal()+np.einsum('ip,ip->i', oa @ jk, oa)
            + np.einsum('ip,ip->i', ob @ jk, ob)+np.einsum('ip,ip->i', oa @ J, ob))


def _perturb(dets, c, e, inside, ints, norb, weights, cut, cfg, signed=False):
    """Run ``_external`` for the coefficients c (n, nroots) on ``dets``."""
    parts = np.array_split(dets.A, max(1, len(dets.A)//2000))
    targets = parts[0][:0]
    for x in _threads(_targets, [(p, norb) for p in parts]):
        targets = np.union1d(targets, x)
    out = _strided(_external, targets, dets.A, dets.ptr, dets.b,
                   np.ascontiguousarray(c), np.asarray(e, float), inside.A, inside.ptr,
                   inside.b, norb, *ints.args, np.asarray(weights, float), float(cut),
                   cfg, signed)
    found = [np.concatenate([x[k] for x in out]) for k in range(3)]
    return found, *(sum(x[k] for x in out) for k in range(3, 6))


def _uncontracted(refs, ints, norb, cut, cfg):
    """Initial signed sum over references (Chilkuri & Neese, JCC, 38–39).

    An identity column is one uncontracted reference. Small batches avoid
    building a square array on the full initial space. A given external
    may occur in several batches, so sum before applying the threshold.
    """
    e = _hdiag(refs, ints)
    if cfg:
        order, first, _, _ = refs.configurations()
        count = np.diff(np.append(first, len(refs)))
        e[order] = np.repeat(np.add.reduceat(e[order], first)/count, count)
    parts = []
    for i in range(0, len(refs), 16):
        sl = slice(i, i+16)
        block = Dets(refs.a[sl], refs.b[sl])
        x, *_ = _perturb(block, np.eye(len(block)), e[sl], refs, ints, norb,
                         np.ones(len(block)), cut, cfg, signed=True)
        parts.append(x)
    a, b, x = [np.concatenate(z) for z in zip(*parts)]
    if len(parts) == 1 or not len(a):
        return a, b, x
    order, first = _groups(a, b)
    return a[order[first]], b[order[first]], np.add.reduceat(x[order], first)


def _aufbau(ints, norb, nelec):
    """A determinant that no single or double replacement (nor the move of two
    electron pairs) lowers in energy.  Descents start from the orbitals in the
    given order and in the order of the one-electron energies."""
    na, nb = nelec
    best = None
    for order in (range(norb), np.argsort(ints.h.diagonal(), kind='stable')):
        a, b = (sum(1 << int(p) for p in order[:n]) for n in (na, nb))
        e = np.inf
        while True:
            ta, tb = (_targets(np.array([x], np.int64), norb) for x in (a, b))
            sa, sb = (np.array([y for y in t if (int(y) ^ x).bit_count() <= 2], np.int64)
                      for t, x in ((ta, a), (tb, b)))
            u = [ta, np.full(len(tb), a), np.repeat(sa, len(sb))]
            v = [np.full(len(ta), b), tb, np.tile(sb, len(sa))]
            if na == nb:
                u, v = u+[ta], v+[ta]
            d = Dets(np.concatenate(u), np.concatenate(v))
            x = _hdiag(d, ints)
            k = int(np.argmin(x))
            if x[k] > e-1e-9:
                break
            a, b, e = int(d.a[k]), int(d.b[k]), x[k]
        if best is None or e < best[0]-1e-9:
            best = e, a, b
    return Dets([best[1]], [best[2]])


class SelectedCI(lib.StreamObject):
    """Selected CI with the interface of ``pyscf.fci.direct_spin1.FCISolver``.

    tgen            generator threshold on the weight c^2
    tvar            threshold on the perturbative energy; None: 1e-7 tgen
    contracted      initial reference-by-reference selection followed by
                    generator eigenstates and a signed sum over roots
    selection       'configuration' (weights and energies summed over a
                    spatial configuration) or 'determinant'
    spin_complete   add all spin partners (always so for 'configuration')
    ss, ss_shift    wanted S(S+1) and the level shift of other spins
    refs            starting occupations, e.g. [[2, 2, 0], [2, 1, 1]]
    weights         state weights in the selection, relative to the largest;
                    default equal, or those of ``state_average_``
    max_dets        stop the expansion at this many determinants
    fixed           a ``Dets``: diagonalize there without selection
    gpu             run the Davidson iterations on the GPU
    """

    _keys = {'mol', 'tgen', 'tvar', 'selection', 'spin_complete', 'ss', 'ss_shift',
             'refs', 'weights', 'max_dets', 'fixed', 'gpu', 'nroots', 'conv_tol',
             'max_cycle', 'max_space', 'select_tol', 'max_select_cycle', 'spin',
             'wfnsym', 'orbsym', 'max_memory', 'verbose', 'stdout', 'converged',
             'eci', 'ci', 'history', 'level_shift', 'norb', 'nelec', 'contracted'}

    weights = None                       # ``undo_state_average`` deletes the attribute

    def __init__(self, mol=None, tgen=1e-4, tvar=None, **options):
        self.mol = mol
        self.verbose = logger.NOTE if mol is None else mol.verbose
        self.stdout = lib.StreamObject.stdout if mol is None else mol.stdout
        self.max_memory = lib.param.MAX_MEMORY if mol is None else mol.max_memory
        self.tgen, self.tvar = tgen, tvar
        self.contracted = False
        self.selection, self.spin_complete = 'configuration', True
        self.ss, self.ss_shift = None, .2
        self.refs = self.fixed = None
        self.max_dets = 5_000_000
        self.gpu = False
        self.nroots, self.spin = 1, None
        self.wfnsym = self.orbsym = None
        self.conv_tol, self.max_cycle, self.max_space = 1e-10, 100, 12
        self.level_shift = 1e-3
        self.select_tol, self.max_select_cycle = 1e-7, 20
        self.converged = False
        self.eci = self.ci = self.norb = self.nelec = None
        self.history = []
        for k, v in options.items():
            if k not in self._keys:
                raise ValueError(f'unknown option {k}')
            setattr(self, k, v)

    # ------------------------------------------------------------- settings
    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('******** %s ********', self.__class__)
        for k in ('tgen', 'tvar', 'contracted', 'selection', 'spin_complete', 'ss', 'nroots', 'conv_tol',
                  'select_tol', 'max_dets', 'gpu'):
            log.info('%s = %s', k, getattr(self, k))
        return self

    def _check(self):
        if self.selection not in ('configuration', 'determinant'):
            raise ValueError("selection is 'configuration' or 'determinant'")
        if self.wfnsym is not None:
            raise ValueError('point-group symmetry selection is not available; '
                             'use wfnsym=None')
        if any(not np.isfinite(x) or x < 0 for x in (self.tgen, self.tvar)
               if x is not None) or self.tgen is None:
            raise ValueError('thresholds must be finite and non-negative')
        if not isinstance(self.max_dets, (int, np.integer)) or self.max_dets < 1:
            raise ValueError('max_dets must be a positive integer')
        if self.refs is not None and not len(self.refs):
            raise ValueError('refs must contain at least one reference')
        if self.selection == 'determinant' and not self.spin_complete \
                and self._spin_target(0) is not None:
            raise ValueError('a spin target needs spin_complete=True')

    def _spin_target(self, sz):
        """(S(S+1), shift) from ``ss`` or PySCF's ``fix_spin_``, or None."""
        if hasattr(self, 'ss_penalty'):
            ss = sz*(sz+1) if self.ss_value is None else self.ss_value
            return ss, self.ss_penalty
        return None if self.ss is None else (self.ss, self.ss_shift)

    def _weights(self, nroots):
        w = np.ones(nroots) if self.weights is None else np.asarray(self.weights, float)
        if w.shape != (nroots,) or not np.isfinite(w).all() or w.min() < 0 or w.max() <= 0:
            raise ValueError('one non-negative selection weight per root is needed')
        # Not divided by their sum: the accuracy of a root should not fall with
        # the number of roots.
        return w/w.max()

    # ------------------------------------------------------------ CI problem
    def _solve(self, dets, ints, nroots, sz, guess, tol, max_cycle, max_memory, log,
               pspace=True):
        """The lowest roots in a fixed space: energies, (n, nroots) vectors."""
        n = len(dets)
        nroots = min(nroots, n)
        target = self._spin_target(sz)
        hop = _h_operator(dets, ints, max_memory)
        if n <= DENSE:
            v, conv = np.linalg.eigh(_dense(dets, ints, target, sz))[1][:, :nroots], True
        else:
            s2 = None if target is None else _s2_operator(dets)
            hd = _hdiag(dets, ints)
            if s2 is not None:
                hd = hd+target[1]*_penalty(s2.scipy().diagonal()-target[0], *target, sz)
            x0 = [] if guess is None else list(guess.T)
            if pspace or len(x0) < nroots:
                sub, k = self._low_space(dets, hd)
                # A Krylov space never leaves the symmetry of its guess, so start
                # from many more vectors than roots, other spins shifted far up.
                far = None if target is None else (target[0], max(target[1], 2.))
                g = np.linalg.eigh(_dense(sub, ints, far, sz))[1][:, :3*nroots+8]
                for x in g.T:
                    x0.append(np.zeros(n))
                    x0[-1][k] = x
            if guess is None or guess.shape[1] < nroots:
                # A few loose steps for more roots than wanted: the order of the
                # approximate roots of the small space need not be the final one.
                _, v = self._davidson(hop, s2, target, sz, x0, hd, min(n, 2*nroots+2), 1e-6,
                                      max_cycle, log)
                x0 = list(v.T)
            conv, v = self._davidson(hop, s2, target, sz, x0, hd, nroots, tol, max_cycle, log)
        v = v/np.linalg.norm(v, axis=0)
        e = np.array([x @ hop(x) for x in v.T])
        return e, v, bool(np.all(conv))

    def _low_space(self, dets, hd):
        """At most about ``DENSE`` determinants of low energy (spin complete if
        the space is) and their positions."""
        m = DENSE
        order = np.argsort(hd, kind='stable')
        while True:
            sub = Dets(dets.a[order[:m]], dets.b[order[:m]])
            if self._closed():
                sub = sub.spin_complete()
            if len(sub) <= 2*DENSE or m == 1:
                k = dets.find(sub.a, sub.b)
                keep = k >= 0                    # all, unless ``fixed`` is incomplete
                return Dets(sub.a[keep], sub.b[keep]), k[keep]
            m //= 2

    def _closed(self):
        return self.selection == 'configuration' or self.spin_complete

    def _davidson(self, hop, s2, target, sz, x0, hd, nroots, tol, max_cycle, log):
        if self.gpu and isinstance(hop, _CSR):
            import cupy as cp
            from cupyx.scipy.sparse import csr_matrix
            from electrolites.fci_gpu import _davidson
            xp, hop = cp, csr_matrix(hop.scipy())
            s2 = None if s2 is None else csr_matrix(s2.scipy())
            mul, smul = hop.__matmul__, None if s2 is None else s2.__matmul__
        else:
            if self.gpu:
                raise MemoryError('GPU Davidson needs the stored CI matrix. Increase max_memory '
                                  'or request gpu=False for direct CPU CI')
            xp, mul, smul = np, hop, s2

        def op(x):
            y = mul(x)
            if s2 is not None:
                d = smul(x)-target[0]*x
                if _squared(*target, sz):
                    d = smul(d)-target[0]*d
                y = y+target[1]*d
            return y
        if xp is not np:
            conv, _, v = _davidson(op, x0, xp.asarray(hd), self.level_shift, nroots, tol,
                                   None, 1e-14, max_cycle, max(self.max_space, len(x0)+4), log)
        else:
            conv, _, v = lib.davidson1(
                lambda xs: [op(x) for x in xs], x0,
                lib.make_diag_precond(hd, self.level_shift), tol=tol, max_cycle=max_cycle,
                max_space=max(self.max_space, len(x0)+4), nroots=nroots, verbose=log)
        return conv, np.array(v).T

    # ------------------------------------------------------------- selection
    def _generators(self, dets, v, w):
        """Mask of the determinants whose (configuration) weight reaches tgen."""
        x = v**2 @ w
        if self.selection == 'determinant':
            return x >= self.tgen
        order, first, _, _ = dets.configurations()
        keep = np.add.reduceat(x[order], first) >= self.tgen
        mask = np.empty(len(dets), bool)
        mask[order] = np.repeat(keep, np.diff(np.append(first, len(order))))
        return mask

    def _contract(self, gen, ints, sz, projection, opts):
        """Solve P_G H P_G and match roots to the projected variational states.

        The match is one-to-one, even if two columns prefer the same root.
        Only labels (and hence the weights) move. Keep each Ritz value with
        its own eigenvector, and leave the variational spectrum energy-ordered.
        """
        from scipy.optimize import linear_sum_assignment
        nr = projection.shape[1]
        if len(gen) < nr or np.linalg.matrix_rank(projection) < nr:
            raise ValueError('generator space loses a root. Lower tgen or supply more references')
        e, c, conv = self._solve(gen, ints, nr, sz, projection, *opts)
        if not conv:
            raise RuntimeError('the generator eigensolver did not converge')
        target = self._spin_target(sz)
        if target is not None:
            s2 = _s2_operator(gen)
            if any(np.linalg.norm(s2(y)-target[0]*y) > 1e-4 for y in c.T):
                raise ValueError('generator space misses the target spin. Lower tgen or '
                                 'increase ss_shift')
        overlap = (projection/np.linalg.norm(projection, axis=0)).T @ c
        _, match = linear_sum_assignment(-(overlap**2))
        score = abs(overlap[np.arange(nr), match])
        if score.min() < 1e-8 or np.linalg.matrix_rank(overlap) < nr:
            raise ValueError('generator overlap loses a root. Lower tgen')
        return e[match], c[:, match], match, score

    def _accept(self, found, cut, na, room):
        """The determinants to add, at most ``room``, and whether some were left."""
        a, b, x = found
        if not len(a):
            return a, b, False
        if self.contracted and self.selection == 'determinant':
            keep = abs(x) >= cut
            a, b, x = a[keep], b[keep], abs(x[keep])
            if not len(a):
                return a, b, False
        if self.selection == 'determinant' and not self.spin_complete:
            order = np.argsort(-x, kind='stable')
            return a[order[:room]], b[order[:room]], len(a) > room
        d, s = a & b, a ^ b
        order, first = _groups(d, s)
        d, s, x = d[order][first], s[order][first], np.add.reduceat(x[order], first)
        if self.contracted:
            x = abs(x)
        keep = np.flatnonzero(x >= cut)
        keep = keep[np.argsort(-x[keep], kind='stable')]
        size = np.array([comb(int(j).bit_count(), na-int(i).bit_count())
                         for i, j in zip(d[keep], s[keep])], int)
        fits = np.cumsum(size) <= room
        return *_expand(d[keep][fits], s[keep][fits], na), not fits.all()

    @staticmethod
    def _usable(ci0, log):
        """The guess as a list; PySCF hands over the vector of an earlier
        solver, which is of no use here."""
        if ci0 is None:
            return None
        ci0 = _as_list(ci0)
        if any(getattr(c, 'dets', None) is None for c in ci0):
            log.info('the CI guess has no determinant list and is ignored')
            return None
        return ci0

    def _start(self, ints, norb, nelec):
        if self.refs is None:
            return _aufbau(ints, norb, nelec)
        d, s = [], []
        for ref in self.refs:
            ref = list(ref)+[0]*(norb-len(ref))
            if len(ref) != norb or sum(ref) != sum(nelec) or set(ref)-{0, 1, 2} \
                    or ref.count(1) < abs(nelec[0]-nelec[1]):
                raise ValueError(f'reference {ref} does not fit the active space')
            d.append(sum(1 << i for i, n in enumerate(ref) if n == 2))
            s.append(sum(1 << i for i, n in enumerate(ref) if n == 1))
        return Dets(*_expand(np.array(d), np.array(s), nelec[0]))

    def kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0, nroots=None, tol=None,
               max_cycle=None, max_space=None, lindep=None, max_memory=None,
               verbose=None, wfnsym=None, orbsym=None):
        """Select and diagonalize.  Returns (energy, vector), or for several
        roots (energies, list of vectors); vectors carry ``.dets``."""
        log = logger.new_logger(self, verbose)
        self._check()
        if wfnsym is not None:
            raise ValueError('point-group symmetry selection is not available')
        nelec = _unpack_nelec(nelec, self.spin)
        nroots = self.nroots if nroots is None else nroots
        if not isinstance(nroots, (int, np.integer)) or nroots < 1:
            raise ValueError('nroots must be a positive integer')
        if min(nelec) < 0 or max(nelec) > norb:
            raise ValueError(f'{nelec} electrons do not fit {norb} orbitals')
        if nroots > comb(norb, nelec[0])*comb(norb, nelec[1]):
            raise ValueError('more roots than determinants')
        ints = _Integrals(h1e, eri, norb)
        sz = .5*abs(nelec[0]-nelec[1])
        w = self._weights(nroots)
        tvar = 1e-7*self.tgen if self.tvar is None else self.tvar
        opts = (self.conv_tol if tol is None else tol,
                self.max_cycle if max_cycle is None else max_cycle,
                self.max_memory if max_memory is None else max_memory, log)
        self.history = []
        ci0 = self._usable(ci0, log)

        guess = None
        if self.fixed is not None:
            dets = self.fixed
            if ci0 is not None:
                guess = np.array([_project(c, dets) for c in ci0]).T
        elif ci0 is not None:
            dets = _dets(ci0[0])
            guess = np.array([_project(c, dets) for c in ci0]).T
        else:
            dets = self._start(ints, norb, nelec)
        dets.validate(norb, nelec)
        if self.fixed is None and self._closed():
            full = dets.spin_complete()
            if len(full) > len(dets) and guess is not None:
                guess = np.array([_project(SCIvector(x, dets), full) for x in guess.T]).T
            dets = full

        if self.fixed is None and len(dets) > self.max_dets:
            raise ValueError('the initial space exceeds max_dets')
        e, v, conv = self._solve(dets, ints, nroots, sz, guess, *opts)
        done = self.fixed is not None
        if done and len(e) < nroots:
            raise ValueError('the fixed space is smaller than the number of roots')
        self.history.append(dict(ndet=len(dets), e=e+ecore))
        # After a restart or a scan the expansion begins again at the generators,
        # so that no determinant stays that mattered only for older orbitals.
        restart = ci0 is not None
        cold = ci0 is None or len(ci0) < nroots
        for cycle in range(0 if done else self.max_select_cycle):
            log.info('selection %d  determinants %d  E = %s', cycle, len(dets), e+ecore)
            all_roots = len(e) == nroots
            wt = w if all_roots else np.ones(len(e))
            # Cold start: the complete singles and doubles, to find the roots.
            scan = not all_roots or (cycle == 0 and cold)
            cfg = self.selection == 'configuration'
            cut = 0. if scan and not self.contracted else tvar
            if self.contracted and scan:
                if cycle:
                    raise ValueError('initial selection has fewer roots than requested. '
                                     'Supply additional refs or lower tvar')
                base = dets
                found = _uncontracted(dets, ints, norb, cut, cfg)
            else:
                mask = self._generators(dets, v, wt)
                if not mask.any():
                    raise ValueError('no generators. Lower tgen')
                gen = Dets(dets.a[mask], dets.b[mask])
                if self.contracted and not cfg and self.spin_complete:
                    gen = gen.spin_complete()
                    mask = dets.find(gen.a, gen.b)
                base = gen if restart else dets
                eg, cg = e, v[mask]
                if self.contracted:
                    eg, cg, match, score = self._contract(gen, ints, sz, cg, opts)
                    self.history[-1].update(ngen=len(gen), generator_e=eg+ecore,
                                            generator_order=match, generator_overlap=score)
                found, *_ = _perturb(gen, cg, eg, base, ints, norb, wt, cut, cfg,
                                     signed=self.contracted)
            a, b, full = self._accept(found, cut, nelec[0], self.max_dets-len(base))
            new = base.union(a, b) if len(a) else base
            if new == dets and not full:
                done = all_roots
                break
            guess = np.array([_project(SCIvector(x, dets), new) for x in v.T]).T
            if scan:
                guess = None
            last, dets = e, new
            e, v, conv = self._solve(dets, ints, nroots, sz, guess, *opts)
            self.history.append(dict(ndet=len(dets), e=e+ecore))
            if full and (self.contracted or not scan):
                log.warn('selection stopped at max_dets = %d', self.max_dets)
                break
            if not (scan or restart) and abs(e-last).max() < self.select_tol:
                done = True
                break
            restart = scan and not self.contracted
        if len(e) < nroots:
            raise ValueError('fewer coupled determinants than roots; give refs')
        self.converged = bool(done and conv)
        if not self.converged:
            log.warn('selected CI not converged (selection %s, Davidson %s)', done, conv)
        ci = [SCIvector(x, dets) for x in v.T]
        target = self._spin_target(sz)
        if target is not None:
            for x in ci:
                ss = SelectedCI.spin_square(self, x, norb, nelec)[0]
                if abs(ss-target[0]) > 1e-3:
                    log.warn('a root has <S^2> = %.4f instead of %.4f; increase ss_shift',
                             ss, target[0])
        log.info('selected CI: %d determinants, E = %s', len(dets), e+ecore)
        self.norb, self.nelec = norb, nelec
        self.eci, self.ci = (e[0]+ecore, ci[0]) if nroots == 1 else (e+ecore, ci)
        return self.eci, self.ci

    def approx_kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0, nroots=None,
                      tol=None, max_memory=None, wfnsym=None, **kwargs):
        """The roots in the determinant space of ``ci0``, for the CASSCF
        micro-iterations: no selection there."""
        ci0 = self._usable(ci0, logger.new_logger(self, kwargs.get('verbose')))
        if ci0 is None:
            return SelectedCI.kernel(self, h1e, eri, norb, nelec, ecore=ecore,
                                     nroots=nroots, tol=tol,
                                     max_memory=max_memory, wfnsym=wfnsym)
        nelec = _unpack_nelec(nelec, self.spin)
        dets = _dets(ci0[0])
        dets.validate(norb, nelec)
        nroots = self.nroots if nroots is None else nroots
        e, v, _ = self._solve(
            dets, _Integrals(h1e, eri, norb, symmetrize=True), nroots,
            .5*abs(nelec[0]-nelec[1]), np.array([_project(c, dets) for c in ci0]).T,
            self.conv_tol if tol is None else tol, self.max_cycle,
            self.max_memory if max_memory is None else max_memory,
            logger.new_logger(self, kwargs.get('verbose')), pspace=False)
        ci = [SCIvector(x, dets) for x in v.T]
        return (e[0]+ecore, ci[0]) if nroots == 1 else (e+ecore, ci)

    def pt2(self, h1e, eri, ci, norb, nelec, max_memory=None):
        """Epstein-Nesbet corrections sum_D <D|H|k>^2/(E_k-H_DD) over all
        determinants outside the space.  Returns a dict: ``e2`` and the
        first-order norm ``norm`` per root, and ``below``, the number of
        external determinants with H_DD <= E_k (a warning sign)."""
        ints = _Integrals(h1e, eri, norb)
        ci = _as_list(ci)
        dets = _dets(ci[0])
        dets.validate(norb, _unpack_nelec(nelec, self.spin))
        if any(_dets(x) != dets for x in ci):
            raise ValueError('the PT2 roots must share a determinant space')
        c = np.array([_project(x, dets) for x in ci]).T
        hop = _h_operator(dets, ints, self.max_memory if max_memory is None else max_memory)
        e = np.array([x @ hop(x) for x in c.T])
        _, e2, norm, below = _perturb(dets, c, e, dets, ints, norb, np.ones(len(e)), -1., False)
        return dict(e2=e2, norm=norm, below=below, e_var=e)

    def freeze(self, ci=None):
        """Keep the determinants of ``ci`` (default: the last result) from now
        on; ``fixed = None`` selects again."""
        self.fixed = _dets(_as_list(self.ci if ci is None else ci)[0])
        return self

    # ------------------------------------------------------------ properties
    def trans_rdm12s(self, bra, ket, norb, nelec, link_index=None, reorder=True, two=True):
        """((a, b), (aa, ab, bb)) in PySCF's order: dm1[p,q] = <q+ p>,
        dm2[p,q,r,s] = <p+ r+ s q>."""
        if not reorder:
            raise ValueError('only normal-ordered density matrices are available')
        dets = _dets(ket)
        if _dets(bra) != dets:
            dets = dets.union(bra.dets.a, bra.dets.b)
        dets.validate(norb, _unpack_nelec(nelec, self.spin))
        x = np.ascontiguousarray(_project(bra, dets), float)
        y = np.ascontiguousarray(_project(ket, dets), float)
        parts = _strided(_rdm, dets.connections(), dets.a, x, y, norb, two)
        d1, d2 = (sum(p[k] for p in parts) for k in (0, 1))
        return (d1[0].T, d1[1].T), tuple(d2)

    def trans_rdm12(self, bra, ket, norb, nelec, link_index=None, reorder=True):
        (a, b), (aa, ab, bb) = SelectedCI.trans_rdm12s(self, bra, ket, norb, nelec,
                                                       reorder=reorder)
        return a+b, aa+bb+ab+ab.transpose(2, 3, 0, 1)

    def trans_rdm1s(self, bra, ket, norb, nelec, link_index=None):
        return SelectedCI.trans_rdm12s(self, bra, ket, norb, nelec, two=False)[0]

    def trans_rdm1(self, bra, ket, norb, nelec, link_index=None):
        return sum(SelectedCI.trans_rdm1s(self, bra, ket, norb, nelec))

    def make_rdm12s(self, ci, norb, nelec, link_index=None, reorder=True):
        return SelectedCI.trans_rdm12s(self, ci, ci, norb, nelec, reorder=reorder)

    def make_rdm12(self, ci, norb, nelec, link_index=None, reorder=True):
        return SelectedCI.trans_rdm12(self, ci, ci, norb, nelec, reorder=reorder)

    def make_rdm1s(self, ci, norb, nelec, link_index=None):
        return SelectedCI.trans_rdm1s(self, ci, ci, norb, nelec)

    def make_rdm1(self, ci, norb, nelec, link_index=None):
        return SelectedCI.trans_rdm1(self, ci, ci, norb, nelec)

    def make_rdm2(self, ci, norb, nelec, link_index=None, reorder=True):
        return SelectedCI.make_rdm12(self, ci, norb, nelec, reorder=reorder)[1]

    def spin_square(self, ci, norb, nelec):
        """(<S^2>, 2S+1)."""
        _dets(ci).validate(norb, _unpack_nelec(nelec, self.spin))
        ss = float(np.asarray(ci) @ _s2_operator(_dets(ci))(np.asarray(ci)))
        return ss, np.sqrt(max(0., 4*ss+1))

    def large_ci(self, ci, norb, nelec, tol=.1, return_strs=True):
        """(c, alpha, beta) for |c| > tol, as binary strings or occupation lists."""
        dets, out = _dets(ci), []
        for k in np.flatnonzero(abs(np.asarray(ci)) > tol):
            x = int(dets.a[k]), int(dets.b[k])
            if return_strs:
                x = tuple(map(bin, x))
            else:
                x = tuple([p for p in range(norb) if (y >> p) & 1] for y in x)
            out.append((float(ci[k]), *x))
        return out


def _as_list(ci):
    return list(ci) if isinstance(ci, (list, tuple)) else [ci]


def _squared(ss, shift, sz):
    """Lower spins exist for this Sz: the penalty must act on both sides."""
    return ss > sz*(sz+1)+.1


def _penalty(d, ss, shift, sz):
    return d*d if _squared(ss, shift, sz) else d


def _dense(dets, ints, target, sz):
    """H plus the spin penalty as a dense matrix."""
    m = _h_operator(dets, ints, np.inf).scipy().toarray()
    if target is not None:
        d = _s2_operator(dets).scipy().toarray()-target[0]*np.eye(len(dets))
        m += target[1]*(d @ d if _squared(*target, sz) else d)
    return .5*(m+m.T)


# -------------------------------------------------------- CASCI / CASSCF level
def _active(mc):
    if not isinstance(mc.fcisolver, SelectedCI) or mc.ci is None:
        raise ValueError('run a CASCI or CASSCF with a SelectedCI solver first')
    h, ecore = mc.get_h1eff(mc.mo_coeff)
    return np.asarray(h), np.asarray(mc.get_h2eff(mc.mo_coeff)), ecore


def pt2(mc):
    """Epstein-Nesbet correction of a finished CASCI/CASSCF, one value per
    root: a dict with ``e_var`` (total), ``e2``, ``e_tot``, ``norm``, ``below``."""
    h, g, ecore = _active(mc)
    x = mc.fcisolver.pt2(h, g, mc.ci, mc.ncas, mc.nelecas, mc.max_memory)
    x['e_var'] = x['e_var']+ecore
    return dict(x, e_tot=x['e_var']+x['e2'])


def fit(e_var, e2):
    """Extrapolate E(var) to E(PT2) = 0 along axis 0 (thresholds, loose to
    tight): straight line through the last three points, and a parabola
    through all when there are at least four."""
    y, x = np.asarray(e_var, float), np.asarray(e2, float)
    if y.shape != x.shape or len(y) < 2:
        raise ValueError('at least two (E(var), E(PT2)) pairs are needed')
    shape = y.shape[1:]
    x, y = x.reshape(len(x), -1), y.reshape(len(y), -1)

    def solve(order, m):
        out = []
        for u, v in zip(x[-m:].T, y[-m:].T):
            if np.ptp(u) < 1e-12:                 # already exact
                out.append(v[-1])
                continue
            s = abs(u).max()
            out.append(np.linalg.lstsq(np.vander(u/s, order+1), v-v[-1],
                                       rcond=None)[0][-1]+v[-1])
        return np.reshape(out, shape)
    line = solve(1, min(3, len(y)))
    curve = solve(2, len(y)) if len(y) > 3 else None
    return dict(linear=line, quadratic=curve,
                spread=None if curve is None else abs(line-curve))


def extrapolate(mc, tgens=None):
    """Repeat the CI of ``mc`` in its orbitals for decreasing ``tgens``
    (default 10^2, 10^1.5, 10, 10^.5 and 1 times ``tgen``), with E(PT2) each, and ``fit``.
    The roots are matched by order; check ``e_var`` near crossings."""
    h, g, ecore = _active(mc)
    solver = mc.fcisolver.copy()
    solver.fixed = None
    if tgens is None:
        tgens = [solver.tgen*10**x for x in (2, 1.5, 1, .5, 0)]
    tgens = sorted(tgens, reverse=True)
    if len(tgens) < 2 or tgens[-1] <= 0:
        raise ValueError('at least two positive thresholds are needed')
    ratio = None if solver.tvar is None else solver.tvar/mc.fcisolver.tgen
    ci, rows = None, []
    for solver.tgen in tgens:
        if ratio is not None:
            solver.tvar = ratio*solver.tgen
        _, ci = SelectedCI.kernel(solver, h, g, mc.ncas, mc.nelecas, ci0=ci, ecore=ecore,
                                  max_memory=mc.max_memory)
        x = solver.pt2(h, g, ci, mc.ncas, mc.nelecas, mc.max_memory)
        rows.append((len(_as_list(ci)[0]), x['e_var']+ecore, x['e2'], solver.converged))
    n, e, e2, conv = (np.array(x) for x in zip(*rows))
    return dict(fit(e, e2), tgen=np.array(tgens), ndet=n, e_var=e, e2=e2, converged=conv)


def natural_orbitals(mc, mo_coeff=None, cycles=1, tgen=None):
    """CASCI in its own natural active orbitals: ``cycles`` times a CI with the
    generator threshold ``tgen`` (default: ten times that of the solver)
    followed by a rotation to the natural orbitals of its (state-averaged)
    density, then the CI with the solver's own thresholds."""
    if not isinstance(mc.fcisolver, SelectedCI):
        raise ValueError('the solver must be a SelectedCI')
    solver, mo = mc.fcisolver, mc.mo_coeff if mo_coeff is None else mo_coeff
    target, core = (solver.tgen, solver.tvar, solver.fixed), mc.ncore
    try:
        solver.fixed = None
        solver.tgen = 10*target[0] if tgen is None else tgen
        for _ in range(cycles):
            h, _ = mc.get_h1eff(mo)
            _, ci = solver.kernel(np.asarray(h), np.asarray(mc.get_h2eff(mo)), mc.ncas,
                                  mc.nelecas, max_memory=mc.max_memory)
            if isinstance(ci, list) and solver.weights is None:
                dm = sum(SelectedCI.make_rdm1(solver, c, mc.ncas, mc.nelecas)
                         for c in ci)/len(ci)
            else:
                dm = solver.make_rdm1(ci, mc.ncas, mc.nelecas)
            occ, u = np.linalg.eigh(-dm)
            mo = np.array(mo)
            mo[:, core:core+mc.ncas] = mo[:, core:core+mc.ncas] @ u
    finally:
        solver.tgen, solver.tvar, solver.fixed = target
    mc.kernel(mo)
    return mc, -occ
