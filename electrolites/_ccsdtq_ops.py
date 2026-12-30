"""Spin-separable application of H_N and of products of excitation operators."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
from pyscf import lib

from ._ccsdtq_space import _jit, spin_tables, strings


@_jit
def _group(rank, ptr, links, product, span):
    """Group beta links by the rank used for the inner array address.

    Keep each original row boundary intact. On RHF the alpha traversal
    reads the same links and can use the original one-dimensional ptr.
    """
    n = len(ptr) - 1
    cuts = np.empty((n, span + 1), np.int32)
    size = 0
    for i in range(n):
        size = max(size, ptr[i + 1] - ptr[i])
    buf = np.empty((size, 2), np.int32)
    for i in range(n):
        start, end = ptr[i], ptr[i + 1]
        pos = 0
        for k in range(span):
            cuts[i, k] = start + pos
            for j in range(start, end):
                idx = abs(links[j, 0]) - 1 if product else links[j, 1]
                if rank[idx] == k:
                    buf[pos, 0] = links[j, 0]
                    buf[pos, 1] = links[j, 1]
                    pos += 1
        assert start + pos == end
        cuts[i, span] = end
        for j in range(pos):
            links[start + j, 0] = buf[j, 0]
            links[start + j, 1] = buf[j, 1]
    return cuts


def _cpu_beta(layout, arrays):
    rank, col, val, e, single, t, product = arrays
    e = _group(rank, e, single, False, layout.order + 2)
    t = _group(rank, t, product, True, layout.order + 1)
    return rank, col, val, e, single, t, product


@_jit
def _ham(lo, hi, base, ia, ib, cols, offset, width, alpha, beta, ab, x, out):
    ra, ca, va, ea, la, _, _ = alpha
    rb, cb, vb, eb, lb, _, _ = beta
    for pos in range(lo, hi):
        a, b = ia + pos // cols, ib + pos % cols
        ka, kb = ra[a], rb[b]
        v = 0.0
        for j in range(ca.shape[1]):
            c = ca[a, j]
            v += va[a, j] * x[offset[ra[c], kb] + c * width[kb] + b]
        for j in range(cb.shape[1]):
            c = cb[b, j]
            v += vb[b, j] * x[offset[ka, rb[c]] + a * width[rb[c]] + c]
        for i in range(ea[a], ea[a + 1]):
            p, u = la[i, 0], la[i, 1]
            t = 0.0
            # One substitution changes the rank by at most one.
            for k in range(max(0, kb - 1), kb + 2):
                start = offset[ra[u], k] + u * width[k]
                for j in range(eb[b, k], eb[b, k + 1]):
                    q, w = lb[j, 0], lb[j, 1]
                    y = ab[abs(p) - 1, abs(q) - 1] * x[start + w]
                    t += y if q > 0 else -y
            v += t if p > 0 else -t
        out[base + pos] = v


@_jit
def _multiply(lo, hi, base, ia, ib, cols, offset, width, alpha, beta, order, mode, x, y, out):
    """Mode 0 builds exp(T), mode 1 subtracts a product, mode 2 assigns it."""
    ra, _, _, _, _, ta, la = alpha
    rb, _, _, _, _, tb, lb = beta
    for pos in range(lo, hi):
        a, b = ia + pos // cols, ib + pos % cols
        ka, kb = ra[a], rb[b]
        value = 0.0
        for i in range(ta[a], ta[a + 1]):
            sign_a, u = la[i, 0], la[i, 1]
            p = abs(sign_a) - 1
            kp, ku = ra[p], ra[u]
            val = 0.0
            for kq in range(1 if kp == 0 else 0, min(kb, order - kp) + 1):
                kw = kb - kq
                op = offset[kp, kq] + p * width[kq]
                src = offset[ku, kw] + u * width[kw]
                scale = float(kp + kq) if mode == 0 else 1.0
                for j in range(tb[b, kq], tb[b, kq + 1]):
                    sign_b, w = lb[j, 0], lb[j, 1]
                    entry = x[op + abs(sign_b) - 1] * y[src + w] * scale
                    val += entry if sign_b > 0 else -entry
            value += val if sign_a > 0 else -val
        if mode == 0:
            out[base + pos] = value / (ka + kb)
        elif mode == 1:
            out[base + pos] -= value
        else:
            out[base + pos] = value


class Projection:
    """Exact through order+2 on the ket and through order on the bra."""

    def __init__(self, layout, fock, eri, xp):
        self.layout = layout
        self.xp = xp
        # A restricted reference has exactly the same one-spin operator
        # and excitation maps in both spaces. Share the immutable tables.
        shared = layout.nocc[0] == layout.nocc[1] and fock[0] is fock[1] and eri[0] is eri[2]
        spins = (0,) if shared else (0, 1)
        self.strings = [strings(layout, s) for s in spins]
        self.width = xp.asarray(layout.width)
        self.offset = xp.asarray(layout.offset)
        self.tables = []
        gaps = []
        for s in spins:
            gap, arrays = spin_tables(layout, s, self.strings[s], fock[s], eri[2 * s])
            self.tables.append(tuple(xp.asarray(x) for x in arrays))
            gaps.append(xp.asarray(gap))
            del gap, arrays
        if shared:
            self.strings *= 2
            self.tables *= 2
            gaps *= 2
        self.ab = xp.asarray(eri[1].reshape(layout.nmo[0] ** 2, -1), order='C')
        self.gap = xp.empty(layout.rows)
        for b in layout.blocks:
            if b.rank > layout.order:
                break
            rows = b.size // b.width
            self.gap[b.start : b.stop].reshape(rows, -1)[:] = (
                gaps[0][b.first_a : b.first_a + rows, None]
                + gaps[1][None, b.first_b : b.first_b + b.width]
            )
        self.pool = None
        self.threads = 1
        if xp is np:
            self.tables[1] = _cpu_beta(layout, self.tables[1])
        else:
            from ._ccsdtq_cuda import Action

            self.device = Action(self)

    @contextmanager
    def workers(self):
        threads = lib.num_threads()
        if self.xp is np and threads > 1 and self.layout.rows > 1000:
            with ThreadPoolExecutor(max_workers=threads) as pool:
                self.pool, self.threads = pool, threads
                try:
                    yield
                finally:
                    self.pool, self.threads = None, 1
        else:
            yield

    def _cpu(self, b, fn, *args):
        data = (
            b.start,
            b.first_a,
            b.first_b,
            b.width,
            self.offset,
            self.width,
            *self.tables,
            *args,
        )
        if self.pool is None or b.size < 1024:
            fn(0, b.size, *data)
            return
        size = max(256, (b.size + self.threads - 1) // self.threads)
        jobs = [
            self.pool.submit(fn, j, min(j + size, b.size), *data) for j in range(0, b.size, size)
        ]
        for job in jobs:
            job.result()

    def hamiltonian(self, ket):
        """Apply the two-body Hamiltonian, keeping projected rows only."""
        out = self.xp.empty(self.layout.rows)
        for b in self.layout.blocks:
            if b.rank > self.layout.order:
                break
            if self.xp is np:
                self._cpu(b, _ham, self.ab, ket, out)
            else:
                self.device.hamiltonian(b, ket, out)
        return out

    def product(self, x, y, out, mode):
        """Multiply the positive-rank part of X by Y, in increasing output rank.

        Every element read from Y has lower rank. Y and out may alias.
        """
        for b in self.layout.blocks[1:]:
            if b.stop > len(out):
                break
            if self.xp is np:
                self._cpu(b, _multiply, self.layout.order, mode, x, y, out)
            else:
                self.device.product(b, mode, x, y, out)
        return out

    def coefficients(self, t):
        # Grading each T_r with lambda**r and differentiating exp(T)
        # gives n C_n = sum_r r T_r C_{n-r} without powers of T.
        c = self.xp.empty(self.layout.size)
        c[0] = 1.0
        return self.product(t, c, c, 0)

    def transformed(self, c, ket):
        # C F = H_N ket. Forward substitution gives F = exp(-T) H_N ket.
        f = self.hamiltonian(ket)
        return self.product(c, f, f, 1)

    def evaluate(self, t):
        """Return the CI expansion and [correlation energy, CC residual]."""
        c = self.coefficients(t)
        return c, self.transformed(c, c)

    def derivative(self, c, f, x):
        """dF[X] = exp(-T) H_N X exp(T) |0> - X F."""
        y = self.xp.empty_like(c)
        y[0] = 0.0
        self.product(x, c, y, 2)
        z = self.transformed(c, y)
        return self.product(x, f, z, 1)


class TriplesProjection(Projection):
    """Rank-three projections. The full CCSDT code is the parent class."""

    def __init__(self, layout, fock, eri, xp, method):
        super().__init__(layout, fock, eri, xp)
        self.method = method
        self.triples = slice(sum(layout.by_rank[:3]), layout.rows)
        self.doubles = slice(sum(layout.by_rank[:2]), self.triples.start)
        if method not in ('ccsdt-4', 'ccsdt', 'cisdt'):
            # Keep the active spin Fock matrices used in the source terms.
            # Their off-diagonal entries matter for the ROHF adjoint.
            self.fock = tuple(fock)
            self.blocks = {(b.alpha, b.beta): b for b in layout.blocks}
            self.one = [self._normal_fock(s, f) for s, f in enumerate(fock)]

    def _normal_fock(self, spin, fock):
        """Pack F within triples and optionally from even to odd ranks."""
        from scipy.sparse import csr_matrix
        from ._population import host

        ptr, links = (host(z) for z in self.tables[spin][3:5])
        if ptr.ndim > 1:  # grouped beta tables on CPU
            ptr = np.append(ptr[:, 0], np.int32(len(links)))
        slot, col = links.T
        data = np.sign(slot)*fock.ravel()[abs(slot)-1]
        # Sparse canonicalization changes both index arrays in place. The
        # same pointer tables are still needed by the two-electron action.
        m = csr_matrix((data, col.copy(), ptr.copy()),
                       shape=(len(ptr)-1, len(self.strings[spin])))
        m.sum_duplicates()
        m.eliminate_zeros()
        result = {}
        cuts = self.layout.ptr[spin]
        steps = (-1, 0, 1) if self.method in ('ccsdt-1a', 'ccsdt-1b', 'ccsdt-2') else (0,)
        for r in range(4):
            for k in steps:
                s = r+k
                if s < 0:
                    continue
                block = m[cuts[r]:cuts[r+1], cuts[s]:cuts[s+1]]
                if block.nnz:
                    if self.xp is not np:
                        from cupyx.scipy.sparse import csr_matrix as gpu_csr
                        block = gpu_csr(block)
                    result[r, s] = block
        return result

    def _fock(self, out, x, *, subtract=False):
        """Add P3 F P3, or subtract P(1,3) F P(2,4) for a bare V action."""
        factor = -1. if subtract else 1.
        for b in self.layout.blocks:
            if b.rank > 3:
                break
            if b.rank != 3 and not (subtract and b.rank == 1):
                continue
            a, d = b.alpha, b.beta
            target = out[b.start:b.stop].reshape(-1, b.width)
            for k in ((-1, 1) if subtract else (0,)):
                left = self.one[0].get((a, a+k))
                if left is not None:
                    q = self.blocks[a+k, d]
                    target += factor*(left @ x[q.start:q.stop].reshape(-1, q.width))
                right = self.one[1].get((d, d+k))
                if right is not None:
                    q = self.blocks[a, d+k]
                    target += factor*(right @ x[q.start:q.stop].reshape(-1, q.width).T).T
        return out

    def _linear(self, x, ref):
        c = self.xp.zeros(self.layout.size)
        c[0] = ref
        c[1:len(x)] = x[1:]
        return c

    def _h3(self, x):
        ket = self.xp.zeros(self.layout.size)
        ket[self.triples] = x[self.triples]
        return self.hamiltonian(ket)

    def _source(self, t, cache=None):
        """Triples source, or its derivative with t a direction and cache set."""
        m, r = self.method, self.triples
        u = t.copy()
        u[r] = 0.
        if m in ('ccsdt-1a', 'ccsdt-1b', 'ccsdt-2'):
            u[:self.doubles.start] = 0.
            if m != 'ccsdt-2':
                # P3 [V,T2] = P3 V T2. V creates doubles on the reference.
                ket = self._linear(u, 0.)
                return (), self._fock(self.hamiltonian(ket), ket, subtract=True)[r]
            # P3 exp(-T2) V exp(T2). Three T2 factors have rank >= 4
            # even after the largest possible de-excitation by V.
            if cache is None:
                c = self.coefficients(u)
                ket = c
            else:
                c, f = cache
                ket = self.product(u, c, self.xp.zeros_like(c), 2)
            y = self._fock(self.hamiltonian(ket), ket, subtract=True)
            self.product(c, y, y, 1)
            if cache is not None:
                self.product(u, f, y, 1)
            return (c, y), y[r]

        # CC3 keeps just the term linear in T2 for the T1-dressed
        # Hamiltonian. Extract the odd part of a polynomial of degree two.
        z = self.xp.zeros(r.stop-r.start)
        terms = []
        signs = (1., -1.) if m == 'cc3' else (1.,)
        for i, sign in enumerate(signs):
            if sign < 0:
                u[self.doubles] *= -1
            if cache is None:
                c, f = super().evaluate(u)
                terms.append((c, f))
            else:
                f = super().derivative(*cache[i], u)
            z += (sign/len(signs))*f[r]
        if m == 'ccsdt-4':
            z += self._h3(t)[r]
        return terms, z

    def evaluate(self, t):
        if self.method == 'cisdt':
            c = self._linear(t, 1.)
            f = self.hamiltonian(c)
            f[1:] -= f[0]*t[1:]
            return c, f
        if self.method == 'ccsdt':
            return super().evaluate(t)

        u = t
        if self.method == 'ccsdt-1a':
            u = t.copy()
            u[self.triples] = 0.
        c, base = super().evaluate(u)
        f = base.copy()
        if self.method == 'ccsdt-1a':
            f += self._h3(t)
        cache, f[self.triples] = self._source(t)
        if self.method != 'ccsdt-4':
            self._fock(f, t)
        return (c, base, cache), f

    def derivative(self, c, f, x):
        if self.method == 'cisdt':
            g = self.hamiltonian(self._linear(x, 0.))
            g[1:] -= g[0]*c[1:len(x)]+f[0]*x[1:]
            return g
        if self.method == 'ccsdt':
            return super().derivative(c, f, x)
        full, base, cache = c
        u = x
        if self.method == 'ccsdt-1a':
            u = x.copy()
            u[self.triples] = 0.
        out = super().derivative(full, base, u)
        if self.method == 'ccsdt-1a':
            out += self._h3(x)
        _, out[self.triples] = self._source(x, cache)
        if self.method != 'ccsdt-4':
            self._fock(out, x)
        return out
