"""Sparse ground, tangent and adjoint actions in projected determinant order.

The two-body matrix is rectangular (ranks 0..p by 0..p+2). Excitation
products have at most one coefficient for each (output, column) pair.
No projected Jacobian, Lagrangian Hessian or full CI matrix is built.
"""
from numbers import Integral

import numpy as np
from numba import njit
from pyscf import lib
from scipy import sparse

from ._population import host
from ._projected_derivatives import _fields, _product, _tables, length


def _counts(layout):
    """Exact numbers of pre-combination Hamiltonian and moment entries."""
    from math import comb
    s = [o*(n-o) for n, o in zip(layout.nmo, layout.nocc)]
    h = sum(1+t+comb(o, 2)*comb(n-o, 2)
            for n, o, t in zip(layout.nmo, layout.nocc, s))
    nz = nf = 0
    for b in layout.blocks:
        if b.rank > layout.order:
            break
        a, d = s[0]+2*b.alpha, s[1]+2*b.beta
        nz += b.size*(h+a*d)
        nf += b.size*(a+d)
    return nz, nf


def plan(calc, space, fields=True, *, quadratic=False):
    """Upper working estimate. Allow for both CSR and transpose workspaces."""
    if isinstance(space, bool) or not isinstance(space, Integral) or space < 1:
        raise ValueError('max_space must be a positive integer')
    layout = calc._space()[0]
    m, k = layout.rows, layout.size
    h, f = _counts(layout)
    linear = getattr(calc, 'method', '') == 'cisdt'
    if linear and not fields:
        # Variational CI uses the energy action and needs no new sparse tables.
        cuda = calc.device == 'cuda'
        work = (24*k+32*m)*1.e-6
        return dict(amplitudes=m-1, ket_size=k, splits=0, h_links=0, field_links=0,
                    host_mb=0. if cuda else work, device_mb=work if cuda else 0.)
    splits = 0 if linear else length(layout)
    if max(h, f, splits) >= 2**31:
        raise MemoryError('projected sparse tables exceed signed 32-bit indexing')
    cuda = calc.device == 'cuda'
    # Index products, Slater-Condon links, coordinate-to-CSR temporaries.
    prep = 32*h+40*splits+(28*f if fields else 0)+128*k
    prep += 1.e6*calc.estimate().links_mb
    # Six complex RHSs (three dipole components at two frequencies).
    p = min(int(space), m-1)
    krylov = (96 if fields else 8)*(m*(p+18)+8*k+4*(p+1)**2)
    live = 36*h+(120 if fields else 80)*splits+256*k
    if fields:
        live += 56*f
    elif getattr(calc, 'method', 'ccsdtq') not in ('cisdt', 'ccsdt', 'ccsdtq'):
        # Base and up to two similarity transforms in the triples source.
        # Include the normal-ordered Fock and signed masks.
        prep += 28*f
        live += 168*splits+40*f+240*k
    if quadratic:
        # Three signed directions, their slopes, streamed pairs, and
        # complex multiplication tables with sparse conversion work.
        live += 16*(92*k+96*m)+112*splits
    work = live+krylov
    return dict(amplitudes=m-1, ket_size=k, splits=splits, h_links=h, field_links=f,
                host_mb=(max(prep, krylov*.05) if cuda else prep+work)*1.e-6,
                device_mb=work*1.e-6 if cuda else 0.)


def budget(calc, xp, memory, space, fields, *, quadratic=False):
    size = plan(calc, space, fields, quadratic=quadratic)
    memory = calc.max_memory if memory is None else memory
    if size['host_mb'] > memory-lib.current_memory()[0]:
        raise MemoryError(f"projected Krylov requires about {size['host_mb']:.1f} additional host MB")
    if xp is not np:
        pool = xp.get_default_memory_pool()
        free = xp.cuda.runtime.memGetInfo()[0]+pool.free_bytes()
        if pool.get_limit():
            free = min(free, pool.get_limit()-pool.used_bytes())
        if size['device_mb'] > free*9.e-7:
            raise MemoryError(f"projected Krylov requires about {size['device_mb']:.1f} device MB")
    return size


@njit(cache=True)
def _hcsr(rows, width, offset, alpha, beta, ab, ptr, col, val):
    """Slater-Condon CSR rows. Diagonal and repeated single links add."""
    ra, ca, va, ea, la, _, _ = alpha
    rb, cb, vb, eb, lb, _, _ = beta
    z = 0
    ptr[0] = 0
    for base, ia, ib, na, nb in rows:
        if base >= len(ptr)-1:
            break
        for a in range(ia, ia+na):
            ka = ra[a]
            for b in range(ib, ib+nb):
                kb = rb[b]
                row = base+(a-ia)*nb+b-ib
                for j in range(ca.shape[1]):
                    u = ca[a, j]
                    col[z] = offset[ra[u], kb]+u*width[kb]+b
                    val[z] = va[a, j]
                    z += 1
                for j in range(cb.shape[1]):
                    v = cb[b, j]
                    col[z] = offset[ka, rb[v]]+a*width[rb[v]]+v
                    val[z] = vb[b, j]
                    z += 1
                for i in range(ea[a], ea[a+1]):
                    p, u = la[i, 0], la[i, 1]
                    for j in range(eb[b], eb[b+1]):
                        q, v = lb[j, 0], lb[j, 1]
                        col[z] = offset[ra[u], rb[v]]+u*width[rb[v]]+v
                        sign = 1 if (p > 0) == (q > 0) else -1
                        val[z] = sign*ab[abs(p)-1, abs(q)-1]
                        z += 1
                ptr[row+1] = z
    assert z == len(val)


@njit(cache=True)
def _ocsr(rows, width, offset, alpha, beta, ptr, col, val, xa, xb):
    ra, _, _, ea, la, _, _ = alpha
    rb, _, _, eb, lb, _, _ = beta
    z = 0
    ptr[0] = 0
    for base, ia, ib, na, nb in rows:
        if base >= len(ptr)-1:
            break
        for a in range(ia, ia+na):
            ka = ra[a]
            for b in range(ib, ib+nb):
                kb = rb[b]
                row = base+(a-ia)*nb+b-ib
                for i in range(ea[a], ea[a+1]):
                    p, u = la[i, 0], la[i, 1]
                    col[z] = offset[ra[u], kb]+u*width[kb]+b
                    for k in range(len(val)):
                        val[k, z] = np.sign(p)*xa[k, abs(p)-1]
                    z += 1
                for j in range(eb[b], eb[b+1]):
                    q, v = lb[j, 0], lb[j, 1]
                    col[z] = offset[ka, rb[v]]+a*width[rb[v]]+v
                    for k in range(len(val)):
                        val[k, z] = np.sign(q)*xb[k, abs(q)-1]
                    z += 1
                ptr[row+1] = z
    assert z == val.shape[1]


def _csr(xp, values, columns, ptr, m, k, linear):
    a = sparse.csr_matrix((values, columns, ptr), shape=(m, k))
    a.sum_duplicates()
    a.eliminate_zeros()
    if linear:
        a = a[:, :m]
    if xp is np:
        return a
    from cupyx.scipy.sparse import csr_matrix
    return csr_matrix(a)


def assemble(calc, op, ao, profile, linear, *, fock=None):
    """Build one sparse two-body matrix and optional Cartesian operators."""
    layout, xp = op.layout, op.xp
    m, k = layout.rows, layout.size
    meta = np.array([(b.start, b.first_a, b.first_b, b.size//b.width, b.width)
                     for b in layout.blocks], dtype=np.int64)
    args = (meta, layout.width, layout.offset, *_tables(op))
    ptr = np.empty(m+1, np.int32)
    col = np.empty(profile['h_links'], np.int32)
    val = np.empty(len(col))
    _hcsr(*args, host(op.ab), ptr, col, val)
    h = _csr(xp, val, col, ptr, m, k, linear)
    del ptr, col, val
    fields = []
    if ao is not None or fock is not None:
        matrices = (_fields(calc, ao) if fock is None else
                    [x.reshape(1, -1) for x in fock])
        ptr = np.empty(m+1, np.int32)
        col = np.empty(profile['field_links'], np.int32)
        val = np.empty((len(matrices[0]), len(col)))
        _ocsr(*args, ptr, col, val, *matrices)
        # Duplicate consolidation modifies both index arrays.
        fields = [_csr(xp, v, col.copy(), ptr.copy(), m, k, linear) for v in val]
    if linear:
        return h, fields, None
    table = _product(profile['splits'], layout.order, *args)
    return h, fields, Products(op, table)


class Products:
    """Sparse excitation action, pair forms and the two extra ket ranks."""

    def __init__(self, op, table):
        self.xp = xp = op.xp
        self.m, self.k = op.layout.rows, op.layout.size
        if xp is np:
            self.csr = sparse.csr_matrix
        else:
            from cupyx.scipy.sparse import csr_matrix
            self.csr = csr_matrix
        r, a, i, s = table
        self.cut = int(np.searchsorted(r, self.m))
        self.data = tuple(xp.asarray(x) for x in table)
        self.keep = xp.asarray(np.flatnonzero(i < self.m), dtype=np.int32)
        self.tail = xp.asarray(np.flatnonzero(i >= self.m), dtype=np.int32)

    def columns(self, c, short=False):
        n = self.m if short else self.k
        r, a, i, s = self.data
        if short:
            r, a, i, s = (v[:self.cut] for v in self.data)
        return self.csr((s*c[i], (r, a)), shape=(n, self.m))

    def pair(self, c):
        idx = self.keep
        r, a, i, s = (v[idx] for v in self.data)
        return self.csr((s*c[r], (a, i)), shape=(self.m, self.m))

    def extend(self, w, c, u):
        z = self.xp.zeros(self.k)
        z[:self.m] = u.T @ w
        if len(self.tail):
            # The remaining ket columns have only identity and singles
            # coefficients in their truncated exp(T) multiplication.
            r, a, i, s = (v[self.tail] for v in self.data)
            self.xp.add.at(z, i, s*w[r]*c[a])
        return z


def _transpose(a):
    # Retain both directions in CSR for repeated applications on the device.
    return a.T.tocsr()


class Action:
    """Analytic derivatives from the same signed links as the projected energy."""

    def __init__(self, op, t, h, products):
        xp = self.xp = op.xp
        self.h, self.ht = h, _transpose(h)
        self.t = t
        self.prod = products
        e = xp.zeros(len(t))
        e[0] = 1.
        if products is None:
            self.c = c = t+e
            self.f = h @ c
            self.f -= self.f[0]*t
            self.b = (self.ht @ e)[1:]
        else:
            self.c = c = op.coefficients(t)
            self.u = products.columns(c)
            self.v = products.columns(op.coefficients(-t), short=True)
            self.ut, self.vt = _transpose(self.u), _transpose(self.v)
            self.f = self.v @ (h @ c)
            self.cf = products.columns(self.f, short=True)
            self.cft = _transpose(self.cf)
            self.b = self._bt(e)[1:]

    def _b(self, x):
        return self.v @ (self.h @ (self.u @ x))

    def _bt(self, x):
        return self.ut @ (self.ht @ (self.vt @ x))

    def _pad(self, x):
        return self.xp.concatenate((self.xp.zeros_like(x[:1]), x), axis=0)

    def j(self, x):
        """Jacobian on real column vectors, excluding the reference row."""
        a = self._pad(x)
        if self.prod is None:
            y = self.h @ a
            return y[1:]-self.t[1:, None]*y[0]-self.f[0]*x
        return (self._b(a)-self.cf @ a)[1:]

    def jt(self, x):
        a = self._pad(x)
        if self.prod is None:
            a[0] = -self.t[1:] @ x
            return (self.ht @ a)[1:]-self.f[0]*x
        return (self._bt(a)-self.cft @ a)[1:]

    def moments(self, q, fields):
        """Build one stationary bra, field gradients and Hessian factors."""
        xp = self.xp
        q.right = self.c
        if self.prod is None:
            self.lam = q.lam
            q.left = xp.empty_like(self.c)
            q.left[0] = 1.-self.t[1:] @ q.lam
            q.left[1:] = q.lam
        else:
            left = xp.concatenate((xp.ones(1), q.lam))
            q.left = self.vt @ left
            if fields:
                z = self.prod.extend(self.ht @ q.left, self.c, self.u)
                z[:len(left)] += self.cft @ left
                self.s = self.prod.pair(z)
                a = xp.zeros_like(self.c)
                a[:len(left)] = left
                self.p = self.prod.pair(a)
        if not fields:
            return
        q.xi = xp.empty((len(self.t)-1, len(fields)))
        q.eta = xp.empty((len(fields), len(self.t)-1))
        for i, o in enumerate(fields):
            d = o @ self.c
            g = o.T @ q.left
            q.dipole[i] -= float(q.left @ d)
            if self.prod is None:
                q.xi[:, i] = d[1:]-self.t[1:]*d[0]
                q.eta[i] = g[1:]-self.lam*d[0]
            else:
                v = self.v @ d
                q.xi[:, i] = v[1:]
                q.eta[i] = (self.ut @ g-self.p @ v)[1:]

    def k(self, x):
        if self.prod is None:
            return -self.lam[:, None]*(self.b @ x)-self.b[:, None]*(self.lam @ x)
        a = self._pad(x)
        return (self.s @ a-self.p @ self._b(a)-self._bt(self.p @ a))[1:]


def apply(action, x, xp):
    """Keep all sparse matrices real even at complex frequencies."""
    if x.dtype.kind != 'c':
        return action(x)
    n = x.shape[1]
    y = action(xp.concatenate((x.real, x.imag), axis=1))
    return y[:, :n]+1j*y[:, n:]


def _reduced(h, beta):
    """Tiny independent least squares on the host, never the Arnoldi basis."""
    coeff = np.empty((len(h), h.shape[2]), h.dtype)
    error = np.empty(len(h))
    v = np.zeros(h.shape[1], h.dtype)
    for i, a in enumerate(h):
        v[0] = beta[i]
        coeff[i] = np.linalg.lstsq(a, v, rcond=None)[0]
        error[i] = np.linalg.norm(a @ coeff[i]-v)
    return coeff, error


def solve(xp, action, rhs, gaps, shifts, tol, space, cycles):
    """Right-preconditioned, restarted GMRES for independent shifted systems.

    Each column has its own Krylov space and Hessenberg matrix. A single
    real sparse matrix pass handles all the columns. Check convergence on
    the original equation every time a basis is discarded.
    """
    n, p = rhs.shape
    shifts = xp.asarray(shifts).reshape(p, 1)
    width = min(n, int(space), int(cycles))
    delta = gaps[None, :]-shifts
    pre = 1./xp.where(xp.abs(delta) < 1.e-8, 1., delta)

    def matrix(a):
        return apply(action, a.T, xp).T-shifts*a

    x = xp.zeros((p, n), dtype=delta.dtype)
    r = -rhs.T
    beta = xp.linalg.norm(r, axis=1)
    scale = xp.maximum(beta, 1.e-14)
    rel = float((beta/scale).max())
    if rel <= tol:
        return x.T, rel, 0
    q = xp.empty((p, width+1, n), x.dtype)
    h = xp.zeros((p, width+1, width), x.dtype)
    target = tol*host(scale)
    step = 0
    while step < cycles:
        size = min(width, cycles-step)
        h.fill(0.)
        q[:, 0] = r/xp.where(beta > 0., beta, 1.)[:, None]
        start = host(beta)
        for i in range(1, size+1):
            w = matrix(pre*q[:, i-1])
            # Two passes of classical Gram-Schmidt. Conjugating w saves
            # making a complex copy of all the stored basis vectors.
            basis = q[:, :i]
            for _ in range(2):
                y = (basis @ w.conj()[:, :, None]).conj()
                h[:, :i, i-1] += y[:, :, 0]
                w -= (y.swapaxes(1, 2) @ basis)[:, 0]
            v = xp.linalg.norm(w, axis=1)
            h[:, i, i-1] = v
            q[:, i] = w/xp.where(v > 1.e-30, v, 1.)[:, None]
            if i % 4 and i < size:
                continue
            y, err = _reduced(host(h[:, :i+1, :i]), start)
            if i == size or np.all(err <= target):
                x += pre*(xp.asarray(y)[:, None, :] @ basis)[:, 0]
                step += i
                break
        r = -rhs.T-matrix(x)
        beta = xp.linalg.norm(r, axis=1)
        rel = float((beta/scale).max())
        if rel <= tol:
            return x.T, rel, step
    raise RuntimeError(f'projected GMRES relative residual {rel:.3g} exceeds {tol:.3g} '
                       f'after {step} iterations')
