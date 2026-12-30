"""Matrix projections in the same determinant order as CCSDTQ.

The host prepares a rectangular normal-ordered Hamiltonian, three
dipole matrices and a signed multiplication table. The reference has
index zero in both the projected and the enlarged determinant space.
"""
from math import comb

import numpy as np
from numba import njit

from ._ccsdtq_space import _locate
from ._determinant_bits import _pop, _sgn
from ._population import host


def length(layout):
    """Exact number of products including the reference split."""
    return sum(b.size*sum(comb(b.alpha, i)**2 * comb(b.beta, j)**2
                          for i in range(min(layout.order, b.alpha)+1)
                          for j in range(min(layout.order-i, b.beta)+1))
               for b in layout.blocks)


def _tables(op):
    """Undo the grouping of beta links in the CPU action."""
    data = []
    for arrays in op.tables:
        a = [host(x) for x in arrays]
        for j in (3, 5):
            if a[j].ndim > 1:
                a[j] = np.append(a[j][:, 0], np.int32(len(a[j+1])))
        data.append(tuple(a))
    return data


@njit(cache=True)
def _product(total, order, rows, width, offset, alpha, beta):
    """For each determinant D give all signed products D = X I, rank(X)<=p."""
    ra, _, _, _, _, ta, la = alpha
    rb, _, _, _, _, tb, lb = beta
    out = np.empty((4, total), dtype=np.int32)
    z = 0
    for base, ia, ib, na, nb in rows:
        for a in range(ia, ia+na):
            for b in range(ib, ib+nb):
                row = base + (a-ia)*nb + b-ib
                for p in range(ta[a], ta[a+1]):
                    ap, u = la[p, 0], la[p, 1]
                    x = abs(ap)-1
                    for q in range(tb[b], tb[b+1]):
                        bp, v = lb[q, 0], lb[q, 1]
                        y = abs(bp)-1
                        if ra[x]+rb[y] > order:
                            continue
                        assert z < total
                        out[0, z] = row
                        out[1, z] = offset[ra[x], rb[y]]+x*width[rb[y]]+y
                        out[2, z] = offset[ra[u], rb[v]]+u*width[rb[v]]+v
                        out[3, z] = 1 if (ap > 0) == (bp > 0) else -1
                        z += 1
    assert z == total
    return out


@njit(cache=True)
def _hamiltonian(rows, width, offset, alpha, beta, ab, matrices, xa, xb):
    """Assemble Hamiltonian and one-electron rows from Slater–Condon links."""
    ra, ca, va, ea, la, _, _ = alpha
    rb, cb, vb, eb, lb, _, _ = beta
    for base, ia, ib, na, nb in rows:
        if base >= matrices.shape[1]:
            break
        for a in range(ia, ia+na):
            ka = ra[a]
            for b in range(ib, ib+nb):
                kb = rb[b]
                row = base+(a-ia)*nb+b-ib
                for k in range(ca.shape[1]):
                    c = ca[a, k]
                    col = offset[ra[c], kb]+c*width[kb]+b
                    matrices[0, row, col] += va[a, k]
                for k in range(cb.shape[1]):
                    c = cb[b, k]
                    col = offset[ka, rb[c]]+a*width[rb[c]]+c
                    matrices[0, row, col] += vb[b, k]
                for j in range(eb[b], eb[b+1]):
                    q, v = lb[j, 0], lb[j, 1]
                    col = offset[ka, rb[v]]+a*width[rb[v]]+v
                    for k in range(len(xb)):
                        matrices[k+1, row, col] += np.sign(q)*xb[k, abs(q)-1]
                for i in range(ea[a], ea[a+1]):
                    p, u = la[i, 0], la[i, 1]
                    col = offset[ra[u], kb]+u*width[kb]+b
                    for k in range(len(xa)):
                        matrices[k+1, row, col] += np.sign(p)*xa[k, abs(p)-1]
                    for j in range(eb[b], eb[b+1]):
                        q, v = lb[j, 0], lb[j, 1]
                        col = offset[ra[u], rb[v]]+u*width[rb[v]]+v
                        sign = 1 if (p > 0) == (q > 0) else -1
                        matrices[0, row, col] += sign*ab[abs(p)-1, abs(q)-1]


def _fields(calc, ao):
    mo = host(calc.mf.mo_coeff)
    if mo.ndim == 2:
        mo = (mo, mo)
    matrices = []
    for coeff, active in zip(mo, calc.active_indices):
        c = coeff[:, active]
        matrices.append((c.T @ ao @ c).reshape(len(ao), -1))
    return matrices


def assemble(calc, op, ao=None, *, linear=False):
    layout = op.layout
    m, k = layout.rows, layout.size
    meta = np.array([(b.start, b.first_a, b.first_b, b.size//b.width, b.width)
                     for b in layout.blocks], dtype=np.int64)
    args = (meta, layout.width, layout.offset, *_tables(op))
    fields = ([np.empty((0, n*n)) for n in layout.nmo]
              if ao is None else _fields(calc, ao))
    h = np.zeros((1+len(fields[0]), m, k))
    _hamiltonian(*args, host(op.ab), h, *fields)
    if linear:
        return op.xp.asarray(h[:, :, :m].copy()), None
    table = _product(length(layout), layout.order, *args)
    return op.xp.asarray(h), Algebra(op, table)


class Algebra:
    """Excitation multiplication and its transposes, including the reference."""

    def __init__(self, op, table):
        self.xp = xp = op.xp
        self.op = op
        self.m, self.k = op.layout.rows, op.layout.size
        r, a, i, s = table
        self.data = tuple(xp.asarray(x) for x in (r, a, i, s))
        # Only X and I in the amplitude space enter d^2/dt_X dt_I.
        keep = i < self.m
        self.split = tuple(xp.asarray(x[keep]) for x in (r, a, i, s))
        # For rank(I)>p only the identity and the single-excitation
        # factor fit in a ket of depth p+2.
        self.tail = tuple(xp.asarray(x[~keep]) for x in (r, a, i, s))
        self.cut = int(np.searchsorted(r, self.m))

    def columns(self, c, *, short=False):
        """Column a of this matrix equals tau_a |c>."""
        n = self.m if short else self.k
        z = self.xp.zeros((n, self.m))
        r, a, i, s = self.data
        if short:
            r, a, i, s = (v[:self.cut] for v in self.data)
        z[r, a] = s*c[i]
        return z

    def pair(self, c):
        """Bilinear form <c| tau_a tau_i |0> restricted to rank <= p+2."""
        r, a, i, s = self.split
        z = self.xp.zeros((self.m, self.m))
        z[a, i] = s*c[r]
        return z

    def transformed(self, t, h):
        """Return exp(-T) H and the restriction of exp(-T) H exp(T)."""
        op = self.op
        left = self.columns(op.coefficients(-t), short=True)
        right = self.columns(op.coefficients(t))
        y = left @ h
        return y, y @ right

    def jacobian(self, bar):
        """Columns of [bar, tau] |0> for a projected operator."""
        return bar-self.columns(bar[:, 0], short=True)

    def hessian(self, t, y, bar, left):
        """<left|[[Hbar,tau_i],tau_j]|0> including ket ranks p+1 and p+2."""
        m, xp = self.m, self.xp
        z = xp.zeros(self.k)
        z[:m] = left
        w = self.pair(z) @ bar
        # First and fourth terms in the double commutator. The fourth
        # vanishes above rank p. For the first, extend <left|Hbar to
        # the two extra ket ranks without forming a k by k exponential.
        z[:m] = left @ (bar+self.columns(bar[:, 0], short=True))
        r, a, i, s = self.tail
        if len(r):
            p = left @ y
            c = t.copy()
            c[0] = 1.
            xp.add.at(z, i, p[r]*c[a]*s)
        return self.pair(z)-w-w.T

@njit(cache=True)
def _density_links(meta, h, width, offset, spin, n, bits, ptr):
    """Signed k+1 indices for the action of normal-ordered one-body operators.

    For an intermediate D of rank <= p+1 store <D|{p+ q}|k>. There is
    at most one source determinant k for each D,p,q. Its rank is at
    most p+2. Diagonal contributions count particles and holes only.
    """
    out = np.zeros((h, n, n), dtype=np.int32)
    for start, ia, ib, na, nb, ra, rb in meta:
        o, count = (ia, na) if spin == 0 else (ib, nb)
        for a in range(o, o+count):
            d = bits[a]
            for p in range(n):
                change = ((d >> p) & 1)-((bits[0] >> p) & 1)
                if change:
                    if spin == 0:
                        row = start + (a-ia)*nb
                        for j in range(nb):
                            out[row+j, p, p] = change*(row+j+1)
                    else:
                        row = start + a-ib
                        for i in range(na):
                            out[row+i*nb, p, p] = change*(row+i*nb+1)
                if not ((d >> p) & 1):
                    continue
                for q in range(n):
                    if (d >> q) & 1:
                        continue
                    x = d ^ (1 << p) ^ (1 << q)
                    sign = _sgn(d, p, q)
                    r = _pop(bits[0] & ~x)
                    k = _locate(bits, ptr, x)
                    if spin == 0:
                        base = offset[r, rb]+k*width[rb]+ib
                        row = start+(a-ia)*nb
                        for j in range(nb):
                            out[row+j, p, q] = sign*(base+j+1)
                    else:
                        base = offset[ra, r]+ia*width[r]+k
                        row = start+a-ib
                        for i in range(na):
                            out[row+i*nb, p, q] = sign*(base+i*width[r]+1)
    return out


def density_links(op, spin):
    layout = op.layout
    blocks = [b for b in layout.blocks if b.rank <= layout.order+1]
    meta = np.array([(b.start, b.first_a, b.first_b, b.size//b.width, b.width,
                      b.alpha, b.beta) for b in blocks], dtype=np.int64)
    return _density_links(meta, blocks[-1].stop, layout.width, layout.offset,
                          spin, layout.nmo[spin], op.strings[spin], layout.ptr[spin])
