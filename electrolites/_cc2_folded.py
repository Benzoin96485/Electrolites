"""Spin-conserving CC2 Schur complement in independent singles and doubles.

Small and medium systems can reuse the two rectangular off-diagonal
blocks. D is diagonal. No doubles-doubles matrix is formed.
"""
import numpy as np

from ._population import host
from .cc_triples import _ein


def estimate(no, nv, lengths):
    """Conservative peak bytes in addition to the response intermediates."""
    (oa, va), (ob, vb) = lengths
    s = oa*va + ob*vb
    d = (oa*(oa-1)*va*(va-1) + ob*(ob-1)*vb*(vb-1))//4 + oa*ob*va*vb
    size = 8.*(7*s*d + 32*s*s + 64*d + 2*no*nv*(no*no+nv*nv))
    return size, s, d


def _indices(cc, spin):
    xp, no, nv = cc.xp, cc.no, cc.nv
    spin = host(spin)
    i, j = np.triu_indices(no, 1)
    a, b = np.triu_indices(nv, 1)
    x, y = np.where((spin[i]+spin[j])[:, None] == (spin[no+a]+spin[no+b])[None])
    return (tuple(map(xp.asarray, np.where(spin[:no, None] == spin[None, no:]))),
            tuple(map(xp.asarray, (i[x], j[x], a[y], b[y]))))


def _block(cc, singles):
    """J11 restricted to the same-spin singles."""
    i, a = singles
    n, b = cc.no, cc.b
    v, o = b[n:, n:], b[:n, :n]
    x = _ein('acP,kiP->iakc', v, o)
    e = (i[:, None], a[:, None], i, a)
    j = (i[:, None], i, a[:, None], a)
    r = ((i[:, None] == i)*cc.fvv[a[:, None], a] -
         (a[:, None] == a)*cc.foo[i, i[:, None]])
    return r + cc.vo[i, a] @ cc.u[i, a].T - x[e] + cc.t2[j] @ cc.bare[j]


def _off_diagonal(cc, singles, doubles, transpose):
    """Build J21 or J12^T by antisymmetrizing a single (ia,jb) term."""
    xp, n, b = cc.xp, cc.no, cc.b
    if transpose:
        # A_ia -> A_ic b_ca u_jb - A_ka b_ik u_jb + A_ia h_jb
        v, o, w = b[n:, n:].swapaxes(0, 1), b[:n, :n].swapaxes(0, 1), cc.u
    else:
        # X_ia -> X_ic b_ac vo_jb - X_ka b_ki vo_jb
        v, o, w = b[n:, n:], b[:n, :n], cc.vo
    vvv = _ein('acP,jbP->ajbc', v, w)
    ooo = _ein('kiP,jbP->ijbk', o, w)
    count = len(doubles[0])
    out = xp.empty((count, len(singles[0])))
    width = max(1, (1 << 22)//(n*cc.nv))
    for start in range(0, count, width):
        i, j, a, b = (x[start:start+width] for x in doubles)
        rows = xp.arange(len(i))
        u = xp.zeros((len(i), n, cc.nv))
        for sign, k, j2, c, d in ((1, i, j, a, b), (-1, j, i, a, b),
                                  (-1, i, j, b, a), (1, j, i, b, a)):
            u[rows, k, :] += sign*vvv[c, j2, d]
            u[rows, :, c] -= sign*ooo[k, j2, d]
            if transpose:
                u[rows, k, c] += sign*cc.h[j2, n+d]
        out[start:start+len(i)] = u[:, singles[0], singles[1]]
    return out


class Folded:
    """Fold the diagonal doubles block into singles for a set of shifts."""

    def __init__(self, cc, spin):
        self.cc = cc
        self.s, self.d = _indices(cc, spin)
        self.a = _block(cc, self.s)
        self.gap = cc.d2[self.d]
        self.b = _off_diagonal(cc, self.s, self.d, True).T
        self.c = _off_diagonal(cc, self.s, self.d, False)

    def _unpack(self, s, d):
        cc = self.cc
        u = cc.xp.zeros_like(cc.t1, dtype=s.dtype)
        v = cc.xp.zeros_like(cc.t2, dtype=s.dtype)
        u[self.s], v[self.d] = s, d
        v = v - v.swapaxes(0, 1)
        return u, v - v.swapaxes(2, 3)

    def _solve(self, shifts, s, d, transpose, tol):
        xp = self.cc.xp
        a, b, c = (self.a.T, self.c.T, self.b.T) if transpose else (self.a, self.b, self.c)
        n = len(a)
        norm = xp.sqrt((s*s).sum(axis=0)+4*(d*d).sum(axis=0))
        norm = xp.where(norm > 1.e-13, norm, 1.)
        results, worst = {}, 0.
        for w in shifts:
            z = w if w.imag else w.real
            g = self.gap-z
            # A pole of the isolated doubles resolvent need not be a
            # pole of the coupled equations. Keep such rows explicitly.
            keep = abs(g) < 1.e-5
            m = int(xp.count_nonzero(keep))
            if m > n:
                # More exact degeneracies than couplings leave a null space.
                # Use the full iterative response for a consistent source.
                return None
            inv = xp.where(keep, 0., 1./xp.where(keep, 1., g))
            matrix = xp.empty((n+m, n+m), dtype=g.dtype)
            rhs = xp.empty((n+m, s.shape[1]), dtype=g.dtype)
            matrix[:n, :n] = a-z*xp.eye(n)-b @ (inv[:, None]*c)
            rhs[:n] = b @ (inv[:, None]*d)-s
            if m:
                matrix[:n, n:] = b[:, keep]
                matrix[n:, :n] = c[keep]
                matrix[n:, n:] = xp.diag(g[keep])
                rhs[n:] = -d[keep]
            sol = xp.linalg.solve(matrix, rhs)
            x = sol[:n]
            y = -inv[:, None]*(d+c @ x)
            if m:
                y[keep] = sol[n:]
            r = a @ x-z*x+b @ y+s
            t = c @ x+g[:, None]*y+d
            error = float((xp.sqrt((abs(r)**2).sum(axis=0)+4*(abs(t)**2).sum(axis=0))/norm).max())
            if not error <= tol:
                raise RuntimeError(f'CC2 folded response residual {error:.3g} exceeds {tol:.3g}')
            worst = max(worst, error)
            results[w] = [self._unpack(p, q) for p, q in zip(x.T, y.T)]
        return results, worst

    def solve(self, sources, shifts, transpose, tol):
        xp = self.cc.xp
        s = xp.stack([x[self.s] for x, _ in sources], axis=1)
        d = xp.stack([y[self.d] for _, y in sources], axis=1)
        return self._solve(shifts, s, d, transpose, tol)
