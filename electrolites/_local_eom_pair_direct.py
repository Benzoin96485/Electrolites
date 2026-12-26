"""CPU RI actions without preprojected links or a stored doubles ladder."""
import numpy as np

from ._local_eom_ri_action import _ranges, coupling
from ._local_eom_ri_factors import contract
from ._local_eom_ri_residual import _parts


def _ip_diagonal(h, space):
    n, v = h.t.shape
    diag = np.empty(space.size)
    diag[:n] = np.diag(-h.u @ h.lo.T @ h.u.T)
    wa, wb = np.empty((2, n, v, v))
    # Only the diagonal mixed links can have equal source and target.
    for j in range(n):
        _, _, a, b = h.column(j)
        wa[j], wb[j] = a[j], b[j]
    for p, q, sl in _ranges(space):
        i, j = divmod(p, n)
        m = h.lv+2*wa[j]-wb[j]-wb[i]
        if i == j:
            m -= wa[j]
        w = (h.z[:, i, i] @ h.z[:, j, j]+np.sum(h.g[i, j]*h.d[i, j])
             - h.lo[i, i]-h.lo[j, j])
        diag[n:][sl] = (np.sum(q*(m @ q), axis=0)+w*np.sum(q*q, axis=0)
                        - np.sum((h.d[i, j] @ q)*(h.j[i, j] @ q), axis=0))
    return diag


def _ea_diagonal(h, space):
    n, v = h.t.shape
    diag = np.empty(space.size)
    diag[:v] = h.lv.diagonal()
    for j, q, sl in _ranges(space):
        _, _, wa, wb = h.column(j)
        m, w, p = (q.T @ z @ q for z in coupling(h, j, j, wa, wb))
        s = q.T @ q
        a = np.einsum('Pck,ck->Pk', h.c @ q, q)
        y = (a.T @ a + np.outer(s.diagonal(), m.diagonal())
             - np.outer(w.diagonal(), s.diagonal()) - s*p.T)
        for k in range(n):
            d = q.T @ h.d[k] @ q
            g = q.T @ h.g[k] @ q
            y += np.sum(d*g, axis=0)
            y -= d[j]*(2*g[j]-g[j].T)
        diag[v:][sl] = y.ravel()
    return diag


def _ip_singles(h, singles, blocks, left):
    n, v = h.t.shape
    tmp = np.zeros((len(singles), v))
    first = -(singles @ h.u) @ (h.lo.T if left else h.lo)
    for p, q, x in blocks:
        i, j = divmod(p, n)
        z = x @ q.T
        if left:
            first -= z @ h.y[:, :, i, j].T
            tmp += z @ h.d[i, j].T
        else:
            f = h.e[j, i]-2*h.e[i, j]
            f[i] += 2*h.f[j]
            f[j] -= h.f[i]
            first += z @ f.T
            tmp += z @ h.j[i, j].T
    return first @ h.u.T, tmp


def _ea21_transpose(h, j, x, *, column=None):
    """Contract <2p1h|J|1p> with a left vector before the last free particle."""
    t, ov, d = h.t, h.ov, h.d
    a, b, _, _ = h.column(j) if column is None else column
    y = -contract('lac,ral->rc', b, x @ t.T)-contract('kbc,rkb->rc', a, t @ x)
    h0 = contract('Pkc,Pl->klc', ov, h.oo[:, :, j])
    g = contract('Pkc,Pl->klc', ov, h.x[:, :, j])
    y += contract('klc,rkl->rc', h0+g, contract('klab,rab->rkl', d, x))
    y += contract('klc,rkl->rc', h0, t @ x @ t.T)
    d1, d2 = d[:, j], d[j]
    y -= contract('kab,rab->rk', d1, x) @ h.f
    z = ov[:, j]+contract('Pld,ldb->Pb', ov, 2*d1-d2)
    for c, leg in ((h.vv, z), (h.c, h.c @ t[j])):
        y += contract('Pac,rPa->rc', c, contract('Pb,rab->rPa', leg, x))
    for k in range(len(t)):
        pair = x @ d1[k].T + x.swapaxes(1, 2) @ d2[k].T
        y -= contract('Pad,rad->rP', h.vv, pair) @ ov[:, k]
    return y


def _ea_singles(h, singles, blocks, left):
    tmp = np.zeros((len(singles), len(h.t)))
    first = singles @ (h.lv if left else h.lv.T)
    for j, q, x in blocks:
        z = q @ x.reshape(len(x), q.shape[1], q.shape[1]) @ q.T
        if left:
            first += _ea21_transpose(h, j, z)
            tmp += contract('kab,rab->rk', h.d[:, j], z)
        else:
            w = 2*z-z.swapaxes(1, 2)
            first += w @ h.f[j]+contract('Pac,rPc->ra', h.c,
                                          contract('Pd,rcd->rPc', h.ov[:, j], w))
            tmp += contract('kab,rab->rk', h.j[:, j], z)
    return first, tmp


class Direct:
    """Keep the diagonal only. Reuse the streamed residual equations."""

    def __init__(self, h, space, xp, tile):
        if xp is not np:
            raise ValueError('direct panels require the CPU backend')
        self.ns, self.tile = space._offset[0], tile
        if space.sector == 'IP':
            self.singles = _ip_singles
            self.diagonal = _ip_diagonal(h, space)
        else:
            self.singles = _ea_singles
            self.diagonal = _ea_diagonal(h, space)
        self.nbytes = self.diagonal.nbytes

    def apply(self, h, space, rows, left):
        first, stream = _parts(h, self, space, rows, np.zeros(len(rows)), left)
        out = np.empty_like(rows)
        out[:, :self.ns] = first
        offset, frames = space._offset, space.blocks
        for j, (y, _) in enumerate(stream):
            if space.sector == 'IP':
                for i in range(self.ns):
                    p = i*self.ns+j
                    out[:, offset[p]:offset[p+1]] = y[:, i] @ frames[p]
            else:
                q = frames[j]
                out[:, offset[j]:offset[j+1]] = (q.T @ y @ q).reshape(len(rows), -1)
        return out
