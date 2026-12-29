"""Spin-conserving actions and exact diagonals without stored EOM links."""
import numpy as np

from ._local_eom_ri_action import _ranges
from ._local_eom_ri_factors import contract
from ._local_ueom_ri_action import ea_labels, ip_labels, links
from ._local_ueom_ri_residual import _packed, _parts
from ._local_ueom_space import _spin, _unpack


def _ip_diagonal(h, space):
    s = _spin(space.spin)
    n = space.nocc[s]
    diag = np.empty(space.size)
    diag[:n] = np.diag(-h.u[s] @ h.fo[s].T @ h.u[s].T)
    labels = ip_labels(space)
    mixed = [[h.link(t, t, j)[j].copy() for j in range(space.nocc[t])] for t in (0, 1)]
    exchange = [h.link(s, 1-s, i, exchange=True)[i].copy() for i in range(n)]
    for p, q, sl in _ranges(space):
        t, i, j = labels[p]
        m = h.fv[t]+mixed[t][j]+(mixed[s][i] if s == t else exchange[i])
        w = h.z[s][:, i, i] @ h.z[t][:, j, j] - h.fo[s][i, i] - h.fo[t][j, j]
        if s == t:
            w -= h.z[s][:, i, j] @ h.z[s][:, j, i]
        d, g = h.d(s, t)[i, j], h.g(s, t)[i, j]
        w += (.5 if s == t else 1.)*np.sum(d*g)
        diag[n:][sl] = (np.sum(q*(m @ q), axis=0)+w*np.sum(q*q, axis=0)
                        - np.sum((d @ q)*(g @ q), axis=0))
    return diag


def _ea_diagonal(h, space, tile):
    s = _spin(space.spin)
    v = space.nvir[s]
    diag = np.empty(space.size)
    diag[:v] = h.fv[s].diagonal()
    labels = ea_labels(space)
    for p, frame, sl in _ranges(space):
        t, j = labels[p]
        a, b = frame[0], frame[-1]
        direct, second, fo = links(h, s, t, j)
        sa, sb = a.T @ a, b.T @ b
        m, w = b.T @ direct[t][j] @ b, a.T @ second[j] @ a-fo[j]*sa
        y = np.outer(sa.diagonal(), m.diagonal()) + np.outer(w.diagonal(), sb.diagonal())
        if s == t:
            y -= sa*m.T+w*sb.T
        for start in range(0, len(h.c[s]), tile):
            panel = slice(start, start+tile)
            c = a.T @ h.c[s][panel] @ a
            e = c if s == t else b.T @ h.c[t][panel] @ b
            y += c.diagonal(axis1=1, axis2=2).T @ e.diagonal(axis1=1, axis2=2)
            if s == t:
                y -= contract('Pab,Pba->ab', c, c)
        for k in range(space.nocc[s]):
            d = a.T @ h.d(s, t)[k] @ b
            g = a.T @ h.g(s, t)[k] @ b
            product = d*g
            y += np.sum(product[:k] if s == t else product, axis=0)
            y -= product[j]
        diag[v:][sl] = _packed(space, p, y[None])[0]
    return diag


def _ip_singles(h, space, a, b, left, tile):
    s = _spin(space.spin)
    first = -(a @ h.u[s]) @ (h.fo[s].T if left else h.fo[s]) @ h.u[s].T
    tmp = np.zeros((len(a), space.nvir[s]))
    labels = ip_labels(space)
    for p, q, sl in _ranges(space):
        t, i, j = labels[p]
        x = b[:, sl]
        if left:
            first += x @ h.ip21(s, t, i, j, tile, q=q)
            tmp += (x @ q.T) @ h.d(s, t)[i, j].T
        else:
            first += x @ (h.ip12(s, t, i, j) @ q).T
            tmp += (x @ q.T) @ h.g(s, t)[i, j].T
    return first, tmp


def _ea21_transpose(h, s, t, j, x):
    """Left EA singles from one rectangular or unfolded antisymmetric block."""
    ov, c, e = h.ov[s], h.c[s], h.c[t]
    d = h.d(s, t)
    y = contract('Pae,rPa->re', c, contract('Pb,rab->rPa', h.j[t][:, j], x))
    z = contract('Pme,Pn->mne', ov, h.z[t][:, :, j])
    u = contract('mne,rmn->re', z, contract('mnab,rab->rmn', d, x))
    row = d[:, j]
    u -= contract('mab,rab->rm', row, x) @ h.f[s]
    for k, mat in enumerate(row):
        leg = contract('Paf,raf->rP', c, x @ mat.T)
        leg += contract('Pbf,rbf->rP', e, x.swapaxes(1, 2) @ mat)
        u -= leg @ ov[:, k]
    # The first term already contains the two exchanged particle orders.
    return y+(.5 if s == t else 1.)*u


def _ea_singles(h, space, a, b, left, tile):
    s = _spin(space.spin)
    first = a @ (h.fv[s] if left else h.fv[s].T)
    tmp = np.zeros((len(a), space.nocc[s]))
    labels = ea_labels(space)
    for p, frame, sl in _ranges(space):
        t, j = labels[p]
        q, r = frame[0], frame[-1]
        z = b[:, sl]
        local = (_unpack(z, q.shape[1]) if s == t
                 else z.reshape(len(z), q.shape[1], r.shape[1]))
        x = q @ local @ r.T
        if left:
            first += _ea21_transpose(h, s, t, j, x)
        else:
            first += x @ h.f[t][j]+contract('Pac,rPc->ra', h.c[s],
                                             contract('Pd,rcd->rPc', h.ov[t][:, j], x))
        factor = h.d(s, t) if left else h.g(s, t)
        tmp += (.5 if s == t else 1.)*contract('kab,rab->rk', factor[:, j], x)
    return first, tmp


class Direct:
    """Only the preconditioner survives between applications of the operator."""
    def __init__(self, h, space, xp, tile):
        if xp is not np:
            raise ValueError('direct panels require the CPU backend')
        self.ns, self.tile = space._offset[0], tile
        if space.sector == 'IP':
            self.singles = _ip_singles
            self.diagonal = _ip_diagonal(h, space)
        else:
            self.singles = _ea_singles
            self.diagonal = _ea_diagonal(h, space, tile)
        self.nbytes = self.diagonal.nbytes

    def apply(self, h, space, rows, left):
        first, stream = _parts(h, self, space, rows, np.zeros(len(rows)), left)
        out = np.empty_like(rows)
        out[:, :self.ns] = first
        for p, y in enumerate(stream):
            start, end = space._offset[p:p+2]
            if start == end:
                continue
            q = space.blocks[p]
            if space.sector == 'IP':
                out[:, start:end] = y @ q
            else:
                out[:, start:end] = _packed(space, p, q[0].T @ y @ q[-1])
        return out
