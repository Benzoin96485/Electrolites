"""Matrix-free neutral action for RHF pair STEOM and IH-FSMR.

All terms are evaluated in the occupied frame of the DLPNO reference.
One normalized SIP or SEA operator is unpacked at a time. See
docs/M3_LOCAL_STEOM_PAIR.md for the three active contractions.
"""
import numpy as np

from ._local_eom_ri_factors import contract as ein
from ._local_eom_ri_residual import _mixed


def _ip_link(h, s, spin):
    """SIP doubles with a spectator particle. Return K[i,a,d] and fh[d]."""
    ss = 2*s-s.swapaxes(0, 1)
    sx = s-spin*s.swapaxes(0, 1)
    hole = ein('ld,ild->i', h.f, ss)-ein('klid,kld->i', h.e, ss)
    ks = -ein('ld,ila->iad', h.f, sx)+ein('klid,kla->iad', h.e, sx)
    ks += hole[:, None, None]*np.eye(s.shape[2])
    ks += ein('Pad,Pi->iad', h.c, ein('Plc,ilc->Pi', h.ov, ss))
    for start in range(0, len(h.ov), h.tile):
        sl = slice(start, start+h.tile)
        for i in range(len(s)):
            ks[i] -= ein('Pac,Pcd->ad', h.c[sl], sx[i].T @ h.ov[sl])
    fh = sum(ein('lcd,ld->c', h.g[k], ss[k]) for k in range(len(s)))
    return ks, fh


def _ea_link(h, t, spin):
    """SEA with a spectator hole and mixed SIP-SEA links for this particle."""
    tt = 2*t-t.swapaxes(1, 2)
    tx = t-spin*t.swapaxes(1, 2)
    part = ein('ld,lad->a', h.f, tt)
    part += ein('Pac,Pc->a', h.c, ein('Pld,lcd->Pc', h.ov, tt))
    kt = -tx @ h.f.T
    kt += ein('klid,kad->ial', h.e, tx)-ein('lkid,kad->ial', h.e, tt)
    kt += np.eye(len(t))[:, None, :]*part[None, :, None]
    for start in range(0, len(h.ov), h.tile):
        sl = slice(start, start+h.tile)
        for i in range(len(t)):
            kt[i] -= ein('Pac,Plc->al', h.c[sl], h.ov[sl] @ tx[i].T)
    fp = np.empty(len(t))
    x = np.empty((len(t),)*3)
    z1, z2, z3 = (np.empty_like(t) for _ in range(3))
    a2 = spin*t.swapaxes(1, 2)-t
    for k in range(len(t)):
        g = h.g[k]
        fp[k] = ein('lcd,lcd->', g, tt)
        x[k] = -ein('lcd,icd->li', g, tt) if spin else ein('lcd,idc->li', g, t)
        z1[k] = ein('ldc,lac->da', g, tt)
        z2[k] = ein('lcd,lac->da', g, tt)
        z3[k] = ein('lcd,lac->da', g, a2)
    return kt, (tx, fp, x, z1, z2, z3)


def _cross(s, spin, fh, factors):
    tx, fp, x, z1, z2, z3 = factors
    st = s.swapaxes(0, 1)
    y = -ein('l,ila->ia', fp, s-spin*st)-ein('d,iad->ia', fh, tx)
    y += ein('kli,kla->ia', x, s)+ein('ikd,kda->ia', 2*s-st, z1)
    y -= ein('ikd,kda->ia', s, z2)+ein('ikd,kda->ia', st, z3)
    return y


class Action:
    """Jacobian and transpose for one spin block of the neutral problem."""

    def __init__(self, h, qo, qv, ds, dt, s, t, triplet=False, cache=False, device=None):
        self.h, self.qo, self.qv = h, qo, qv
        self.o, self.v = qo+ds, qv+dt
        self.s, self.t = s, t
        self.spin = 0 if triplet else 2
        self._factors = h if device is None else device
        self.xp = xp = np if device is None else device.xp
        self._active = tuple(xp.asarray(z) for z in (qo, qv, self.o, self.v))
        self._cache = tuple((m, e, xp.asarray(w)) for m, e, w in self._links()) if cache else None

    @property
    def cache_bytes(self):
        return sum(a.nbytes for _, _, a in self._cache or ())

    def _links(self):
        # None identifies the spectator sector. Keep only one link unless
        # the caller explicitly requests caching across Davidson iterations.
        fh = []
        for m in range(self.qo.shape[1]):
            ks, f = _ip_link(self.h, self.s(m), self.spin)
            fh.append(f)
            yield m, None, ks
        for e in range(self.qv.shape[1]):
            kt, factors = _ea_link(self.h, self.t(e), self.spin)
            yield None, e, kt
            for m, f in enumerate(fh):
                yield m, e, _cross(self.s(m), self.spin, f, factors)

    def apply(self, rows, left=False, ih=False):
        xp, h = self.xp, self._factors
        qo, qv, o, v = self._active
        contract = ein if xp is np else xp.einsum
        x = h.u.T @ xp.asarray(rows)
        y = _mixed(h, x, left, self.spin, -1, xp)
        y += x @ (h.lv if left else h.lv.T)-(h.lo if left else h.lo.T) @ x
        if left:
            b = xp.empty((len(x), qo.shape[1], qv.shape[1]))
            d = xp.empty((len(x), qo.shape[1], len(qv)))
            f = xp.empty((len(x), len(qo), qv.shape[1]))
        else:
            d, f = qo.T @ x, x @ qv
            b = d @ qv
            if ih:
                d, f = b @ v.T, o @ b
        for m, e, w in self._cache or self._links():
            w = xp.asarray(w)
            if e is None:
                if left:
                    d[:, m] = contract('ria,iad->rd', x, w)
                else:
                    y += contract('iad,rd->ria', w, d[:, m])
            elif m is None:
                if left:
                    f[:, :, e] = contract('ria,ial->rl', x, w)
                else:
                    y += contract('ial,rl->ria', w, f[:, :, e])
            elif left:
                b[:, m, e] = contract('ria,ia->r', x, w)
            else:
                y += b[:, m, e, None, None]*w
        if left:
            if ih:
                b += d @ v+o.T @ f
            else:
                y += qo @ d+f @ qv.T
            y += qo @ b @ qv.T
        result = h.u @ y
        return result if xp is np else result.get()
