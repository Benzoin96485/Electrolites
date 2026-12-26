"""One-body responses of the spin-conserving UCCSD commutator."""
import numpy as np

from ._local_eom_ri_factors import contract as ein
from ._local_uee_pair_space import SPINS
from ._local_ueom_pair_direct import _ea21_transpose


def _weights(key):
    return .5 if key[0] == key[1] else 1.


def _bare(h, x, tile, left):
    """Neutral singles-to-singles links in the occupied LMO bases."""
    out = []
    for s in SPINS:
        fo, fv = h.fo[s], h.fv[s]
        y = x[s] @ (fv if left else fv.T)-(fo if left else fo.T) @ x[s]
        for t in SPINS:
            y += h.direct_strip(t, s, x[t], left, tile)
        out.append(y)
    return out


def _from_singles(h, x, tile, ein=ein):
    rho = sum(ein('Pia,ria->rP', b, a) for a, b in zip(x, h.ov))
    u, w = [], []
    for c, z, ov, a in zip(h.c, h.z, h.ov, x):
        b, d = (ein('Pij,rP->rij', mat, rho) for mat in (c, z))
        for first in range(0, len(ov), tile):
            sl = slice(first, first+tile)
            b -= ein('rPam,Pme->rae', ein('Paf,rmf->rPam', c[sl], a), ov[sl])
            d -= ein('rPmn,Pni->rmi', ein('Pme,rne->rPmn', ov[sl], a), z[sl])
        u.append(b)
        w.append(d)
    return u, w


def _to_singles(h, u, w, tile, ein=ein):
    rho = sum(ein('Pij,rij->rP', a, b) for a, b in zip((*h.c, *h.z), (*u, *w)))
    out = []
    for c, z, ov, b, d in zip(h.c, h.z, h.ov, u, w):
        y = ein('Pia,rP->ria', ov, rho)
        for first in range(0, len(ov), tile):
            sl = slice(first, first+tile)
            y -= ein('Paf,rPam->rmf', c[sl], ein('rae,Pme->rPam', b, ov[sl]))
            y -= ein('Pme,rPmn->rne', ov[sl], ein('rmi,Pni->rPmn', d, z[sl]))
        out.append(y)
    return out


def _doubles_to_singles(h, key, y, x):
    """Accumulate Fov, Wooov and Wvovv from an ordered source pair."""
    s, t, i, j = key
    z = ein('rab,Pb->rPa', x, h.ov[t][:, j])
    y[s][:, i] += x @ h.f[t][j]+ein('Pac,rPc->ra', h.c[s], z)
    y[s] -= ein('Pk,rPa->rka', h.z[s][:, i], z)


def _singles_to_doubles(h, key, q, r, x, tile):
    """EA and IP 21 blocks contracted with singles before pair projection."""
    s, t, i, j = key
    ip = h.ip21(s, t, i, j, tile, q=r) @ h.u[s]
    ea = h.ea21(s, t, j, m=x[s][:, i].T)
    return q.T @ (ea.transpose(2, 0, 1) @ r-x[s].swapaxes(1, 2) @ ip.T)


def _adjoint_21(h, key, y, x, tile):
    s, t, i, j = key
    ip = h.ip21(s, t, i, j, tile, q=np.eye(x.shape[2])) @ h.u[s]
    y[s] -= _weights(key)*(ip.T @ x.swapaxes(1, 2))
    y[s][:, i] += _ea21_transpose(h, s, t, j, x)


def _adjoint_12(h, key, q, r, x):
    s, t, i, j = key
    b = h.ov[t][:, j] @ r
    a = ein('Pac,ra->rPc', h.c[s], x[s][:, i])
    a -= ein('Pk,rka->rPa', h.z[s][:, i], x[s])
    z = ein('rPc,Pd->rcd', a @ q, b)
    z += (x[s][:, i] @ q)[:, :, None]*(h.f[t][j] @ r)
    return z/_weights(key)


def start(h, blocks, x, a, left, tile):
    """Reduce the input to two small response matrices per spin."""
    out = _bare(h, x, tile, left)
    if left:
        u = [np.zeros((len(z), z.shape[2], z.shape[2])) for z in x]
        w = [np.zeros((len(z), z.shape[1], z.shape[1])) for z in x]
    else:
        u, w = _from_singles(h, x, tile)
    for key, (q, r) in blocks.items():
        s, t, i, j = key
        z = q @ a[key] @ r.T
        if left:
            _adjoint_21(h, key, out, z, tile)
            v, scale = h.d(s, t)[:, j], _weights(key)
        else:
            _doubles_to_singles(h, key, out, z)
            v, scale = h.g(s, t)[:, j], -_weights(key)
        u[s] += scale*(z @ v[i].T)
        w[s][:, :, i] -= scale*ein('mab,rab->rm', v, z)
    if left:
        for y, delta in zip(out, _to_singles(h, u, w, tile)):
            y += delta
    return out, (x, a, u, w)


def finish(h, key, q, r, args, left, tile):
    """Project responses and singles into one ordered target block."""
    s, t, i, j = key
    x, _, u, w = args
    if left:
        y = _adjoint_12(h, key, q, r, x)
        v, scale = h.g(s, t)[:, j], -1
    else:
        y = _singles_to_doubles(h, key, q, r, x, tile)
        v, scale = h.d(s, t)[:, j], 1
    vr = v @ r
    y += scale*(q.T @ u[s] @ vr[i]-ein('rm,mab->rab', w[s][:, :, i], q.T @ vr))
    return y
