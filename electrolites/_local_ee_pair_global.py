"""Global one-body and response intermediates of the RHF pair EE action."""
import numpy as np

from ._local_eom_pair_direct import _ea21_transpose
from ._local_eom_ri_factors import contract as ein
from ._local_eom_ri_residual import _mixed


def bare(h, x, spin, left):
    y = _mixed(h, x, left, spin, -1, getattr(h, 'xp', np))
    y += x @ (h.lv if left else h.lv.T)-(h.lo if left else h.lo.T) @ x
    return y


def _from_single(h, x, spin):
    """Single excitations to the virtual and occupied response matrices."""
    op = h.xp.einsum if hasattr(h, 'xp') else ein
    u = spin*op('Pac,rP->rac', h.c, op('Pld,rld->rP', h.ov, x))
    for start in range(0, len(h.ov), h.tile):
        sl = slice(start, start+h.tile)
        u -= op('rPal,Plc->rac', op('Pad,rld->rPal', h.c[sl], x), h.ov[sl])
    w = op('klid,rld->rki', spin*h.e-h.e.swapaxes(0, 1), x)
    return u, w


def _to_single(h, u, w, spin):
    op = h.xp.einsum if hasattr(h, 'xp') else ein
    y = spin*op('Pld,rP->rld', h.ov, op('Pac,rac->rP', h.c, u))
    for start in range(0, len(h.ov), h.tile):
        sl = slice(start, start+h.tile)
        y -= op('rPal,Pad->rld', op('Plc,rac->rPal', h.ov[sl], u), h.c[sl])
    y += op('klid,rki->rld', spin*h.e-h.e.swapaxes(0, 1), w)
    return y


def _theta_links(h, i, j, q):
    f = -h.e[i, j] @ q
    f[i] += h.f[j] @ q
    return f, h.c @ q, h.ov[:, j] @ q, h.g[:, j] @ q


def from_theta(h, x, theta, blocks, spin):
    """Accumulate singles and both response matrices from reduced doubles."""
    y = bare(h, x, spin, False)
    u, w = _from_single(h, x, spin)
    for (i, j), q in blocks.items():
        z = theta[i, j]
        f, c, b, g = _theta_links(h, i, j, q)
        y += f @ z.swapaxes(1, 2) @ q.T
        y[:, i] += ein('Pac,rPc->ra', c, ein('Pd,rcd->rPc', b, z))
        u -= q @ z @ g[i].T
        w[:, :, i] += ein('ncd,rcd->rn', q.T @ g, z)
    return y, u, w


def to_theta(h, i, j, q, x, u, w):
    f, c, b, g = _theta_links(h, i, j, q)
    z = q.T @ x.swapaxes(1, 2) @ f
    z += ein('rPc,Pd->rcd', ein('Pac,ra->rPc', c, x[:, i]), b)
    z -= q.T @ u @ g[i]
    z += ein('rn,ncd->rcd', w[:, :, i], q.T @ g)
    return z


def gamma(h, i, j, q, x, u, w, column):
    """Terms common to the opposite- and same-spin pairs."""
    d = h.d[:, j] @ q
    z = q.T @ u @ d[i]
    z -= ein('rm,mab->rab', w[:, :, i], q.T @ d)
    z -= (x @ q).swapaxes(1, 2) @ (h.y[:, :, i, j] @ q)
    a, b = column[:2]
    z += q.T @ h.ea21(j, a, b, m=x[:, i].T).transpose(2, 0, 1) @ q
    return z


def gamma_adjoint(h, x, a, d, blocks, spin):
    """Accumulate adjoints of singles and the two response matrices."""
    n, v = h.t.shape
    y = bare(h, x, spin, True)
    u, w = np.zeros((len(x), v, v)), np.zeros((len(x), n, n))
    for (i, j), q in blocks.items():
        z = a[i, j]+d[i, j] if d else a[i, j]
        t = h.d[:, j] @ q
        u += q @ z @ t[i].T
        w[:, :, i] -= ein('mab,rab->rm', q.T @ t, z)
        y -= (h.y[:, :, i, j] @ q) @ z.swapaxes(1, 2) @ q.T
        y[:, i] += _ea21_transpose(h, j, q @ z @ q.T)
    return y+_to_single(h, u, w, spin), u, w
