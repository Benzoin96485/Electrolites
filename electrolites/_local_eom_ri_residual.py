"""Stream full RI IP/EA residuals one occupied label at a time."""
import numpy as np

from ._local_eom_panels import Panels
from ._local_eom_ri_action import _ranges, coupling, ladder
from ._local_eom_ri_factors import contract
from ._local_eom_space import LocalSpace, _extend


def _mixed(h, x, left, a, b, xp=np):
    """Cross the free occupied index in the mixed IP links.

    Contract (a Wovvo + b Wovov) with a batch of o-by-v slices. Each
    factor acts directly on x. Neither mixed four-index block is stored.
    """
    g, d, t, e = h.g, h.d, h.t, h.e
    ein = contract if xp is np else xp.einsum
    y = xp.zeros_like(x)
    if a:
        if isinstance(g, Panels):
            z = h.ip_correlation(x, left, False)
        elif left:
            z = ein('kica,ria->rkc', g, x)
            z += ein('kmcd,rmd->rkc', h.j, ein('imad,ria->rmd', d, x))
            z -= ein('kmcd,rmd->rkc', g, ein('miad,ria->rmd', d, x))
        else:
            z = ein('kica,rkc->ria', g, x)
            z += ein('imad,rmd->ria', d, ein('kmcd,rkc->rmd', h.j, x))
            z -= ein('miad,rmd->ria', d, ein('kmcd,rkc->rmd', g, x))
        if left:
            z -= ein('mkic,rmi->rkc', e, ein('ma,ria->rmi', t, x))
            z += ein('Pkc,rP->rkc', h.ov, ein('Pia,ria->rP', t @ h.vv, x))
        else:
            z -= ein('ma,rmi->ria', t, ein('mkic,rkc->rmi', e, x))
            z += ein('Pia,rP->ria', t @ h.vv, ein('Pkc,rkc->rP', h.ov, x))
        y += a*z
    if b:
        if isinstance(g, Panels):
            z = -h.ip_correlation(x, left, True)
        elif left:
            z = -ein('kmcd,rmc->rkd', g, ein('imcb,rib->rmc', d, x))
        else:
            z = -ein('imcb,rmc->rib', d, ein('kmcd,rkd->rmc', g, x))
        step = getattr(h, 'tile', len(h.z))
        for start in range(0, len(h.z), step):
            sl = slice(start, start+step)
            if left:
                z += ein('rPkb,Pbd->rkd', ein('Pki,rib->rPkb', h.z[sl], x), h.vv[sl])
            else:
                z += ein('rPid,Pbd->rib', ein('Pki,rkd->rPid', h.z[sl], x), h.vv[sl])
        if left:
            z -= ein('kmid,rmi->rkd', e, ein('mb,rib->rmi', t, x))
        else:
            z -= ein('mb,rmi->rib', t, ein('kmid,rkd->rmi', e, x))
        y += b*z
    return y


def _ip(h, blocks, s, tmp, energy, left, reverse):
    """Yield (i,j) for fixed j, optionally also (j,i) for domain enlargement."""
    n, v = h.t.shape
    s = s @ h.u
    lo = h.lo.T if left else h.lo
    lv = h.lv if left else h.lv.T
    for j in range(n):
        if left:
            wa, wb = h.row(j)
            w = (contract('Pik,Pl->ikl', h.z, h.z[:, j])
                 + contract('icd,klcd->ikl', h.g[:, j], h.d))
        else:
            _, _, wa, wb = h.column(j)
            w = (contract('Pki,Pl->ikl', h.z, h.z[:, :, j])
                 + contract('klcd,icd->ikl', h.g, h.d[:, j]))
        m = 2*wa-wb
        for i in range(n):
            w[i, :, j] -= lo[:, i]
            w[i, i, :] -= lo[:, j]

        def single_and_global(swap):
            a, b = (j, slice(None)) if swap else (slice(None), j)
            if left:
                z = (2*s[:, :, None]*h.f[j] - s[:, j, None, None]*h.f
                     if not swap else 2*s[:, j, None, None]*h.f - s[:, :, None]*h.f[j])
                z += contract('ikb,rk->rib', h.e[b, a]-2*h.e[a, b], s)
                return z-contract('icd,rc->rid', h.j[a, b], tmp)
            return (-contract('kbi,rk->rib', h.y[:, :, a, b], s)
                    - contract('icb,rc->rib', h.d[a, b], tmp))

        y = single_and_global(False)
        r = single_and_global(True) if reverse else None
        xj = np.zeros((len(s), n, v))
        jx = np.zeros_like(xj)
        for pair, q, x in blocks:
            k, ell = divmod(pair, n)
            z = x @ q.T
            y += w[:, k, ell, None]*z[:, None]
            if reverse:
                r += w[:, ell, k, None]*z[:, None]
            if ell == j:
                xj[:, k] = z
            if k == j:
                jx[:, ell] = z
            if left:
                y[:, k] += z @ m[ell]
                if reverse:
                    r[:, k] -= z @ wa[ell]
                    r[:, ell] -= z @ wb[k]
            else:
                y[:, k] += z @ m[ell].T
                y[:, ell] -= z @ wa[k].T
                if reverse:
                    r[:, ell] -= z @ wb[k].T
        y += xj @ lv - energy[:, None, None]*xj - _mixed(h, xj, left, 0, 1)
        if left:
            y -= _mixed(h, jx, True, 1, 0)
        if reverse:
            r += jx @ lv - energy[:, None, None]*jx + _mixed(h, jx, left, 2, -1)
            if not left:
                r -= _mixed(h, xj, False, 1, 0)
        yield y, r


def _ea(h, blocks, s, tmp, energy, left, tile):
    """Yield the unprojected virtual matrix for one target hole j."""
    n = len(h.t)
    d, g = (h.g, h.d) if left else (h.d, h.g)
    for j in range(n):
        if left:
            wa, wb = h.row(j)
            y = h.ea12(j, m=s.T)
            y -= contract('kab,rk->rab', h.j[:, j], tmp)
        else:
            a, b, wa, wb = h.column(j)
            y = h.ea21(j, a, b, m=s.T).transpose(2, 0, 1)
            y -= contract('kab,rk->rab', h.d[:, j], tmp)
        for ell, q, x in blocks:
            m, b, p = coupling(h, j, ell, wa, wb, left)
            z = x.reshape(len(x), q.shape[1], q.shape[1])
            if left:
                y += q @ z @ (q.T @ m) - (b.T @ q) @ z @ q.T
                y -= (p.T @ q) @ z.swapaxes(1, 2) @ q.T
            else:
                y += q @ z @ (q.T @ m.T) - (b @ q) @ z @ q.T
                y -= q @ z.swapaxes(1, 2) @ (q.T @ p.T)
            if j == ell:
                c = h.c.swapaxes(1, 2) if left else h.c
                y += ladder(c @ q, z, False, tile, np)
                if isinstance(g, Panels):
                    t = contract('klcd,rcd->rkl', g, q @ z @ q.T)
                else:
                    t = contract('klcd,rcd->rkl', q.T @ g @ q, z)
                y += contract('klab,rkl->rab', d, t)
                y -= energy[:, None, None]*(q @ z @ q.T)
        yield y, None


def _parts(h, op, space, rows, energy, left, reverse=False):
    """Compute the complete singles and the low-rank global intermediate once."""
    a, b = rows[:, :op.ns], rows[:, op.ns:]
    blocks = [(p, q, b[:, sl]) for p, q, sl in _ranges(space)]
    if hasattr(op, 'singles'):
        first, tmp = op.singles(h, a, blocks, left)
    else:
        first, tmp = _cached_singles(op, a, b, left)
    if space.sector == 'IP':
        stream = _ip(h, blocks, a, tmp, energy, left, reverse)
    else:
        stream = _ea(h, blocks, a, tmp, energy, left, op.tile)
    return first-energy[:, None]*a, stream


def _cached_singles(op, a, b, left):
    h1, h12, h21, t, g = op.data[:5]
    if left:
        h1, h12, g = h1.T, h21.T, t.T
    u, v = op.xp.asarray(a), op.xp.asarray(b)
    first, tmp = u @ h1.T + v @ h12.T, v @ g.T
    if op.xp is not np:
        first, tmp = first.get(), tmp.get()
    return first, tmp


def image(h, op, space, rows, left):
    """Canonical output for the full-vector solve compatibility interface."""
    n, v = h.t.shape
    x = space.compress(rows)
    first, stream = _parts(h, op, space, x, np.zeros(len(x)), left)
    out = np.empty_like(rows)
    out[:, :op.ns] = first
    if space.sector == 'IP':
        y = np.empty((len(x), n, n, v))
        for j, (z, _) in enumerate(stream):
            y[:, :, j] = z
        y = contract('iI,jJ,rIJb->rijb', h.u, h.u, y)
    else:
        y = np.empty((len(x), n, v, v))
        for j, (z, _) in enumerate(stream):
            y[:, j] = z
        y = contract('iI,rIab->riab', h.u, y)
    out[:, op.ns:] = y.reshape(len(x), -1)
    return out


def assess(h, op, roots, add=0, *, observer=None):
    """Norm both residuals, optionally enlarge, without global excitation rows."""
    space = roots.space
    n, v = h.t.shape
    blocks = list(space.blocks)
    streams, norms, errors = [], [], []
    for left, x in ((False, roots.right), (True, roots.left)):
        first, stream = _parts(h, op, space, x, roots.energies, left,
                               bool(add) or observer is not None)
        streams.append(stream)
        norms.append(np.linalg.norm(x, axis=1))
        errors.append(np.sum(first**2, axis=1))
    for j, pair in enumerate(zip(*streams)):
        for err, (r, _) in zip(errors, pair):
            err += np.sum(r*r, axis=(1, 2))
        if observer is not None:
            if space.sector == 'EA':
                observer.ea(j, tuple(x for x, _ in pair))
            else:
                for i in range(j+1):
                    slots = (i*n+j,) if i == j else (i*n+j, j*n+i)
                    rows = tuple(tuple(x[k][:, i] for x in pair) for k in range(len(slots)))
                    observer.ip(slots, rows)
        if not add:
            continue
        if space.sector == 'EA':
            q = blocks[j]
            rows = [a for (x, _), scale in zip(pair, norms)
                    for a in (x/scale[:, None, None], x.swapaxes(1, 2)/scale[:, None, None])]
            blocks[j] = _extend(q, np.vstack(rows).reshape(-1, v), add)
        else:
            for i in range(j+1):
                p, partner = i*n+j, j*n+i
                q = blocks[p]
                rows = [a[:, i]/scale[:, None] for images, scale in zip(pair, norms)
                        for a in images]
                blocks[p] = blocks[partner] = _extend(q, np.vstack(rows), add)
    residual = np.maximum(*(np.sqrt(z)/scale for z, scale in zip(errors, norms)))
    return residual, LocalSpace(space.sector, space.occupied, tuple(blocks)) if add else space
