"""Host/device projected links for the spin-conserving EE Jacobian."""
import numpy as np

from ._local_ee_pair_links import prepare
from ._local_eom_panels import Panels
from ._local_eom_ri_action import _device, _memory
from ._local_eom_ri_factors import contract as ein
from ._local_uee_pair_device import Factors
from ._local_uee_pair_direct import _mixed, _symmetry
from ._local_uee_pair_global import _from_singles, _to_singles, _weights
from ._local_uee_pair_space import reverse


def _ladder(h, key, q, r):
    """One local ladder per independent pair. Process one T strip at a time."""
    s, t = key[:2]
    c, d = q.T @ h.c[s] @ q, r.T @ h.c[t] @ r
    n, k = len(h.u[t]), q.shape[1]*r.shape[1]
    z = ein('Pac,Pbd->abcd', c, d).reshape(k, k)
    for i in range(len(h.u[s])):
        a = (q.T @ h.d(s, t)[i] @ r).reshape(n, k)
        b = (q.T @ h.g(s, t)[i] @ r).reshape(n, k)
        z += _weights(key)**2*(a.T @ b)
    return z


def _one(h, key, q, r, tile):
    """Project both singles links and both one-body response maps."""
    s, t, i, j = key
    d = h.d(s, t)
    panels = Panels(len(h.u[s]), lambda m: q.T @ d[m] @ r,
                    partner=lambda m: r.T @ h.d(t, s)[m] @ q, m=len(h.u[t]))
    ip = h.ip21(s, t, i, j, tile, q=r) @ h.u[s]
    ea = h.ea21(s, t, j, q=q, r=r, local_t=panels)
    b = h.ov[t][:, j] @ r
    f = -h.z[s][:, i].T @ b
    f[i] += h.f[t][j] @ r
    c = ein('Pac,Pd->acd', h.c[s] @ q, b)
    g, tau = h.g(s, t)[:, j] @ r, d[:, j] @ r
    phi = f, c, g[i].copy(), q.T @ g
    gamma = ip, ea, tau[i].copy(), q.T @ tau
    return q, q.T @ h.fv[s] @ q, phi, gamma


def _edges(blocks, key):
    s, t, i, _ = key
    for src, (p, w) in blocks.items():
        u, v, k, m = src
        occ, mixed = (s, t) == (u, v), (s, i) == (u, k)
        if occ or mixed:
            yield src, p, w, m, occ, mixed, mixed and s != t and v == t


def _budget(sp):
    """Conservative payload count, ignoring any shared frames."""
    n = sum((p.q.shape[1]*p.r.shape[1])**2 for p in sp.pairs if p.size)
    for key, (q, r) in sp.blocks.items():
        s = key[0]
        v, k = q.shape
        m = r.shape[1]
        n += v*k+k*k+2*(sp.nocc[s]+v)*m*(k+1)
        for _, p, w, _, occ, mixed, cross in _edges(sp.blocks, key):
            n += k*p.shape[1]*(1+cross)+m*w.shape[1]*(occ+mixed)+1
    return 8*n


def _build(h, space, tile, xp, limit, cache, batch_limit):
    packed, couplings, ladders = {}, [], {}
    for p in space.pairs:
        if p.size:
            ladders[p.key] = _ladder(h, p.key, p.q, p.r)
    last = None
    for key in sorted(space.blocks, key=lambda k: (k[0], k[1], k[3], k[2])):
        s, t, _, j = key
        q, r = space.blocks[key]
        packed[key] = _one(h, key, q, r, tile)
        occ = h.occupied(*key)
        if last != (s, t, j):
            direct, cross = _mixed(h, key, False)
            last = s, t, j
        for src, p, w, m, use_occ, use_mixed, use_cross in _edges(space.blocks, key):
            ov = q.T @ p
            weight = .5*_weights(key)*occ[src[2:]] if use_occ else 0.
            b = w.T @ r if use_occ else None
            link = w.T @ direct[src[1]][m].T @ r if use_mixed else None
            other = q.T @ cross[m] @ p if use_cross else None
            couplings.append((key, src, weight, ov, b, link, other))
    stored = _memory((list(packed.values()), couplings, list(ladders.values())))
    if stored > limit:
        raise MemoryError('projected UHF EE cache exceeds the budget, use direct mode')
    packed = {k: _device(z, xp, cache) for k, z in packed.items()}
    ladders = {k: _device(z, xp, cache) for k, z in ladders.items()}
    forward, backward = ({k: [] for k in packed} for _ in range(2))
    for dst, src, wt, ov, b, m, c in _device(couplings, xp, cache):
        forward[dst].append((src, wt, ov, b, m, c))
        transpose = tuple(None if a is None else a.T for a in (ov, b, m, c))
        backward[src].append((dst, wt, *transpose))
    batch = prepare(space, couplings, xp, batch_limit, spin=True)
    return stored, packed, ladders, (forward, backward), batch


class Projected:
    """CPU setup and optional device-resident action, with host Davidson rows."""
    def __init__(self, h, space, tile, xp, limit, batch_limit=0):
        if _budget(space) > limit:
            raise MemoryError('projected UHF EE cache exceeds the budget, use direct mode')
        cache = {}
        self.space, self.xp, self.tile = space, xp, tile
        self.h = Factors(h, tile, xp, cache)
        self.indices = {n: _device(idx, xp, cache) for n, idx in space._indices.items()}
        self.nbytes, self.data, self.ladders, self.links, self.batch = _build(
            h, space, tile, xp, limit, cache, batch_limit)

    def _start(self, rows, left):
        xp, h, sp = self.xp, self.h, self.space
        x, a = sp._split(rows, xp=xp, occupied=h.u, indices=self.indices)
        y = h.bare(x, left)
        if left:
            u = [xp.zeros((len(rows), n, n)) for n in sp.nvir]
            w = [xp.zeros((len(rows), n, n)) for n in sp.nocc]
        else:
            u, w = _from_singles(h, x, self.tile, xp.einsum)
        for key, (q, _, phi, gamma) in self.data.items():
            s, _, i, _ = key
            z, weight = a[key], _weights(key)
            if left:
                ip, ea, v, panel = gamma
                y[s] -= weight*(ip.T @ z.swapaxes(1, 2) @ q.T)
                y[s][:, i] += weight*xp.einsum('abe,rab->re', ea, z)
                scale = weight
            else:
                f, c, v, panel = phi
                y[s] += f @ z.swapaxes(1, 2) @ q.T
                y[s][:, i] += xp.einsum('acd,rcd->ra', c, z)
                scale = -weight
            u[s] += scale*(q @ z @ v.T)
            w[s][:, :, i] -= scale*xp.einsum('mab,rab->rm', panel, z)
        if left:
            for a1, delta in zip(y, _to_singles(h, u, w, self.tile, xp.einsum)):
                a1 += delta
        return y, (x, a, u, w)

    def _orientation(self, key, args, left, images):
        ein = self.xp.einsum
        s, t, i, _ = key
        q, fv, phi, gamma = self.data[key]
        x, a, u, w = args
        if left:
            f, c, v, panel = phi
            y = q.T @ x[s].swapaxes(1, 2) @ f
            y += ein('acd,ra->rcd', c, x[s][:, i])
            y /= _weights(key)
            scale = -1
        else:
            ip, ea, v, panel = gamma
            y = ein('abe,re->rab', ea, x[s][:, i])
            y -= q.T @ x[s].swapaxes(1, 2) @ ip.T
            scale = 1
        y += scale*(q.T @ u[s] @ v-ein('rm,mab->rab', w[s][:, :, i], panel))
        y += (fv.T if left else fv) @ a[key]
        if images is not None:
            y += images[key][0]
            return y
        for src, weight, ov, b, link, cross in self.links[int(left)][key]:
            z = ov @ a[src]
            if b is not None:
                y += weight*(z @ b)
            if link is not None:
                m = z @ link
                y += m
                if s == t:
                    y -= m.swapaxes(1, 2)
            if cross is not None:
                y += cross @ a[src] @ b
        return y

    def apply(self, rows, left):
        out = self._contract(self.xp.asarray(rows), left)
        return out if self.xp is np else out.get()

    def _contract(self, data, left):
        if self.batch is not None and 0 < self.batch.max_rows < len(data):
            return self.batch.split(self._contract, data, left)
        xp, sp = self.xp, self.space
        out = xp.empty_like(data)
        y, args = self._start(data, left)
        sp._put_singles(out, y, self.h.u)
        images = self.batch.apply(args[1], left) if self.batch is not None else None
        for p in sp.pairs:
            if not p.size:
                continue
            a = self._orientation(p.key, args, left, images)
            b = self._orientation(reverse(p.key), args, left, images)
            z = _symmetry(a, b, p.same)
            ld = self.ladders[p.key]
            ladder = args[1][p.key].reshape(len(data), -1) @ (ld if left else ld.T)
            z += ladder.reshape(z.shape)
            sp._put(out, p, z, self.indices)
        return out
