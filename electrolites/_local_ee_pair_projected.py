"""Optional projected EE couplings on the host or device.

Only the retained pair ladder is cached. Evaluate its T2 contribution
stripwise in setup, with no transformation of the ground T2 array.
"""
import numpy as np

from ._local_ee_pair_direct import _couple, _finish, _occupied, _symmetry, _theta
from ._local_ee_pair_global import bare, _from_single, _to_single, _theta_links
from ._local_ee_pair_links import prepare
from ._local_eom_panels import Panels
from ._local_eom_ri_action import _device, _memory
from ._local_eom_ri_factors import contract
from ._local_steom_pair_device import Device


def _ladder(h, q):
    r = q.shape[1]**2
    c = q.T @ h.c @ q
    z = contract('Pac,Pbd->abcd', c, c).reshape(r, r)
    n = len(h.t)
    for m in range(n):
        t = (q.T @ h.d[m] @ q).reshape(n, r)
        g = (q.T @ h.g[m] @ q).reshape(n, r)
        z += t.T @ g
    return z


def _gamma(h, column, i, j, q):
    n = len(h.t)
    local = Panels(n, lambda m: q.T @ h.d[m] @ q)
    ea = h.ea21(j, *column[:2], q=q, local_t=local)
    ip = h.y[:, :, i, j] @ q
    tc = h.d[:, j] @ q
    return tc[i].copy(), q.T @ tc, ip, ea


def _theta_data(h, i, j, q):
    f, c, b, g = _theta_links(h, i, j, q)
    return f, contract('Pac,Pd->acd', c, b), g[i].copy(), q.T @ g


def _build(h, space, xp, limit, batch_limit):
    n, v = h.t.shape
    ranks = [p.q.shape[1] for p in space.pairs if p.size]
    edges = [q.shape[1] for q in space.blocks.values()]
    budget = sum(k**4 for k in ranks)+3*sum(edges)**2
    budget += sum((2*n+2*v+1)*k*k+(3*v+n)*k for k in edges)
    if 8*budget > limit:
        raise MemoryError('projected EE cache exceeds the budget, use direct mode')
    packed, couplings = {}, []
    ladders = {}
    for j in range(n):
        column = h.column(j)
        wa, wb = column[-2:]
        for i in range(n):
            key = i, j
            if key not in space.blocks:
                continue
            q = space.blocks[key]
            if id(q) not in ladders:
                ladders[id(q)] = _ladder(h, q)
            data = (q, ladders[id(q)], q.T @ h.lv @ q, _theta_data(h, i, j, q),
                    _gamma(h, column, i, j, q))
            packed[key] = data
            w = _occupied(h, i, j, False)
            for (k, j2), p in space.blocks.items():
                mixed = (q.T @ wa[j2] @ p, q.T @ wb[j2] @ p) if i == k else None
                couplings.append((key, (k, j2), w[k, j2], q.T @ p, mixed))
    stored = _memory((list(packed.values()), couplings))
    if stored > limit:
        raise MemoryError('projected EE cache exceeds the budget, use direct mode')
    cache = {}
    packed = {k: _device(z, xp, cache) for k, z in packed.items()}
    links = {k: [] for k in packed}
    reverse = {k: [] for k in packed}
    for dst, src, weight, s, mixed in _device(couplings, xp, cache):
        links[dst].append((src, weight, s, mixed))
        rev = None if mixed is None else (mixed[0].T, mixed[1].T)
        reverse[src].append((dst, weight, s.T, rev))
    batch = prepare(space, couplings, xp, batch_limit, spin=False)
    return stored, packed, (links, reverse), batch


def _one(z, kl, lv, left):
    k = z.shape[0]
    t = z.reshape(k, -1) @ (kl if left else kl.T)
    return .5*t.reshape(z.shape)+z @ (lv if left else lv.T)


class Projected:
    """Projected links and their transpose. Davidson uses host rows."""
    def __init__(self, h, space, xp, limit, batch_limit=0):
        self.spin = 0 if space.triplet else 2
        self.space, self.xp = space, xp
        self.indices = space._indices(xp)
        self.nbytes, self.data, self.links, self.batch = _build(h, space, xp, limit, batch_limit)
        self.h = h
        if xp is not np:
            self.h = Device(h, xp)
            self.h.c = xp.asarray(h.c)

    def _start(self, rows, left):
        xp, h, sp = self.xp, self.h, self.space
        x, a, d = sp._split(rows, left, xp, self.indices, h.u)
        y = bare(h, x, self.spin, left)
        if left:
            u = xp.zeros((len(x), sp.nvir, sp.nvir))
            r = xp.zeros((len(x), sp.nocc, sp.nocc))
            for p, (q, _, _, _, args) in self.data.items():
                i, _ = p
                z = a[p]+d[p] if sp.triplet else a[p]
                t, tt, ip, ea = args
                u += q @ z @ t.T
                r[:, :, i] -= xp.einsum('mab,rab->rm', tt, z)
                y -= ip @ z.swapaxes(1, 2) @ q.T
                y[:, i] += xp.einsum('abc,rab->rc', ea, z)
            y += _to_single(h, u, r, self.spin)
            theta = None
        else:
            u, r = _from_single(h, x, self.spin)
            theta = _theta(a, d)
            for p, (q, _, _, args, _) in self.data.items():
                i, _ = p
                z = theta[p]
                f, c, g, gg = args
                y += f @ z.swapaxes(1, 2) @ q.T
                y[:, i] += xp.einsum('acd,rcd->ra', c, z)
                u -= q @ z @ g.T
                r[:, :, i] += xp.einsum('ncd,rcd->rn', gg, z)
        return (h.u @ y).reshape(len(rows), -1), (x, a, d, theta, u, r)

    def _orientation(self, p, args, left, images):
        xp, triplet = self.xp, self.space.triplet
        x, a, d, theta, u, r = args
        i, j = p
        q, kl, lv, phi, ga = self.data[p]
        ya = _one(a[p], kl, lv, left)
        yd = .5*_one(d[p], kl, lv, left) if triplet else None
        if left:
            f, c, g, gg = phi
            z = q.T @ x.swapaxes(1, 2) @ f
            z += xp.einsum('acd,ra->rcd', c, x[:, i])
            z -= q.T @ u @ g
            z += xp.einsum('rn,ncd->rcd', r[:, :, i], gg)
        else:
            z = None
            t, tt, ip, ea = ga
            common = q.T @ u @ t-xp.einsum('rm,mab->rab', r[:, :, i], tt)
            common -= (x @ q).swapaxes(1, 2) @ ip
            common += xp.einsum('abc,rc->rab', ea, x[:, i])
            ya += common
            if triplet:
                yd += common
        if images is not None:
            ca, cd, cz = images[p]
            ya += ca
            if yd is not None:
                yd += cd
            if left:
                z += cz
            return _finish(ya, yd, z)
        for src, weight, s, mixed in self.links[int(left)][p]:
            y = a[src]
            ya += weight*(s @ y @ s.T)
            if triplet:
                yd += (.5*weight)*(s @ d[src] @ s.T)
            if mixed is None:
                continue
            _couple(ya, yd, z, src, a, d, theta, s, *mixed, left)
        return _finish(ya, yd, z)

    def apply(self, rows, left):
        y = self._contract(self.xp.asarray(rows), left)
        return y if self.xp is np else y.get()

    def _contract(self, rows, left):
        if self.batch is not None and 0 < self.batch.max_rows < len(rows):
            return self.batch.split(self._contract, rows, left)
        sp, xp = self.space, self.xp
        y = xp.empty_like(rows)
        y[:, :sp.ns], args = self._start(rows, left)
        images = self.batch.apply(args[1], left, args[2]) if self.batch is not None else None
        for p in sp.pairs:
            if not p.size:
                continue
            i, j = p.i, p.j
            a, d = self._orientation((i, j), args, left, images)
            b, t = (a, d) if i == j else self._orientation((j, i), args, left, images)
            a, d = _symmetry(a, d, b, t, sp.sign, left)
            sp._put(y, p, a, d, self.indices)
        return y
