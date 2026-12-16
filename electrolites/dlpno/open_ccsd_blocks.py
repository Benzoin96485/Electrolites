"""Rank-batched occupied contributions to the open-shell CCSD residual.

Every coefficient is differentiable in the final source sweep. Only the
amplitude-dependent paths enter the batched transpose used during GMRES.
"""

from collections import defaultdict

import numpy as np

from . import reverse as ad
from .open_ccsd_groups import OccupiedGroups, _chunks, _stack, _tr
from .open_ccsd_fused import fock_pairs, occupied_term, ring_columns, virtual_ladder


def _dress_ri(b, tn):
    """(I - tau) B (I + tau), where tau has only a vo rectangle.

    The two uses of Tn are separate parents. Their bars can each be
    traced as one linear product when building the CCSD transpose.
    """
    x, t = ad.primal(b), ad.primal(tn)
    o, v = t.shape
    value = x.copy()
    value[:, :, :o] += x[:, :, o:] @ t.T
    value[:, o:] -= t.T @ value[:, :o]

    def reverse(z, need):
        dx = dl = dr = None
        if need[0]:
            # B is independent of the CC amplitudes. This branch is only
            # visited by the final source sweep, with a numerical seed.
            dx = z.copy()
            dx[:, :o] -= t @ z[:, o:]
            dx[:, :, o:] += dx[:, :, :o] @ t
        if need[1]:
            # The occupied rows of B R and virtual columns of L B are
            # both already present in L B R. Do not retain B R or L B.
            dl = -np.einsum('Qkq,Qpq->kp', value[:, :o], z[:, o:], optimize=True)
        if need[2]:
            rows = len(x)*(o+v)
            dr = z[:, :, :o].reshape(rows, o).transpose() @ value[:, :, o:].reshape(rows, v)
        return dx, dl, dr

    return ad.operation(value, (b, tn, tn), None, reverse, owns_cotangents=True)


def _dress_fock(b, tn):
    """Coulomb and exchange increments with one joint RI cotangent.

    The occupied and virtual selections overlap in the ov rectangle,
    which receives contributions from all three appearances of B.
    """
    x, t = ad.primal(b), ad.primal(tn)
    o, v = t.shape
    q, n = len(x), o+v
    ov = x[:, :o, o:].reshape(q, o*v)
    xv, xo = x[:, :, o:], x[:, :o]
    gam = ov @ t.ravel()
    inc = xv @ t.T
    value = (gam @ x.reshape(q, n*n)).reshape(n, n)
    value -= inc.transpose(1, 0, 2).reshape(n, q*o) @ xo.reshape(q*o, n)

    def reverse(z, need):
        dg = x.reshape(q, n*n) @ z.reshape(n*n, 1)
        # Produce (k,Qp) directly. The amplitude transpose then only
        # needs a permutation of z, not a scatter of Q*n*o elements.
        du = (xo.transpose(1, 0, 2).reshape(o*q, n) @ z.transpose()).reshape(o, q*n)
        dx = dc = de = None
        if need[0]:
            dx = gam[:, None, None]*z
            dx[:, :o, o:] += dg[:, :, None]*t
            dx[:, :, o:] -= (t.T @ du).reshape(v, q, n).transpose(1, 2, 0)
            dx[:, :o] -= (xv @ t.T).transpose(0, 2, 1) @ z
        if need[1]:
            dc = (dg.transpose() @ ov).reshape(o, v)
        if need[2]:
            de = -(du @ xv.reshape(q*n, v))
        return dx, dc, de

    return ad.operation(value, (b, tn, tn), None, reverse, owns_cotangents=True)


def strong_dress(st, p):
    """T1 dressing for a tracked pair with a full doubles residual."""
    d = st.cc[p]
    b, o = d['B'], d['o']
    tn = _stack([st.S(p, st._sp((k, k))) @ st.T1[k] for k in d['occ']])
    tau = ad.Numpy().zeros(d['f'].shape)
    tau[o:, :o] = tn.T
    identity = np.eye(len(tau))
    fd = d['f'] + _dress_fock(b, tn)
    ft = (identity-tau) @ fd @ (identity+tau)
    return dict(Bt=_dress_ri(b, tn), Ft=ft, Tn=tn, tau=tau, FD=fd)


def weak_dress(st, p):
    """Only the pair's occupied rows enter the singles and occupied Fock terms.

    The ring needs the full projected T1 but no dressed virtual block.
    Off-diagonal weak pairs have no CCSD doubles residual of their own.
    """
    d = st.cc[p]
    x, y = st.pl.pairs[p]
    b, o = d['B'], d['o']
    occ = d['occ']
    tn = _stack([st.S(p, st._sp((k, k))) @ st.T1[k] for k in occ])
    labels = [k for k in occ if st.so[k][0] in (x, y)]
    rows = np.asarray([d['pos'][k] for k in labels], dtype=int)
    q, n = b.shape[0], len(labels)
    slots = np.ix_(rows, rows)
    # Keep the derivative on B even when Bov agrees with its ov slice.
    gam = b[:, :o, o:].reshape(q, -1) @ tn.ravel()
    inc = (b[:, rows, o:].reshape(q*n, -1) @ tn.T).reshape(q, n, o)
    coulomb = (gam @ b[:, rows[:, None], rows].reshape(q, n*n)).reshape(n, n)
    exchange = inc.transpose(1, 0, 2).reshape(n, q*o) @ b[:, :o, rows].reshape(q*o, n)
    return dict(Tn=tn, occupied=b[:, rows, :o]+inc, FD=d['f'][slots]+(coulomb-exchange),
                selected={k: r for r, k in enumerate(labels)})


def virtual_fock(st, p, occ):
    """Gather the occupied rows of each spin, including beta SOMO columns."""
    labels, spin = np.asarray([st.so[k] for k in occ]).T
    ia, ib = np.flatnonzero(spin == 0), np.flatnonzero(spin == 1)
    pao, somo = st.pao[p], st._somos(p)
    ka, kb, ks = np.ix_(labels[ia], pao), np.ix_(labels[ib], pao), np.ix_(labels[ib], somo)
    inputs = st.Fa_lp, st.Fb_lp, st.Fb_lmo, st.Xa[p], st.Xb[p]
    fa, fb, fs, a, b = map(ad.primal, inputs)
    m, n = len(pao), a.shape[1]
    val = np.zeros((len(occ), n+b.shape[1]))
    val[ia, :n] = fa[ka] @ a
    val[ib, n:] = fb[kb] @ b[:m] + fs[ks] @ b[m:]

    def reverse(z):
        za, zb = z[ia, :n], z[ib, n:]
        db = np.concatenate((fb[kb].T @ zb, fs[ks].T @ zb))
        return (ad.IndexedCotangent(fa.shape, ka, za @ a.T),
                ad.IndexedCotangent(fb.shape, kb, zb @ b[:m].T),
                ad.IndexedCotangent(fs.shape, ks, zb @ b[m:].T),
                fa[ka].T @ za, db)

    return ad.operation(val, inputs, reverse, owns_cotangents=True)


def pair_matrices(st, p, occ, oo, ov, vv):
    """Assemble each spatial pair without recording every Fock assignment."""
    q, o, v = ov.shape
    b = np.empty((q, o+v, o+v))
    b[:, :o, :o], b[:, o:, o:] = ad.primal(oo), ad.primal(vv)
    b[:, :o, o:], b[:, o:, :o] = ad.primal(ov), _tr(ad.primal(ov))

    def split(z):
        return z[:, :o, :o], z[:, :o, o:]+_tr(z[:, o:, :o]), z[:, o:, o:]

    labels, spin = np.asarray([st.so[k] for k in occ]).T
    rows = [np.flatnonzero(spin == s) for s in (0, 1)]
    keys = [np.ix_(labels[ix], labels[ix]) for ix in rows]
    slots = [np.ix_(ix, ix) for ix in rows]
    inputs = st.Fa_lmo, st.Fb_lmo, st._f_ov(p, occ), st._evec(p)
    fa, fb, fov, ev = map(ad.primal, inputs)
    f = np.zeros((o+v, o+v))
    f[slots[0]], f[slots[1]] = fa[keys[0]], fb[keys[1]]
    f[:o, o:], f[o:, :o], f[o:, o:] = fov, fov.T, np.diag(ev)

    def reverse(z):
        return (ad.IndexedCotangent(fa.shape, keys[0], z[slots[0]]),
                ad.IndexedCotangent(fb.shape, keys[1], z[slots[1]]),
                z[:o, o:]+z[o:, :o].T, np.diag(z[o:, o:]))

    return ad.operation(b, (oo, ov, vv), split), ad.operation(f, inputs, reverse)


def _collect(target, keys, blocks, signs=None):
    """Accumulate rows with repeated destinations. The transpose is a gather."""
    slots = {}
    ix = np.asarray([slots.setdefault(key, len(slots)) for key in keys])
    x = ad.primal(blocks)
    if signs is not None:
        signs = np.reshape(signs, (-1,) + (1,)*(x.ndim-1))
    y = np.zeros((len(slots), *x.shape[1:]))
    np.add.at(y, ix, x if signs is None else signs*x)

    def reverse(z):
        rows = z[ix]
        return (rows if signs is None else rows*signs,)

    total = ad.operation(y, (blocks,), reverse) if isinstance(blocks, ad.Variable) else y
    for key, pos in slots.items():
        t = total[pos]
        target[key] = target[key]+t if key in target else t


class BlockResidual(OccupiedGroups):
    """Local projections shared across the spin orientations of a pair."""

    def __init__(self, state, *, fuse=False, fused_vjp=False, fuse_ring=False):
        super().__init__(state, fuse=fuse)
        self.fused_vjp = fused_vjp
        self.fuse_ring = fuse_ring
        self.ring_columns = {}
        self.counts = state.diagnostics['ccsd_blocks'] = dict(
            singles_rows=0, singles_products=0, fock_terms=0, fock_tiles=0,
            ring_terms=0, ring_tiles=0, fused_vjp=fused_vjp, ring_column_groups=0,
            fused_ring=fuse_ring)

    virtual_ladder = staticmethod(virtual_ladder)

    def occupied(self, ladder, bo, spin, pi, pj, t):
        if not self.fused_vjp:
            return super().occupied(ladder, bo, spin, pi, pj, t)
        u = bo[:, :, pi].T @ bo[:, :, pj]
        result = 0.
        for k, l, gc, projected in ladder[spin]:
            result = result + occupied_term(u, k, l, gc, projected, t)
        return result

    def external_ring(self, d, kpos, jpos, k, tau, tj):
        if not self.fused_vjp:
            return super().external_ring(d, kpos, jpos, k, tau, tj)
        columns, slots = self.ring_columns[id(d)]
        y = columns[slots[kpos, jpos]]
        c = d['external'][k]
        v = tj.shape[0]
        exchange = (c.transpose(0, 2, 1)-c).reshape(v*v, v)
        return tau @ y + (exchange @ tj).reshape(v, v)

    def singles_b(self, dr):
        """For fixed KL, contract the dressed (KI|LC) for every I together."""
        st = self.state
        out = {}
        for p, (x, y) in enumerate(st.pl.pairs):
            if x > y:
                continue
            d = st.cc[p]
            o = d['o']
            # Both orders of a spatial pair use this same dressed block.
            # Include both ordered spin pairs even for x == y.
            u = None
            for k in d['occ']:
                a = st.so[k][0]
                if a != x and a != y:
                    continue
                b = y if a == x else x
                if 'selected' in dr[p]:
                    left = dr[p]['occupied'][:, dr[p]['selected'][k]]
                else:
                    left = dr[p]['Bt'][:, d['pos'][k], :o]
                for l in d['occ']:
                    if l == k or st.so[l][0] != b:
                        continue
                    right = d['B'][:, d['pos'][l], o:]
                    term = (left.T @ right) @ st.T2[k, l].T
                    u = term if u is None else u+term
                    self.counts['singles_rows'] += o
                    self.counts['singles_products'] += 1
            if u is not None:
                for i in d['occ']:
                    dd = st._sp((i, i))
                    t = st.S(dd, p) @ u[d['pos'][i]]
                    out[i] = out[i]+t if i in out else t
        return out

    def fock(self, dr, gu):
        """Move the two fixed projections onto G before contracting with T."""
        st, groups, fp = self.state, defaultdict(list), {}
        for p, (x, y) in enumerate(st.pl.pairs):
            d = st.cc[p]
            jj = st.pl.ij[y, y]
            dj = st.cc[jj]
            for spin in (0, 1):
                k, j = st.so_index.get((x, spin)), st.so_index.get((y, spin))
                if k not in d['pos'] or j not in d['pos']:
                    continue
                pos = dr[p].get('selected', d['pos'])
                fp[k, j] = (dr[p]['FD'][pos[k], pos[j]]
                            + dr[jj]['FD'][dj['pos'][k], dj['o']:] @ st.T1[j])
                for l in d['occ']:
                    if l == k or l == j:
                        continue
                    kl, jl = st._sp((k, l)), st._sp((j, l))
                    groups[st.nv(kl), st.nv(jl)].append((k, j, l, kl, jl))
        for ranks, terms in groups.items():
            for rows in _chunks(terms, max(ranks)):
                self.counts['fock_terms'] += len(rows)
                self.counts['fock_tiles'] += 1
                s = _stack([st.S(kl, jl) for k, j, l, kl, jl in rows])
                g = _stack([gu[k, l] for k, j, l, kl, jl in rows])
                t = _stack([st.T2[j, l] for k, j, l, kl, jl in rows])
                if self.fuse_ring:
                    values = fock_pairs(s, g, t)
                else:
                    values = .5*((_tr(s) @ g @ s)*t).sum(axis=(1, 2))
                _collect(fp, [(k, j) for k, j, l, kl, jl in rows], values)
        return fp

    def coupled(self, dr, gu, strong):
        """Share S(p,ik) T_IK between the ring and occupied Fock terms."""
        st, groups, result = self.state, defaultdict(list), {}
        fp = self.fock(dr, gu)
        owners = getattr(st, '_cc_owners', {})
        requests = {}
        for a, b in strong:
            p = st._sp((a, b))
            owner = owners.get((a, b), 0)
            for i, j, sign in ((a, b, 1), (b, a, -1)):
                for k in st.cc[p]['occ']:
                    if k == i:
                        continue
                    ik, jk = st._sp((i, k)), st._sp((j, k))
                    if self.fused_vjp:
                        d = st.cc[jk]
                        if 'external' in d:
                            # ij and ji share this spatial block. A Z_JK
                            # used by several residual rows needs one Y.
                            slots = requests.setdefault(id(d), (d, {}))[1]
                            slots.setdefault((d['pos'][k], d['pos'][j]), len(slots))
                    ranks = st.nv(p), st.nv(ik), st.nv(jk)
                    direction = sign if (k, j) in fp else 0
                    # Do not fuse projections belonging to different shards.
                    groups[ranks, direction, owner].append(((a, b), sign, p, i, j, k, ik, jk))

        for key, (d, slots) in requests.items():
            self.ring_columns[key] = ring_columns(d['B'], d['o'], list(slots)), slots
        self.counts['ring_column_groups'] = len(requests)
        for (ranks, direction, _), terms in groups.items():
            for rows in _chunks(terms, max(ranks)):
                self.counts['ring_terms'] += len(rows)
                self.counts['ring_tiles'] += 1
                keys, signs, s, t, a, z, b, w = ([] for _ in range(8))
                for key, sign, p, i, j, k, ik, jk in rows:
                    keys.append(key)
                    signs.append(sign)
                    s.append(st.S(p, ik))
                    t.append(st.T2[i, k])
                    a.append(st.S(p, jk))
                    z.append(st._ring_Z(dr, gu, j, k))
                    b.append(st.S(jk, ik))
                    w.append(st._ring_np(p, k, j, ik))
                s = _stack(s)
                u = s @ _stack(t)
                w = _stack(w) + _stack(a) @ _stack(z) @ _stack(b)
                ring = u @ _tr(w)
                value = ring-_tr(ring)
                if direction:
                    # The ring reverses sign on swapping I and J, but both
                    # Fock terms enter with a minus. Keep the ordered weak
                    # amplitude inputs independent even before the MP2 VJP.
                    f = _stack([fp[k, j] for _, _, _, i, j, k, _, _ in rows])
                    if direction < 0:
                        u = s @ _stack([st.T2[k, i] for _, _, _, i, j, k, _, _ in rows])
                    value -= (u @ _tr(s))*(direction*f).reshape(-1, 1, 1)
                _collect(result, keys, value, signs)
        return result
