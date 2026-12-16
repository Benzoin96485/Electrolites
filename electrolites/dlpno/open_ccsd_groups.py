"""Occupied sums for the local spin-orbital CCSD reverse equations.

Group pairs by their actual virtual rank. Keep the operations seen by
the amplitude transpose linear in the incoming cotangent, so that the
same residual supplies the host derivative and the device GEMM schedule.
"""
from collections import defaultdict

import numpy as np

from . import reverse as ad
from .local_projection import projection_bars


def _projections(rows, *, exchange=False):
    """Stack S G S^T, or S^T K^T S, for a ragged occupied neighborhood."""
    inputs = [x for row in rows for x in row]
    if exchange:
        terms = [(ad.primal(s).T, ad.primal(k).T) for s, k in rows]
    else:
        terms = [(ad.primal(s), ad.primal(k)) for s, k in rows]
    value = np.stack([s @ k @ s.T for s, k in terms])

    def reverse(seed):
        bars = []
        for (s, k), z in zip(terms, seed):
            ds, dk, _ = projection_bars(s, k, z)
            bars.extend((ds.T, dk.T) if exchange else (ds, dk))
        return bars

    return ad.operation(value, inputs, reverse, owns_cotangents=True)


def _ring_right(rows):
    """Stack A G^T B, where the inner virtual ranks can vary by row."""
    inputs = [x for row in rows for x in row]
    terms = [tuple(map(ad.primal, row)) for row in rows]
    value = np.stack([a @ g.T @ b for a, g, b in terms])

    def reverse(seed):
        bars = []
        for (a, g, b), z in zip(terms, seed):
            dz = z @ b.T
            bars.extend((dz @ g, dz.T @ a, g @ (a.T @ z)))
        return bars

    return ad.operation(value, inputs, reverse, owns_cotangents=True)


def _project_vectors(rows, initial=None):
    """Stack local singles projections or sum them into a Fock row."""
    inputs = [x for row in rows for x in row]
    terms = [(ad.primal(s), ad.primal(v)) for s, v in rows]
    if initial is None:
        value = np.stack([s @ v for s, v in terms])
    else:
        inputs.append(initial)
        value = ad.primal(initial).copy()
        for s, v in terms:
            value += s @ v

    def reverse(seed, needed):
        # Keep the amplitude transpose traceable by the GPU BatchPlan.
        bars = []
        for i, (s, v) in enumerate(terms):
            z = seed if initial is not None else seed[i]
            bars.append(z[:, None]*v if needed[2*i] else None)
            bars.append((s.T @ z.reshape(-1, 1)).reshape(-1) if needed[2*i+1] else None)
        if initial is not None:
            bars.append(seed)
        return bars

    return ad.operation(value, inputs, None, reverse)


def _stack(blocks):
    # Slices also work with symbolic cotangent addresses in BatchPlan.
    if not any(isinstance(x, ad.Variable) for x in blocks):
        return np.stack(blocks)
    n = len(blocks)
    return ad.operation(np.stack([ad.primal(x) for x in blocks]), blocks,
                        lambda z: tuple(z[i] for i in range(n)))


def _tr(x):
    return x.transpose(0, 2, 1)


def _chunks(rows, width):
    # Bound the temporary batch of projections within a local neighborhood.
    n = max(1, (32 << 20)//(8*width*width*10))
    for start in range(0, len(rows), n):
        yield rows[start:start+n]


class OccupiedGroups:
    """Short-lived caches valid for just one evaluation of the CC residual."""

    def __init__(self, state, *, fuse=False):
        self.state = state
        self.fuse = fuse
        self.local_fock = {}
        self.singles = {}
        self.diagonal = {}
        self.ring = {}
        self.stats = state.diagnostics['ccsd_groups'] = dict(
            ladder_batches=0, ladder_pairs=0, ring_batches=0, ring_pairs=0)

    def ladder(self, p, dr, gu):
        """Build F'_vv and the projected occupied ladder for one spatial pair."""
        st = self.state
        d, o = st.cc[p], st.cc[p]['o']
        v = st.nv(p)
        fv = dr[p]['Ft'][o:, o:]
        groups = defaultdict(list)
        for k in d['occ']:
            for l in d['occ']:
                if k >= l:
                    continue
                kl = st._sp((k, l))
                if kl >= 0:
                    groups[st.nv(kl), st.so[k][1]+st.so[l][1]].append((k, l, kl))
        ladder = defaultdict(list)
        for (n, spin), rows in groups.items():
            for chunk in _chunks(rows, max(v, n)):
                self.stats['ladder_pairs'] += len(chunk)
                self.stats['ladder_batches'] += 1
                s = _stack([st.S(kl, p) for k, l, kl in chunk])
                t = _stack([st.T2[k, l] for k, l, kl in chunk])
                g = _stack([gu[k, l] for k, l, kl in chunk])
                left = _tr(s) @ t
                fv = fv - (left @ (_tr(g) @ s)).sum(axis=0)
                projected = (left @ s).reshape(len(chunk), v*v)
                exchange = _stack([d['exchange'][k, l] for k, l, kl in chunk])
                gc = (exchange-_tr(exchange)).reshape(len(chunk), v*v)
                ki = np.array([d['pos'][k] for k, l, kl in chunk])
                li = np.array([d['pos'][l] for k, l, kl in chunk])
                ladder[spin].append((ki, li, gc, projected))
        return fv, ladder

    @staticmethod
    def occupied(ladder, bo, spin, pi, pj, t):
        """Two DF columns give all <KL||IJ> for the spatial domain."""
        u = bo[:, :, pi].T @ bo[:, :, pj]
        result = 0.
        for k, l, gc, projected in ladder[spin]:
            weights = u[k, l]-u[l, k] + .5*(gc @ t.ravel())
            result = result + (weights @ projected).reshape(t.shape)
        return result

    def singles_terms(self, ik, dd, k, t, sm):
        """F~ term and exchange with projected singles in the diagonal space."""
        st = self.state
        key = ik, k
        if key not in self.local_fock:
            d = st.cc[ik]
            fkc = d['f'][d['pos'][k], d['o']:]
            exchange, labels, projections = [], [], []
            for l in d['occ']:
                kl = st._sp((k, l))
                if k == l or kl < 0:
                    continue
                ll = st._sp((l, l))
                if (k, l) not in self.singles:
                    self.singles[k, l] = st._Gkl(k, l) @ (st.S(kl, ll) @ st.T1[l])
                left = st.S(ik, kl)
                if self.fuse:
                    projections.append((left, self.singles[k, l]))
                else:
                    fkc = fkc + left @ self.singles[k, l]
                # Pull the exchange into ik before taking its inner
                # product with t_IK. Both occurrences of s are active.
                s = st.S(kl, ik)
                matrix = st._Kx(k, l)
                exchange.append((s, matrix) if self.fuse else s.T @ matrix.T @ s)
                labels.append(l)
            if projections:
                fkc = _project_vectors(projections, fkc)
                block = _projections(exchange, exchange=True)
            else:
                block = _stack(exchange) if labels else None
            self.local_fock[key] = fkc, labels, block
        fkc, labels, exchange = self.local_fock[key]
        result = sm @ (t @ fkc)
        if labels:
            pair = (dd, tuple(labels))
            if pair not in self.diagonal:
                rows = [(st.S(dd, st._sp((l, l))), st.T1[l]) for l in labels]
                self.diagonal[pair] = (_project_vectors(rows) if self.fuse else
                                       _stack([s @ t for s, t in rows]))
            weights = exchange.reshape(len(labels), -1) @ t.ravel()
            result -= weights @ self.diagonal[pair]
        return result

    @staticmethod
    def external_ring(d, kpos, jpos, k, tau, tj):
        """Combine the two occupied and the two three-virtual products."""
        b, o = d['B'], d['o']
        q, v = b.shape[0], tj.shape[0]
        y = b[:, kpos, jpos] @ b[:, :o, o:].reshape(q, -1)
        y = y.reshape(o, v) - b[:, :o, jpos].T @ b[:, kpos, o:]
        c = d['external'][k]
        exchange = (c.transpose(0, 2, 1)-c).reshape(v*v, v)
        return tau @ y + (exchange @ tj).reshape(v, v)

    def ring_terms(self, q, j, k, tau, tj, gu):
        """Occupied exchange and doubles dressing of Z_JK."""
        st = self.state
        if (q, k) not in self.ring:
            exch, ix = [], []
            for r, l in enumerate(st.cc[q]['occ']):
                kl = st._sp((k, l))
                if k == l or kl < 0:
                    continue
                s = st.S(q, kl)
                exch.append((s, gu[k, l]) if self.fuse else s @ gu[k, l] @ s.T)
                ix.append(r)
            project = _projections if self.fuse else _stack
            self.ring[q, k] = (ix, project(exch) if ix else None)
        ix, exch = self.ring[q, k]
        z = 0.
        v = st.nv(q)
        if ix:
            tmp = (exch.reshape(-1, v) @ tj).reshape(len(ix), v)
            z = -(tau[:, ix] @ tmp)
        groups = defaultdict(list)
        for x in st.lmos[q]:
            for l in (st.so_index.get((x, 0)), st.so_index.get((x, 1))):
                if l is None or l == k or l == j:
                    continue
                jl, kl = st._sp((j, l)), st._sp((k, l))
                groups[st.nv(jl)].append((l, jl, kl))
        for n, rows in groups.items():
            for chunk in _chunks(rows, max(n, v)):
                self.stats['ring_batches'] += 1
                self.stats['ring_pairs'] += len(chunk)
                if getattr(self, 'fuse_ring', False):
                    from .open_ccsd_fused import ring_sum
                    links = [(st.S(q, jl), st.T2[j, l], st.S(jl, kl), gu[k, l], st.S(kl, q))
                             for l, jl, kl in chunk]
                    z = z + ring_sum(links)
                    continue
                left = _stack([st.S(q, jl) for l, jl, kl in chunk])
                amp = _stack([st.T2[j, l] for l, jl, kl in chunk])
                # Only the middle factor depends on the amplitudes.
                terms = [(st.S(jl, kl), gu[k, l], st.S(kl, q)) for l, jl, kl in chunk]
                right = (_ring_right(terms) if self.fuse else
                         _stack([a @ g.T @ b for a, g, b in terms]))
                z = z + .5*(left @ amp @ right).sum(axis=0)
        return z
