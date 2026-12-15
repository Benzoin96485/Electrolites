"""Occupied sums for the local spin-orbital CCSD reverse equations.

Group pairs by their actual virtual rank. Keep the operations seen by
the amplitude transpose linear in the incoming cotangent, so that the
same residual supplies the host derivative and the device GEMM schedule.
"""
from collections import defaultdict

import numpy as np

from . import reverse as ad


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

    def __init__(self, state):
        self.state = state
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
            exchange, labels = [], []
            for l in d['occ']:
                kl = st._sp((k, l))
                if k == l or kl < 0:
                    continue
                ll = st._sp((l, l))
                if (k, l) not in self.singles:
                    self.singles[k, l] = st._Gkl(k, l) @ (st.S(kl, ll) @ st.T1[l])
                fkc = fkc + st.S(ik, kl) @ self.singles[k, l]
                # Pull the exchange into ik before taking its inner
                # product with t_IK. Both occurrences of s are active.
                s = st.S(kl, ik)
                exchange.append(s.T @ st._Kx(k, l).T @ s)
                labels.append(l)
            self.local_fock[key] = fkc, labels, (_stack(exchange) if labels else None)
        fkc, labels, exchange = self.local_fock[key]
        result = sm @ (t @ fkc)
        if labels:
            pair = (dd, tuple(labels))
            if pair not in self.diagonal:
                self.diagonal[pair] = _stack([st.S(dd, st._sp((l, l))) @ st.T1[l] for l in labels])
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
                exch.append(s @ gu[k, l] @ s.T)
                ix.append(r)
            self.ring[q, k] = (ix, _stack(exch) if ix else None)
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
                left = _stack([st.S(q, jl) for l, jl, kl in chunk])
                amp = _stack([st.T2[j, l] for l, jl, kl in chunk])
                # Only the middle factor depends on the amplitudes.
                right = _stack([st.S(jl, kl) @ gu[k, l].T @ st.S(kl, q)
                                for l, jl, kl in chunk])
                z = z + .5*(left @ amp @ right).sum(axis=0)
        return z
