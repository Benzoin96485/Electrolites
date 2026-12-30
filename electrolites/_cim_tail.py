"""Batched fixed-domain dipole tail and its four orbital sources.

Ragged individual virtual domains are grouped by rank. Only a slab of
unordered pairs is resident at any time. Each spin orbital collects a
single bar per center, occupied Fock element, dipole and virtual Fock block.
"""
import numpy as np

from ._population import host
from .cc_triples import _need
from .dlpno import reverse as ad


class _Bucket:
    """Transitions with equal virtual rank, indexed by original LMO number."""

    def __init__(self, xp, data, ids):
        self.ids = np.asarray(ids)
        self.nodes = [data[i] for i in ids]
        variables = list(zip(*self.nodes))
        self.r = xp.asarray(np.stack([x.v for x in variables[0]]))
        self.d = xp.asarray(np.stack([x.v for x in variables[2]]))
        self.gap = xp.asarray(np.stack([np.diag(v.v)-f.v for _, f, _, v in self.nodes]))
        n, nv = self.gap.shape
        self.br = xp.zeros_like(self.r)
        self.bf = xp.zeros(n)
        self.bd = xp.zeros_like(self.d)
        self.bv = xp.zeros((n, nv, nv))

    def collect(self, nodes, bars):
        blocks = [host(x) for x in (self.br, self.bf, self.bd, self.bv)]
        for variables, row in zip(self.nodes, zip(*blocks), strict=True):
            nodes.extend(variables)
            bars.extend(row)


def _transpose(a):
    return a.swapaxes(-1, -2)


def _slab(xp, a, i, b, j, weight):
    """Differentiate the stationary rectangular dipole functional.

    a[i] is fixed on the first leg. The distinct b[j] on the second
    leg always have *larger* original labels, even in the same bucket.
    """
    r = a.r[i]-b.r[j]
    rr = (r*r).sum(axis=1)
    h = xp.eye(3)-3*r[:, :, None]*r[:, None, :]/rr[:, None, None]
    da, db = a.d[i], b.d[j]
    v = (da.T @ h) @ db
    den = a.gap[i, :, None]+b.gap[j, None, :]
    t = v/den
    scaled = (weight/rr**3)[:, None, None]*t
    e = -(scaled*v).sum(axis=(1, 2))
    df = -(scaled*t).sum(axis=(1, 2))
    a.bf[i] += df.sum()
    b.bf[j] += df
    a.bv[i] += (scaled @ _transpose(t)).sum(axis=0)
    b.bv[j] += _transpose(scaled) @ t
    vbar = -2*scaled
    a.bd[i] += ((h @ db) @ _transpose(vbar)).sum(axis=0)
    b.bd[j] += (h @ da) @ vbar
    # Center motion affects both R^-6 and the angular projector h.
    bh = (da @ vbar) @ _transpose(db)
    z = ((bh+_transpose(bh)) @ r[:, :, None])[:, :, 0]
    dr = (-3/rr)[:, None]*(z+(2*e-(r*z).sum(axis=1)/rr)[:, None]*r)
    a.br[i] += dr.sum(axis=0)
    b.br[j] -= dr
    return e.sum()


def dipole_tail(xp, near, data, weight, diagnostics, max_memory, *, slab_bytes=16 << 20):
    """Scalar energy with a single reverse node for all selected pairs."""
    groups = {}
    gaps = np.full(len(near), np.inf)
    centers = np.zeros((len(near), 3))
    size = 0
    for i, (r, f, d, v) in data.items():
        n = v.shape[0]
        if n:
            groups.setdefault(n, []).append(i)
            gaps[i] = np.min(np.diag(v.v)-f.v)
            centers[i] = r.v
            size += n*n+7*n+7
    if not groups:
        return 0.
    largest = max(groups)
    peak = 8*(3*largest**2+2*largest+64)
    budget = max(peak, min(slab_bytes, len(data)*peak))
    _need(np, max_memory, 8*size, 'CIM dipole sources')
    _need(xp, max_memory, 8*size+4*budget, 'CIM dipole adjoint')
    buckets = {n: _Bucket(xp, data, ids) for n, ids in groups.items()}
    total = xp.zeros(())
    blocks = count = peak_pairs = 0
    for na, a in buckets.items():
        for i, label in enumerate(a.ids):
            for nb, b in buckets.items():
                indices = np.flatnonzero((b.ids > label) & ~near[label, b.ids])
                if not len(indices):
                    continue
                other = b.ids[indices]
                dr = centers[label]-centers[other]
                if (not np.all((dr*dr).sum(axis=1) >= 1e-24)
                        or not np.all(gaps[label]+gaps[other] > 0.)):
                    raise RuntimeError('invalid CIM dipole pair on the fixed graph')
                block = max(1, slab_bytes//(8*(na*nb+na*na+nb*nb+na+nb+64)))
                for start in range(0, len(indices), block):
                    j = xp.asarray(indices[start:start+block])
                    total += _slab(xp, a, i, b, j, weight)
                    blocks += 1
                    count += len(j)
                    peak_pairs = max(peak_pairs, len(j))
    nodes, bars = [], []
    for group in buckets.values():
        group.collect(nodes, bars)
    diagnostics.update(tail_blocks=blocks, tail_pairs=count, largest_tail_batch=peak_pairs)
    return ad.operation(host(total), nodes, lambda seed: tuple(seed*x for x in bars))
