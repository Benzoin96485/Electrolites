"""Unrestricted canonical CC on one CIM cluster and projected (T) shares."""
import numpy as np
from pyscf.lib import logger

from . import cc_family as cf
from ._population import host
from .cc_triples import Factors, _ein, _need, _outer


class _Integrals(cf._Factored):
    def ladder(self, t, s, u):
        # A cluster can have no occupied or no virtual orbitals of one spin.
        if not t.size:
            return t.copy()
        return super().ladder(t, s, u)


def amplitudes(job, xp, b):
    """pCCSD(1,1,1) is ordinary CCSD. Use the existing unrestricted
    equations for semicanonical UHF. Both spin blocks use the same metric.
    """
    from .pccsd import _Clusters, _Engine

    no = job.nocc
    eps = [xp.asarray(x) for x in job.eps]
    o, v = max(no), max(len(e)-n for e, n in zip(eps, no))
    slab = min(v**4, max(1e8, v**3))
    _need(xp, job.max_memory, 8.*(sum(x.size for x in b)+78*(o*v)**2+3*slab),
          'UCCSD of a cluster')
    f = Factors(eps, b, no)
    eng = _Engine(_Integrals(xp, b, no), eps, False, xp)
    cc = _Clusters(eng, f)
    e, ok, _, norm, t1, t2 = cf._solve(
        eng, cc.step, cc.energy, f.zero_singles(), eng.start(), job.conv_tol,
        job.conv_tol_normt, job.max_cycle, 8, logger.new_logger(job.mol), 'CIM-UCCSD')
    if not ok or not np.isfinite(e):
        raise RuntimeError(f'UCCSD of a cluster did not converge (|dt| = {norm:.1e})')
    return e, t1, t2


def _expand(xp, b, no, nv, t1, t2):
    """Spin-orbital tensors with all occupied indices first in their own
    alpha, beta order, and likewise for virtuals. Return only the blocks
    needed by (T). No four-virtual block is expanded."""
    o, v, rank = sum(no), sum(nv), b[0].shape[-1]
    oo = xp.zeros((o, o, rank))
    ov = xp.zeros((o, v, rank))
    vv = xp.zeros((v, v, rank))
    a = (slice(None, no[0]), slice(no[0], None))
    r = (slice(None, nv[0]), slice(nv[0], None))
    singles = xp.zeros((o, v))
    doubles = xp.zeros((o, o, v, v))
    for s, n in enumerate(no):
        i, p, bs = a[s], r[s], b[s]
        oo[i, i] = bs[:n, :n]
        ov[i, p] = bs[:n, n:]
        vv[p, p] = bs[n:, n:]
        singles[i, p] = t1[s]
        doubles[i, i, p, p] = t2[s, s]
    i, j = a
    p, q = r
    doubles[i, j, p, q] = t2[0, 1]
    doubles[j, i, p, q] = -t2[0, 1].transpose(1, 0, 2, 3)
    doubles[i, j, q, p] = -t2[0, 1].transpose(0, 1, 3, 2)
    doubles[j, i, q, p] = t2[0, 1].transpose(1, 0, 3, 2)
    g = _outer(oo, ov).transpose(0, 2, 1, 3)
    ooov = g-g.transpose(1, 0, 2, 3)
    g = _outer(ov, ov).transpose(0, 2, 1, 3)
    oovv = g-g.transpose(0, 1, 3, 2)
    g = _outer(ov, vv).transpose(0, 2, 1, 3)
    ovvv = g-g.transpose(0, 1, 3, 2)
    return singles, doubles, ooov, oovv, ovvv


def _terms(j, k, t, d, ooov, oovv, ovvv):
    """Connected W and W+V for (i,j,k). Cyclic sums over occupied and
    virtual indices complete the antisymmetry of each numerator."""
    w = _ein('ae,iecb->iabc', d[j, k], ovvv)
    w += _ein('iae,ecb->iabc', d[k], ovvv[j])
    w += _ein('iae,ecb->iabc', d[:, j], ovvv[k])
    w -= _ein('imbc,ma->iabc', d, ooov[j, k])
    w -= _ein('mbc,ima->iabc', d[j], ooov[k])
    w -= _ein('mbc,ima->iabc', d[k], ooov[:, j])
    v = t[:, :, None, None]*oovv[j, k]
    v += t[j, :, None, None]*oovv[k, :, None]
    v += t[k, :, None, None]*oovv[:, j, None]

    def cyclic(z):
        return z+z.transpose(0, 2, 3, 1)+z.transpose(0, 3, 1, 2)

    w = cyclic(w)
    return w, w+cyclic(v)


def triples(job, xp, b, t1, t2):
    """Project the open occupied index of W/D and W+V back onto the LMOs.
    The four columns count beta spins in the occupied triple. Values include
    1/36 and both orders of the contracted occupied pair j,k."""
    no = job.nocc
    nv = tuple(len(e)-n for n, e in zip(no, job.eps))
    o, v = sum(no), sum(nv)
    out = np.zeros((o, 4))
    if sum(map(min, no, nv)) < 3:
        return out
    _need(xp, job.max_memory, 8.*(
        (o*o+o*v+v*v)*b[0].shape[-1] + 2*o**3*v + 4*(o*v)**2 + 10*o*v**3),
        'Projected (T) of a cluster')
    args = _expand(xp, b, no, nv, t1, t2)
    eo = xp.asarray(np.concatenate([e[:n] for e, n in zip(job.eps, no)]))
    ev = xp.asarray(np.concatenate([e[n:] for e, n in zip(job.eps, no)]))
    sv = xp.arange(v) >= nv[0]
    count = sv.astype(xp.int8)[:, None, None]+sv[:, None]+sv
    eabc = ev[:, None, None]+ev[:, None]+ev
    # Unlike spin gaps can have either sign. Restrict to the conserving
    # virtual sector *before* division and exclude all spin-forbidden zeros.
    ids = [xp.flatnonzero(count.ravel() == n) for n in range(4)]
    sums = [eabc.ravel()[a] for a in ids]
    m = [xp.zeros((4, n, n)) for n in no]
    slices = slice(None, no[0]), slice(no[0], None)
    for j in range(o):
        for k in range(j):
            w, z = _terms(j, k, *args)
            for s, sl in enumerate(slices):
                q = s+int(j >= no[0])+int(k >= no[0])
                if min(no[0], nv[0]) < 3-q or min(no[1], nv[1]) < q:
                    continue
                x = w[sl].reshape(no[s], -1)[:, ids[q]]
                y = z[sl].reshape(no[s], -1)[:, ids[q]]
                x /= (eo[sl]+eo[j]+eo[k])[:, None]-sums[q]
                m[s][q] += x @ y.T
            del w, z
    for s, sl in enumerate(slices):
        u = xp.asarray(job.rotation[s])
        out[sl] = host(((u @ m[s])*u).sum(axis=2).T)/18
    if not np.isfinite(out).all():
        raise FloatingPointError('nonfinite projected (T) energy')
    return out
