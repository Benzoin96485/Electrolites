"""Galerkin UCCSD on the spin PNOs of a UCIM cluster.

Only the independent doubles live in pair spaces. The full singles and the
dense residual contractions use a common RI metric and the separate virtual
spaces of the parent UHF. There is no assumption of shared spatial orbitals.
"""
from dataclasses import dataclass

import numpy as np
from pyscf.lib import logger

from . import cc_family as cf
from ._ucim_cc import _Integrals
from .cc_triples import Factors, _dress, _need
from .pccsd import _Clusters, _Engine


def _rotate(z, u, v):
    """Rotate the two occupied indices of a spin block, preserving virtuals."""
    if not z.size:
        return z
    m, n = z.shape[:2]
    return (v @ (u @ z.reshape(m, -1)).reshape(m, n, -1)).reshape(z.shape)


def _antisymmetric(x):
    return .5*(x-x.swapaxes(-1, -2))


@dataclass
class _PairBlock:
    """Batch of unordered hole pairs, padded within a single spin class."""
    indices: tuple
    left: object
    right: object
    start: object
    gap_inv: object


def _pair_blocks(job, xp, mp):
    sel = mp.selection
    pao = [c[:, n:].T @ mp.s @ o.p for c, n, o in zip(job.c, job.nocc, mp.orb)]
    blocks = {}
    for s, t in cf._PAIRS:
        ids = [p for p, key in enumerate(sel.pairs) if key[:2] == (s, t)]
        if not ids:
            continue
        nr, nc = np.max([mp.pair[p].t.shape for p in ids], axis=0)
        left = np.zeros((len(ids), len(pao[s]), nr))
        right = np.zeros((len(ids), len(pao[t]), nc)) if s != t else left
        q = np.zeros((len(ids), nr, nc))
        inv = np.zeros_like(q)
        for k, p in enumerate(ids):
            d = mp.pair[p]
            a, b = d.t.shape
            left[k, :, :a] = pao[s][:, sel.columns.dl[p]] @ d.xl
            if s != t:
                right[k, :, :b] = pao[t][:, sel.columns.dr[p]] @ d.xr
            for frame in (left[k, :, :a], right[k, :, :b]):
                if not np.allclose(frame.T @ frame, np.eye(frame.shape[1]), atol=1.e-7, rtol=0.):
                    raise ValueError(f'nonorthonormal PNO frame of pair {sel.pairs[p]}')
            q[k, :a, :b], inv[k, :a, :b] = d.t, 1./d.gap
        ij = tuple(xp.asarray([sel.pairs[p][i] for p in ids]) for i in (2, 3))
        left = xp.asarray(left)
        blocks[s, t] = _PairBlock(ij, left, xp.asarray(right) if s != t else left,
                                  xp.asarray(q if s != t else _antisymmetric(q)), xp.asarray(inv))
    return blocks


class _Projected:
    """Expand a pair-space trial vector and restrict the undivided residual."""

    def __init__(self, job, xp, b, mp):
        eps = [xp.asarray(x) for x in job.eps]
        self.factors = Factors(eps, b, job.nocc)
        self.eng = _Engine(_Integrals(xp, b, job.nocc), eps, False, xp)
        self.cc = _Clusters(self.eng, self.factors)
        self.rot = [xp.asarray(x) for x in job.rotation]
        self.blocks = _pair_blocks(job, xp, mp)
        self.den = [self.factors.gap(s) for s in (0, 1)]

    def start(self):
        return {p: self.blocks[p].start if p in self.blocks else self.eng.xp.empty(0)
                for p in self.eng.pairs()}

    def expand(self, q):
        """Embed each projected pair and rotate the two holes to semicanonical MOs."""
        out = {}
        for p in self.eng.pairs():
            s, t = p
            local = self.eng.xp.zeros(self.eng.v2[p].shape)
            if p in self.blocks:
                block = self.blocks[p]
                i, j = block.indices
                x = block.left @ q[p] @ block.right.swapaxes(1, 2)
                if s == t:
                    x = _antisymmetric(x)
                    local[j, i] = -x
                local[i, j] = x
                local = _rotate(local, self.rot[s].T, self.rot[t].T)
            out[p] = local
        return out

    def restrict(self, p, x):
        """Left and right test frames are the trial PNO frames."""
        s, t = p
        block = self.blocks[p]
        local = _rotate(x, self.rot[s], self.rot[t])[block.indices]
        r = block.left.swapaxes(1, 2) @ local @ block.right
        return r if s != t else _antisymmetric(r)

    def residual(self, t1, q):
        t2 = self.expand(q)
        self.eng.load(*_dress(self.factors, t1))
        # The T1-dressed singles residual is complete. The engine omits
        # D*T2 from its doubles residual. Restore this term in the full
        # virtual space, before using any pair-specific preconditioner.
        r1, r2 = self.eng.full_residual(t2, t1)
        for p in r2:
            if p in self.blocks:
                s, t = p
                r2[p] -= self.den[s][:, None, :, None]*t2[p]
                r2[p] -= self.den[t][None, :, None, :]*t2[p]
                r2[p] = self.restrict(p, r2[p])
            else:
                r2[p] = self.eng.xp.empty(0)
        return r1, r2

    def correction(self, r1, r2):
        delta = r2.copy()
        for p, b in self.blocks.items():
            delta[p] = -b.gap_inv*r2[p]
        return [r/d for r, d in zip(r1, self.den)], delta

    def step(self, t1, q):
        d1, d2 = self.correction(*self.residual(t1, q))
        return [a+d for a, d in zip(t1, d1)], {p: q[p]+d2[p] for p in q}

    def energy(self, t1, q):
        return self.cc.energy(t1, self.expand(q))


def amplitudes(job, xp, b, mp):
    """Return semicanonical singles and doubles at the projected root."""
    o = max(job.nocc)
    v = max(len(e)-n for e, n in zip(job.eps, job.nocc))
    slab = min(v**4, max(1e8, v**3))
    _need(xp, job.max_memory, 8.*(sum(x.size for x in b)+92*(o*v)**2+3*slab),
          'Projected UCCSD of a cluster')
    cc = _Projected(job, xp, b, mp)
    e, ok, it, norm, t1, q = cf._solve(
        cc.eng, cc.step, cc.energy, cc.factors.zero_singles(), cc.start(), job.conv_tol,
        job.conv_tol_normt, job.max_cycle, 8, logger.new_logger(job.mol), 'UCIM-PNO-UCCSD')
    if not ok or not np.isfinite(e):
        raise RuntimeError(f'PNO-UCCSD of a cluster did not converge (|dt| = {norm:.1e})')
    r1, r2 = cc.residual(t1, q)
    residual = float(xp.linalg.norm(cc.eng.pack(r1, r2)))
    # The DIIS driver tests the update *before* extrapolation. Recheck the
    # vector actually returned, including any extrapolation by the last step.
    final = float(xp.linalg.norm(cc.eng.pack(*cc.correction(r1, r2))))
    if not np.isfinite(residual+final) or final > job.conv_tol_normt:
        raise RuntimeError(f'PNO-UCCSD final iterate did not converge (|dt| = {final:.1e})')
    return e, t1, cc.expand(q), it, residual
