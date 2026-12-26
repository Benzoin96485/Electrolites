"""Optional constrained reference for fragment-resolved charged states.

Use the ordinary fitted CCSD update as a residual provider. Project the
*undivided* equations, with any frozen weak amplitudes held constant.
The original DLPNO solver and its energy accounting are read only.
"""
from copy import copy
from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
from pyscf import lib

from ._local_eom_space import _integer, _rotate


@dataclass(frozen=True)
class Diagnostics:
    """Euclidean residuals with both orders of every like-spin pair included."""
    cycles: int
    coordinates: int
    retained: float
    full: float


class _Coordinates:
    """Map each retained LMO pair to one or two virtual frames."""

    def __init__(self, ref, blocked, eris):
        cc = ref.cc
        self.spin = isinstance(ref.occupied, tuple)
        if self.spin:
            self.u = ref.occupied
            self.pairs = ((0, 0), (0, 1), (1, 1))
            fock = (eris.focka, eris.fockb)
        else:
            self.u = (ref.occupied,)
            self.pairs = ((0, 0),)
            fock = (eris.fock,)
        self.ns = len(self.u)
        self.axes = []
        self.gaps = []
        fo, fv = [], []
        for u, f in zip(self.u, fock):
            n = len(u)
            foo, fvv = f[:n, :n], f[n:, n:]
            gap = foo.diagonal()[:, None]-fvv.diagonal()
            fo.append((u.T @ foo @ u).diagonal())
            fv.append(fvv)
            self.gaps.append(gap)
        for s, t in self.pairs:
            self.gaps.append(lib.direct_sum('ia,jb->ijab', self.gaps[s], self.gaps[t]))
        if any(np.min(abs(x)) < 1e-12 for x in self.gaps):
            raise ValueError('degenerate active CC denominators')
        self.fixed = self._local(cc.t1, cc.t2)
        n = len(ref.strong)

        def frame(i, j, s):
            return ref.blocks[i, j, s] if self.spin else ref.blocks[i*n+j]

        def gap(i, s, q):
            return fo[s][i] - (q.T @ fv[s] @ q).diagonal()

        denominators = []
        for s, u in enumerate(self.u):
            self.fixed[s].fill(0.)
            for i in range(len(u)):
                if not blocked[i, i]:
                    q = frame(i, i, s)
                    self.axes.append((s, i, q, None))
                    denominators.append(gap(i, s, q))
        for b, (s, t) in enumerate(self.pairs, start=self.ns):
            active = ref.strong[:len(self.u[s]), :len(self.u[t])]
            mask = blocked[:len(self.u[s]), :len(self.u[t])]
            self.fixed[b][mask] = 0.
            # A weak non-HF pair keeps the prescribed MP2 or zero completion.
            for i, j in zip(*np.nonzero(active & ~mask)):
                if self.spin and s == t and i == j:
                    self.fixed[b][i, j] = 0.
                    continue
                q, r = frame(i, j, s), frame(i, j, t)
                self.axes.append((b, (i, j), q, r))
                denominators.append((gap(i, s, q)[:, None]+gap(j, t, r)).ravel())
        self.diagonal = np.concatenate(denominators) if denominators else np.empty(0)
        if np.any(abs(self.diagonal) < 1e-10):
            raise ValueError('degenerate projected reference preconditioner')

    def _local(self, t1, t2):
        a, b = (t1, t2) if self.spin else ((t1,), (t2,))
        x = [u.T @ t for u, t in zip(self.u, a)]
        x.extend(_rotate(d, self.u[s], self.u[t]) for d, (s, t) in zip(b, self.pairs))
        return x

    def pack(self, t1, t2):
        x = self._local(t1, t2)
        out = []
        for b, idx, q, r in self.axes:
            v = q.T @ x[b][idx]
            out.append(v if r is None else (v @ r).ravel())
        return np.concatenate(out) if out else np.empty(0)

    def unpack(self, coeff):
        x = [z.copy() for z in self.fixed]
        start = 0
        for b, idx, q, r in self.axes:
            end = start + q.shape[1]*(1 if r is None else r.shape[1])
            w = coeff[start:end]
            x[b][idx] = q @ w if r is None else q @ w.reshape(q.shape[1], r.shape[1]) @ r.T
            start = end
        t1 = tuple(u @ a for u, a in zip(self.u, x))
        t2 = []
        for d, (s, t) in zip(x[self.ns:], self.pairs):
            if s == t:
                if self.spin:
                    d = .5*(d - d.swapaxes(2, 3))
                d = .5*(d + d.transpose(1, 0, 3, 2))
            t2.append(np.ascontiguousarray(_rotate(d, self.u[s].T, self.u[t].T)))
        return (t1, tuple(t2)) if self.spin else (t1[0], t2[0])

    def residual(self, cc, x, eris):
        t1, t2 = self.unpack(x)
        a, b = cc.update_amps(t1, t2, eris)
        if self.spin:
            old, new = t1+t2, a+b
        else:
            old, new = (t1, t2), (a, b)
        raw = tuple(g*(n-o) for g, n, o in zip(self.gaps, new, old))
        if self.spin:
            local = self.pack(raw[:self.ns], raw[self.ns:])
        else:
            local = self.pack(*raw)
        full = np.sqrt(sum(float(np.vdot(y, y)) for y in raw))
        return local, full, t1, t2


def projected_reference(ref, blocked, *, tol, max_cycle):
    """Converge a frozen-domain reference without the excluded fragment pairs."""
    max_cycle = _integer(max_cycle, 'max_cycle')
    if isinstance(tol, bool) or not isinstance(tol, Real) or not np.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be finite and positive')
    cc = copy(ref.cc)
    if hasattr(cc, '_gscf') or cc.level_shift:
        raise ValueError('expected an unshifted host DF reference')
    eris = cc.ao2mo()
    p = _Coordinates(ref, blocked, eris)
    x = p.pack(cc.t1, cc.t2)
    diis = lib.diis.DIIS()
    diis.space = 8
    scale = 1.
    for it in range(1, max_cycle+1):
        residual, full, t1, t2 = p.residual(cc, x, eris)
        norm = float(np.linalg.norm(residual))
        if not np.isfinite(full):
            raise RuntimeError('nonfinite fragment reference residual')
        if norm <= tol:
            break
        # PySCF discards eigenvalues of the DIIS Gram matrix below
        # 1e-14. Restart with a common error scale for the final digits.
        if scale*norm < 1e-5:
            scale = 1./norm
            diis = lib.diis.DIIS()
            diis.space = 8
        x = diis.update(x + residual/p.diagonal, xerr=scale*residual)
    else:
        raise RuntimeError(f'fragment reference residual {norm:.3g} exceeds {tol:g}')
    cc.t1, cc.t2 = t1, t2
    cc.l1 = cc.l2 = None
    cc.converged = cc.converged_lambda = False
    cc.e_corr = float(cc.energy(t1, t2, eris))
    e = float(cc.e_hf+cc.e_corr)
    if not np.isfinite(e):
        raise RuntimeError('nonfinite constrained CCSD energy')
    if p.spin:
        blocks = {key: np.empty((len(q), 0)) if blocked[key[:2]] else q
                  for key, q in ref.blocks.items()}
    else:
        blocks = tuple(np.empty((len(q), 0)) if skip else q
                       for skip, q in zip(blocked.ravel(), ref.blocks))
    new = replace(ref, cc=cc, blocks=blocks, strong=ref.strong & ~blocked,
                  e_reference=e, e_corrected=e)
    return new, Diagnostics(it, len(x), norm, float(full))
