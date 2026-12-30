"""Packed CCSDTQ iteration with DIIS and optional matrix-free Newton steps."""

from dataclasses import dataclass

import numpy as np
from pyscf.lib import logger

from ._population import host


@dataclass(frozen=True)
class Iteration:
    cycle: int
    e_corr: float
    residual_norm: float
    update: str


class _DIIS:
    """Normalize the error vectors before solving the affine least squares."""

    def __init__(self, xp, space, size):
        self.xp = xp
        self.count = 0
        self.trials = xp.empty((space, size))
        self.errors = xp.empty_like(self.trials)
        self.scale = np.empty(space)
        self.gram = np.empty((space, space))

    def update(self, trial, step):
        cap = len(self.scale)
        if cap < 2:
            return trial
        length = float(self.xp.linalg.norm(step))
        if length == 0:
            return trial
        i = self.count % cap
        self.count += 1
        n = min(self.count, cap)
        self.scale[i] = length
        self.trials[i] = trial
        self.errors[i] = step / length
        v = host(self.errors[:n] @ self.errors[i])
        self.gram[:n, i] = self.gram[i, :n] = v
        if n == 1:
            return trial
        constraint = self.scale[:n].min() / self.scale[:n]
        mat = np.zeros((n + 1, n + 1))
        mat[:n, :n] = self.gram[:n, :n]
        mat[:n, n] = mat[n, :n] = constraint
        rhs = np.zeros(n + 1)
        rhs[n] = 1.0
        c = np.linalg.lstsq(mat, rhs, rcond=1e-12)[0][:n] * constraint
        if abs(c.sum() - 1.0) > 1e-6 or np.linalg.norm(c) > 1e4:
            self.count = 0
            return trial
        return self.xp.asarray(c) @ self.trials[:n]


def _newton(op, c, f, gap, norm, space):
    """One right-preconditioned GMRES cycle. The zero entry is never varied."""
    xp = op.xp
    size = min(space, len(f) - 1)
    q = xp.empty((size + 1, len(f)))
    q[0] = -f / norm
    q[0, 0] = 0.0
    h = np.zeros((size + 1, size))
    right = np.zeros(size + 1)
    right[0] = norm
    target = norm * max(1e-6, min(0.1, norm**0.5))
    for k in range(1, size + 1):
        w = op.derivative(c, f, q[k - 1] / gap)
        w[0] = 0.0
        basis = q[:k]
        for _ in range(2):
            projection = basis @ w
            w -= projection @ basis
            h[:k, k - 1] += host(projection)
        beta = h[k, k - 1] = float(xp.linalg.norm(w))
        hk = h[: k + 1, :k]
        b = right[: k + 1]
        coeff = np.linalg.lstsq(hk, b, rcond=None)[0]
        if beta < 1e-14 or np.linalg.norm(b - hk @ coeff) < target:
            break
        q[k] = w / beta
    return (xp.asarray(coeff) @ basis) / gap


def solve(calc, op, t):
    """Iterate until both the energy change and full residual norm pass."""
    log = logger.Logger(calc.mf.stdout, calc.verbose)
    xp = op.xp
    gap = op.gap.copy()
    gap[0] = 1.0
    for b in op.layout.blocks[1:]:
        if b.rank <= op.layout.order:
            gap[b.start : b.stop] += calc.level_shift * b.rank
    nvec = min(calc.diis_space, calc.max_cycle, len(t))
    diis = _DIIS(xp, nvec if calc.newton_after != 0 else 0, len(t))
    previous = np.inf
    history = []
    c, f = op.evaluate(t)
    for cycle in range(1, calc.max_cycle + 1):
        energy, norm = float(f[0]), float(xp.linalg.norm(f[1:]))
        if not np.isfinite(energy) or not np.isfinite(norm):
            raise RuntimeError(f'nonfinite {calc._label} energy or residual')
        converged = norm < calc.conv_tol_residual and abs(energy - previous) < calc.conv_tol
        end = converged or cycle == calc.max_cycle
        newton = calc.newton_after is not None and cycle > calc.newton_after
        mode = 'end' if end else 'newton' if newton else 'diis' if calc.diis_space > 1 else 'jacobi'
        history.append(Iteration(cycle, energy, norm, mode))
        log.info('%s cycle %3d  E_corr = %.13f  |R| = %.4e  %s',
                 calc._label, cycle, energy, norm, mode)
        if end:
            break
        previous = energy
        if newton and norm > 0:
            # Newton replaces DIIS, so release the extrapolation vectors
            # before allocating a basis and a second rank-six ket.
            if len(diis.scale):
                diis = _DIIS(xp, 0, len(t))
            step = _newton(op, c, f, gap, norm, calc.newton_space)
            # Backtrack on the projected residual. At a stalled step use
            # a fresh preconditioned update.
            factor = calc.damping
            c = None
            for _ in range(7):
                trial = t + factor * step
                c1, f1 = op.evaluate(trial)
                if float(xp.linalg.norm(f1[1:])) < norm:
                    t, c, f = trial, c1, f1
                    del c1, f1
                    break
                del c1, f1
                factor *= 0.5
            else:
                step = None
            if step is not None:
                continue
        step = -f / gap
        step[0] = 0.0
        t = diis.update(t + calc.damping * step, step)
        del c
        c, f = op.evaluate(t)
    return converged, tuple(history), t
