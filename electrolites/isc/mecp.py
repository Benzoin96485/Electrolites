"""Minimum-energy crossing point between two states of different spin (the
n-1 dimensional seam): minimise E1 subject to E1 = E2.

GPU4PySCF's ``nac/mecp.py`` covers only the n-2 conical intersection of
same-spin TDDFT states and raises for ``'n-1'``; this module is the n-1
optimiser SPINKS gets from ORCA's ``SurfCrossOpt``.

The step is the sequential-quadratic-programming split of Harvey's
effective gradient (Harvey et al., Theor. Chem. Acc. 99, 95 (1998);
Bearpark, Robb, Schlegel, Chem. Phys. Lett. 223, 269 (1994)):

* along n = (g1 - g2)/|g1 - g2| a Newton step on the gap,
  -(E1 - E2)/|g1 - g2| n;
* in the seam's tangent space a BFGS step on the Lagrangian gradient
  g_L = g1 - (g1.n) n (= g1 - lam (g1 - g2), lam = g1.n/|dg|, the
  multiplier at which E1 - lam (E1 - E2) is stationary), the BFGS Hessian
  approximating that of the Lagrangian -- the effective Hessian of
  :mod:`electrolites.isc.seam`;

with rigid translations and rotations removed and a trust radius on the
largest atomic displacement.  Convergence follows ORCA's SurfCrossOpt
items (energy change, gap, RMS/max gradient g_L, RMS/max step), with a
tighter default on the gap.

The two states are any callables coords (N, 3) bohr -> (E, gradient
(N, 3)); :func:`scanner` wraps a PySCF or GPU4PySCF SCF object, keeping
each state's orbitals from step to step.
"""
import time
from dataclasses import dataclass, field

import numpy as np

CONV_DEFAULT = {
    'energy': 5e-6,      # Eh, change of E1 between steps
    'gap': 1e-5,         # Eh, |E1 - E2|   (ORCA: 1e-4)
    'grms': 1e-4,        # Eh/bohr, RMS of g_L
    'gmax': 3e-4,        # Eh/bohr
    'srms': 2e-3,        # bohr
    'smax': 4e-3,        # bohr
}


def scanner(mf, spin_square=True):
    """(coords bohr) -> (E, grad) for the SCF object ``mf`` (PySCF or
    GPU4PySCF, any spin), restarting from the previous step's orbitals.
    The returned callable has ``.last`` with E, <S^2> and convergence."""
    sc = mf.nuc_grad_method().as_scanner()
    mol0 = mf.mol

    def run(coords):
        t0 = time.perf_counter()
        mol = mol0.set_geom_(np.asarray(coords), unit='Bohr', inplace=False)
        e, g = sc(mol)
        info = {'energy': float(e), 'converged': bool(sc.base.converged),
                'cycles': getattr(sc.base, 'cycles', None)}
        if spin_square and hasattr(sc.base, 'spin_square'):
            try:
                ss = sc.base.spin_square()[0]
                info['s2'] = float(ss.get() if hasattr(ss, 'get') else ss)
            except Exception:
                pass
        g = g.get() if hasattr(g, 'get') else g
        info['seconds'] = time.perf_counter() - t0
        run.last = info
        return float(e), np.asarray(g, dtype=float)

    run.last = {}
    run.scanner = sc
    return run


def _tr_basis(xyz):
    """Orthonormal (3N, <=6) basis of rigid translations and rotations
    (unweighted Cartesian)."""
    n = len(xyz)
    r = xyz - xyz.mean(axis=0)
    v = np.zeros((3 * n, 6))
    for k in range(3):
        v[k::3, k] = 1.0
        e = np.zeros(3)
        e[k] = 1.0
        v[:, 3 + k] = np.cross(e, r).ravel()
    u, s, _ = np.linalg.svd(v, full_matrices=False)
    return u[:, s > 1e-8 * s[0]]


def _evaluate(state1, state2, x):
    """Both states at ``x``; a state with ``submit``/``result`` (e.g.
    :class:`electrolites.isc.remote.RemoteState` on another GPU) runs
    while the other is computed here."""
    if hasattr(state2, 'submit'):
        state2.submit(x)
        e1, g1 = state1(x)
        e2, g2 = state2.result()
    elif hasattr(state1, 'submit'):
        state1.submit(x)
        e2, g2 = state2(x)
        e1, g1 = state1.result()
    else:
        e1, g1 = state1(x)
        e2, g2 = state2(x)
    return e1, g1, e2, g2


@dataclass
class MECPResult:
    coords: np.ndarray            # bohr
    e1: float
    e2: float
    g1: np.ndarray
    g2: np.ndarray
    converged: bool
    nsteps: int
    history: list = field(default_factory=list)

    @property
    def gap(self):
        return self.e1 - self.e2


def optimize(state1, state2, coords, maxsteps=100, conv=None, trust=0.15,
             hess0=0.5, log=print, callback=None):
    """Locate the MECP from ``coords`` (N, 3) bohr.

    ``state1``, ``state2``: callables coords -> (E, grad (N, 3)).  E1 is
    minimised on the seam (the result is the same whichever is 1).
    ``trust``: largest atomic displacement per step, bohr.  ``hess0``:
    initial Lagrangian Hessian, a scalar times the identity or a (3N, 3N)
    matrix (e.g. an effective Hessian).
    """
    crit = dict(CONV_DEFAULT, **(conv or {}))
    x = np.asarray(coords, dtype=float).copy()
    n3 = x.size
    b = (np.eye(n3) * hess0 if np.isscalar(hess0)
         else np.asarray(hess0, dtype=float).copy())
    hist = []
    e1_old = gl_old = g1_old = dg_old = step = None
    for it in range(maxsteps + 1):
        t0 = time.perf_counter()
        e1, g1, e2, g2 = _evaluate(state1, state2, x)
        wall = time.perf_counter() - t0
        g1, g2 = g1.ravel(), g2.ravel()
        dg = g1 - g2
        ndg = np.linalg.norm(dg)
        nvec = dg / ndg
        z = _tr_basis(x)
        # tangent-space projector: remove n and rigid motions
        q = np.column_stack([z, nvec - z @ (z.T @ nvec)])
        q, _ = np.linalg.qr(q)
        p = np.eye(n3) - q @ q.T
        gl = p @ g1
        lam = (g1 @ nvec) / ndg
        if gl_old is not None and step is not None:
            # Lagrangian gradients at the old and new points, same multiplier
            yv = (g1 - lam * dg) - (g1_old - lam * dg_old)
            sv = step
            sy = sv @ yv
            if sy > 1e-10:
                bs = b @ sv
                b = b + np.outer(yv, yv) / sy - np.outer(bs, bs) / (sv @ bs)
        gap = e1 - e2
        rec = {'step': it, 'e1': e1, 'e2': e2, 'gap': gap,
               'grms': float(np.sqrt(np.mean(gl ** 2))),
               'gmax': float(np.abs(gl).max()), 'dg': ndg,
               'srms': None if step is None else float(np.sqrt(np.mean(step ** 2))),
               'smax': None if step is None else float(np.abs(step).max())}
        rec['seconds'] = wall
        for st, k in ((state1, '1'), (state2, '2')):
            last = getattr(st, 'last', {}) or {}
            for key in ('s2', 'seconds', 'cycles'):
                if last.get(key) is not None:
                    rec[f'{key}_{k}'] = last[key]
        hist.append(rec)
        if log:
            tt = ''
            if 'seconds_1' in rec and 'seconds_2' in rec:
                tt = (f'  {wall:.1f} s (states {rec["seconds_1"]:.1f} / '
                      f'{rec["seconds_2"]:.1f} s)')
            log(f'MECP {it:3d}  E1 {e1:.8f}  gap {gap:+.2e}  |g_L| rms {rec["grms"]:.1e} '
                f'max {rec["gmax"]:.1e}  step max {rec["smax"] or 0:.1e}' + tt)
        if callback:
            callback(x, rec)
        done = (abs(gap) < crit['gap'] and rec['grms'] < crit['grms']
                and rec['gmax'] < crit['gmax'])
        if step is not None:
            done = done and (rec['srms'] < crit['srms'] and rec['smax'] < crit['smax']
                             and abs(e1 - e1_old) < crit['energy'])
        if done:
            return MECPResult(x.reshape(-1, 3), e1, e2, g1.reshape(-1, 3),
                              g2.reshape(-1, 3), True, it, hist)
        if it == maxsteps:
            break
        # tangent step: Newton with the BFGS Hessian restricted to the
        # tangent space (rank-deficient: solve in the projected basis)
        w, v = np.linalg.eigh(p @ b @ p)
        keep = np.abs(w) > 1e-8
        v, w = v[:, keep], w[keep]
        w = np.maximum(np.abs(w), 1e-3)   # keep it a descent direction
        s_t = -v @ ((v.T @ gl) / w)
        s_n = -(gap / ndg) * nvec
        step = s_t + s_n
        step -= z @ (z.T @ step)
        dmax = np.max(np.linalg.norm(step.reshape(-1, 3), axis=1))
        if dmax > trust:
            step *= trust / dmax
        x = x + step.reshape(-1, 3)
        e1_old, gl_old, g1_old, dg_old = e1, gl, g1, dg
    return MECPResult(x.reshape(-1, 3), e1, e2, g1.reshape(-1, 3),
                      g2.reshape(-1, 3), False, maxsteps, hist)
