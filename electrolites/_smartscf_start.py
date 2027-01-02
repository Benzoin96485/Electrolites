"""Full diagonalization, AO-DIIS and Camp–King steps for SmartSCF.

Only accepted physical points enter the AO history. The history is local
to one run and is independent of the projected and quasi-Newton solvers.
"""
from collections import deque

import numpy as np

from ._population import host


def _commutator(point):
    """F and FPS - SPF in the fixed free AO span for each spin.

    The dual free orbitals S C embed the physical MO Fock blocks in AO
    coordinates. This equals the ordinary AO expression for a complete
    unconstrained basis, and projects out frozen directions otherwise.
    """
    model = point.model
    focks, errors = [], []
    for s, (c, f, occ) in enumerate(zip(point.c, point.fock, model.occ)):
        idx = model.xp.asarray(np.flatnonzero(model.free[s]))
        y = model.s1e @ c[:, idx]
        block = f[idx[:, None], idx]
        n = occ[idx]
        focks.append(y @ block @ y.T)
        errors.append(y @ (block*n - n[:, None]*block) @ y.T)
    return model.xp.stack(focks), model.xp.stack(errors)


def _target_block(xp, target):
    """Minimal occupied/virtual Cayley block to reach a target projector."""
    # X_occ = U cos(theta) V^T. Then X_virt V = W sin(theta) and
    # K_vo = 2 W tan(theta/2) U^T, including at theta = pi/2.
    n = target.shape[1]
    u, cosine, vt = xp.linalg.svd(target[:n], full_matrices=False)
    k = (target[n:] @ vt.T)*(2./(1.+cosine))
    return k @ u.T


def _shift(xp, gap, coupling, bound):
    required = xp.maximum(abs(coupling)/bound, 1.e-6)
    return max(0., float((required-gap).max()))


def _diagonalize(xp, f, occupied, bound):
    """Occupied/virtual Cayley block to reach the shifted Fock determinant.

    Rotate to a semicanonical frame *only* to choose the common level
    shift. SVD aligns the target occupied subspace to the current frame,
    avoiding spurious gauge rotations and singular inverse overlaps.
    """
    n = occupied
    shift = coefficient = 0.
    if bound is not None:
        eo, u = xp.linalg.eigh(f[:n, :n])
        ev, v = xp.linalg.eigh(f[n:, n:])
        coupling = abs(v.T @ f[n:, :n] @ u)
        gap = ev[:, None] - eo
        shift = _shift(xp, gap, coupling, bound)
        coefficient = float((coupling/(gap+shift)).max())
        if shift:
            f = f.copy()
            f[n:, n:] += shift*xp.eye(len(ev))
    target = xp.linalg.eigh(f)[1][:, :n]
    return _target_block(xp, target), shift, coefficient


def _direction(point, focks, bound):
    """Free occupied columns first, then free virtuals in model.pack order."""
    m = point.model
    xp = m.xp
    parts = []
    shift = coefficient = 0.
    for s, (c, f) in enumerate(zip(point.c, focks)):
        if not m.sizes[s]:
            continue
        occ = np.flatnonzero((m.occ_host[s] > 0) & m.free[s])
        vir = np.flatnonzero((m.occ_host[s] == 0) & m.free[s])
        free = c[:, xp.asarray(np.r_[occ, vir])]
        mat = free.T @ f @ free
        k, delta, ratio = _diagonalize(xp, .5*(mat+mat.T), len(occ), bound)
        parts.append(k.ravel())
        shift = max(shift, delta)
        coefficient = max(coefficient, ratio)
    return xp.concatenate(parts), dict(level_shift=shift, first_order=coefficient)


def _coefficients(gram, best=None):
    """Constrained least squares, optionally favoring the lowest energy."""
    n = len(gram)
    scale = abs(gram).max()
    if not np.isfinite(scale) or not scale:
        return None
    b = np.ones((n+1, n+1))
    b[:-1, :-1] = gram/scale + 1.e-14*np.eye(n)
    # A positive diagonal penalty on all but the best energy leaves
    # the Pulay form positive semidefinite even for dependent errors.
    if best is not None:
        other = np.arange(n) != best
        b[np.arange(n)[other], np.arange(n)[other]] *= 1.05
    b[-1, -1] = 0.
    try:
        coef = np.linalg.solve(b, np.eye(n+1)[-1])[:-1]
    except np.linalg.LinAlgError:
        return None
    return coef if np.max(abs(coef)) <= 10. else None


class Opening:
    """Projected AO Fock history with one optional plateau rescue."""

    def __init__(self, memory, bound, camp_king, mo=None):
        self.data = deque(maxlen=memory)
        self.mo = mo
        self.bound = bound
        self.camp_king = camp_king
        self.restarted = False

    def clear(self):
        self.data.clear()
        if self.mo is not None:
            self.mo.clear()

    def extrapolate(self, run):
        xp = run.model.xp
        while len(self.data) > 1:
            energies, focks, errors = zip(*self.data)
            r = xp.stack(errors).reshape(len(errors), -1)
            coef = _coefficients(host(r @ r.T), np.argmin(energies))
            if coef is not None:
                return xp.tensordot(xp.asarray(coef), xp.stack(focks), axes=1)
            self.data.popleft()
            run.event('drop', kind='aodiis', vectors=len(self.data))
        return None

    def step(self, run):
        point = run.point
        explicit = self.mo is not None and self.mo.explicit
        if explicit and run.macro:
            return self.mo.step(run)
        fock, error = _commutator(point)
        peak = float(abs(error).max())
        if not explicit:
            self.data.append((point.energy, fock, error))
            if self.mo is not None:
                dx = self.mo.step(run, peak)
                if dx is not None:
                    return dx
        mixed = self.extrapolate(run)
        if mixed is not None:
            direction, info = _direction(point, mixed, self.bound)
            dx = run.search(direction, 'aodiis', None, 1, error=peak,
                            vectors=len(self.data), **info)
            if dx is not None:
                return dx
            self.data.clear()
            run.event('reset', kind='aodiis')
        direction, info = _direction(point, fock, self.bound)
        return run.search(direction, 'fdii', None, 10, error=peak, **info)

    def restart(self, run):
        """Try a fresh Fock history once before the plateau rescue."""
        if self.restarted:
            return False
        self.clear()
        self.restarted = True
        explicit = self.mo is not None and self.mo.explicit
        run.event('relaunch', kind='modiis' if explicit else 'aodiis', trigger='stagnation')
        return True

    def rescue(self, run, reason):
        """Try the unshifted physical Fock endpoint, then shorter Cayley steps."""
        if not self.camp_king:
            return None
        self.camp_king = False
        run.event('rescue', kind='camp_king', trigger=reason)
        self.clear()
        fock, _ = _commutator(run.point)
        direction, _ = _direction(run.point, fock, None)
        return run.search(direction, 'camp_king', None, 6)
