"""Common-reference rotation DIIS for SmartSCF.

Table 2.26 of the ORCA 7 manual and Kollmar, Int. J. Quantum Chem.
62, 617 (1997), Eqs. 84, 89 and 95–99. The coordinate map is Cayley.
"""
from collections import deque

import numpy as np

from ._population import host
from ._smartscf_start import _coefficients, _shift, _target_block


def _frame(point):
    """Fix a semicanonical reference without rotating a live secant history."""
    m, xp = point.model, point.model.xp
    result = []
    for s, (c, f) in enumerate(zip(point.c, point.fock)):
        u = xp.eye(m.nmo)
        for group in (m.occ_host[s] > 0, m.occ_host[s] == 0):
            idx = xp.asarray(np.flatnonzero(m.free[s] & group))
            if idx.size:
                block = f[idx[:, None], idx]
                u[idx[:, None], idx] = xp.linalg.eigh(.5*(block+block.T))[1]
        result.append(c @ u)
    return result


def _coordinates(model, origin, target):
    """Cayley coordinates of the target determinant in a fixed free space."""
    xp = model.xp
    parts = []
    for s, (c0, c1) in enumerate(zip(origin, target)):
        if model.sizes[s]:
            occ = np.flatnonzero(model.free[s] & (model.occ_host[s] > 0))
            vir = np.flatnonzero(model.free[s] & (model.occ_host[s] == 0))
            free = c0[:, xp.asarray(np.r_[occ, vir])]
            relative = free.T @ model.s1e @ c1[:, xp.asarray(occ)]
            parts.append(_target_block(xp, relative).ravel())
    return xp.concatenate(parts)


def _update(point, frame, bound):
    """Kollmar Eq. 84 at the physical point in its common-reference gauge."""
    m, xp = point.model, point.model.xp
    parts = []
    shift = 0.
    for s, (c, f, ref) in enumerate(zip(point.c, point.fock, frame)):
        if not m.sizes[s]:
            continue
        transform = c.T @ m.s1e @ ref
        block = transform.T @ f @ transform
        a, i = m.pairs[s]
        e = block.diagonal()
        gap = e[a]-e[i]
        coupling = block[a, i]
        delta = _shift(xp, gap, coupling, bound)
        parts.append(-coupling/(gap+delta))
        shift = max(shift, delta)
    return xp.concatenate(parts), shift


def _predict(data, xp):
    """Minimize the norm of the rotation update, extrapolate theta + Q."""
    if len(data) == 1:
        return data[0][0]+data[0][1]
    theta, update = zip(*data)
    q = xp.stack(update)
    weights = _coefficients(host(q @ q.T))
    if weights is None:
        return None
    return xp.asarray(weights) @ (xp.stack(theta)+q)


class KDIIS:
    """Collect on either trigger. Failed mixed proposals return to AO-DIIS."""

    def __init__(self, explicit, bound, collect, start, memory, minimum, start_iter):
        self.explicit = explicit
        self.bound = bound
        self.collect = collect
        self.start = start
        self.minimum = 1 if explicit else minimum
        self.start_iter = start_iter
        self.data = deque(maxlen=memory)
        self.failures = 0
        self.clear()

    def clear(self):
        self.data.clear()
        self.origin = None
        self.launched = False

    def step(self, run, error=None):
        if self.failures >= 2:
            return None
        point, m = run.point, run.model
        peak = float(abs(point.g).max())
        trigger = peak if error is None else min(peak, error)
        if not self.explicit and trigger > self.collect:
            self.clear()
            return None
        if self.origin is None:
            self.origin = _frame(point)
            run.event('collect', kind='modiis', peak=peak, error=error)
        theta = _coordinates(m, self.origin, point.c)
        current = m.rotate(self.origin, theta)
        update, shift = _update(point, current, self.bound)
        self.data.append((theta, update))
        if not self.explicit and (run.macro == 0 or trigger > self.start
                                  or run.macro+1 < self.start_iter):
            return None
        if len(self.data) < self.minimum:
            return None
        if not self.launched:
            run.event('launch', kind='modiis', peak=peak, error=error, vectors=len(self.data))
            self.launched = True
        while len(self.data) >= self.minimum:
            prediction = _predict(self.data, m.xp)
            if prediction is not None:
                delta = prediction-theta
                maximum = float(abs(delta).max())
                if np.isfinite(maximum) and maximum <= self.bound*(1.+1.e-12):
                    target = m.rotate(self.origin, prediction)
                    direction = _coordinates(m, point.c, target)
                    step = run.search(direction, 'modiis', None, 1, vectors=len(self.data),
                                      first_order=float(abs(update).max()), level_shift=shift,
                                      displacement=maximum, error=error)
                    if step is not None:
                        self.failures = 0
                        return step
            self.data.popleft()
            run.event('drop', kind='modiis', vectors=len(self.data))
        # The explicit route retains the one-point update after a rescue.
        # A mixed run can retire a repeatedly failed model and keep AO-DIIS.
        if not self.explicit:
            self.failures += 1
        reason = 'retire' if self.failures >= 2 else 'reset'
        run.event(reason, kind='modiis')
        self.clear()
        return None
