"""Shared Pulay mixer for orthonormal valence-space SCF."""
import numpy as np

from ._population import host


class _DIIS:
    """Pulay extrapolation of both spin blocks using a joint residual."""
    def __init__(self, xp, size):
        self.xp, self.size = xp, size
        self.values, self.errors = [], []

    def update(self, value, error):
        xp = self.xp
        if len(self.values) == self.size:
            self.values.pop(0)
            self.errors.pop(0)
        self.values.append(value)
        self.errors.append(error.ravel())
        if len(self.values) == 1:
            return value
        r = xp.stack(self.errors)
        g = host(r @ r.T)
        scale = max(float(g.max()), 1.e-30)
        n = len(g)
        b = np.ones((n+1, n+1))
        b[:n, :n] = g/scale
        b[n, n] = 0.
        rhs = np.zeros(n+1)
        rhs[n] = 1.
        weights = np.linalg.lstsq(b, rhs, rcond=1e-13)[0][:-1]
        return xp.tensordot(xp.asarray(weights), xp.stack(self.values), axes=1)
