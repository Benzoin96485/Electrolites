"""Canonical GFN linear response about a stable finite-temperature branch."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from .gfn_stability import _Curvature
from .xtb import _integer, _positive


class LinearResponse(_Curvature):
    """Reuse the trace-free GFN curvature for several perturbations."""

    def __init__(self, mf, method, tol, max_cycle, cutoff, threshold, gap_tol, *,
                 freeze_solvent=False):
        mf._check()
        if method not in ('auto', 'dense', 'iterative'):
            raise ValueError("method must be 'auto', 'dense' or 'iterative'")
        if not isinstance(freeze_solvent, bool):
            raise ValueError('freeze_solvent must be a bool')
        self.method = method
        self.tol = _positive('tol', tol)
        self.threshold = _positive('threshold', threshold)
        self.gap_tol = _positive('gap_tol', gap_tol)
        self.max_cycle = _integer('max_cycle', max_cycle, 1)
        cutoff = _positive('cutoff', cutoff)
        # The SLIC warm start and diagnostics belong to the electronic SCF.
        interface = getattr(mf._model.moist, 'interface', None)
        if interface is not None:
            q, info = interface.q, interface.newton_info
            interface.newton_info = info.copy()
        try:
            super().__init__(mf, cutoff, freeze_solvent=freeze_solvent)
        finally:
            if interface is not None:
                interface.q, interface.newton_info = q, info

    def solve(self, rhs):
        """Solve H x = b for each row b and report all relative residuals."""
        if self.n == 0:
            return np.empty_like(rhs), np.inf, np.zeros(len(rhs))
        dense = self.n == 1 or self.method == 'dense' or (self.method == 'auto' and self.n <= 40)
        values, u = self.eigenpairs(self.n if dense else 1, self.method, self.tol, self.max_cycle)
        lowest = float(values[0])
        limit = max(1.e-10, 10*self.tol)
        error = np.linalg.norm(self.action(u[0])-lowest*u[0])
        if not np.isfinite(lowest) or error > limit*(1+abs(lowest)):
            raise RuntimeError('inaccurate GFN curvature eigenpair')
        if lowest <= self.threshold:
            raise RuntimeError('GFN response needs a stable regular branch, '
                               f'lowest scaled curvature {lowest:.6g}')
        if dense:
            x = ((rhs@u.T)/values)@u
        else:
            a = LinearOperator((self.n, self.n), self.action, dtype=float)
            x = np.empty_like(rhs)
            for i, b in enumerate(rhs):
                x[i], info = cg(a, b, rtol=self.tol, atol=0., maxiter=self.max_cycle)
                if info:
                    raise RuntimeError('GFN response did not converge')
        residuals = np.array([np.linalg.norm(self.action(y)-b)/(np.linalg.norm(b) or 1.)
                              for y, b in zip(x, rhs)])
        if not np.isfinite(residuals).all() or np.max(residuals) > limit:
            raise RuntimeError('inaccurate GFN response')
        return x, lowest, residuals
