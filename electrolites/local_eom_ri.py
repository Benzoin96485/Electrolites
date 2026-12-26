"""Direct RHF local RI IP/EA-EOM-CCSD contractions.

Use the same spaces and back-transformed references as local_eom.
Davidson and its diagonal preconditioner use the retained coordinates
only. solve_local returns reduced vectors. solve also computes the full
residual and supports Dyson amplitudes and refinement.

See docs/M3_LOCAL_EOM_RI.md for scope and memory scaling.
"""
from dataclasses import dataclass, replace

import numpy as np

from . import local_eom as le
from ._local_eom_ri_action import IP, EA
from ._local_eom_ri_factors import Dressed, Factors
from ._local_eom_ri_residual import assess, image
from ._local_eom_space import LocalSpace, _integer


@dataclass(frozen=True)
class LocalRoots:
    """Retained coordinates with optional full residual norms, in hartree."""
    space: LocalSpace
    energies: np.ndarray
    e_reference: float
    right: np.ndarray
    left: np.ndarray
    projected_residual: np.ndarray
    active_mo: np.ndarray
    full_residual: np.ndarray | None = None

    @property
    def total_energies(self):
        return self.e_reference + self.energies

    def _local_score(self, other):
        """Cosines in a shared occupied basis, allowing unrelated virtual frames."""
        a, b = self.space, other.space
        if not np.allclose(a.occupied, b.occupied, rtol=0., atol=1e-12):
            raise ValueError('tracking reduced roots requires the same occupied rotation')
        n = a._offset[0]
        scores = []
        for x, y in ((self.right, other.right), (self.left, other.left)):
            u, v = le._unit(x), le._unit(y)
            z = u[:, :n] @ v[:, :n].T
            for i, (p, q) in enumerate(zip(a.blocks, b.blocks)):
                if not (p.shape[1] and q.shape[1]):
                    continue
                s = p.T @ q
                r = u[:, a._offset[i]:a._offset[i+1]]
                if a.sector == 'IP':
                    projected = r @ s
                else:
                    k = len(s)
                    projected = (s.T @ r.reshape(len(u), k, k) @ s).reshape(len(u), -1)
                z += projected @ v[:, b._offset[i]:b._offset[i+1]].T
            scores.append(z)
        return np.sqrt(abs(scores[0]*scores[1]))


class _Reduced:
    """Common Davidson, reduced roots and streamed refinement for RI EOM."""

    def __init__(self, reference, sector, *, tile=32, backend=None):
        self._reference(reference, sector)
        self.tile = _integer(tile, 'tile')
        if backend is None:
            backend = 'gpu' if self.gpu else 'cpu'
        if backend == 'gpu':
            import cupy as xp
        elif backend == 'cpu':
            xp = np
        else:
            raise ValueError("backend must be 'cpu' or 'gpu'")
        self.backend, self._xp = backend, xp
        self._op = self._space = self._h = None
        self._fit = self._factors()

    def prepare(self, space):
        """Project and cache the operator. Treat input spaces as read only."""
        self._check_space(space)
        if self._space is not space:
            self._space = self._op = None
            cls = self._operators[self.sector]
            self._op = cls(self._dressed(space), space, self._xp, self.tile)
            self._space = space
        return self

    def release_intermediates(self):
        """Free host setup tensors after projection. Regenerate for diagnostics."""
        self._h = self._fit = None

    @property
    def action_bytes(self):
        """Stored numeric payload of the reduced action and local diagonal."""
        return self._op.nbytes if self._op is not None else 0

    def diagonal(self, space):
        """Exact diagonal of the reduced, generally nonsymmetric operator."""
        return self.prepare(space)._op.diagonal.copy()

    def _preconditioner(self, space):
        return None, self.diagonal(space)

    def _image(self, space, rows, left):
        self.prepare(space)
        return self._full_image(self._dressed(space), self._op, space, rows, left)

    def action(self, space, vectors, *, left=False):
        """Apply the retained Jacobian or its transpose to a row or batch."""
        self.prepare(space)
        x = space._rows(vectors, space.size)
        y = self._op.apply(np.atleast_2d(x), left)
        return y[0] if x.ndim == 1 else y

    def solve_local(self, space, nroots=1, *, method='auto', tol=1e-8,
                    max_cycle=100, max_space=30, check_full=False):
        """Get reduced roots. Always check both projected residuals.

        Set check_full to accumulate the omitted-space diagnostic one
        occupied label at a time. For Dyson properties use solve.
        """
        e, r, left = self._vectors(space, nroots, method, tol, max_cycle, max_space)
        dr = self.action(space, r) - e[:, None]*r
        dl = self.action(space, left, left=True) - e[:, None]*left
        err = np.maximum(le._norm(dr)/le._norm(r), le._norm(dl)/le._norm(left))
        if not np.all(err <= tol):
            raise RuntimeError(f'projected EOM residual {err.max():.3g} exceeds {tol:g}')
        roots = self._roots(space, e, self.e_reference, r, left, err, self.active_mo)
        if check_full:
            error, _ = self._assess(self._dressed(space), self._op, roots)
            roots = replace(roots, full_residual=error)
        return roots

    def refine_local(self, space, nroots=1, *, target=1e-3, add=1, max_steps=10, **options):
        """Enlarge virtual domains from streamed full-space residuals.

        Returns a Refinement with reduced roots. As with refine, inspect
        the root assignments separately from the residual stopping test.
        """
        add, max_steps = _integer(add, 'add'), _integer(max_steps, 'max_steps')
        if not (np.isfinite(target) and target > 0):
            raise ValueError('target must be finite and positive')
        options.pop('check_full', None)  # Already part of each enlargement pass.
        history, matches = [], []
        for step in range(max_steps):
            roots = self.solve_local(space, nroots, **options)
            full = getattr(space, 'sector_size', space.full_size)
            room = add if step+1 < max_steps and space.size < full else 0
            residual, new = self._assess(self._dressed(space), self._op, roots, room)
            roots = replace(roots, full_residual=residual)
            if history:
                matches.append(le.track(history[-1], roots))
            history.append(roots)
            converged = bool(np.all(residual <= target))
            if converged or new.size == space.size:
                break
            space = new
        return le.Refinement(tuple(history), tuple(matches), converged)


class Problem(_Reduced, le.Problem):
    """Cache one projected operator for a fixed fitted RHF ground reference.

    Use a PySCF DFCCSD or Electrolites GPU DFCCSD, including a reference
    from local_eom.back_transform(). Host setup projects the RI blocks.
    The GPU option places the subsequent reduced actions on device.
    Without backend, follow the reference. tile bounds the IP virtual
    panel width or the EA auxiliary batch size.
    """

    _operators = {'IP': IP, 'EA': EA}
    _roots = LocalRoots
    _full_image = staticmethod(image)
    _assess = staticmethod(assess)

    def _factors(self):
        return Factors(self.cc, self.active_mo, self.gpu)

    def _dressed(self, space):
        if self._h is None or not np.array_equal(self._h.u, space.occupied):
            self._h = None
            if self._fit is None:
                self._fit = self._factors()
            self._h = Dressed(self._fit, space.occupied, self.sector)
        return self._h


def kernel(reference, space, nroots=1, **options):
    """Solve with the same semantics as local_eom.kernel on a fitted reference."""
    return Problem(reference, space.sector).solve(space, nroots, **options)
