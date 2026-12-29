"""Direct RHF local RI IP/EA-EOM-CCSD contractions.

Use the same spaces and back-transformed references as local_eom.
Davidson and its diagonal preconditioner use the retained coordinates
only. solve_local returns reduced vectors. solve also computes the full
residual and supports Dyson amplitudes and refinement.

See docs/M3_LOCAL_EOM_RI.md for scope and memory scaling.
"""
from dataclasses import dataclass, replace
import warnings

import numpy as np

from . import local_eom as le
from . import _local_eom_multiplets as multiplets, _local_eom_overlap
from ._local_eom_external import Analysis, External
from ._local_eom_external_checks import path_warnings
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
    external: External | None = None
    action_bytes: int = 0
    window_separation: float | None = None
    pair_refined: bool = False

    @property
    def total_energies(self):
        return self.e_reference + self.energies

    subspace_cosines = multiplets.subspace_cosines
    _local_score = _local_eom_overlap.score
    in_basis = _local_eom_overlap.in_basis


class Refinement(le.Refinement):
    """Local trajectory including any assignment or estimate warnings."""
    @property
    def warnings(self):
        return path_warnings(self.steps, self.matches)


class _Reduced:
    """Common Davidson, reduced roots and streamed refinement for RI EOM."""

    def __init__(self, reference, sector, *, tile=32, backend=None, ea_cache='auto'):
        self._reference(reference, sector)
        if ea_cache not in ('auto', 'local', 'compact'):
            raise ValueError("ea_cache must be 'auto', 'local' or 'compact'")
        self._project_ea = self.sector == 'EA' and getattr(self, 'mode', 'projected') == 'projected'
        if not self._project_ea and ea_cache != 'auto':
            raise ValueError("ea_cache applies only to projected EA problems")
        self.ea_cache = ea_cache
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
            args = (self._dressed(space), space, self._xp, self.tile)
            if self._project_ea:
                self._op = self._prepare_ea(cls, args)
            else:
                self._op = cls(*args)
            self._space = space
        return self

    def _prepare_ea(self, cls, args):
        if self.backend != 'gpu' or self.ea_cache != 'auto':
            return cls(*args, ea_cache=self.ea_cache)
        try:
            return cls(*args, ea_cache='auto')
        except self._xp.cuda.memory.OutOfMemoryError:
            warnings.warn("Insufficient GPU memory for the automatic EA cache. "
                          "Retrying with ea_cache='compact'.", RuntimeWarning, stacklevel=3)
        # Outside except, the failed operator no longer owns device arrays.
        return cls(*args, ea_cache='compact')

    def release_intermediates(self):
        """Free host setup tensors after projection. Regenerate for diagnostics."""
        self._h = self._fit = None

    @property
    def action_bytes(self):
        """Stored numeric payload of the reduced action and local diagonal."""
        return self._op.nbytes if self._op is not None else 0

    @property
    def ea_cache_info(self):
        """Ladder counts and bytes, or None until a projected EA action exists."""
        return getattr(self._op, 'ea_cache_info', None)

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

    def _measure(self, roots, estimate, min_gap, add=0, coverage=None, amplitude=False,
                 tie_tol=None):
        h = self._dressed(roots.space)
        select = coverage is not None and add
        observer = None
        if estimate or select:
            fock = None
            if estimate:
                fock = self._fit.fock if self._fit is not None else self.reference._fock
            observer = Analysis(roots, fock, min_gap, add if select else 0, coverage, amplitude,
                                tie_tol)
        error, new = self._assess(h, self._op, roots, 0 if select else add, observer=observer)
        external = None
        if observer is not None:
            selected, external = observer.finish()
            if select:
                new = selected
        return replace(roots, full_residual=error, external=external), new

    def solve_local(self, space, nroots=1, *, method='auto', tol=1e-8,
                    max_cycle=100, max_space=30, check_full=False,
                    estimate=False, min_gap=.01, window_gap=None):
        """Get reduced roots. Always check both projected residuals.

        Set check_full to accumulate the omitted-space diagnostic one
        occupied label at a time. estimate=True adds the external Fock
        model and full check. The returned solved energies are unchanged.
        For Dyson properties use solve. A positive window_gap requests
        an additional right-side probe for a cut multiplet or missing root.
        """
        pair_refined = False
        probe = None
        if window_gap is not None:
            _integer(nroots, 'nroots')
            _integer(max_cycle, 'max_cycle')
            _integer(max_space, 'max_space', 2)
            if (method not in ('auto', 'davidson', 'dense') or not np.isfinite(tol)
                    or tol <= 0 or nroots > space.size):
                raise ValueError('invalid local root count, method or tolerance')
            probe = multiplets.window_probe(
                lambda x: self.action(space, x), self.diagonal(space), nroots, window_gap,
                method=method, nsingles=space._offset[0], tol=tol, max_cycle=max_cycle,
                max_space=max_space, memory=self.cc.max_memory)
        if window_gap is not None and (
                method == 'davidson' or (method == 'auto' and space.size > 64)):
            # Use the ordinary reduced Davidson action and preconditioner,
            # retaining both raw sides for a possible two-sided Ritz step.
            args = (None, self.diagonal(space), nroots, tol, max_cycle,
                    max_space, self.cc.max_memory, space._offset[0])

            def action(rows):
                return self.action(space, rows)

            e, r = le._davidson(action, *args)
            el, x = le._davidson(lambda rows: self.action(space, rows, left=True), *args)
            e, r, left, pair_refined = multiplets.checked_pair(e, r, el, x, action, tol)
        else:
            e, r, left = self._vectors(space, nroots, method, tol, max_cycle, max_space)
        separation = multiplets.window_separation(e, probe, window_gap, tol)
        dr = self.action(space, r) - e[:, None]*r
        dl = self.action(space, left, left=True) - e[:, None]*left
        err = np.maximum(le._norm(dr)/le._norm(r), le._norm(dl)/le._norm(left))
        if not np.all(err <= tol):
            raise RuntimeError(f'projected EOM residual {err.max():.3g} exceeds {tol:g}')
        roots = self._roots(space, e, self.e_reference, r, left, err, self.active_mo,
                            action_bytes=self.action_bytes, window_separation=separation,
                            pair_refined=pair_refined)
        if check_full or estimate:
            roots = self._measure(roots, estimate, min_gap)[0]
        return roots

    def refine_local(self, space, nroots=1, *, target=1e-3, add=1, max_steps=10,
                     coverage=None, weight='residual', estimate=False, min_gap=.01,
                     tie_tol=None, **options):
        """Enlarge virtual domains from streamed full-space residuals.

        Optional coverage in (0, 1] selects across domains by residual
        weight per coordinate. weight='amplitude' enables the external
        estimate and ranks first-order amplitudes. Inspect the assignments
        and warnings separately from the actual full residual test.
        Set tie_tol to a relative tolerance on gain per added coordinate
        for a coverage boundary. None preserves the original hard cutoff.
        """
        multiplets.check_tolerance(tie_tol, optional=True)
        add, max_steps = _integer(add, 'add'), _integer(max_steps, 'max_steps')
        if not (np.isfinite(target) and target > 0):
            raise ValueError('target must be finite and positive')
        if coverage is not None and (isinstance(coverage, bool) or not 0 < coverage <= 1):
            raise ValueError('coverage must be in (0, 1]')
        if weight not in ('residual', 'amplitude'):
            raise ValueError("weight must be 'residual' or 'amplitude'")
        if weight == 'amplitude':
            estimate = True
            if coverage is None:
                coverage = 1.
        options.pop('check_full', None)  # Already part of each enlargement pass.
        history, matches = [], []
        for step in range(max_steps):
            roots = self.solve_local(space, nroots, **options)
            full = getattr(space, 'sector_size', space.full_size)
            room = add if step+1 < max_steps and space.size < full else 0
            roots, new = self._measure(roots, estimate, min_gap, room, coverage,
                                       weight == 'amplitude', tie_tol)
            if history:
                matches.append(le.track(history[-1], roots))
            history.append(roots)
            converged = bool(np.all(roots.full_residual <= target))
            if converged or new.size == space.size:
                break
            space = new
        return Refinement(tuple(history), tuple(matches), converged)


class Problem(_Reduced, le.Problem):
    """Cache one projected operator for a fixed fitted RHF ground reference.

    Use a PySCF DFCCSD or Electrolites GPU DFCCSD, including a reference
    from local_eom.back_transform(). Host setup projects the RI blocks.
    The GPU option places the subsequent reduced actions on device.
    Without backend, follow the reference. tile bounds the IP virtual
    panel width or the EA auxiliary batch size. ea_cache='auto' shares RI
    factors on large EA particle legs when storage falls. 'compact' drops
    the work bound and 'local' keeps the original per-hole layout.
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
