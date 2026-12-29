"""Projected singlet and triplet EE-EOM-CCSD on RHF pair amplitudes.

Only ordered excitation pair blocks and active singles enter an iteration.
The default direct action and full residual diagnostics use occupied strips.
See docs/M3_LOCAL_EE_PAIR.md for the coordinates and fixed-T conventions.
"""
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.linalg import eig

from . import _local_eom_multiplets as multiplets, local_eom_pair as pair
from ._local_ee_davidson import lowest, real_rows
from ._local_ee_graph import GraphControls, optional_backend, wrap
from ._local_ee_pair_direct import Direct
from ._local_ee_pair_external import External, FockModel
from ._local_ee_pair_links import batch_limit
from ._local_ee_pair_projected import Projected
from ._local_ee_pair_refine import Bulk
from ._local_ee_pair_space import Space
from ._local_eom_external_checks import path_warnings
from ._local_eom_space import _integer
from ._local_steom_pair_solver import diagonal
from .local_eom import track
from .ueom_dyson import _pair

__all__ = ['Problem', 'Roots', 'Path', 'Space', 'External', 'track']


@dataclass(frozen=True)
class Roots:
    """Reduced rows with left @ right.T = I where left roots were requested."""
    space: Space
    e_reference: float
    energies: np.ndarray
    right: np.ndarray
    left: np.ndarray | None
    singles_weight: np.ndarray
    projected_residual: np.ndarray
    _reference: pair.PairReference = field(repr=False, compare=False)
    full_residual: np.ndarray | None = None
    absorption: object = None
    external: External | None = None
    cache_bytes: int = 0
    window_separation: float | None = None
    pair_refined: bool = False

    @property
    def total_energies(self):
        return self.e_reference+self.energies

    @property
    def triplet(self):
        return self.space.triplet

    @property
    def active_mo(self):
        cc = self._reference.cc
        return cc.mo_coeff[:, cc.get_frozen_mask()]

    subspace_cosines = multiplets.subspace_cosines

    def _local_score(self, other):
        """Physical cosine scores with reduced-frame overlaps on both legs."""
        if (self.left is None) != (other.left is None):
            raise ValueError('both root sets must use the same left-vector option')

        def normalized(roots, left):
            sp = roots.space
            x = sp.metric(roots.left, inverse=True) if left else roots.right
            return x/np.sqrt(np.sum(sp.metric(x)*x, axis=1, keepdims=True))

        def overlap(left):
            x = self.space.metric(normalized(self, left))
            y = self.space.project(other.space, normalized(other, left))
            return np.abs(x @ y.T)

        right = overlap(False)
        return right if self.left is None else np.sqrt(right*overlap(True))


@dataclass(frozen=True)
class Path:
    """Steps of a residual-controlled solve, with explicit convergence status."""
    steps: tuple[Roots, ...]
    target: float

    @property
    def matches(self):
        """One assignment per step. Inspect accepted before labeling roots."""
        return tuple(track(a, b) for a, b in zip(self.steps, self.steps[1:]))

    @property
    def warnings(self):
        """Close roots, estimated crossings and changes in state assignment."""
        return path_warnings(self.steps, self.matches)

    @property
    def converged(self):
        return bool(np.all(self.steps[-1].full_residual <= self.target))


def _diagonal(h, space):
    """Singles approximation and local particle-hole energy gaps."""
    z = np.empty(space.size)
    z[:space.ns] = diagonal(h, space.triplet).ravel()
    for p in space.pairs:
        if not p.size:
            continue
        v = (p.q.T @ h.lv @ p.q).diagonal()
        e = v[:, None]+v[None, :]-h.lo[p.i, p.i]-h.lo[p.j, p.j]
        if p.i == p.j:
            z[p.ab] = e[np.tril_indices(len(v), -int(space.triplet))]
        else:
            z[p.ab] = e.ravel()
            if space.triplet:
                z[p.aa] = e[np.tril_indices(len(v), -1)]
    return z


def _dense(apply, n, want, max_memory):
    if n*n*8 > max_memory*1e6/8:
        raise MemoryError('use Davidson for this EE dimension')
    mat = np.empty((n, n))
    for i in range(0, n, 8):
        width = min(8, n-i)
        mat[:, i:i+width] = apply(np.eye(width, n, k=i)).T
    w, x = eig(mat)
    keep = np.argsort(w.real, kind='stable')[:want]
    return real_rows(w[keep], x[:, keep].T)


class Problem(GraphControls):
    """Fixed-T EE Jacobian in one spin sector. Use the same ground LMO frame."""
    def __init__(self, reference, *, triplet=False, tile=32, mode='direct', backend='cpu',
                 cache_mb=None, graph_mb=None, batch_mb=None):
        if not isinstance(triplet, bool):
            raise ValueError('triplet must be a bool')
        self._batch = batch_limit(mode, batch_mb)
        optional = optional_backend(mode, backend, graph_mb)
        p = pair.Problem(reference, 'IP', tile=tile, mode=mode,
                         backend='cpu' if optional else backend)
        self.reference, self.triplet, self.mode = reference, triplet, mode
        self.max_memory = float(reference.cc.max_memory)
        limit = .5*self.max_memory if cache_mb is None else cache_mb
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError('cache_mb must be finite and positive')
        self._limit, self._xp = int(limit*1e6), optional or p._xp
        h = self._h = p._dressed(None)
        h.c = h.vv-h.t.T @ h.ov
        self.clear_cache()

    def local_space(self):
        """Retain the reference strong-pair PNO frames."""
        return Space(self.reference.local_space('IP'), self.triplet)

    def full_space(self):
        """All physical EE coordinates, at unchanged ground amplitudes."""
        return Space(self.reference.full_space('IP'), self.triplet)

    def clear_cache(self):
        self._space = self._op = self._direct = self._diag = None

    @property
    def cache_bytes(self):
        """Projected link payload only, excluding device copies of ground factors."""
        return getattr(self._op, 'nbytes', 0)

    def prepare(self, space):
        if self._space is not None and space is self._space:
            return self
        if (not isinstance(space, Space) or space.triplet != self.triplet
                or (space.nocc, space.nvir) != self._h.t.shape
                or not np.array_equal(space.occupied, self.reference.occupied)):
            raise ValueError('incompatible EE spin, dimensions or ground occupied frame')
        self.clear_cache()
        self._direct = Direct(self._h, space)
        if self.mode == 'direct':
            self._op = self._direct
        else:
            op = Projected(self._h, space, self._xp, self._limit, self._batch)
            self._op = wrap(op, self._xp)
        self._diag = _diagonal(self._h, space)
        self._space = space
        return self

    def action(self, space, rows, *, left=False):
        """Apply the reduced operator or its algebraic transpose."""
        self.prepare(space)
        x = space._rows(rows)
        y = self._op.apply(np.atleast_2d(x), left)
        return y[0] if x.ndim == 1 else y

    def absorption(self, roots, *, bra=None, tol=1e-9, max_cycle=100, check_full=False):
        """Singlet transition densities with the physical fixed-T ground bra.

        Supply a local_eom_pair_dyson.Bra with independent particle domains
        or solve in the excited-state domains, reusing this projection.
        check_full measures the full residual of a newly solved bra.
        """
        if not isinstance(roots, Roots):
            raise ValueError('use paired singlet roots on this reference')
        from ._local_ee_pair_density import absorption
        return absorption(self, roots, tol, max_cycle, physical=True, bra=bra,
                          check_full=check_full)

    def _assess(self, roots, estimate, min_gap, add=0, coverage=None, amplitude=False,
                tie_tol=None):
        select = Bulk(roots.space, add, coverage, tie_tol) if coverage is not None and add else None
        model = FockModel(roots, min_gap, select if amplitude else None) if estimate else None
        observers = tuple(x for x in (model, None if amplitude else select) if x is not None)
        error, larger = self._direct.assess(roots, 0 if select else add, observers=observers)
        external = model.finish() if model else None
        return (replace(roots, full_residual=error, external=external),
                select.finish() if select else larger)

    def solve(self, space, nroots=1, *, method='davidson', tol=1e-8, max_cycle=100,
              max_space=40, left=False, check_full=False, properties=False,
              estimate=False, min_gap=.01, window_gap=None):
        """Lowest EE roots with optional fixed-T singlet moments or a separate
        external contribution. The estimate never changes the solved energies.
        window_gap optionally checks a further root before the main solve.

        properties='fixed_t' uses the connected commutator adjoint.
        'fixed_t_bra' includes the disconnected singles residual in the
        ground bra equation. A supplied physical Bra can use other domains.
        """
        for n, name in ((nroots, 'nroots'), (max_cycle, 'max_cycle'), (max_space, 'max_space')):
            _integer(n, name)
        if method not in ('dense', 'davidson') or not np.isfinite(tol) or tol <= 0:
            raise ValueError('invalid EE method or tolerance')
        physical, bra = False, None
        if properties is not False:
            from .local_eom_pair_dyson import Bra
            if isinstance(properties, Bra) and properties.reference is self.reference:
                physical, bra = True, properties
            elif isinstance(properties, str) and properties in ('fixed_t', 'fixed_t_bra'):
                physical = properties == 'fixed_t_bra'
            else:
                raise ValueError("use properties='fixed_t', 'fixed_t_bra' or a Lambda bra "
                                 "on this reference")
            if self.triplet:
                raise NotImplementedError('moments are available for singlets only')
        self.prepare(space)
        if nroots > space.size:
            raise ValueError('nroots exceeds the EE space')

        probe = multiplets.window_probe(
            lambda x: self._op.apply(x, False), self._diag, nroots, window_gap, method=method,
            nsingles=space.ns, tol=tol, max_cycle=max_cycle, max_space=max_space,
            memory=self.max_memory)

        def side(transpose):
            def apply(rows):
                return self._op.apply(rows, transpose)

            if method == 'dense':
                e, x = _dense(apply, space.size, nroots, self.max_memory)
            else:
                e, x = lowest(apply, self._diag, nroots, tol*.5, max_cycle,
                              self.max_memory, space.ns, max_space)
            x /= np.linalg.norm(x, axis=1)[:, None]
            return e, x

        e, r = side(False)
        pair_refined = False
        dual = None
        if left or properties or estimate:
            el, x = side(True)
            if window_gap is None:
                dual = _pair(e, r, el, x)
            else:
                e, r, dual, pair_refined = multiplets.checked_pair(
                    e, r, el, x, lambda v: self.action(space, v), tol)
        separation = multiplets.window_separation(e, probe, window_gap, tol)
        err = np.linalg.norm(self.action(space, r)-e[:, None]*r, axis=1)
        if dual is not None:
            z = self.action(space, dual, left=True)-e[:, None]*dual
            err = np.maximum(err, np.linalg.norm(z, axis=1)/np.linalg.norm(dual, axis=1))
        if not np.all(err <= tol):
            raise RuntimeError(f'EE residuals {err} exceed tolerance')
        norm = np.sum(r*space.metric(r), axis=1)
        weights = 2*np.sum(r[:, :space.ns]**2, axis=1)/norm
        roots = Roots(space, self.reference.e_reference, e, r, dual, weights, err, self.reference,
                      cache_bytes=self.cache_bytes,
                      window_separation=separation, pair_refined=pair_refined)
        if check_full or estimate:
            roots = self._assess(roots, estimate, min_gap)[0]
        if physical:
            result = self.absorption(roots, bra=bra, tol=min(tol, 1e-9), max_cycle=max_cycle,
                                     check_full=check_full)
            roots = replace(roots, absorption=result)
        elif properties:
            from ._local_ee_pair_density import absorption
            roots = replace(roots, absorption=absorption(self, roots, tol, max_cycle))
        return roots

    def refine(self, space, nroots=1, *, target, add=1, max_steps=10, coverage=None,
               weight='residual', estimate=False, min_gap=.01, tie_tol=None, **options):
        """Enlarge domains by residual SVD. Optional coverage in (0, 1] ranks
        directions across all pairs by squared residual weight per coordinate.
        weight='amplitude' enables the external estimate and ranks first-order
        amplitudes instead. Both modes stop on the actual full residual.
        Set tie_tol to a relative tolerance on gain per added coordinate
        for a coverage boundary. None preserves the original hard cutoff.
        """
        multiplets.check_tolerance(tie_tol, optional=True)
        if not np.isfinite(target) or target <= 0:
            raise ValueError('target must be finite and positive')
        if coverage is not None and (isinstance(coverage, bool) or not 0 < coverage <= 1):
            raise ValueError('coverage must be in (0, 1]')
        if weight not in ('residual', 'amplitude'):
            raise ValueError("weight must be 'residual' or 'amplitude'")
        if weight == 'amplitude':
            estimate = True
            if coverage is None:
                coverage = 1.
        _integer(add, 'add')
        _integer(max_steps, 'max_steps', 0)
        if 'check_full' in options:
            raise ValueError('refine always checks full residuals')
        if estimate:
            options['left'] = True
        steps = []
        for i in range(max_steps+1):
            roots = self.solve(space, nroots, **options)
            roots, larger = self._assess(roots, estimate, min_gap,
                                        add if i < max_steps else 0, coverage,
                                        weight == 'amplitude', tie_tol)
            steps.append(roots)
            # The first virtual in a triplet diagonal pair adds no
            # coordinates, but the following step can make it active.
            if np.all(roots.full_residual <= target) or np.array_equal(
                    larger.domains.ranks, space.domains.ranks):
                break
            space = larger
        return Path(tuple(steps), target)
