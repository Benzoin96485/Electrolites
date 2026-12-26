"""Spin-conserving EE-EOM-UCCSD on a fixed QRO or ROHF pair reference.

All vectors use independent determinant coordinates in a fixed occupied
LMO frame. The projection never mixes alpha and beta particle spaces.
"""
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.linalg import block_diag

from . import local_ueom_pair as pair
from ._local_ee_davidson import lowest
from ._local_ee_graph import GraphControls, optional_backend, wrap
from ._local_ee_pair_links import batch_limit
from ._local_eom_external_checks import path_warnings
from ._local_eom_space import _integer
from ._local_uee_pair_direct import Direct
from ._local_uee_pair_external import External, FockModel
from ._local_uee_pair_refine import assess
from ._local_uee_pair_space import SPINS, Space
from .local_ee_pair import _dense
from .local_eom import track
from .ueom_dyson import _pair

__all__ = ['Problem', 'Roots', 'Path', 'Space', 'External', 'track']


@dataclass(frozen=True)
class Roots:
    """Reduced right and optional biorthogonal left rows in one EE space."""
    space: Space
    e_reference: float
    energies: np.ndarray
    right: np.ndarray
    left: np.ndarray | None
    singles_weight: np.ndarray
    projected_residual: np.ndarray
    _reference: pair.PairReference = field(repr=False, compare=False)
    full_residual: np.ndarray | None = None
    cache_bytes: int = 0
    absorption: object = None
    external: External | None = None

    @property
    def total_energies(self):
        return self.e_reference+self.energies

    @property
    def active_mo(self):
        cc = self._reference.cc
        return block_diag(*(c[:, m] for c, m in zip(cc.mo_coeff, cc.get_frozen_mask())))

    def subspace_cosines(self, other, indices, other_indices=None, *, left=False):
        """Principal cosines between equal-size root spans on this reference.

        Use zero-based index sequences. This compares determinant subspaces
        without assigning individual labels within a degenerate multiplet.
        """
        if not isinstance(other, Roots) or other._reference is not self._reference:
            raise ValueError('use neutral roots on the same reference')

        def frame(roots, which):
            rows = roots.left if left else roots.right
            if rows is None:
                raise ValueError('the comparison needs both sets of left roots')
            idx = np.asarray(which)
            if (idx.ndim != 1 or idx.dtype.kind not in 'iu' or not idx.size
                    or np.any(idx < 0) or np.any(idx >= len(rows)) or len(set(idx)) != len(idx)):
                raise ValueError('supply distinct zero-based root indices')
            _, w, v = np.linalg.svd(rows[idx], full_matrices=False)
            if w[-1] <= 1e-12*w[0]:
                raise ValueError('linearly dependent EE root span')
            return v

        a = frame(self, indices)
        b = frame(other, indices if other_indices is None else other_indices)
        if len(a) != len(b):
            raise ValueError('supply equally many roots on both sides')
        gram = a @ self.space.project(other.space, b).T
        return np.minimum(np.linalg.svd(gram, compute_uv=False), 1.)

    def _local_score(self, other):
        if (self.left is None) != (other.left is None):
            raise ValueError('use the same left-vector option for both root sets')

        def overlap(x, y):
            x = x/np.linalg.norm(x, axis=1, keepdims=True)
            y = y/np.linalg.norm(y, axis=1, keepdims=True)
            return np.abs(x @ self.space.project(other.space, y).T)

        right = overlap(self.right, other.right)
        return right if self.left is None else np.sqrt(right*overlap(self.left, other.left))


@dataclass(frozen=True)
class Path:
    """Full residuals control stopping. Inspect warnings for root assignments."""
    steps: tuple[Roots, ...]
    target: float

    @property
    def matches(self):
        return tuple(track(a, b) for a, b in zip(self.steps, self.steps[1:]))

    @property
    def warnings(self):
        return path_warnings(self.steps, self.matches)

    @property
    def converged(self):
        return bool(np.all(self.steps[-1].full_residual <= self.target))


def _diagonal(h, space):
    """Approximate gaps from dressed one-body blocks in the relevant bases."""
    z = np.empty((1, space.size))
    for s in SPINS:
        o = np.diag(h.u[s] @ h.fo[s] @ h.u[s].T)
        z[0, space.ss[s]] = (np.diag(h.fv[s])[None, :]-o[:, None]).ravel()
    for p in space.pairs:
        if p.size:
            s, t, i, j = p.key
            a, b = (np.diag(q.T @ h.fv[u] @ q) for u, q in ((s, p.q), (t, p.r)))
            value = a[:, None]+b[None, :]-h.fo[s][i, i]-h.fo[t][j, j]
            space._put(z, p, value[None])
    return z[0]


def _check_steps(target, add, coverage, max_steps, low=0):
    _integer(add, 'add')
    _integer(max_steps, 'max_steps', low)
    if not np.isfinite(target) or target <= 0:
        raise ValueError('target must be finite and positive')
    if isinstance(coverage, bool) or not 0 < coverage <= 1:
        raise ValueError('coverage must be in (0, 1]')


class Problem(GraphControls):
    """Neutral spin-conserving commutator in the ground occupied frame."""
    def __init__(self, reference, *, tile=32, mode='direct', backend='cpu', cache_mb=None,
                 graph_mb=None, batch_mb=None):
        self._batch = batch_limit(mode, batch_mb)
        optional = optional_backend(mode, backend, graph_mb)
        p = pair.Problem(reference, 'IP', tile=tile, mode=mode,
                         backend='cpu' if optional else backend)
        self.reference, self.mode, self.tile = reference, mode, tile
        self.max_memory = float(reference.cc.max_memory)
        limit = .5*self.max_memory if cache_mb is None else cache_mb
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError('cache_mb must be finite and positive')
        self._limit, self._xp = int(limit*1e6), optional or p._xp
        self._h = p._dressed(None)
        self.clear_cache()

    def local_space(self):
        """Strong-pair particle frames and all active singles."""
        return Space.from_reference(self.reference)

    def full_space(self):
        """All active neutral determinants through double excitations."""
        return Space.from_reference(self.reference, full=True)

    def clear_cache(self):
        self._space = self._op = self._direct = self._diag = None

    @property
    def cache_bytes(self):
        """Retained projected links, excluding RI and ground-amplitude arrays."""
        return getattr(self._op, 'nbytes', 0)

    def prepare(self, space):
        if self._space is not None and space is self._space:
            return self
        if (not isinstance(space, Space)
                or space.nvir != tuple(x.shape[1] for x in self.reference.singles)
                or any(not np.array_equal(x, y) for x, y in
                       zip(space.occupied, self.reference.occupied))):
            raise ValueError('incompatible UHF EE dimensions or ground occupied frame')
        self.clear_cache()
        self._direct = Direct(self._h, space, self.tile)
        if self.mode == 'projected':
            from ._local_uee_pair_projected import Projected
            op = Projected(self._h, space, self.tile, self._xp, self._limit, self._batch)
            self._op = wrap(op, self._xp)
        else:
            self._op = self._direct
        self._diag = _diagonal(self._h, space)
        self._space = space
        return self

    def action(self, space, rows, *, left=False):
        """Apply the reduced Jacobian or its algebraic transpose."""
        self.prepare(space)
        x = space._rows(rows)
        y = self._op.apply(np.atleast_2d(x), left)
        return y[0] if x.ndim == 1 else y

    def absorption(self, roots, *, bra=None, tol=1e-9, max_cycle=100, check_full=False):
        """Contract active spin densities for paired roots and a fixed-T bra.

        If bra is omitted, reuse the preparation of the excited-state space
        to solve its bra equation. check_full adds a full bra residual.
        """
        from ._local_uee_pair_density import absorption
        return absorption(self, roots, bra=bra, tol=tol, max_cycle=max_cycle,
                          check_full=check_full)

    def _assess(self, roots, estimate, min_gap, add=0, coverage=1., amplitude=False,
                tie_tol=1e-12):
        model = FockModel(roots, min_gap, amplitude and add > 0) if estimate else None
        error, larger = assess(self._direct, (roots.right, roots.left), energies=roots.energies,
                               add=add, coverage=coverage, model=model, tie_tol=tie_tol)
        return replace(roots, full_residual=error,
                       external=model.finish() if model else None), larger

    def estimate(self, roots, *, min_gap=.01):
        """Estimate omitted pair contributions to existing paired EE roots."""
        if not isinstance(roots, Roots) or roots._reference is not self.reference:
            raise ValueError('use paired EE roots on this reference')
        self.prepare(roots.space)
        return self._assess(roots, True, min_gap)[0].external

    def solve(self, space, nroots=1, *, method='davidson', tol=1e-8, max_cycle=100,
              max_space=40, left=False, check_full=False, properties=False,
              estimate=False, min_gap=.01):
        """Lowest spin-conserving roots in the specified determinant space.

        Pass properties='fixed_t' to solve for a bra in the same space
        or supply a local_ueom_pair_dyson.Bra with its own domains.
        estimate=True requests both sides, their full residuals and a
        separate external Fock estimate at the solved energies.
        """
        if estimate:
            left = True
        bra = None
        if properties is not False:
            from .local_ueom_pair_dyson import Bra
            if isinstance(properties, Bra) and properties.reference is self.reference:
                bra = properties
            elif not isinstance(properties, str) or properties != 'fixed_t':
                raise ValueError("use properties='fixed_t' or a Lambda bra on this reference")
            left = True
        for n, name in ((nroots, 'nroots'), (max_cycle, 'max_cycle'), (max_space, 'max_space')):
            _integer(n, name)
        if method not in ('dense', 'davidson') or not np.isfinite(tol) or tol <= 0:
            raise ValueError('invalid EE method or tolerance')
        self.prepare(space)
        if nroots > space.size:
            raise ValueError('nroots exceeds the EE space')

        def side(transpose):
            def apply(rows):
                return self._op.apply(rows, transpose)

            if method == 'dense':
                e, x = _dense(apply, space.size, nroots, self.max_memory)
            else:
                e, x = lowest(apply, self._diag, nroots, tol*.5, max_cycle,
                              self.max_memory, space.ns, max_space)
            return e, x/np.linalg.norm(x, axis=1, keepdims=True)

        e, r = side(False)
        error = np.linalg.norm(self.action(space, r)-e[:, None]*r, axis=1)
        dual = None
        if left:
            el, x = side(True)
            dual = _pair(e, r, el, x)
            z = self.action(space, dual, left=True)-e[:, None]*dual
            error = np.maximum(error, np.linalg.norm(z, axis=1)/np.linalg.norm(dual, axis=1))
        if not np.all(error <= tol):
            raise RuntimeError(f'EE residuals {error} exceed tolerance')
        weights = np.sum(r[:, :space.ns]**2, axis=1)
        roots = Roots(space, self.reference.e_reference, e, r, dual, weights, error,
                      self.reference, cache_bytes=self.cache_bytes)
        if check_full or estimate:
            roots = self._assess(roots, estimate, min_gap)[0]
        if properties is not False:
            a = self.absorption(roots, bra=bra, tol=min(tol, 1e-9), max_cycle=max_cycle,
                                check_full=check_full)
            roots = replace(roots, absorption=a)
        return roots

    def refine(self, space, nroots=1, *, target, add=1, max_steps=10, coverage=1.,
               weight='residual', estimate=False, min_gap=.01, tie_tol=1e-12, **options):
        """Grow both particle frames by the leading omitted residual modes.

        coverage sets the fraction of candidate squared weight retained
        each step. The initial equal-spin wedge needs at least two vectors.
        weight='amplitude' enables the external estimate and uses estimated
        first-order vectors for selection. Stopping uses raw full residuals.
        tie_tol is the relative squared-weight tolerance at the coverage
        boundary, applied after the per-leg cap.
        """
        _check_steps(target, add, coverage, max_steps)
        if isinstance(tie_tol, bool) or not 0 <= tie_tol < 1:
            raise ValueError('tie_tol must be in [0, 1)')
        if weight not in ('residual', 'amplitude'):
            raise ValueError("weight must be 'residual' or 'amplitude'")
        if weight == 'amplitude':
            estimate = True
        if estimate:
            options['left'] = True
        if 'check_full' in options:
            raise ValueError('refine always checks full residuals')
        steps = []
        for i in range(max_steps+1):
            roots = self.solve(space, nroots, **options)
            roots, larger = self._assess(roots, estimate, min_gap, add if i < max_steps else 0,
                                         coverage, weight == 'amplitude', tie_tol)
            steps.append(roots)
            if np.all(roots.full_residual <= target) or larger.size <= space.size:
                break
            space = larger
        return Path(tuple(steps), target)
