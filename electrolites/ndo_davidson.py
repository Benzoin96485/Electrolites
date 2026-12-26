"""Block Davidson solver for molecular valence CIS and real SCF stability.

Only trial vectors and their images are retained in the singles space.
Projected matrices are bounded by max_space. See docs/M6_NDO_DAVIDSON.md.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from ._ndo_response import _Action
from ._population import host

__all__ = ['DavidsonInfo', 'DavidsonConvergenceError']


@dataclass(frozen=True)
class DavidsonInfo:
    """Iteration statistics for A or A+B, before stability curvature scaling.

    The requested residuals and guard residuals are Euclidean norms in Eh.
    A converged projected problem alone cannot certify the absence of a
    lower eigenvector orthogonal to the trial space. boundary_degenerate
    reports a small gap after the last requested root. It is None when the
    spectrum is truncated and guard_roots=0. workspace_mb is an estimate.
    """
    dimension: int
    iterations: int
    matvecs: int
    restarts: int
    initial_space: int
    peak_space: int
    block_size: int
    workspace_mb: float
    residuals: np.ndarray
    guard_energies: np.ndarray
    guard_residuals: np.ndarray
    boundary_degenerate: bool | None

    @property
    def full_space(self):
        return self.peak_space == self.dimension


class DavidsonConvergenceError(RuntimeError):
    """Failed solve with the last Ritz values and residuals for inspection."""

    def __init__(self, reason, energies, diagnostics, tol):
        self.energies = energies
        self.diagnostics = diagnostics
        norms = np.r_[diagnostics.residuals, diagnostics.guard_residuals]
        self.unresolved = np.flatnonzero(norms > tol)+1
        super().__init__(f'valence Davidson {reason} after {diagnostics.iterations} cycles, '
                         f'unresolved roots including guards {self.unresolved.tolist()}, '
                         f'max residual {max(norms):.3e} Eh')


def _positive_integer(x, name, low=1):
    if isinstance(x, bool) or not isinstance(x, Integral) or x < low:
        raise ValueError(f'{name} must be an integer >= {low}')
    return int(x)


def _workspace(mf, size, space, batch, tile):
    """Estimate simultaneous AO, trial, projection and diagonal buffers in MB."""
    n, ns = mf.nao, len(mf._occupied)
    pair = mf._eri.ndim == 6
    width = mf._eri.shape[2] if pair else 1
    padded = mf.mol.natm*width if pair else n
    products = padded*width
    resident = mf._eri.size*(3 if pair else 1)+n*n*(4+ns*3)
    if not pair:
        for ids, eri in mf._local:
            resident += 2*eri.size
            products = max(products, ids.shape[0]*ids.shape[1]**2)
    vectors = 6*size*space+8*space**2
    apply = batch*ns*(5*n*n+(5*padded**2 if pair else 0))
    diagonal = products*(3*tile+3*n)
    return 8e-6*(resident+vectors+max(apply, diagonal))


def _orthogonalize(xp, y, previous):
    """Twice project normalized trial rows and discard linearly dependent ones."""
    norms = xp.linalg.norm(y, axis=1)
    y = y/xp.maximum(norms, 1.e-30)[:, None]
    if len(previous):
        for _ in range(2):
            y -= (y @ previous.T) @ previous
    # The correction block can be rank deficient at an exact degeneracy.
    # Only its small Gram matrix is factored on the host.
    gram = host(y @ y.T)
    if not np.all(np.isfinite(gram)):
        raise RuntimeError('nonfinite valence Davidson correction block')
    weight, vec = np.linalg.eigh(gram)
    keep = weight > 1.e-12
    if not np.any(keep):
        return y[:0]
    q = xp.asarray((vec[:, keep]/np.sqrt(weight[keep])).T) @ y
    if len(previous):
        q -= (q @ previous.T) @ previous
    # Correct the conditioning lost by taking the Gram matrix.
    tri = np.linalg.cholesky(host(q @ q.T))
    return xp.asarray(np.linalg.solve(tri, np.eye(len(tri)))) @ q


def _iterate(action, diagonal, nroots, target, *, max_cycle, max_space, nguess,
             tol, seed, workspace_mb):
    """Lowest eigenpairs of a symmetric row-block operator, with thick restarts."""
    xp, n = action.xp, action.size
    rng = np.random.default_rng(seed)
    v = xp.empty((max_space, n))
    av = xp.empty_like(v)
    # Pure coordinate seeds can miss a whole invariant subspace even when
    # their residuals vanish. Give each direction broad support and include
    # independent random probes beyond the low-diagonal candidates.
    starts = xp.asarray(rng.standard_normal((nguess, n))*(.03/np.sqrt(n)))
    low = max(target, nguess-3)
    starts[xp.arange(low), xp.argsort(diagonal)[:low]] += 1.
    initial = _orthogonalize(xp, starts, v[:0])
    del starts
    if len(initial) < target:
        raise RuntimeError('insufficient independent valence Davidson guesses')
    used = peak = matvecs = len(initial)
    v[:used] = initial
    av[:used] = action(initial)
    del initial
    restarts = 0

    def diagnostics():
        cut = None if nroots < n else False
        if len(values) > nroots:
            cut = bool(values[nroots]-values[nroots-1] <= max(10*tol, 1e-8))
        return DavidsonInfo(n, cycle, matvecs, restarts, nguess, peak, action.block_size,
                            workspace_mb, norms[:nroots].copy(), values[nroots:].copy(),
                            norms[nroots:].copy(), cut)

    for cycle in range(1, max_cycle+1):
        h = v[:used] @ av[:used].T
        e, rotation = xp.linalg.eigh(.5*(h+h.T))
        coeff = rotation[:, :target].T
        x = coeff @ v[:used]
        ax = coeff @ av[:used]
        values = host(e[:target])
        r = ax-e[:target, None]*x
        norms = host(xp.linalg.norm(r, axis=1))
        if not np.isfinite(norms).all():
            raise RuntimeError('nonfinite valence Davidson residual')
        if max(norms) <= tol:
            # Independently reapply the operator after any restarts.
            r = action(x)-e[:target, None]*x
            matvecs += target
            norms = host(xp.linalg.norm(r, axis=1))
            if max(norms) <= tol:
                return e[:nroots].copy(), x[:nroots].T.copy(), diagnostics()
        if cycle == max_cycle or used == n:
            break

        active = xp.asarray(np.flatnonzero(norms > tol))
        denom = e[active, None]-diagonal
        denom = xp.copysign(xp.maximum(abs(denom), 1.e-3), denom)
        trial = r[active]/denom
        # Early unpreconditioned Krylov directions help expose collective
        # low states whose individual transition diagonals are all high.
        if cycle <= 3:
            trial = xp.concatenate((trial, r[active]))
        if used+len(trial) > max_space and max_space < n:
            retain = max(target, min(used, max_space//2, target+max(4, target//2)))
            basis = rotation[:, :retain].T
            v[:retain] = basis @ v[:used]
            av[:retain] = basis @ av[:used]
            used = retain
            restarts += 1
        available = max_space-used
        extra = _orthogonalize(xp, trial[:available], v[:used])
        if not len(extra):
            extra = _orthogonalize(xp, r[active][:available], v[:used])
        if not len(extra):
            raise DavidsonConvergenceError('stagnated', values, diagnostics(), tol)
        stop = used+len(extra)
        v[used:stop] = extra
        av[used:stop] = action(extra)
        matvecs += len(extra)
        used = stop
        peak = max(peak, used)

    raise DavidsonConvergenceError('did not converge', values, diagnostics(), tol)


def _prepare(mf, blocks, mult, nroots, *, static=False, tol=1e-8, max_cycle=120,
             max_space=None, block_size=8, nguess=None, guard_roots=2, seed=8731):
    """Prepare the response operator for Davidson and the optional adjoint solve.

    tol bounds every Ritz residual in Eh, including guard_roots additional
    states. max_space limits basis rows and block_size limits simultaneous
    AO actions. nguess and seed control randomized initial directions.
    """
    size = sum(gap.size for _, _, gap in blocks)
    if not isinstance(tol, Real) or isinstance(tol, bool) or not 0 < tol < np.inf:
        raise ValueError('tol must be a positive finite residual norm')
    max_cycle = _positive_integer(max_cycle, 'max_cycle')
    batch = min(size, _positive_integer(block_size, 'block_size'))
    target = min(size, nroots+_positive_integer(guard_roots, 'guard_roots', 0))
    seed = _positive_integer(seed, 'seed', 0)
    if max_space is None:
        max_space = max(48, 6*target+12)
    space = min(size, _positive_integer(max_space, 'max_space', min(size, target+1)))
    limit = space if space == size else space-1
    if nguess is None:
        nguess = min(limit, max(12, 2*target+6))
    if _positive_integer(nguess, 'nguess', target) > limit:
        raise ValueError(f'nguess too large for the available subspace (maximum {limit})')
    tile = min(size, 256)
    mb = _workspace(mf, size, space, batch, tile)
    while mb > mf.max_memory and (batch > 1 or tile > 1):
        batch, tile = max(1, batch//2), max(1, tile//2)
        mb = _workspace(mf, size, space, batch, tile)
    if mb > mf.max_memory:
        raise MemoryError(f'valence Davidson needs approximately {mb:.2f} MB, exceeds max_memory')
    op = _Action(mf, blocks, mult, static=static, block_size=batch, tile=tile)
    controls = dict(nroots=nroots, target=target, max_cycle=max_cycle,
                    max_space=space, nguess=nguess, tol=tol, seed=seed, workspace_mb=mb)
    return op, op.diagonal(), controls


def solve(mf, blocks, mult, nroots, *, static=False, **options):
    """Diagonalize the response directly from its action and exact diagonal."""
    op, diagonal, controls = _prepare(mf, blocks, mult, nroots, static=static, **options)
    return _iterate(op, diagonal, **controls)
