"""Sequential physical-space ADC(2) solves with hard locking."""
from dataclasses import dataclass

import numpy as np

from ._adc_lanczos import Lanczos, _layout, _next


@dataclass(frozen=True)
class Rootwise:
    """Controls for adc_ee.solve(..., solver=Rootwise(...)).

    Each search targets one Ritz vector. max_space bounds active rows,
    excluding the previously locked roots. max_cycle counts steps per
    root across restarts. max_memory includes locked storage in the
    estimated solver workspace, in decimal MB.
    """
    method: str = 'davidson'
    max_space: int = 40
    max_cycle: int = 500
    max_memory: float | None = None

    def __post_init__(self):
        if not isinstance(self.method, str) or self.method not in ('davidson', 'lanczos'):
            raise ValueError("Rootwise method must be 'davidson' or 'lanczos'")
        if self.max_space is None:
            raise ValueError('max_space must be a positive integer')
        self._limits()

    def _limits(self):
        return Lanczos(max_space=self.max_space, block_size=2, max_cycle=self.max_cycle,
                       max_memory=self.max_memory)


def _project(x, locked):
    """Rows of locked are orthonormal in physical coordinates."""
    if len(locked):
        return x - (x @ locked.T) @ locked
    return x


def _ritz(q, aq, xp):
    small = q @ aq.T
    if not bool(xp.isfinite(small).all()) or float(abs(small-small.T).max()) > 1.e-8:
        raise ArithmeticError('nonfinite or nonsymmetric rootwise projection')
    return xp.linalg.eigh(.5*(small+small.T))


def _search(sigma, diag, order, storage, images, index, controls, tol, rng, xp):
    """Obtain a single low Ritz vector in the complement of earlier locks."""
    n = len(diag)
    active = n-index
    cap = min(len(images), active)
    width = min(2, active)
    locked = storage[:index]
    basis = storage[index:index+cap]
    # Distinct local probes allow more than one direction in a degenerate
    # space even if the diagonal hints point to the same physical state.
    trial = (.05/np.sqrt(n))*rng.standard_normal((width, n))
    trial[xp.arange(width), order[index:index+width]] += 1.
    block, lost = _next(trial, locked, width, rng, xp)
    del trial
    size = peak = actions = restarts = 0
    for step in range(1, int(controls.max_cycle)+1):
        start = size
        size += len(block)
        peak = max(size, peak)
        basis[start:size] = block
        for j in range(start, size):
            images[j] = sigma(basis[j].copy())
        actions += size-start
        q, aq = basis[:size], images[:size]
        w, c = _ritz(q, aq, xp)
        x = c[:, 0] @ q
        raw = c[:, 0] @ aq-w[0]*x
        r = _project(raw, locked)
        norm = float(xp.linalg.norm(r))
        if norm < tol:
            # The next lock is tested again with a fresh image during
            # the final Rayleigh-Ritz refinement in the entire locked span.
            storage[index] = x
            return dict(energy=float(w[0]), projected_residual=norm,
                        full_residual=float(xp.linalg.norm(raw)), steps=step,
                        matvecs=actions, peak_space=peak, restarts=restarts, deflated=lost)
        if size == active or step == controls.max_cycle:
            break
        if controls.method == 'lanczos':
            candidates = aq[start:]
        else:
            # Davidson's diagonal correction and the raw residual probe
            # the same one-root problem. The latter can expose a low level
            # disconnected from the lowest diagonal coordinates.
            denom = w[0]-diag
            correction = r / xp.where(abs(denom) > 1.e-8, denom, 1.e-8)
            candidates = xp.stack((correction, r))
        # The projection includes the locks and the complete old basis,
        # even when we are about to discard Ritz vectors at a restart.
        block, missing = _next(candidates, storage[:index+size], min(width, active-size), rng, xp)
        lost += missing
        if size+len(block) > cap:
            keep = min(4, cap-width)
            rotation = c[:, :keep].T
            basis[:keep] = rotation @ q
            images[:keep] = rotation @ aq
            size = keep
            restarts += 1
    raise RuntimeError(f'rootwise {controls.method} failed on root {index+1} after {step} steps '
                       f'({restarts} restarts, projected residual {norm:.3g})')


def _refine(sigma, locked, tol, xp):
    """Remove lock-order dependence, then test the original eigenproblem."""
    # Rebuild the restricted matrix with fresh images of all locks. The
    # small rotation is shared by complete multiplets and isolated roots.
    images = xp.empty_like(locked)
    for i, v in enumerate(locked):
        images[i] = sigma(v.copy())
    energies, c = _ritz(locked, images, xp)
    del images
    x = c.T @ locked
    error = float(abs(x @ x.T-xp.eye(len(locked))).max())
    if not error < 1.e-8:
        raise ArithmeticError('nonorthogonal rootwise eigenvectors')
    residual = xp.stack([xp.linalg.norm(sigma(v.copy())-e*v) for v, e in zip(x, energies)])
    conv = residual < tol
    if not bool(conv.all()):
        raise ArithmeticError('rootwise eigenvectors failed original-space residual validation')
    return energies, x, conv, residual, error


def solve(adc, sigma, diag, nroots, guess, controls, xp):
    """Lock one vector at a time in the original orthonormal ADC space."""
    if guess is not None:
        raise ValueError('rootwise solves require a fresh starting space')
    n = len(diag)
    if (not 1 <= nroots <= n or diag.shape != (n,) or diag.dtype.kind != 'f'
            or not bool(xp.isfinite(diag).all())):
        raise ValueError('rootwise requires a finite physical ADC diagonal and valid root count')
    # Lock bank and either final images or rotated output, plus small
    # eigensolver work arrays for the final projected diagonalization.
    extra = 8*(2*nroots*n+12*nroots**2)
    _, cap, memory = _layout(adc, controls._limits(), n, 1, xp, extra=extra, name='rootwise')
    storage = xp.empty((nroots+cap, n), dtype=float)
    images = xp.empty((cap, n), dtype=float)
    allocated = storage.nbytes+images.nbytes
    rng = xp.random.RandomState(65)
    order = xp.argsort(diag)
    # Every new direction has a component outside the final locked span
    # bounded by the projected tolerance. Reserve a factor of two beyond
    # the sqrt(k) Frobenius bound for rounding and the final rotation.
    local_tol = float(adc.tol_residual)/(2.*np.sqrt(nroots))
    locks = tuple(_search(sigma, diag, order, storage, images, i, controls,
                          local_tol, rng, xp) for i in range(nroots))
    del images, order
    e, x, conv, residual, error = _refine(sigma, storage[:nroots], adc.tol_residual, xp)
    adc.rootwise_info = dict(
        method=controls.method, dimension=n, roots=nroots, max_space=cap,
        peak_space=max(q['peak_space'] for q in locks), locks=locks,
        steps=sum(q['steps'] for q in locks), restarts=sum(q['restarts'] for q in locks),
        matvecs=sum(q['matvecs'] for q in locks)+2*nroots, local_tol=float(local_tol),
        storage_mb=allocated/1.e6, workspace_mb=memory/1.e6, orthogonality=error,
        max_residual=float(residual.max()), backend='cpu' if xp is np else 'gpu')
    return e, x, conv, residual
