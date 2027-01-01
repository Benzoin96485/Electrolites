"""Thick-restart block Lanczos in orthonormal physical ADC(2) coordinates."""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Lanczos:
    """Optional controls for adc_ee.solve(..., solver=Lanczos(...)).

    max_space is the total number of basis rows, including retained
    Ritz vectors. block_size is the number of new vectors per step.
    max_cycle counts block steps across restarts. max_memory is a cap
    in MB on estimated solver workspace, excluding the sigma operation.
    """
    max_space: int | None = None
    block_size: int | None = None
    max_cycle: int = 300
    max_memory: float | None = None

    def __post_init__(self):
        for name in ('max_space', 'block_size', 'max_cycle'):
            value = getattr(self, name)
            if value is None and name != 'max_cycle':
                continue
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        mb = self.max_memory
        if mb is not None and (not isinstance(mb, Real) or isinstance(mb, bool)
                               or not np.isfinite(mb) or mb <= 0.):
            raise ValueError('max_memory must be a positive finite budget in MB')


def _workspace(n, size, width, target):
    # Persistent V and A V, orthogonalization/QR, thick-restart rotation,
    # fresh residuals and projected matrix work arrays. No n x n operator.
    return 8*((2*size+10*width+5*target+8)*n+12*size**2)


def _layout(adc, controls, n, target, xp, *, extra=0, name='Lanczos'):
    width = min(n, int(controls.block_size or max(target, 2)))
    cap = min(n, int(controls.max_space or max(80, 20*target, target+2*width)))
    minimum = min(n, target+width)
    if cap < minimum:
        raise ValueError(f'{name} max_space must allow {minimum} rows for this root window')
    if xp is np:
        from pyscf import lib
        free = max(0., adc.max_memory-lib.current_memory()[0])*1.e6
    else:
        pool = xp.get_default_memory_pool()
        free = xp.cuda.runtime.memGetInfo()[0]+pool.free_bytes()
        if pool.get_limit():
            free = min(free, pool.get_limit()-pool.used_bytes())
    budget = .5*free
    if controls.max_memory is not None:
        budget = min(budget, controls.max_memory*1.e6)
    budget -= extra
    if _workspace(n, minimum, width, target) > budget:
        raise MemoryError(f'insufficient {name} workspace for the retained roots and one block')
    lo, hi = minimum, cap
    while lo < hi:
        mid = (lo+hi+1)//2
        if _workspace(n, mid, width, target) <= budget:
            lo = mid
        else:
            hi = mid-1
    return width, lo, _workspace(n, lo, width, target)+extra


def _orthogonalize(block, basis, xp):
    """Twice project against the full history. Reveal rank on the small R."""
    work = block.copy()
    for _ in range(2):
        work -= (work @ basis.T) @ basis
    q, r = xp.linalg.qr(work.T, mode='reduced')
    u, s, _ = xp.linalg.svd(r, full_matrices=False)
    threshold = 128.*np.finfo(float).eps*max(1., float(xp.linalg.norm(block)))
    rank = int((s > threshold).sum())
    if not rank:
        return block[:0].copy()
    return (q @ u[:, :rank]).T.copy()


def _next(images, basis, width, rng, xp, *, replenish=True):
    """Extend the last Lanczos block and replenish deflated directions."""
    q = _orthogonalize(images, basis, xp)[:width]
    missing = width-len(q)
    if missing and (replenish or not len(q)):
        # A true invariant subspace can exclude an entire disconnected
        # spin or spatial sector. Continue from its orthogonal complement.
        probe = rng.standard_normal((missing, basis.shape[1]))
        for _ in range(2):
            probe -= (probe @ q.T) @ q
            probe -= (probe @ basis.T) @ basis
        fill = _orthogonalize(probe, basis, xp)
        q = xp.concatenate((q, fill))
        if len(q) != width:
            raise ArithmeticError('failed to complete Lanczos block after rank loss')
    # A near breakdown can amplify errors from the first QR. Project
    # once more before normalizing the accepted block.
    q -= (q @ basis.T) @ basis
    return xp.linalg.qr(q.T, mode='reduced')[0].T.copy(), missing


def _initial(diag, width, guess, rng, xp):
    """Bias towards low configurations without excluding disconnected blocks."""
    n = len(diag)
    trial = rng.standard_normal((width, n))*(.05/np.sqrt(n))
    trial[xp.arange(width), xp.argsort(diag)[:width]] += 1.
    if guess is not None:
        if len(guess) > width:
            raise ValueError('Lanczos block_size must accommodate every supplied guess')
        trial[:len(guess)] = guess
    q, r = xp.linalg.qr(trial.T, mode='reduced')
    if not bool(xp.all(abs(xp.diag(r)) > 1.e-12)):
        raise ValueError('dependent Lanczos starting vectors')
    return q.T.copy()


def solve(adc, sigma, diag, nroots, guess, controls, xp):
    """Expand by the unpreconditioned images of the last orthonormal block.

    The restart keeps low Ritz vectors and their images together. The
    next block is formed against the entire old basis before discarding
    any directions. A fresh application tests the returned eigenpairs.
    """
    n = len(diag)
    if (not 1 <= nroots <= n or diag.shape != (n,) or diag.dtype.kind != 'f'
            or not bool(xp.isfinite(diag).all())):
        raise ValueError('Lanczos requires a finite physical ADC diagonal and a valid root count')
    width, cap, memory = _layout(adc, controls, n, nroots, xp)
    basis = xp.empty((cap, n), dtype=float)
    images = xp.empty_like(basis)
    storage = basis.nbytes+images.nbytes
    rng = xp.random.RandomState(65)
    block = _initial(diag, width, guess, rng, xp)
    size = peak = matvecs = restarts = replacements = 0
    keep = min(nroots+width, cap-width) if cap < n else 0
    for step in range(1, int(controls.max_cycle)+1):
        start = size
        size += len(block)
        peak = max(peak, size)
        basis[start:size] = block
        for i in range(start, size):
            images[i] = sigma(basis[i].copy())
        matvecs += size-start
        q, aq = basis[:size], images[:size]
        sub = q @ aq.T
        if not bool(xp.isfinite(sub).all()) or float(abs(sub-sub.T).max()) > 1.e-8:
            raise ArithmeticError('nonfinite or nonsymmetric Lanczos projection')
        w, c = xp.linalg.eigh(.5*(sub+sub.T))
        e, left = w[:nroots], c[:, :nroots].T
        x = left @ q
        residual = xp.linalg.norm(left @ aq-e[:, None]*x, axis=1)
        if size >= nroots and bool((residual < adc.tol_residual).all()):
            # Reapplying sigma detects a corrupted image or restart.
            residual = xp.stack([xp.linalg.norm(sigma(v.copy())-a*v) for v, a in zip(x, e)])
            matvecs += nroots
            error = float(abs(x @ x.T-xp.eye(nroots)).max())
            conv = residual < adc.tol_residual
            if error > 1.e-8 or not bool(conv.all()):
                raise ArithmeticError('inaccurate Lanczos eigenvectors after direct validation')
            adc.lanczos_info = dict(dimension=n, roots=nroots, block_size=width, max_space=cap,
                                    peak_space=peak, retained=keep if restarts else 0,
                                    restarts=restarts, deflated=replacements, steps=step,
                                    matvecs=matvecs, storage_mb=storage/1.e6,
                                    workspace_mb=memory/1.e6,
                                    orthogonality=error, max_residual=float(residual.max()),
                                    backend='cpu' if xp is np else 'gpu')
            return e.copy(), x, conv, residual
        if size == n or step == controls.max_cycle:
            break
        del x
        block, missing = _next(aq[start:], q, min(width, n-size), rng, xp)
        replacements += missing
        if size+len(block) > cap:
            rotation = c[:, :keep].T
            basis[:keep] = rotation @ q
            images[:keep] = rotation @ aq
            size = keep
            restarts += 1
    raise RuntimeError(f'ADC Lanczos did not converge in {step} steps '
                       f'({restarts} restarts, maximum residual {float(residual.max()):.3g})')
