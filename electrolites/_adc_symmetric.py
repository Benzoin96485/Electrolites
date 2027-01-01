"""Dense, restarted Davidson and block Lanczos solves for symmetric ADC(2)."""
import numpy as np


def orth(candidates, basis, xp):
    """Two-pass orthogonalization, relative rank test after normalization."""
    new = []
    for v in candidates:
        norm = xp.linalg.norm(v)
        if norm == 0.:
            continue
        v = v / norm
        for _ in range(2):
            if basis is not None:
                v = v - basis.T @ (basis @ v)
            for w in new:
                v = v - w * (w @ v)
        norm = xp.linalg.norm(v)
        if norm > 1.e-8:
            new.append(v / norm)
    return new


def dense_block(sigma, diag, nroots, nsingles, tolerance, xp):
    """Reconstruct a real ADC(2) block from only the singles columns.

    The doubles subblock is diagonal at this order.  The singles to
    doubles coupling follows from symmetry. Check returned vectors
    against the original action, including the reconstructed entries.
    """
    matrix = xp.diag(diag)
    unit = xp.zeros_like(diag)
    for i in range(nsingles):
        unit[i] = 1.
        matrix[:, i] = sigma(unit.copy())
        unit[i] = 0.
    matrix[:nsingles, nsingles:] = matrix[nsingles:, :nsingles].T
    if not bool(xp.isfinite(matrix).all()) or float(xp.max(abs(matrix-matrix.T))) > 1.e-8:
        raise ArithmeticError('nonfinite or nonsymmetric ADC matrix')
    if float(xp.max(abs(matrix.diagonal()-diag))) > 1.e-8:
        raise ArithmeticError('inconsistent ADC diagonal')
    w, u = xp.linalg.eigh(.5 * (matrix + matrix.T))
    w, x = w[:nroots].copy(), u[:, :nroots].T.copy()
    residual = xp.stack([xp.linalg.norm(sigma(v.copy()) - e*v) for v, e in zip(x, w)])
    return w, x, residual < tolerance, residual


def _seeds(diag, blocks, nroots, xp):
    """Low diagonal entries globally and within every spin and rank."""
    parts = [xp.argsort(diag)[:nroots + max(3, nroots // 2)]]
    start = 0
    for n in blocks:
        if n:
            local = xp.argsort(diag[start:start+n])[:max(2, nroots)]
            parts.append(local + start)
        start += n
    return xp.unique(xp.concatenate(parts))


def solve_block(adc, sigma, diag, nroots, guess, blocks=(), *, xp, nsingles=None,
                dense_limit=512, cis=None):
    """Lowest roots in one symmetric block. Rows hold trial vectors."""
    controls = getattr(adc, '_adc_solver', None)
    if controls is not None:
        from . import _adc_davidson, _adc_lanczos, _adc_rootwise
        if isinstance(controls, _adc_davidson.Davidson):
            if nsingles is None:
                nsingles = sum(blocks[:2])
            return _adc_davidson.solve(adc, sigma, diag, nroots, guess, controls, xp, nsingles, cis)
        if isinstance(controls, _adc_rootwise.Rootwise):
            result = _adc_rootwise.solve(adc, sigma, diag, nroots, guess, controls, xp)
            info = adc.rootwise_info
        else:
            result = _adc_lanczos.solve(adc, sigma, diag, nroots, guess, controls, xp)
            info = adc.lanczos_info
        # Charged UADC invokes this once per spin. Preserve both records
        # before the next sector overwrites the current solver diagnostics.
        if getattr(adc, 'method_type', None) in ('ip', 'ea'):
            adc._block_history = (*getattr(adc, '_block_history', ()), dict(info))
        return result
    if blocks and len(diag) <= dense_limit:
        if nsingles is None:
            nsingles = sum(blocks[:2]) if adc.method_type == 'ee' else blocks[0]
        return dense_block(sigma, diag, nroots, nsingles, adc.tol_residual, xp)

    # A converged Ritz vector says nothing about an unrepresented symmetry.
    # In addition to low coordinate guesses, probe all configurations with
    # independent mixtures and expose their off-diagonal couplings directly.
    idx = _seeds(diag, blocks, nroots, xp)
    nprobe = min(len(diag)-len(idx), max(3, nroots))
    nstart = min(len(diag), len(idx) + 2*nprobe + (0 if guess is None else len(guess)))
    if xp is np:
        from pyscf import lib
        free = max(0., adc.max_memory - lib.current_memory()[0]) * 1.e6
    else:
        free = xp.cuda.runtime.memGetInfo()[0] + xp.get_default_memory_pool().free_bytes()
    room = int(.4 * free // (16 * len(diag)))
    limit = min(len(diag), max(adc.max_space, 2*nstart), room)
    if limit < min(len(diag), 2*nstart):
        raise MemoryError('ADC Davidson subspace exceeds available memory')
    trial = xp.zeros((len(idx), len(diag)))
    trial[xp.arange(len(idx)), idx] = 1.
    if guess is not None:
        extra = orth(guess, trial, xp)
        if extra:
            trial = xp.vstack((trial, xp.stack(extra)))
        del extra
    nprobe = min(nprobe, len(diag)-len(trial))
    if nprobe:
        # A local generator leaves the caller's random state untouched.
        mixed = xp.random.RandomState(65).standard_normal((nprobe, len(diag)))
        probes = orth(mixed, trial, xp)
        del mixed
        nprobe = len(probes)
        if probes:
            trial = xp.vstack((trial, xp.stack(probes)))
        del probes
    images = xp.stack([sigma(v.copy()) for v in trial])
    if nprobe:
        extra = orth(images[-nprobe:] - trial[-nprobe:] * diag, trial, xp)
        if extra:
            trial = xp.vstack((trial, xp.stack(extra)))
            images = xp.vstack((images, xp.stack([sigma(v.copy()) for v in extra])))
        del extra
    nwant = min(len(trial), nroots + max(3, nroots // 2))
    previous = None
    for cycle in range(adc.max_cycle):
        sub = trial @ images.T
        if not bool(xp.isfinite(sub).all()) or float(xp.max(abs(sub-sub.T))) > 1.e-8:
            raise ArithmeticError('nonfinite or nonsymmetric ADC projected matrix')
        w, c = xp.linalg.eigh(.5*(sub + sub.T))
        w, c = w[:nwant], c[:, :nwant]
        x = c.T @ trial
        ax = c.T @ images
        r = ax[:nroots] - w[:nroots, None] * x[:nroots]
        residual = xp.linalg.norm(r, axis=1)
        converged = residual < adc.tol_residual
        if previous is not None:
            converged &= (abs(w[:nroots]-previous) < adc.conv_tol) | (residual < 1.e-12)
        else:
            converged &= residual < 1.e-12
        if bool(converged.all()) or cycle+1 == adc.max_cycle:
            break
        previous = w[:nroots]
        denom = previous[:, None] - diag
        correction = r / xp.where(abs(denom) < 1.e-8, 1.e-8, denom)
        if len(trial) + nroots > limit and len(trial) < len(diag):
            trial, images = x, ax
        new = orth(correction[~converged], trial, xp)
        if not new:
            # If a full space is reached, use the actual residual.
            converged = residual < adc.tol_residual
            break
        trial = xp.vstack((trial, xp.stack(new)))
        images = xp.vstack((images, xp.stack([sigma(v.copy()) for v in new])))
    return w[:nroots], x[:nroots], converged, residual


def check_block(label, e, vectors, conv, residual, tolerance, xp):
    """An unconverged high Ritz value cannot rule out a lower root."""
    if not bool(xp.isfinite(e).all() & xp.isfinite(vectors).all()
                & xp.isfinite(residual).all()):
        raise ArithmeticError(f'nonfinite UADC {label} eigenpair')
    if not bool(conv.all() & (residual < tolerance).all()):
        raise RuntimeError(f'UADC {label} did not converge. Residuals {residual}')
