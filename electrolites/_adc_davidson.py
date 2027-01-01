"""Block Davidson with a restricted CIS initial problem for EE-ADC(2)."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from . import _adc_cis
from ._adc_lanczos import Lanczos, _layout, _next


@dataclass(frozen=True)
class Davidson:
    """Simultaneous CIS-guided EE solver.

    ndav limits rows per working root (including guards). ninit_s
    selects singles per requested root. Zero uses the preset.
    max_memory is an estimated workspace cap in decimal MB.
    """
    use_cis_update: bool = True
    check_each_root: bool = True
    ninit_s: int = 0
    ndav: int = 40
    max_cycle: int = 300
    max_memory: float | None = None

    def __post_init__(self):
        for key in ('use_cis_update', 'check_each_root'):
            if not isinstance(getattr(self, key), (bool, np.bool_)):
                raise TypeError(f'{key} must be a boolean')
        for key, minimum in (('ninit_s', 0), ('ndav', 2)):
            value = getattr(self, key)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
                raise ValueError(f'{key} must be an integer of at least {minimum}')
        self._limits(1)

    def _limits(self, count):
        return Lanczos(max_space=int(self.ndav)*count, block_size=count,
                       max_cycle=self.max_cycle, max_memory=self.max_memory)


def _start(gap, diagonal, selected, matrix, diag, count, rng, xp):
    """Combine low CIS vectors with diagonal hints from untouched rows."""
    if not bool(xp.allclose(matrix, matrix.T, atol=1.e-10, rtol=0.)):
        raise ArithmeticError('nonsymmetric or nonfinite CIS estimate')
    energies, vectors = xp.linalg.eigh(matrix)
    if not bool(xp.isfinite(energies).all() & xp.isfinite(vectors).all()):
        raise ArithmeticError('nonfinite CIS eigenpairs')
    # Low doubles can lie below nominal CIS roots. The unused singles
    # and doubles keep their own diagonal entries in this initial model.
    estimate = diag.copy()
    estimate[:len(gap)] = diagonal
    estimate[selected] = energies
    indices = xp.argsort(estimate)[:count]
    lookup = xp.full(len(diag), -1, dtype=int)
    lookup[selected] = xp.arange(len(selected))
    trial = xp.zeros((count, len(diag)))
    loc = lookup[indices]
    cis = xp.flatnonzero(loc >= 0)
    other = xp.flatnonzero(loc < 0)
    trial[other, indices[other]] = 1.
    trial[cis[:, None], selected] = vectors[:, loc[cis]].T
    # The hint alone can exclude an entire invariant sector. Independent
    # mixtures also avoid selecting just one direction of a degenerate pair.
    trial += (.005/np.sqrt(len(diag)))*rng.standard_normal(trial.shape)
    return xp.linalg.qr(trial.T, mode='reduced')[0].T.copy(), len(cis)


def _workspace(eris, singles, m):
    # HDF5 gathers one occupied slice at a time. In-memory arrays support
    # paired advanced indexing, so no additional integral copy is required.
    slab = 0
    for name in ('oovv', 'ovvo', 'OOVV', 'OVVO', 'ovVO'):
        tensor = getattr(eris, name, None)
        if tensor is not None and hasattr(tensor, 'file'):
            slab = max(slab, int(np.prod(tensor.shape[1:])))
    return 8*(12*m*m + 12*singles + slab)


def solve(es, sigma, diag, count, guess, controls, xp, nsingles, cis):
    """Use the original physical metric, with a fresh final sigma check."""
    if guess is not None:
        raise ValueError('CIS-guided Davidson requires a fresh starting space')
    if cis is None or getattr(es, 'method_type', None) != 'ee':
        raise ValueError('CIS-guided Davidson requires the EE integral blocks')
    eris, rows, triplet, requested = cis
    n = len(diag)
    if (not 1 <= requested <= count <= n or not 1 <= nsingles <= n
            or diag.shape != (n,) or diag.dtype.kind != 'f' or not bool(xp.isfinite(diag).all())):
        raise ValueError('Davidson requires a finite physical ADC diagonal and valid dimensions')
    m = min(nsingles, int(controls.ninit_s or max(20, controls.ndav))*requested)
    total = int(np.dot(es._nocc, es._nvir))
    _, cap, memory = _layout(es, controls._limits(count), n, count, xp,
                             extra=_workspace(eris, total, m), name='Davidson')
    gap, diagonal, selected, matrix = _adc_cis.matrix(es, eris, triplet=triplet, rows=rows, size=m)
    if len(diagonal) != nsingles or len(selected) != m:
        raise ValueError('CIS and ADC singles dimensions disagree')
    rng = xp.random.RandomState(65)
    block, hints = _start(gap, diagonal, selected, matrix, diag, count, rng, xp)
    update = diag.copy()
    update[:nsingles] = diagonal if controls.use_cis_update else gap
    del gap, diagonal, selected, matrix
    basis = xp.empty((cap, n))
    images = xp.empty_like(basis)
    size = peak = actions = restarts = lost = 0
    history = []
    tol = es.tol_residual
    for step in range(1, int(controls.max_cycle)+1):
        start = size
        size += len(block)
        peak = max(peak, size)
        basis[start:size] = block
        for j in range(start, size):
            images[j] = sigma(basis[j].copy())
        actions += size-start
        q, aq = basis[:size], images[:size]
        small = q @ aq.T
        if not bool(xp.isfinite(small).all()) or float(abs(small-small.T).max()) > 1.e-8:
            raise ArithmeticError('nonfinite or nonsymmetric Davidson projection')
        w, c = xp.linalg.eigh(.5*(small+small.T))
        e = w[:count]
        x = c[:, :count].T @ q
        residual = c[:, :count].T @ aq-e[:, None]*x
        norms = xp.linalg.norm(residual, axis=1)
        maximum, joint = float(norms.max()), float(xp.linalg.norm(norms))
        history.append((size, maximum, joint))
        if maximum < tol:
            check = xp.stack([xp.linalg.norm(sigma(v.copy())-value*v) for v, value in zip(x, e)])
            orth = float(abs(x @ x.T-xp.eye(count)).max())
            if not orth < 1.e-8 or not bool((check < tol).all()):
                raise ArithmeticError('invalid Davidson eigenpairs in the physical ADC space')
            es.davidson_info = dict(
                dimension=n, singles=nsingles, roots=count, requested=requested, cis_guess=m,
                cis_seeds=hints, use_cis_update=bool(controls.use_cis_update),
                check_each_root=bool(controls.check_each_root),
                steps=step, matvecs=actions+count, restarts=restarts, deflated=lost,
                max_space=cap, peak_space=peak, storage_mb=(basis.nbytes+images.nbytes)/1.e6,
                workspace_mb=memory/1.e6, orthogonality=orth, history=tuple(history),
                max_residual=float(check.max()), joint_residual=float(xp.linalg.norm(check)),
                backend='cpu' if xp is np else 'gpu')
            return e.copy(), x, check < tol, check
        if size == n or step == controls.max_cycle:
            break
        if controls.check_each_root:
            residual, e = residual[norms >= tol], e[norms >= tol]
        denom = e[:, None]-update
        correction = residual / xp.where(abs(denom) > 1.e-8, denom, 1.e-8)
        width = min(len(correction), n-size)
        # A converged row can be effectively zero when checking the full
        # block. Keep the independent corrections without padding each
        # dependent row by noise. Probe only on a complete rank breakdown.
        block, missing = _next(correction, q, width, rng, xp, replenish=False)
        lost += missing
        if size+len(block) > cap:
            keep = min(2*count, cap-len(block), size)
            rotation = c[:, :keep].T
            basis[:keep] = rotation @ q
            images[:keep] = rotation @ aq
            size = keep
            restarts += 1
    raise RuntimeError(f'Davidson failed after {step} steps and {restarts} restarts '
                       f'(residual {maximum:.3g})')
