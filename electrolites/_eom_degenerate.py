"""Complete real eigenspaces of a molecular EOM-CCSD Jacobian."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from . import _charged_roots as charged
from . import _cvs_roots as projected
from . import cvs


@dataclass(frozen=True)
class Space:
    omega: float
    spread: float
    gap: float
    condition: float
    right: np.ndarray
    left: np.ndarray


def eigenspace(matrix, indices):
    """Locate the entire cluster, then solve for real left/right null spaces.

    An eigensolver may return nearly collinear vectors for multiple roots
    even at a semisimple eigenvalue. Recover the two invariant subspaces
    separately. The singular values of their overlap bound the norm of
    the spectral projector, independently of the bases chosen by the SVD.
    """
    if not np.isrealobj(matrix) or not np.isfinite(matrix).all():
        raise ValueError('EOM Jacobian must be finite and real')
    n = len(matrix)
    if indices[-1] >= n:
        raise ValueError('root indices exceed the dimension of this sector')
    w = linalg.eigvals(matrix)
    order = np.argsort(w.real)
    group = order[list(indices)]
    chosen = w[group]
    if max(abs(chosen.imag)) > 1e-11:
        raise ValueError('the selected EOM roots are not real')
    spread = float(np.ptp(chosen.real))
    if spread > 1e-9:
        raise ValueError('the selected EOM roots are not degenerate')
    omega = float(chosen.real.mean())
    other = np.delete(w, group)
    gap = float(np.min(abs(other - omega), initial=np.inf))
    if np.any(abs(other.real - omega) <= 1e-7):
        raise ValueError('select the complete, isolated EOM cluster')

    shifted = np.array(matrix, dtype=float, order='F', copy=True)
    shifted.flat[::n+1] -= omega
    u, s, vh = linalg.svd(shifted, overwrite_a=True)
    m = len(indices)
    if s[-m] > 1e-9 or (n > m and s[-m-1] < 1e-8):
        raise ValueError('defective or poorly separated EOM eigenspace')
    right, left = vh[-m:].copy(), u[:, -m:].T
    overlap = left @ right.T
    smallest = linalg.svdvals(overlap)[-1]
    if smallest < 1e-5:
        raise ValueError('ill-conditioned EOM spectral projector')
    left = np.linalg.solve(overlap, left)
    return Space(omega, spread, gap, float(1/smallest), right, left)


def _operator(mc, eris, u, gpu, sector):
    if sector == 'SF':
        import cupy as cp
        from . import dfueom

        obj = mc.EOMEESpinFlip()
        imds = obj.make_imds()

        def spin_flip(rows, left):
            return dfueom._sigma_batch(obj, imds, rows, left=left)[1]

        return cp, spin_flip
    if sector != 'EE':
        xp, _, action = (charged._device(mc, u, sector) if gpu
                         else charged._host(mc, u, sector, eris))
        return xp, action
    if not gpu:
        return np, projected._ee_host(mc, u, eris)[1]

    import cupy as cp
    from . import dfueom

    obj = mc.EOMEESpinKeep() if u else None
    cache = {}

    def action(rows, left):
        if left not in cache:
            cache.clear()
            if u:
                cache[left] = dfueom._action_data(obj, None, None, left)[0]
            else:
                cache[left] = cvs._restricted_action(mc, 'EE', left)[1]
        if u:
            return dfueom._sigma_batch(obj, cache[left], rows, left=left)[1]
        return cache[left](rows)

    return cp, action


def solve(mc, eris, u, gpu, sector, indices, kept, full, basis, core):
    """Assemble the restricted Jacobian and check both physical actions.

    The SF projector consists of three disjoint slices in a packed
    spin sector. Delay expanding them until after the memory estimate.
    """
    n = int(sum(sl.stop-sl.start for sl in kept)) if sector == 'SF' else len(kept)
    m = len(indices)
    full = int(full)
    if indices[-1] >= n:
        raise ValueError('root indices exceed the dimension of this sector')
    # Matrix, eigensolver and SVD workspaces, trial blocks and both bases.
    batch = min(16, n)
    mb = 8e-6 * (10*n*n + (4*batch + 8*m)*full + 2*m*m*mc.mol.nao**2)
    if mb > mc.max_memory:
        raise MemoryError(f'complete EOM subspace solve needs about {mb:.0f} MB')
    if sector == 'SF':
        kept = np.concatenate([np.arange(sl.start, sl.stop) for sl in kept])
    elif isinstance(kept, range):
        kept = np.arange(n)
    xp, action = _operator(mc, eris, u, gpu, sector)
    host = np.asarray if xp is np else xp.asnumpy
    k = xp.asarray(kept)
    matrix = np.empty((n, n))
    for j in range(0, n, batch):
        cols = k[j:j+batch]
        rows = xp.zeros((len(cols), full))
        rows[xp.arange(len(cols)), cols] = 1.
        cols = host(action(rows, False)[:, k])
        if not np.isrealobj(cols):
            raise ValueError('complex EOM action')
        matrix[:, j:j+batch] = cols.T
    sub = eigenspace(matrix, indices)
    del matrix
    right, left = np.zeros((m, full)), np.zeros((m, full))
    right[:, kept], left[:, kept] = sub.right, sub.left
    if basis is not None:
        right = basis.T @ right
        left = np.linalg.solve(basis, left)
    if np.max(abs(left @ right.T - np.eye(m))) > 1e-9:
        raise ValueError('EOM subspace lost biorthogonality')

    # Report Euclidean packed left vectors, but contract the singlet
    # Lambda amplitudes against the physical left action and densities.
    dual = projected._inverse_metric(left, *mc.t1.shape) if sector == 'EE' and not u else left

    def check(x, is_left):
        y = host(action(xp.asarray(x, order='C'), is_left))
        diff = y - sub.omega * x
        if core is not None:
            diff = diff[:, kept]
        err = np.linalg.norm(diff, axis=1) / np.linalg.norm(x, axis=1)
        if not np.isrealobj(y) or not np.isfinite(y).all() or not np.all(err <= 1e-8):
            raise RuntimeError('EOM subspace failed the physical residual check')
        return y, err

    raw, rn = check(right, False)
    _, ln = check(dual, True)
    jr1 = [None]*m
    if core is not None:
        for j, y in enumerate(raw):
            a, _ = charged.unpack(mc, u, sector, y)
            jr1[j] = tuple(t.copy() for t in (a if u else (a,)))
    space = Space(sub.omega, sub.spread, sub.gap, sub.condition, right, left)
    return space, dual, jr1, rn, ln
