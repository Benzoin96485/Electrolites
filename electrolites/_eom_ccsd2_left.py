"""Matrix-free RHF EOM-CCSD(2) roots in packed Euclidean coordinates."""

import numpy as np


def _groups(energy, tol):
    """Sorted-root groups of bounded width, measured from each first root."""
    start = 0
    out = []
    for stop in range(1, len(energy) + 1):
        if stop == len(energy) or energy[stop] - energy[start] > tol:
            out.append(tuple(range(start, stop)))
            start = stop
    return tuple(out)


def _pair(er, right, el, left, tol):
    """Match the independently converged Ritz values and form their duals.

    Do not trust the order or the axes within a multiple root. Enforce the
    left/right eigenvalue identity before inversion, then the caller checks
    the actual adjoint action on the normalized rows.
    """
    from scipy.optimize import linear_sum_assignment

    if (er.shape != el.shape or right.shape != left.shape or right.shape[0] != len(er)
            or not all(np.isrealobj(x) and np.isfinite(x).all()
                       for x in (er, el, right, left))):
        raise RuntimeError('EOM-CCSD(2) requires matching finite real eigenpairs')
    overlap = left @ right.T
    delta = abs(el[:, None] - er)
    # Small residuals require (el_i - er_j) <L_i|R_j> to be small for
    # normalized trial vectors. This also catches admixtures of other roots.
    if np.max(delta * abs(overlap)) > 5 * tol:
        raise RuntimeError('inconsistent left/right EOM-CCSD(2) subspaces')
    _, order = linear_sum_assignment(delta.T - tol * abs(overlap.T))
    if np.max(abs(el[order] - er)) > 20 * tol:
        raise RuntimeError('left and right EOM-CCSD(2) energies do not match')
    sv = np.linalg.svd(overlap, compute_uv=False)
    if sv[-1] < 1e-8 * max(1., sv[0]):
        raise RuntimeError('singular EOM-CCSD(2) overlap, check root multiplicities')
    # Solve only in root space. The inverse cancels any row permutation
    # of the raw left eigenvectors, avoiding a second copy of those rows.
    transform = np.linalg.solve(overlap, np.eye(len(er)))
    dual = transform @ left
    if np.max(abs(dual @ right.T - np.eye(len(er)))) > 1e-9:
        raise RuntimeError('EOM-CCSD(2) biorthogonalization lost precision')
    return el[order], dual


def _ee_transpose(cc):
    """Apply the transpose of the fixed-T singlet Jacobian to device rows.

    In packed coordinates J.T = M B M^-1. B is the Lambda-linear
    operator with the adjoint of the disconnected R1 Z1 term removed.
    M is the spin-adapted metric, including triangular storage weights.
    """
    import cupy as cp
    from . import bt_eom, ccsd_lambda_gpu as lg, eom_gpu as eg

    h = eg._Imds(cc)
    z = bt_eom._singles_gpu(h)
    h = lg.make_intermediates(h)
    no, nv = h.nocc, h.nvir
    i, a = cp.arange(no)[:, None], cp.arange(nv)
    k = cp.arange(no*nv)
    diag = no*nv + k*(k+3)//2

    def adjoint(rows):
        x, y = eg._unpack_singlet(rows, no, nv)
        # (2-P)^-1 = (2+P)/3 for virtual exchange P. Off-diagonal
        # packed pairs have multiplicity two, diagonal pairs just one.
        l2 = (2*y + y.swapaxes(3, 4))/6
        l2[:, i, i, a, a] *= 2
        del y
        s, t = lg.lambda_linear(h, cc, x*.5, l2)
        s -= eg._ein('nijab,jb->nia', 2*l2 - l2.swapaxes(3, 4), z)
        out = eg._pack_singlet(2*s, 4*t - 2*t.swapaxes(3, 4))
        out[:, diag] *= .5
        return out

    return adjoint


def _blocked(action, no, nv):
    """Bound unpacked tensors by the same block size as the EE solver."""
    import cupy as cp
    from .eom_gpu import _ee_blk

    def apply(rows):
        size = _ee_blk(no, nv)
        if len(rows) <= size:
            return action(rows)
        out = cp.empty_like(rows)
        for i in range(0, len(rows), size):
            out[i:i+size] = action(rows[i:i+size])
        return out

    return apply


def _actions(cc, sector):
    """Device diagonal, right action and a lazy factory for its transpose.

    Release the EE right intermediates before building the Lambda ones.
    IP and EA share their intermediates between the two actions.
    """
    if sector == 'EE':
        from .cvs import _restricted_action
        diag, right = _restricted_action(cc, 'EE', False)
        return diag, right, lambda: _ee_transpose(cc)
    from ._charged_roots import _device
    _, diag, action = _device(cc, False, sector)
    return diag, lambda x: action(x, False), lambda: lambda x: action(x, True)


def _starts(diag, split, nroots):
    """Low diagonal starts in both excitation classes, including satellites.

    A global cutoff can exclude an entire symmetry subspace if all its low
    states are mostly doubles. A wider second block also seeds combinations
    lowered by off-diagonal interactions within that block.
    """
    import cupy as cp

    def low(values, n):
        # Also complete a tie at each individual cut. Bound the number of
        # extra columns in very large manifolds as in dfueom._complete_ties.
        indices = cp.argsort(values)[:2*n]
        if len(indices) > n:
            indices = indices[values[indices] <= values[indices[n-1]] + 1e-6]
        return cp.asnumpy(indices)

    count = nroots + max(3, nroots//2)
    selected = np.concatenate((low(diag[:split], count),
                               split + low(diag[split:], 2*count)))
    # The host-subspace solver streams these in blocks. Allocating all of
    # them on the device first could exhaust memory before its size check.
    rows = np.zeros((len(selected), len(diag)))
    rows[np.arange(len(selected)), selected] = 1.
    return rows


def _davidson(eom, action, diag, nroots, tol, split, guess=None):
    import cupy as cp
    from pyscf.lib import logger
    from .eom_gpu import _davidson_nosym

    if guess is None:
        starts = _starts(diag, split, nroots)
    else:
        # The targeted solve selects a *space* by its projection on the
        # converged right roots. A separate energy ordering can lose an
        # intervening 2p1h or 2h1p state.
        starts = guess
    conv, w, x = _davidson_nosym(
        action, starts, diag, nroots, eom.conv_tol, tol, eom.max_cycle,
        max(28 + len(starts), 5*nroots), logger.new_logger(eom), target=guess is not None)
    if len(w) != nroots:
        side = 'right' if guess is None else 'left'
        raise RuntimeError(f'missing {side} EOM-CCSD(2) roots')
    vectors = x if isinstance(x, np.ndarray) else cp.asnumpy(x)
    return w, vectors, conv


def _residuals(action, energy, rows, tol, side, shape):
    """Reapply the full action after all root-space transformations."""
    import cupy as cp
    from .eom_gpu import _ee_blk

    errors = np.empty(len(rows))
    block = _ee_blk(*shape)
    for i in range(0, len(rows), block):
        sl = slice(i, i + block)
        v = cp.asarray(rows[sl])
        d = action(v) - cp.asarray(energy[sl])[:, None]*v
        errors[sl] = cp.asnumpy(cp.linalg.norm(d, axis=1)/cp.linalg.norm(v, axis=1))
    if not np.all(np.isfinite(errors) & (errors <= tol)):
        raise RuntimeError(f'{side} EOM-CCSD(2) residuals {errors} exceed {tol:g} Eh')
    return errors


def solve(eom, sector, nroots, degeneracy_tol=None):
    """Search both excitation classes. Optionally complete and pair the roots."""
    import cupy as cp
    from .eom_ccsd2 import PairedRoots, Roots

    cc = eom._cc
    diag, right, make_left = _actions(cc, sector)
    if not bool(cp.isfinite(diag).all()):
        raise ValueError('EOM-CCSD(2) requires a finite diagonal')
    right = _blocked(right, *cc.t1.shape)
    no, nv = cc.t1.shape
    split = {'IP': no, 'EA': nv, 'EE': no*nv}[sector]
    tol = min(1e-9, np.sqrt(eom.conv_tol))
    # Expand at least two additional Ritz vectors and reserve room for
    # two pairs even for a single root. A near-degenerate shell mixed
    # with satellites can require a wider window (see the ZnH2 IP control).
    count = min(len(diag), max(4, min(8, split), nroots + 2))
    while True:
        w, r, converged = _davidson(eom, right, diag, count, tol, split)
        if degeneracy_tol is None:
            # Preserve the requested row count and per-root flags. Do not
            # build any transpose intermediates for a right-only call.
            return Roots(w[:nroots].copy(), r[:nroots].copy(), converged[:nroots].copy())
        if not np.all(converged):
            raise RuntimeError('right EOM-CCSD(2) roots did not converge')
        groups = _groups(w, degeneracy_tol)
        end = next(i for i, block in enumerate(groups) if nroots-1 in block)
        stop = groups[end][-1] + 1
        if stop < count or count == len(diag):
            break
        count = min(len(diag), count + max(2, count//2))
    w, r = w[:stop].copy(), r[:stop].copy()
    rn = _residuals(right, w, r, 2*tol, 'right', cc.t1.shape)
    del right
    left = _blocked(make_left(), *cc.t1.shape)
    el, raw_left, converged = _davidson(eom, left, diag, stop, tol, split, guess=r)
    if not np.all(converged):
        raise RuntimeError('left EOM-CCSD(2) roots did not converge')
    el, dual = _pair(w, r, el, raw_left, tol)
    ln = _residuals(left, w, dual, 10*tol, 'left', cc.t1.shape)
    return PairedRoots(w, r, np.ones(stop, dtype=bool), dual, el, rn, ln,
                       groups[:end+1], nroots)
