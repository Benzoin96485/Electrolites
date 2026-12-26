"""Root subspaces and second-order interactions for real local EOM vectors."""
import numpy as np

from ._local_eom_external_checks import root_warnings


def check_tolerance(tie_tol, *, optional=False):
    if tie_tol is None and optional:
        return
    if (isinstance(tie_tol, bool) or not isinstance(tie_tol, (int, float, np.number))
            or not np.isrealobj(tie_tol) or not 0 <= tie_tol < 1):
        raise ValueError('tie_tol must be in [0, 1)')


def window_probe(apply, diagonal, nroots, threshold, *, method, nsingles, tol, max_cycle,
                 max_space, memory):
    """Optional independent right solve including one root beyond the window."""
    if threshold is None:
        return None
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.number))
            or not np.isrealobj(threshold) or not np.isfinite(threshold) or threshold <= 0):
        raise ValueError('window_gap must be finite and positive')
    n = len(diagonal)
    if nroots >= n:
        return None
    from ._local_ee_davidson import lowest
    from .local_ee_pair import _dense

    if method == 'dense' or (method == 'auto' and n <= 64):
        e, rows = _dense(apply, n, nroots+1, memory)
    else:
        e, rows = lowest(apply, diagonal, nroots+1, tol*.5, max_cycle,
                         memory, nsingles, max_space)
    residual = np.linalg.norm(apply(rows)-e[:, None]*rows, axis=1)
    if not np.all(residual <= tol*np.linalg.norm(rows, axis=1)):
        raise RuntimeError('extra-root probe failed the projected residual check')
    gap = e[-1]-e[-2]
    if gap <= threshold:
        raise RuntimeError(f'root window ends at a gap of {gap:.6g} Eh between roots '
                           f'{nroots} and {nroots+1}, widen the window')
    return e


def checked_pair(e, r, el, left, apply, tol):
    """Resolve weakly separated roots by a two-sided Ritz step if needed.

    Keep ordinary biorthogonalization when it passes. Never merge two
    energies or fit one root at the expense of another. All callers must
    retest the actual residuals on both sides of the original operator.
    """
    from .ueom_dyson import _pair

    try:
        return e, r, _pair(e, r, el, left), False
    except RuntimeError:
        if not np.allclose(e, el, atol=max(1e-8, tol*5.), rtol=0.):
            raise
    from scipy.linalg import eig
    from ._local_ee_davidson import real_rows

    def check_rank(x):
        w = np.linalg.svd(x, compute_uv=False)
        if w[-1] <= 1e-8*max(w[0], 1.):
            raise RuntimeError('singular overlap in the paired root window')

    # Orthonormal rows on each side, before solving the small projected
    # problem. Do not use a pseudoinverse to fill a missing direction.
    check_rank(r)
    check_rank(left)
    r, left = [np.linalg.qr(a.T)[0].T for a in (r, left)]
    s = left @ r.T
    check_rank(s)
    dual = np.linalg.solve(s, left)
    w, v = eig(dual @ apply(r).T)
    idx = np.argsort(w.real, kind='stable')
    values, mix = real_rows(w[idx], v[:, idx].T)
    check_rank(mix)
    if not np.allclose(e, values, atol=max(1e-8, tol*5.), rtol=0.):
        raise RuntimeError('two-sided Ritz values disagree with the root window')
    return values, mix @ r, np.linalg.solve(mix.T, dual), True


def window_separation(energies, probe, threshold, tol):
    if threshold is None:
        return None
    if probe is None:
        return np.inf
    if not np.allclose(energies, probe[:-1], atol=max(1e-8, tol*5), rtol=0.):
        raise RuntimeError('extra-root probe disagrees with the root window, '
                           'increase nroots or check dense eigenvalues')
    return float(probe[-1]-probe[-2])


def subspace_cosines(self, other, indices, other_indices=None, *, left=False):
    """Principal cosines between selected equal-size spans in one MO basis.

    Supply zero-based indices for both sets or one list for both.
    Neutral roots share a fixed pair reference. Charged roots may use
    independently localized occupied frames on the same active orbitals.
    """
    if (type(self) is not type(other) or self.space.sector != other.space.sector
            or getattr(self.space, 'spin', None) != getattr(other.space, 'spin', None)):
        raise ValueError('compare like root types, sectors and spins')
    neutral = self.space.sector == 'EE'
    if neutral:
        if self._reference is not other._reference:
            raise ValueError('use neutral roots on the same reference')
    elif (self.space.nocc != other.space.nocc or self.space.nvir != other.space.nvir
          or self.active_mo.shape != other.active_mo.shape
          or not np.allclose(self.active_mo, other.active_mo, atol=1e-10, rtol=0.)):
        raise ValueError('use charged roots in the same active MO basis')

    def frame(roots, which):
        rows = roots.left if left else roots.right
        if rows is None:
            raise ValueError('the comparison needs both sets of left roots')
        idx = np.asarray(which)
        if (idx.ndim != 1 or idx.dtype.kind not in 'iu' or not idx.size
                or np.any(idx < 0) or np.any(idx >= len(rows)) or len(set(idx)) != len(idx)):
            raise ValueError('supply distinct zero-based root indices')
        metric = getattr(roots.space, 'metric', None) if neutral else None
        x = rows[idx]
        if metric is not None and left:
            x = metric(x, inverse=True)
        _, w, v = np.linalg.svd(x, full_matrices=False)
        if w[-1] <= 1e-12*w[0]:
            raise ValueError('linearly dependent EE root span' if neutral
                             else 'linearly dependent charged root span')
        if metric is not None:
            v = np.linalg.solve(np.linalg.cholesky(metric(v) @ v.T), v)
        return v

    a = frame(self, indices)
    b = frame(other, indices if other_indices is None else other_indices)
    if len(a) != len(b):
        raise ValueError('supply equally many roots on both sides')
    if neutral:
        if hasattr(self.space, 'metric'):
            a = self.space.metric(a)
        gram = a @ self.space.project(other.space, b).T
    else:
        from ._local_eom_overlap import dot
        gram = dot(self.space, other.space, a[None], b[None])[0]
    return np.minimum(np.linalg.svd(gram, compute_uv=False), 1.)


def _orthogonalizers(roots, norms):
    """Whiten each tied subspace independently on the two normalized sides."""
    n = len(roots.energies)
    maps = None
    remaining = np.ones(n, dtype=bool)
    for k in np.argsort(roots.energies):
        if not remaining[k]:
            continue
        tied = remaining & (abs(roots.energies-roots.energies[k]) <= 1e-9)
        remaining[tied] = False
        if np.count_nonzero(tied) < 2:
            continue
        if maps is None:
            maps = np.stack([np.eye(n), np.eye(n)])
        for mat, side, norm in zip(maps, (roots.right, roots.left), norms):
            x = side[tied]/norm[tied, None]
            # An SVD of the short stack avoids squaring its condition number.
            u, w, _ = np.linalg.svd(x, full_matrices=False)
            if w[-1] <= 1e-12*w[0]:
                raise ValueError('linearly dependent roots in a tied EOM subspace')
            mat[np.ix_(tied, tied)] = (u/w) @ u.T
    return maps


class Interaction:
    """Accumulate the projected second-order effective matrix one panel at a time."""
    def __init__(self, roots, *, norms=None, amplitude=False):
        if roots.left is None:
            raise ValueError('the external estimate requires paired EOM roots')
        if not all(np.isrealobj(x) and np.isfinite(x).all()
                   for x in (roots.energies, roots.right, roots.left)):
            raise ValueError('the external estimate requires finite real roots')
        if norms is None:
            norms = tuple(np.linalg.norm(x, axis=1) for x in (roots.right, roots.left))
        overlap = np.sum(roots.right*roots.left, axis=1)
        if np.any(abs(overlap) <= 1e-12*norms[0]*norms[1]):
            raise ValueError('singular left/right overlap in external estimate')
        self.scale = norms[0]*norms[1]/overlap
        self.factors = norms[1][:, None]*norms[0][None, :]/overlap[:, None]
        self.energy = roots.energies
        self.matrix = np.diag(self.energy)
        self.maps = _orthogonalizers(roots, norms) if amplitude else None

    def accumulate(self, left_residual, right_amplitude, multiplicity=1):
        self.matrix += multiplicity*(left_residual @ right_amplitude.T)*self.factors

    def select(self, rows):
        """Orthonormalize both sides within tied groups for amplitude SVD only."""
        if self.maps is None:
            return rows
        x = np.asarray(rows)
        return (self.maps @ x.reshape(*x.shape[:2], -1)).reshape(x.shape)

    def finish(self, shifts, bounds):
        warnings = root_warnings(self.energy, shifts, bounds)
        values = np.sort_complex(np.linalg.eigvals(self.matrix))
        if np.max(abs(values.imag)) > 1e-9:
            warnings += ('complex eigenvalues in the external effective matrix',)
        return warnings, self.matrix, values
