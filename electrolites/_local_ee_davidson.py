"""Real Davidson subspaces for local and back-transformed neutral excitations."""
import numpy as np
from scipy.linalg import eig


def _orthogonal(rows, basis, limit):
    """Reorthogonalize before the rank decision, especially near saturation."""
    x = np.vstack((rows.real, rows.imag))
    for _ in range(2):
        x -= (x @ basis.T) @ basis
    _, sigma, v = np.linalg.svd(x, full_matrices=False)
    trial = v[:min(limit, np.count_nonzero(sigma > 1e-12))]
    # A singular vector with a tiny nonzero singular value can pick up
    # previously converged directions from the SVD backward error.
    trial -= (trial @ basis.T) @ basis
    return np.linalg.qr(trial.T)[0].T


def real_rows(energies, rows):
    """Keep both directions of a numerically real conjugate Ritz pair.

    Real LAPACK returns the two members consecutively. A stable sort on
    the real energy retains that order. Taking only their real parts
    would duplicate one root and lose the other before pairing. The
    caller tests the true residual for every returned real direction.
    """
    if np.max(abs(energies.imag)) > 1e-9:
        raise RuntimeError('complex neutral eigenvalue, change the active space')
    real = rows.real.copy()
    k = 0
    while k+1 < len(rows):
        if energies[k].imag and energies[k+1] == energies[k].conjugate():
            block = np.vstack((rows[k].real, rows[k].imag))
            _, w, v = np.linalg.svd(block, full_matrices=False)
            if w[-1] <= 1e-12*w[0]:
                raise RuntimeError('singular conjugate Ritz subspace')
            real[k:k+2] = v
            k += 2
        else:
            k += 1
    return energies.real, real


def lowest(apply, diag, nroots, tol, max_cycle, max_memory, nsingles=0, max_space=32):
    """Real thick-restart Davidson with both directions of complex Ritz pairs."""
    n = len(diag)
    want = min(n, nroots+2)
    limit = min(n, max(max_space, 7*want))
    if limit*n*8*4 > max_memory*1e6:
        raise MemoryError('insufficient memory for the neutral Davidson subspace')
    idx = np.argsort(diag, kind='stable')[:2*want]
    if nsingles:
        singles = np.argsort(diag[:nsingles], kind='stable')[:want]
        idx = np.union1d(idx, singles)
    trial = np.zeros((len(idx), n))
    trial[np.arange(len(idx)), idx] = 1
    basis = images = np.empty((0, n))
    for _ in range(max_cycle):
        basis = np.vstack((basis, trial))
        images = np.vstack((images, apply(trial)))
        w, v = eig(basis @ images.T)
        select = np.argsort(w.real, kind='stable')[:want]
        e, c = w[select], v[:, select].T
        x = c @ basis
        r = c @ images-e[:, None]*x
        norms = np.linalg.norm(r, axis=1)
        if np.all(norms[:nroots] <= tol*.5) or len(basis) == n:
            break
        d = e[:, None]-diag
        z = r/np.where(abs(d) < 1e-8, 1e-8, d)
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-14)
        if len(basis)+want > limit and len(basis) < n and limit < n:
            # Compress both bases by the same orthogonal transformation.
            u = _orthogonal(c, np.empty((0, len(basis))), limit-want)
            basis, images = u @ basis, u @ images
        trial = _orthogonal(z[norms > tol*.25], basis, limit-len(basis))
        if not len(trial):
            break
    return real_rows(e[:nroots], x[:nroots])
