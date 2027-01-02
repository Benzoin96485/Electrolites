"""Bloch QD-NEVPT2 model-space eigenvectors. See docs/M5_QD_NEVPT_BLOCH.md."""

import warnings
from dataclasses import dataclass
from numbers import Real

import numpy as np

__all__ = ['BlochSpectrum', 'diagonalize']


@dataclass(frozen=True)
class BlochSpectrum:
    """Ordered roots and biorthogonal columns, with left.conj().T @ right = I.

    The columns describe model-space projections only. Right vectors have
    Euclidean norm one. Left vectors are the duals of that basis. Residuals
    refer to the equations after subtraction of a common energy offset.
    """
    heff: np.ndarray
    e_tot: np.ndarray
    right: np.ndarray
    left: np.ndarray
    condition_number: float
    right_residual: float
    left_residual: float
    biorthogonality_error: float

    @property
    def has_complex_roots(self):
        return bool(np.any(self.e_tot.imag != 0.))


def diagonalize(heff, *, max_condition=1.e8):
    """Solve a real, possibly nonsymmetric Bloch matrix on the host.

    Preserve complex roots and emit RuntimeWarning if any occur. Reject a
    singular or ill-conditioned right eigenbasis before constructing its
    dual. The default 2-norm condition limit is 1e8. A repeated eigenvalue
    with a complete, well-conditioned basis is allowed.
    """
    if (isinstance(max_condition, bool) or not isinstance(max_condition, Real)
            or not np.isfinite(max_condition) or max_condition < 1.):
        raise ValueError('max_condition must be finite and at least one')
    h = np.asarray(heff)
    if (h.ndim != 2 or not len(h) or h.shape[0] != h.shape[1]
            or h.dtype.kind not in 'fiu' or not np.isfinite(h).all()):
        raise ValueError('a finite nonempty real square Bloch matrix is required')
    h = h.astype(float, copy=True)
    eye = np.eye(len(h))
    offset = h[0, 0]
    a = h-offset*eye
    e, r = np.linalg.eig(a)
    order = np.lexsort((e.imag, e.real))
    e, r = e[order], r[:, order]
    pivot = r[np.argmax(abs(r), axis=0), np.arange(len(h))]
    r *= pivot.conj()/abs(pivot)

    cond = float(np.linalg.cond(r))
    if not np.isfinite(cond) or cond > max_condition or cond*np.finfo(float).eps >= 1.:
        raise np.linalg.LinAlgError(f'defective or ill-conditioned Bloch eigenbasis '
                                   f'(condition number {cond:.3g})')
    # Construct one dual basis, including within any repeated eigenspace.
    # Pairwise rescaling of individual left eigenvectors does not suffice.
    left = np.linalg.solve(r.conj().T, eye)
    dual = left.conj().T
    err = float(np.max(abs(dual @ r-eye)))
    norm = np.linalg.norm(a)
    rr = np.linalg.norm(a @ r-r*e)/max(1., norm*np.linalg.norm(r))
    lr = np.linalg.norm(dual @ a-e[:, None]*dual)/max(1., norm*np.linalg.norm(dual))
    if not (err <= 1.e-7 and rr <= 1.e-8 and lr <= 1.e-8):
        raise np.linalg.LinAlgError('unstable Bloch eigenvectors or biorthogonalization')
    out = BlochSpectrum(h, e+offset, r, left, cond, float(rr), float(lr), err)
    if out.has_complex_roots:
        warnings.warn('Bloch QD-NEVPT2 has complex roots. These are unreliable as physical '
                      'energies. Imaginary parts have been retained.', RuntimeWarning, stacklevel=2)
    return out
