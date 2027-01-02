"""Weight derivative for the (1 - reference weight) E_corr correction."""
import numpy as np

from electrolites import fic_nevpt_relax as det
from electrolites._fic_nevpt_orbitals import _pair
from electrolites._population import host


def _basis(r, c, blocks):
    """Reference and FIC rows in the energy solver's amplitude order."""
    xp = r._space.data.xp
    basis = xp.zeros((r.dimension+1, len(c)))
    basis[0] = c
    at, slices = 1, []
    for block in blocks:
        ne, nk, _ = block.basis.shape
        part = slice(at, at+nk*ne)
        v = basis[part].reshape(nk, ne, -1)
        v[:, xp.arange(ne)[:, None], block.support] = block.basis.transpose(1, 0, 2)
        slices.append((part, nk, ne))
        at += nk*ne
    det._check_close(basis @ basis.T, np.eye(len(basis)), 'Davidson contracted basis', 2.e-7)
    return basis, slices


def _adjoint(r, basis, links, gap_tol):
    """Solve in the complement of the normalized MRCI eigenvector."""
    data = r._space.data
    xp, n, k = data.xp, len(r._dm0), len(basis)
    matrix = xp.empty((k, k))
    for start in range(0, k, 8):
        rows = basis[start:start+8]
        images = (links @ rows.T).T.reshape(len(rows), n, n, -1)
        sigma = det._action(xp, links, images, data.tensors['h1'], data.eri)
        matrix[:, start:start+8] = basis @ sigma.T

    a = np.sqrt(r.c0)*np.r_[1., host(r._x)]
    h = det._sym(host(matrix))-(r._projected_ref+r.e_corr)*np.eye(k)
    det._check_close(h @ a, 0., 'MRCI eigenvector in the Davidson adjoint', 2.e-6)
    # Last k-1 columns of a Householder reflector taking a to -e_0.
    v = a.copy()
    v[0] += 1.
    p = np.eye(k)[:, 1:] - np.outer(v, a[1:])/v[0]
    values, vectors = np.linalg.eigh(p.T @ h @ p)
    gap = np.min(abs(values), initial=np.inf)
    if gap <= gap_tol:
        raise ValueError(f'near-degenerate contracted MRCI state (gap {gap:.3g} Eh)')
    vectors = p @ vectors
    # -E_corr d(a_0^2) = z^T (dH_FIC) a. The root phase is a_0 > 0.
    z = 2.*r.e_corr*a[0]*(vectors @ (vectors[0]/values))
    det._check_close(z @ a, 0., 'Davidson tangent normalization')
    return xp.asarray(z), gap


def weight_derivative(r, psi, qfull, hp, blocks, links, embed, gap_tol, relax):
    """One- and two-body terms and the active CI source from -E_corr dw."""
    data = r._space.data
    xp, n = data.xp, len(r._dm0)
    basis, slices = _basis(r, psi[0], blocks)
    z, gap = _adjoint(r, basis, links, gap_tol)
    zdet = z @ basis
    qz = (links @ zdet).reshape(n, n, -1)
    root = np.sqrt(r.c0)
    one = root*(qfull @ zdet)
    pair = root*_pair(xp, qz, qfull, qfull @ zdet)
    if not relax:
        return one, pair, None, gap

    # Differentiate both basis factors in B^T H B. The tangent equation
    # gives B^T(H-E)B z parallel to a in the external rows. Its product
    # with the antisymmetric within-space rotation of a therefore vanishes.
    e = r._projected_ref+r.e_corr
    residual = hp.sum(0)-e*psi.sum(0)
    hz = det._action(xp, links, qz[None], data.tensors['h1'], data.eri)[0]
    rz = hz-e*zdet
    rz -= (basis @ rz) @ basis
    grad = (z[0]*residual+rz)[xp.asarray(embed)]
    for block, (part, nk, ne) in zip(blocks, slices):
        # The shared metric routine differentiates a symmetric quadratic
        # form. Each of these two distinct bilinear terms occurs once.
        grad += .5*block.stationary_gradient(residual, z[part].reshape(nk, ne))
        grad += .5*block.stationary_gradient(rz)
    return one, pair, root*grad, gap
