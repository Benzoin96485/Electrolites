"""Static first hyperpolarizability of a canonical GFN solution.

See docs/M6_GFN_HYPER.md for the fixed-number adjoint and conventions.
"""
from dataclasses import dataclass
from itertools import permutations

import numpy as np
import torch

from ._gfn_response import LinearResponse
from .gfn_electric import _raw, _solve_fields
from .xtb import _integer


@dataclass(frozen=True)
class HyperResponse:
    """Beta = band + interaction in atomic units, without symmetrization."""
    beta: np.ndarray
    band: np.ndarray
    interaction: np.ndarray
    polarizability: np.ndarray
    lowest_curvature: float
    dimension: int
    residuals: np.ndarray
    freeze_solvent: bool

    @property
    def permutation_error(self):
        """Maximum absolute discrepancy among all axis permutations."""
        return max(float(abs(self.beta-self.beta.transpose(p)).max())
                   for p in permutations(range(3)))


def _divided(e, f, w, kt, block):
    """Second Fermi divided difference for orbital triples, sliced in index 0.

    w_ij = -f[e_i,e_j]. For each of the three choices of endpoints,
    (e_k-e_i)*f[e_i,e_j,e_k] = w_ij - w_jk. Average with weights
    (e_k-e_i)^2, avoiding a small denominator for any single equal pair.
    """
    u = e[None, :]-e[block, None]
    v = e[None, :]-e[:, None]
    ij, ik, jk = w[block, :, None], w[block, None, :], w[None, :, :]
    den = u.square()[:, :, None]+u.square()[:, None, :]+v.square()
    num = u[:, :, None]*(ik-jk)+u[:, None, :]*(ij-jk)+v*(ij-ik)
    # The common-energy limit at the centroid has a quadratic error in
    # the spread. Use the mean occupation to the same order, with no
    # explicit chemical potential even for full and empty channels.
    near = den < (1.e-5*kt)**2
    mean = (f[block, None, None]+f[None, :, None]+f[None, None, :])/3
    limit = mean*(1-mean)*(1-2*mean)/(2*kt*kt)
    return torch.where(near, limit, num/den.masked_fill(near, 1.))


def _band(e, f, w, kt, screened, block_size):
    """Contract the screened field with D²f for one fixed-number spin."""
    # Project out the first-order chemical potential in all three slots.
    # With no thermally active levels a common shift drops out already.
    weights = w.diagonal()
    diag = screened.diagonal(dim1=-2, dim2=-1)
    total = weights.sum()
    mu = diag@(weights/torch.where(total > 0, total, 1.))
    a = screened-torch.diag_embed(mu[:, None].expand_as(diag))
    out = a.new_zeros((3, 3, 3))
    # For symmetric screened fields the two orders in D²f give the
    # same triangle contraction. Never store a full orbital rank-four tensor.
    for i in range(0, len(e), block_size):
        block = slice(i, i+block_size)
        scale = _divided(e, f, w, kt, block)
        left = a[:, block, :].transpose(0, 1)[:, None]
        mid = scale[:, None]*a[None]
        out -= 2*(left@mid@left.mT).sum(0)
    return out


def _screen(op, operators, density):
    """Screen the one-electron fields and contract the cubic interaction."""
    screened = []
    third = density.new_zeros((3, 3, 3))
    for i, (v, di) in enumerate(zip(operators, density)):
        hv, = torch.autograd.grad(op.first, op.density, grad_outputs=di,
                                  retain_graph=True, create_graph=True)
        # Mulliken derivatives need both triangles, as in the SCF Fock.
        h = v+.5*(hv.detach()+hv.detach().mT)
        screened.append(op.coeff.mT@h@op.coeff)
        if hv.requires_grad:
            for j, dj in enumerate(density):
                cubic, = torch.autograd.grad(hv, op.density, grad_outputs=dj,
                                              retain_graph=True)
                third[i, j] = -torch.einsum('suv,ksuv->k', cubic, density)
    return torch.stack(screened), third


@torch.enable_grad()
def analyze(mf, *, method='auto', tol=1.e-10, max_cycle=200, cutoff=1.e-12,
            threshold=1.e-7, freeze_solvent=False, block_size=None):
    """Analytic beta[i,j,k] = d alpha[i,j] / d F[k] on a stable branch.

    Geometry, both electron numbers, temperature and QField stay fixed.
    freeze_solvent holds the reference reaction potential fixed through
    all orders. The default includes its full self-consistent response.
    block_size counts orbitals per slice of the second divided difference.
    """
    op = LinearResponse(mf, method, tol, max_cycle, cutoff, threshold, 1.e-9,
                        freeze_solvent=freeze_solvent)
    n = mf.basis.nao
    if block_size is None:
        block_size = max(1, 2**19//(n*n))
    block_size = _integer('block_size', block_size, 1)
    operators = _raw(mf, 1)[1]
    a, _, density, lowest, residuals = _solve_fields(mf, op, operators)
    screened, interaction = _screen(op, operators, density)
    eps = np.broadcast_to(mf.mo_energy, mf.occupations.shape)
    band = torch.zeros_like(interaction)
    for i, channel in enumerate(op.channels):
        band += _band(op.m.value(eps[i].copy()), op.m.value(mf.occupations[i]),
                      op.m.value(channel.w), mf._kt, screened[:, i], block_size)
    beta = band+interaction
    if not bool(torch.isfinite(beta).all()):
        raise RuntimeError('nonfinite GFN first hyperpolarizability')
    return HyperResponse(mf._numpy(beta), mf._numpy(band), mf._numpy(interaction),
                         a, lowest, op.n, residuals, freeze_solvent)
