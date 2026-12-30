"""Analytic derivative matrices at isolated RHF EOM-CCSD(2) degeneracies.

Rows are bras and columns are kets. The matrices are generally asymmetric.
For examples see docs/M3_EOM_CCSD2_DEGENERATE.md.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import schur

from . import adc_degenerate, eom_ccsd2_grad, eom_degenerate
from .adc_degenerate import Branch

__all__ = ['Result', 'Branch', 'kernel']


def _projectors(matrix, tolerance):
    """Real spectral projectors, including semisimple ties of directional slopes."""
    n = len(matrix)
    eye = np.eye(n)
    tol = max(tolerance, 64*np.finfo(float).eps*np.linalg.norm(matrix))
    mean = np.trace(matrix)/n
    if np.linalg.norm(matrix - mean*eye) <= tol:
        return [(mean, n, eye)]
    values = np.linalg.eigvals(matrix)
    if np.max(abs(values.imag)) > tol:
        raise ValueError('non-real directional EOM-CCSD(2) slopes')
    values = np.sort(values.real)
    groups = np.split(values, np.flatnonzero(np.diff(values) > tol)+1)
    out = []
    for group in groups:
        k = len(group)

        def subspace(a):
            # Sort the real Schur form of each side independently. A repeated
            # eigenspace requires no arbitrary choice of individual eigenvectors.
            def select(real, imag):
                return group[0]-.5*tol <= real <= group[-1]+.5*tol
            _, q, count = schur(a, sort=select)
            if count != k:
                raise ValueError('unresolved directional EOM-CCSD(2) eigenspace')
            return q[:, :k]

        r, left = subspace(matrix), subspace(matrix.T)
        overlap = left.T @ r
        if np.linalg.svd(overlap, compute_uv=False)[-1] < 1.e-6:
            raise ValueError('ill-conditioned directional EOM-CCSD(2) eigenspace')
        p = r @ np.linalg.solve(overlap, left.T)
        w = group.mean()
        if np.linalg.norm(matrix @ r-w*r) > 10*tol*k:
            raise ValueError('defective or unresolved directional EOM-CCSD(2) eigenspace')
        out.append((w, k, p))
    if np.linalg.norm(sum(p for _, _, p in out)-eye) > 1.e-7:
        raise ValueError('ill-conditioned directional EOM-CCSD(2) projectors')
    return out


@dataclass(frozen=True)
class Result(adc_degenerate.Result):
    """Non-Hermitian derivative matrices in a biorthogonal packed basis.

    The AO densities and tangent contraction convention match ADC. The
    state-space matrices, spectral projectors and gap modes here retain
    both independent off-diagonal entries. left @ right.T is the identity.
    """
    centroid: eom_ccsd2_grad.Result
    block_residual: float

    def _split(self, direction, field, potential, relative):
        matrix, scale = self._direction(direction, field, potential, relative)
        tol = max(1.e-9, 5*self.block_residual, 5*self.centroid.z_residual)
        return _projectors(matrix, tol*scale)

    def slopes(self, direction=None, *, field=None, potential=None, relative=False):
        """Real slopes in ascending order, including the multiplicity of each tie."""
        return np.array([w for w, k, _ in self._split(direction, field, potential, relative)
                         for _ in range(k)])

    def branches(self, direction=None, *, field=None, potential=None, relative=False,
                 group_degenerate=False):
        """Limiting derivatives or their means over tied first-order branches."""
        if not isinstance(group_degenerate, (bool, np.bool_)):
            raise ValueError('group_degenerate must be boolean')
        blocks = self._split(direction, field, potential, relative)
        if not group_degenerate and len(blocks) < len(self.indices):
            raise ValueError('the tangent must split all slopes or use group_degenerate=True')

        def branch(w, k, p):
            def average(a, ref):
                if a is not None:
                    # tr(P.A) contracts P_ij with A_ji for a nonorthogonal basis.
                    value = np.tensordot(p.T, a, axes=2)/k
                    return value-ref if relative else value
            return Branch(w, k, p, average(self.gradient_matrix, self.reference_gradient),
                          average(self.dipole_matrix, self.reference_dipole),
                          average(self.dm1_matrix, self.reference_dm1))
        return tuple(branch(*block) for block in blocks)

    def squared_gap_modes(self, *, rtol=1.e-8, atol=1.e-16):
        """Signed quadratic form for the two-state gap, with Cartesian axes."""
        if self.gradient_matrix is None:
            raise ValueError('request gradient=True for Cartesian derivatives')
        return eom_degenerate.Result.squared_gap_modes(self, rtol=rtol, atol=atol)

    def branching_plane(self, *, rtol=1.e-8, atol=1.e-16):
        """Require two independent real gap modes and no negative ones."""
        return eom_degenerate.Result.branching_plane(self, rtol=rtol, atol=atol)


def _bound(rows, residual, spread):
    """Conservative common-energy residual for all unit linear combinations."""
    sv = np.linalg.svd(rows, compute_uv=False)
    if sv[-1] < 1.e-8*sv[0]:
        raise ValueError('linearly dependent EOM-CCSD(2) roots')
    return (residual+spread)*np.linalg.norm(sv)/sv[-1]


def _matrices(problem, basis):
    m = len(problem.indices)
    left, right = map(np.stack, zip(*problem.pairs))
    bound = max(_bound(left, problem.left_residual, problem.spread),
                _bound(right, problem.right_residual, problem.spread))
    if not bound <= 2.e-8 or problem.gap <= 50*bound:
        raise ValueError('unresolved EOM-CCSD(2) eigenspace')
    ref = problem.evaluate(())
    blocks = [None if a is None else np.empty((m, m, *a.shape)) for a in ref[:3]]
    maxima = np.zeros(3)
    for i, bra in enumerate(left):
        for j, ket in enumerate(right):
            row = problem.evaluate(((bra, ket),), diagonal=i == j)
            np.maximum(maxima, row[3:], out=maxima)
            for out, value, base in zip(blocks, row, ref):
                if out is not None:
                    out[i, j] = value if i == j else value-base
    means = [None if a is None else np.trace(a, axis1=0, axis2=1)/m for a in blocks]
    centroid = problem.assemble((*means, *map(float, maxima)), ref)
    if basis is not None:
        # Transform after the response so an arbitrary coordinate choice
        # cannot amplify reference cancellation in off-diagonal entries.
        inv = np.linalg.inv(basis)
        left, right = inv @ left, basis.T @ right
        for a in blocks:
            if a is not None:
                a[:] = np.einsum('ai,ij...,jb->ab...', inv, a, basis, optimize=True)
    if np.max(abs(left @ right.T - np.eye(m))) > 1.e-8:
        raise ValueError('EOM-CCSD(2) subspace lost biorthogonality')
    return Result(centroid, problem.spread, right, left, *blocks, bound)


def kernel(mf, indices, sector='EE', *, basis=None, frozen=None, density_fit=False,
           auxbasis=None, backend='gpu', gradient=True, origin=(0., 0., 0.),
           z_tol=1.e-10, max_cycle=150):
    """Differentiate the complete isolated cluster at consecutive zero-based indices.

    The full spread must be at most 1e-9 Eh with an external gap above
    1e-7 Eh. An optional real nonsingular basis acts on the right columns,
    R' = R S and L' = S^-1 L. Other settings follow eom_ccsd2_grad.kernel.
    """
    indices, basis = eom_degenerate._options(indices, basis)
    p = eom_ccsd2_grad._prepare(mf, sector, indices[0], frozen, density_fit, auxbasis,
                                backend, gradient, origin, True, 1.e-7, z_tol, max_cycle)
    if p.indices != indices:
        raise ValueError('select the complete degenerate EOM-CCSD(2) cluster')
    if p.spread > 1.e-9:
        raise ValueError('root spread exceeds 1e-9 Eh, use a centroid for a split cluster')
    return _matrices(p, basis)
