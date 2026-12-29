"""Analytic gradients of isolated valence CIS roots.

RHF singlets and triplets and spin-conserving UHF singles share one
orbital Lagrangian. Canonical frozen and truncated spaces include their
occupied-occupied and virtual-virtual boundary response. See
docs/M6_NDO_CIS_GRAD.md for conventions and validation.
"""
from dataclasses import dataclass

import numpy as np

from ._ndo_grad import _adjoint, _controls, _explicit, _pullback, _transpose
from ._ndo_zvector import CISGradientInfo, CISResponseError
from ._population import host
from .ndo_post import _integer, _spaces


__all__ = ['CISGradient', 'CISGradientInfo', 'CISResponseError', 'cis_gradient']


@dataclass(frozen=True)
class CISGradient:
    """Energy and gradient of a one-based singles root in atomic units.

    The unrelaxed and response terms sum to the derivative of the
    excitation energy. Adding the ground-state gradient gives the total
    excited-state gradient. Arrays are returned on the host.
    """
    root: int
    multiplicity: int | None
    spin_square: float
    e_exc: float
    e_tot: float
    ground_gradient: np.ndarray
    unrelaxed_gradient: np.ndarray
    response_gradient: np.ndarray
    response_density: np.ndarray
    response_residual: float
    root_gap: float
    min_orbital_gap: float
    curvature: float
    spin_breaking_curvature: float | None
    diagnostics: CISGradientInfo | None = None

    @property
    def excitation_gradient(self):
        return self.unrelaxed_gradient+self.response_gradient

    @property
    def gradient(self):
        return self.ground_gradient+self.excitation_gradient


def _densities(mf, cis, k, spaces):
    """P is per-spin, U and T use the same normalization as the CIS vector."""
    xp = mf._xp
    p = mf._spins(mf.make_rdm1())
    u, t = xp.zeros_like(p), xp.zeros_like(p)
    for s, (o, v, _) in enumerate(spaces):
        x = xp.asarray(cis.amplitudes[s][k])
        a, b = v @ x.T, o @ x
        u[s] = a @ a.T-b @ b.T
        t[s] = b @ v.T
    return p, u, t


def _orbital_rhs(mf, p, u, t, c, triplet):
    """Derivative of U:F + T:G(T) under real MO rotations."""
    f = mf.get_hcore()+mf._veff(p)
    if triplet:
        # Opposite spin transition densities cancel the Coulomb part.
        gt = mf._veff(mf._xp.concatenate((t, -t)))[:1]
    else:
        gt = mf._veff(t)
    a = _pullback(mf._veff(u), p)+_pullback(f, u)+2*_pullback(gt, t)
    a = _transpose(c) @ a @ c
    return _transpose(a)-a, float((u*f+t*gt).sum())


def _transition_term(mf, t, triplet):
    transition = t.sum(axis=0)

    def add_pair(weight, i, j, ia, jb):
        if not triplet:
            weight += 2*mf._fac*np.einsum(
                'ij,kl->ijkl', transition[ia, ia], transition[jb, jb])
        # The transition density is nonsymmetric. Both exchange
        # orientations must be contracted before using pair symmetry.
        for block in (t[:, ia, jb], _transpose(t[:, jb, ia])):
            weight -= np.einsum('sik,sjl->ijkl', block, block)
    return add_pair


def cis_gradient(mf, root=1, *, singlet=None, frozen=0, nvir=None, tol=1e-7,
                 solver='dense', residual_tol=None, max_cg=None, **solver_options):
    """Differentiate a one-based CIS root of an NDO, NDDO or ZNDDO reference.

    Singlet, frozen and nvir follow mf.cis. The threshold in Eh excludes
    unresolved excitation roots, orbital gaps, window boundaries and
    small or negative eigenvalues of the static response matrix.

    solver='davidson' checks CIS and both required real stability channels
    iteratively, then solves the full orbital adjoint by preconditioned CG.
    residual_tol (default 1e-11) controls the eigenpair and adjoint residuals.
    max_cg defaults to 300. Other iterative controls follow mf.cis.
    """
    max_cg = _controls(mf, tol, solver, residual_tol, max_cg, solver_options)
    spaces = _spaces(mf, frozen, nvir)
    if mf.scf_summary['residual'] > 1.e-7:
        raise ValueError('tighten SCF convergence before computing CIS gradients')
    size = sum(g.size for _, _, g in spaces)
    if not size:
        raise ValueError('no occupied-to-virtual excitations in this space')
    root = _integer(root, 1, size, 'root')
    cis = mf.cis(min(size, root+1), singlet=singlet, frozen=frozen, nvir=nvir,
                 dipole='ndo', solver=solver, **solver_options)
    k = root-1
    omega = float(cis.energies[k])
    separation = min(abs(np.delete(cis.energies, k)-omega), default=np.inf)
    uncertainty = 0. if cis.diagnostics is None else max(cis.diagnostics.residuals)
    if omega <= tol+uncertainty or separation <= tol+2*uncertainty:
        raise ValueError('CIS root is nonpositive or near-degenerate')
    triplet = cis.multiplicity == 3
    p, u, t = _densities(mf, cis, k, spaces)
    c = mf.mo_coeff if mf.unrestricted else mf.mo_coeff[None]
    rhs, value = _orbital_rhs(mf, p, u, t, c, triplet)
    w, residual, gap, curvature, breaking, info = _adjoint(
        mf, rhs, c, frozen, nvir, tol, solver, solver_options, max_cg, cis.diagnostics)
    if not np.isfinite(value) or abs(value-omega) > 1e-8:
        raise RuntimeError('CIS eigenvalue and transition-density contraction disagree')
    add_pair = _transition_term(mf, host(t), triplet)
    unrelaxed, response = _explicit(mf, host(p), host(u), host(w), add_pair)
    return CISGradient(root, cis.multiplicity, float(cis.spin_square[k]), omega,
                       mf.e_tot+omega, mf.gradient(), unrelaxed, response, host(w),
                       residual, float(separation), gap, curvature, breaking, info)
