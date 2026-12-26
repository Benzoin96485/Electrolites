"""Analytic gradients of isolated valence CIS roots.

RHF singlets and triplets and spin-conserving UHF singles share one
orbital Lagrangian. Canonical frozen and truncated spaces include their
occupied-occupied and virtual-virtual boundary response. See
docs/M6_NDO_CIS_GRAD.md for conventions and validation.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from ._ndo_integrals import gamma, resonance
from ._ndo_zvector import CISGradientInfo, CISResponseError, response as _iterative_response
from ._population import host
from .nddo import NDDO
from .nddo_integrals import pair
from .ndo import NDO
from .ndo_davidson import _positive_integer
from .ndo_post import _check_memory, _integer, _response, _spaces
from .znddo import ZNDDO
from .znddo_integrals import interaction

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


def _transpose(a):
    return a.swapaxes(-1, -2)


def _pullback(a, y):
    # A : [kappa,Y] = (A Y^T - Y^T A) : kappa in an orthogonal metric.
    return a @ _transpose(y)-_transpose(y) @ a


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


def _boundary_density(mf, rhs, c, frozen, nvir, tol):
    """Eliminate the same-occupation multipliers at window boundaries."""
    xp = mf._xp
    w = xp.zeros_like(rhs)
    for spin, n in enumerate(mf._occupied):
        end = mf.nao if nvir is None else n+nvir
        if n == frozen or n == end:
            continue
        eps = mf.mo_energy[spin] if mf.unrestricted else mf.mo_energy
        for lo, cut, hi in ((0, frozen, n), (n, end, mf.nao)):
            if cut == lo or cut == hi:
                continue
            left, right = slice(lo, cut), slice(cut, hi)
            gap = eps[right][None, :]-eps[left][:, None]
            if float(gap.min()) <= tol:
                raise ValueError('CIS window splits degenerate or inverted orbitals')
            w[spin, left, right] = -.5*rhs[spin, left, right]/gap
    return c @ (w+_transpose(w)) @ _transpose(c)


def _dense_response(mf, blocks, b, tol):
    xp = mf._xp
    breaking = None
    if not mf.unrestricted:
        trip = _response(mf, blocks, 3, static=True)
        minimum = float(xp.linalg.eigvalsh(trip)[0])
        del trip
        if minimum <= tol:
            raise ValueError('RHF reference unstable or singular to spin breaking')
        breaking = 4*minimum
    h = _response(mf, blocks, None if mf.unrestricted else 1, static=True)
    e, modes = xp.linalg.eigh(h)
    if float(e[0]) <= tol:
        raise ValueError('unstable or singular real orbital response of the SCF reference')
    z = -modes @ ((modes.T @ b)/e)
    residual = float(xp.linalg.norm(h @ z+b))
    if not np.isfinite(residual) or residual > 1.e-9*(1+float(xp.linalg.norm(b))):
        raise RuntimeError('inaccurate CIS orbital response solve')
    return z, residual, 2*mf._fac*float(e[0]), breaking, None


def _solve(mf, p, u, t, triplet, frozen, nvir, tol, cis_info, options, max_cg):
    """One full occupied-virtual adjoint solve, including frozen orbitals."""
    xp = mf._xp
    blocks = _spaces(mf, 0, None)
    if cis_info is None:
        _check_memory(mf, sum(g.size for _, _, g in blocks))
    gap = min(float(g.min()) for _, _, g in blocks if g.size)
    if gap <= tol:
        raise ValueError('CIS gradient requires a positive, resolved occupied-virtual gap')
    c = mf.mo_coeff if mf.unrestricted else mf.mo_coeff[None]
    rhs, value = _orbital_rhs(mf, p, u, t, c, triplet)
    w = _boundary_density(mf, rhs, c, frozen, nvir, tol)
    if frozen or nvir is not None:
        # Perturbations of occupied-virtual rotations change F within
        # the occupied and virtual spaces through the reference density.
        rhs += 2*(_transpose(c) @ mf._veff(w) @ c)
    b = xp.concatenate([rhs[s, :n, n:].ravel() for s, n in enumerate(mf._occupied)])
    if cis_info is None:
        z, residual, curvature, breaking, info = _dense_response(mf, blocks, b, tol)
    else:
        z, residual, curvature, breaking, info = _iterative_response(
            mf, blocks, b, tol, cis_info, options, max_cg)
    start = 0
    for s, (o, v, d) in enumerate(blocks):
        half = o @ z[start:start+d.size].reshape(d.shape) @ v.T
        w[s] += .5*(half+half.T)
        start += d.size
    return w, value, residual, gap, curvature, breaking, info


def _pair_derivatives(mf, a, b, vector):
    """d(AA|BB) and dH_AB with respect to R_B-R_A in compact AO order."""
    n, m = a.nbf, b.nbf
    if isinstance(mf, NDDO):
        g, h, _ = pair(a, b, vector, gradient=True)
        return g[:, :n, :n, :m, :m], h[:, :n, :m]
    if isinstance(mf, ZNDDO):
        _, h = resonance(a, b, vector, mf.pp_scale)
        return interaction(a, b, vector, derivative=True), h
    _, h = mf._resonance(a, b, vector)
    r = np.linalg.norm(vector)
    _, dr = gamma(a, b, r, mf.fgamma)
    g = np.zeros((3, n, n, m, m))
    i, j = np.arange(n)[:, None], np.arange(m)
    g[:, i, i, j, j] = (vector/r)[:, None, None]*dr
    return g, h


def _neutral(mf, a):
    if isinstance(mf, NDDO):
        # MNDO, AM1 and PM3 use only the s-s product as the core charge.
        return np.r_[a.core, np.zeros(a.nbf-1)]
    return np.array(a.population)[a.angular]/(2*a.angular+1)


def _explicit(mf, p, u, t, w, triplet):
    """Unrelaxed and response derivatives of the excitation energy."""
    offsets = np.cumsum([0]+[a.nbf for a in mf._atoms])
    slices = [slice(lo, hi) for lo, hi in zip(offsets, offsets[1:])]
    core = np.concatenate([_neutral(mf, a) for a in mf._atoms])
    q = mf._fac*p.sum(axis=0)-np.diag(core)
    change = np.stack((u, w))
    d, transition = change.sum(axis=1), t.sum(axis=0)
    grad = np.zeros((2, mf.mol.natm, 3))
    for i, a in enumerate(mf._atoms):
        ia = slices[i]
        for j, b in enumerate(mf._atoms[:i]):
            jb = slices[j]
            dg, dh = _pair_derivatives(mf, a, b, mf._coords[j]-mf._coords[i])
            weight = (np.einsum('eij,kl->eijkl', d[:, ia, ia], q[jb, jb])
                      + np.einsum('ij,ekl->eijkl', q[ia, ia], d[:, jb, jb])
                      - 2*np.einsum('esik,sjl->eijkl', change[:, :, ia, jb], p[:, ia, jb]))
            if not triplet:
                weight[0] += 2*mf._fac*np.einsum(
                    'ij,kl->ijkl', transition[ia, ia], transition[jb, jb])
            # The transition density is nonsymmetric. Both exchange
            # orientations must be contracted before using pair symmetry.
            for block in (t[:, ia, jb], _transpose(t[:, jb, ia])):
                weight[0] -= np.einsum('sik,sjl->ijkl', block, block)
            val = np.einsum('xijkl,eijkl->ex', dg, weight)
            val += 2*np.einsum('xij,eij->ex', dh, d[:, ia, jb])
            grad[:, i] -= val
            grad[:, j] += val
    return grad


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
    if not isinstance(mf, (NDO, NDDO, ZNDDO)):
        raise TypeError('expected an NDO, NDDO or ZNDDO reference')
    if (not isinstance(tol, Real) or isinstance(tol, bool)
            or not np.isfinite(tol) or tol <= 0):
        raise ValueError('tol must be a positive finite energy in Eh')
    spaces = _spaces(mf, frozen, nvir)
    if mf.scf_summary['residual'] > 1.e-7:
        raise ValueError('tighten SCF convergence before computing CIS gradients')
    size = sum(g.size for _, _, g in spaces)
    if not size:
        raise ValueError('no occupied-to-virtual excitations in this space')
    root = _integer(root, 1, size, 'root')
    if solver == 'davidson':
        if residual_tol is None:
            residual_tol = 1e-11
        if (not isinstance(residual_tol, Real) or isinstance(residual_tol, bool)
                or not 0 < residual_tol < np.inf):
            raise ValueError('residual_tol must be a positive finite threshold')
        # Preserve the dense residual bound and resolve the gap threshold.
        solver_options['tol'] = min(residual_tol, 1e-9, .01*tol)
        max_cg = 300 if max_cg is None else _positive_integer(max_cg, 'max_cg')
    elif residual_tol is not None or max_cg is not None:
        raise ValueError('iterative response controls require solver="davidson"')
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
    w, value, residual, gap, curvature, breaking, info = _solve(
        mf, p, u, t, triplet, frozen, nvir, tol, cis.diagnostics, solver_options, max_cg)
    if not np.isfinite(value) or abs(value-omega) > 1e-8:
        raise RuntimeError('CIS eigenvalue and transition-density contraction disagree')
    unrelaxed, response = _explicit(mf, host(p), host(u), host(t), host(w), triplet)
    return CISGradient(root, cis.multiplicity, float(cis.spin_square[k]), omega,
                       mf.e_tot+omega, mf.gradient(), unrelaxed, response, host(w),
                       residual, float(separation), gap, curvature, breaking, info)
