"""Displaced CASCI + spin-orbit manifolds in the reference eigenbasis."""

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
from pyscf import fci, gto
from pyscf.data import nist

from ._magrelax_kinetics import _scalar
from ._magrelax_derivatives import differentiate
from ._harmonic_modes import _normal_modes
from .vibrations import _inputs

if TYPE_CHECKING:
    from .magrelax import SpinPhononModel


def displacements(mol, hessian, *, mass=None):
    """Vibrational frequencies (cm^-1) and zero-point displacements (bohr).

    Rigid translations and rotations are projected out. All internal
    modes must be stable. Masses are in amu, Hessians in atomic units.
    """
    h, mass, _ = _inputs(mol, hessian, mass)
    n = 3 * mol.natm
    h = h.transpose(0, 2, 1, 3).reshape(n, n)
    xyz = mol.atom_coords()
    if not np.isfinite(xyz).all() or not np.any(xyz != xyz[0]):
        raise ValueError("expected distinct finite nuclear sites")
    w, u = _normal_modes(xyz, mass, h)
    if w[0] <= 0:
        raise ValueError("spin-phonon analysis requires positive vibrational frequencies")
    q = np.sqrt(2 * w[:, None] * mass * nist.AMU2AU)
    return w * nist.HARTREE2WAVENUMBER, u.reshape(-1, mol.natm, 3) / q[:, :, None]


def _check(q):
    if (q.mol is None or q.active is None or q.core is None
            or any(not hasattr(st, "highest") for st in q.states)):
        raise ValueError("expected a CASCI interaction with full CI vectors and orbitals")
    if np.iscomplexobj(q.core) or np.iscomplexobj(q.active):
        raise ValueError("expected real spatial orbitals")


def wavefunction_overlap(reference, displaced):
    """Adiabatic overlaps of two QDPT wavefunctions, reference on the left.

    Factor out the common doubly occupied determinant by a Schur
    complement. A spin scalar only couples equal S and M, with the
    same matrix element at every M. Thus just the highest-weight CI
    vectors are needed even in a spin-orbit mixture.
    """
    a, b = reference, displaced
    _check(a)
    _check(b)
    k = a.core.shape[1]
    if (b.core.shape[1] != k or a.active.shape[1] != b.active.shape[1]
            or a.mol.nelectron != b.mol.nelectron):
        raise ValueError("displaced CAS has different dimensions or electron number")
    sab = gto.intor_cross("int1e_ovlp", a.mol, b.mol)
    s = np.hstack((a.core, a.active)).T @ sab @ np.hstack((b.core, b.active))
    active = s[k:, k:]
    factor = 1.
    if k:
        core = s[:k, :k]
        if np.linalg.svd(core, compute_uv=False)[-1] < 1e-8:
            raise ValueError("singular core overlap across geometries")
        active = active - s[k:, :k] @ np.linalg.solve(core, s[:k, k:])
        factor = np.linalg.det(core)**2
    roots = np.zeros((len(a.states), len(b.states)), dtype=complex)
    for i, bra in enumerate(a.states):
        transformed = fci.addons.transform_ci(bra.highest, bra.nelec, active)
        for j, ket in enumerate(b.states):
            if bra.s == ket.s:
                roots[i, j] = factor * np.vdot(transformed, ket.highest)
    rows, _, ma = np.asarray(a.labels).T
    cols, _, mb = np.asarray(b.labels).T
    block = roots[np.ix_(rows.astype(int), cols.astype(int))]
    block *= ma[:, None] == mb
    return a.vectors.conj().T @ block @ b.vectors


def _stationary_energies(q, n):
    # In a weakly split multiplet the roundoff of a full diagonalization
    # can be appreciable after differencing. The Rayleigh quotient is
    # stationary with respect to eigenvector errors. Form it using the
    # offset-free Hamiltonian and average numerical Kramers splittings.
    u = q.vectors[:, :n]
    e = np.einsum("ia,ia->a", u.conj(), q.hamiltonian @ u).real
    e = (e - e[0]) * nist.HARTREE2WAVENUMBER
    if q.mol.nelectron % 2:
        if n % 2 or np.any(abs(e[1::2] - e[::2]) > 1e-7):
            raise ValueError("odd-electron manifold lacks Kramers pairs")
        e = np.repeat(e.reshape(-1, 2).mean(axis=1), 2)
    return e - e[0]


def _levels(q, count):
    _check(q)
    e = q.levels_cm
    if count is None:
        count = len(e)
    if (not isinstance(count, Integral) or isinstance(count, bool)
            or not 2 <= count <= len(e)):
        raise ValueError("invalid number of projected levels")
    if count < len(e) and e[count] - e[count-1] < 1e-7:
        raise ValueError("projection would split a degenerate block")
    return count


@dataclass(frozen=True)
class Projection:
    """Aligned traceless Hamiltonian, L+g_e S, and overlap diagnostics."""

    hamiltonian_cm: np.ndarray
    moment: np.ndarray
    rotation: np.ndarray
    singular_values: np.ndarray


def project_qdpt(reference, displaced, *, levels=None, minimum_overlap=.9, origin=None):
    """Align the lowest isolated SOC manifold by the unitary polar factor.

    A small principal cosine flags a lost state, a large step or an
    unstable choice of orbitals. The trace is immaterial to transitions.
    The optional Zeeman origin is fixed in bohr, otherwise each geometry
    uses its own center of nuclear charge.
    """
    n = _levels(reference, levels)
    _levels(displaced, n)
    if _scalar(minimum_overlap, "minimum_overlap") > 1:
        raise ValueError("minimum_overlap cannot exceed one")
    overlap = wavefunction_overlap(reference, displaced)[:n, :n]
    u, cos, vh = np.linalg.svd(overlap)
    if cos[-1] < minimum_overlap:
        raise ValueError(f"lost spin-orbit subspace (minimum overlap {cos[-1]:.8g})")
    rot = u @ vh
    e = _stationary_energies(displaced, n)
    h = (rot * (e - e.mean())) @ rot.conj().T
    op = rot @ displaced.zeeman(origin)[:, :n, :n] @ rot.conj().T
    return Projection((h + h.conj().T) / 2, (op + op.conj().transpose(0, 2, 1)) / 2, rot, cos)


@dataclass(frozen=True)
class ProjectedDerivatives:
    """Finite differences along selected zero-point displacements.

    overlaps[mode, sample, :] contains the singular values of the
    wavefunction overlap. samples gives signed step factors, ordered
    +h, -h and optionally +2h, -2h. With quadratic=True, pair_modes
    contains the off-diagonal pairs of absolute mode indices, pair_samples
    the signed displacements for those modes, and pair_overlaps gives
    the singular values for each pair and displacement.
    """

    model: "SpinPhononModel"
    modes: np.ndarray
    zero_point_bohr: np.ndarray
    samples: np.ndarray
    overlaps: np.ndarray
    pair_modes: np.ndarray | None = None
    pair_samples: np.ndarray | None = None
    pair_overlaps: np.ndarray | None = None


def qdpt_derivatives(reference, hessian, evaluate, *, levels=None, modes=None,
                     mass=None, step=.01, extrapolate=False, minimum_overlap=.9,
                     origin=None, quadratic=False):
    """Obtain spin-phonon and Zeeman derivatives from displaced QDPT models.

    evaluate(mol) must recompute a qdpt.casci interaction in the same
    lab frame. step is a fraction of each zero-point displacement.
    extrapolate=True uses a five-point stencil. modes selects zero-based
    vibrational modes in increasing frequency order, after rigid projection.
    quadratic=True adds all second derivatives in this mode subset,
    reusing the single-mode data and displacing each pair at four corners.
    With extrapolate=True both derivatives have fourth-order stencils.
    """
    from .magrelax import SpinPhononModel, _operators

    n = _levels(reference, levels)
    h = _scalar(step, "step")
    if _scalar(minimum_overlap, "minimum_overlap") > 1:
        raise ValueError("minimum_overlap cannot exceed one")
    nu, z = displacements(reference.mol, hessian, mass=mass)
    mu = _operators(reference.zeeman(origin)[:, :n, :n], (3, n, n), "moment")
    e = _stationary_energies(reference, n)
    center = np.concatenate((np.diag(e-e.mean())[None], mu))
    xyz = reference.mol.atom_coords()

    def evaluate_at(delta):
        coords = xyz + delta
        mol = reference.mol.set_geom_(coords, unit="Bohr", inplace=False)
        trial = evaluate(mol)
        _check(trial)
        if (not np.array_equal(trial.mol.atom_charges(), reference.mol.atom_charges())
                or not np.allclose(coords, trial.mol.atom_coords(), atol=1e-9, rtol=0)):
            raise ValueError("the callback must preserve displaced geometries and orientation")
        aligned = project_qdpt(reference, trial, levels=n,
                               minimum_overlap=minimum_overlap, origin=origin)
        data = np.concatenate((aligned.hamiltonian_cm[None], aligned.moment))
        return data, aligned.singular_values

    st = differentiate(z, modes, h, extrapolate, quadratic, center, evaluate_at)
    w = ddm = pair_overlaps = None
    if quadratic:
        w, ddm = st.curvature[:, :, 0], st.curvature[:, :, 1:]
        pair_overlaps, = st.pair_diagnostics
    model = SpinPhononModel(e, nu[st.modes], st.derivative[:, 0], mu, st.derivative[:, 1:], w, ddm)
    return ProjectedDerivatives(model, st.modes, z[st.modes], st.samples, st.diagnostics[0],
                                st.pair_modes, st.pair_samples, pair_overlaps)
