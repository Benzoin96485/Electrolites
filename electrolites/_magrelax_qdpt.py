"""Displaced CASCI + spin-orbit manifolds in the reference eigenbasis."""

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
from pyscf import fci, gto
from pyscf.data import nist

from ._magrelax_kinetics import _scalar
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
    +h, -h and optionally +2h, -2h.
    """

    model: "SpinPhononModel"
    modes: np.ndarray
    zero_point_bohr: np.ndarray
    samples: np.ndarray
    overlaps: np.ndarray


def qdpt_derivatives(reference, hessian, evaluate, *, levels=None, modes=None,
                     mass=None, step=.01, extrapolate=False, minimum_overlap=.9,
                     origin=None):
    """Obtain spin-phonon and Zeeman derivatives from displaced QDPT models.

    evaluate(mol) must recompute a qdpt.casci interaction in the same
    lab frame. step is a fraction of each zero-point displacement.
    extrapolate=True uses a five-point stencil. modes selects zero-based
    vibrational modes in increasing frequency order, after rigid projection.
    """
    from .magrelax import SpinPhononModel

    n = _levels(reference, levels)
    h = _scalar(step, "step")
    if _scalar(minimum_overlap, "minimum_overlap") > 1:
        raise ValueError("minimum_overlap cannot exceed one")
    nu, z = displacements(reference.mol, hessian, mass=mass)
    modes = np.arange(len(nu)) if modes is None else np.asarray(modes)
    if (modes.ndim != 1 or modes.dtype.kind not in "iu" or not modes.size
            or np.any(modes >= len(nu)) or np.any(modes < 0)
            or len(np.unique(modes)) != len(modes)):
        raise ValueError("give distinct valid vibrational mode indices")
    mu = reference.zeeman(origin)[:, :n, :n]
    samples = h * np.array([1, -1, 2, -2] if extrapolate else [1, -1])
    xyz = reference.mol.atom_coords()
    values, overlaps = [], []
    for mode in modes:
        data, diagnostics = [], []
        for shift in samples:
            coords = xyz + shift * z[mode]
            mol = reference.mol.set_geom_(coords, unit="Bohr", inplace=False)
            trial = evaluate(mol)
            _check(trial)
            if (not np.array_equal(trial.mol.atom_charges(), reference.mol.atom_charges())
                    or not np.allclose(coords, trial.mol.atom_coords(), atol=1e-9, rtol=0)):
                raise ValueError("the callback must preserve displaced geometries and orientation")
            aligned = project_qdpt(reference, trial, levels=n,
                                   minimum_overlap=minimum_overlap, origin=origin)
            data.append(np.concatenate((aligned.hamiltonian_cm[None], aligned.moment)))
            diagnostics.append(aligned.singular_values)
        dv = (data[0] - data[1]) / (2 * h)
        if extrapolate:
            dv = (4 * dv - (data[2] - data[3]) / (4 * h)) / 3
        values.append(dv)
        overlaps.append(diagnostics)
    values = np.asarray(values)
    model = SpinPhononModel(_stationary_energies(reference, n), nu[modes], values[:, 0],
                            mu, values[:, 1:])
    return ProjectedDerivatives(model, modes, z[modes], samples, np.asarray(overlaps))
