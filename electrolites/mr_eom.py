"""Multireference EOM-CC and EOM-CCPT spectra (roadmap H09).

    from electrolites import mr_eom
    result = mr_eom.kernel(mc, {0: 3, 1: 1}, level='U')
    print(result.e_tot, result.excitation_ev)

The reference is a solved real, restricted CASCI or CASSCF. The root keys
are spins S as in electrolites.mrci. Energies are in Hartree. See
docs/M5_MR_EOM.md for conventions and the measured ORCA differences.
"""

from dataclasses import dataclass, replace
from math import comb
from numbers import Integral, Real

import numpy as np
from pyscf import ao2mo, fci, scf
from pyscf.data.nist import HARTREE2EV

from ._mr_eom_algebra import Algebra
from ._mr_eom_cis import CISOrbitals, cis_orbitals
from ._mr_eom_direct import CIInfo, DirectCI
from ._mr_eom_properties import Properties, density, properties, state_interaction
from ._mr_eom_selection import Selection, SelectionBlock, check_space, choose
from ._mr_eom_spaces import project
from ._mr_eom_wide import hamiltonian as _wide_hamiltonian
from ._mr_eom_steps import Step, Transform
from ._mr_eom_traces import TracedAlgebra
from ._mr_eom_spatial import SpatialAlgebra
from ._population import host, real_array
from .mrci import _internal_matrix

__all__ = [
    "kernel",
    "cis_orbitals",
    "CISOrbitals",
    "CIInfo",
    "select_orbitals",
    "Result",
    "State",
    "Step",
    "Selection",
    "SelectionBlock",
    "density",
    "properties",
    "Properties",
    "state_interaction",
]

_CLASSES = {
    "T": ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (2, 1)),
    "SXD": ((0, 0), (1, 0), (0, 1), (2, 0)),
    "U": ((0, 0), (1, 0), (0, 1)),
}
_EXCITATIONS = {
    "1h": (1, 0),
    "1p": (0, 1),
    "2h": (2, 0),
    "1h1p": (1, 1),
    "2h1p": (2, 1),
}


@dataclass(frozen=True)
class State:
    """Normalized EOM eigenvector in M_S=S. Bits are alpha then beta."""

    spin: float
    root: int
    energy: float
    codes: np.ndarray
    coefficients: np.ndarray
    weights: dict

    @property
    def ref_weight(self):
        return self.weights[0, 0]


@dataclass(frozen=True)
class Result:
    """One state-universal Hamiltonian, shared by all requested spin blocks."""

    level: str
    ccpt: bool
    reference_energy: float
    steps: tuple[Step, ...]
    states: tuple[State, ...]
    dimensions: dict
    cas_energies: dict
    constant: float
    h1: np.ndarray
    eri: np.ndarray
    selection: Selection | None
    mol: object
    mo_coeff: np.ndarray
    frozen: int
    max_memory: float
    algebra: str
    ncore: int
    ncas: int
    u_vertex: str | None = None
    ci_solver: str = "dense"
    ci_tol: float = 1e-9
    ci_max_cycle: int = 100
    ci_info: dict | None = None

    def diagonalize(
        self, roots, *, excitations=None, ci_solver=None, ci_tol=None, ci_max_cycle=None
    ):
        """Resolve the stored Hamiltonian in new spin or excitation spaces.

        The same defaults as kernel apply, including on a result obtained
        with an override. No orbital selection or amplitude step is repeated.
        Omitted CI options retain the previous solver settings.
        """
        solver = self.ci_solver if ci_solver is None else ci_solver
        tol = self.ci_tol if ci_tol is None else ci_tol
        cycles = self.ci_max_cycle if ci_max_cycle is None else ci_max_cycle
        direct = _direct(solver, self.ncore, self.ncore + self.ncas, tol, cycles)
        ne = self.mol.nelectron - 2 * self.frozen
        spaces = _spaces(
            len(self.h1),
            self.ncore,
            self.ncore + self.ncas,
            ne,
            roots,
            self.level,
            self.max_memory,
            excitations,
            direct=direct,
        )
        states, dimensions, cas = _diagonalize(
            spaces, self.constant, self.h1, self.eri, direct
        )
        return replace(
            self,
            states=states,
            dimensions=dimensions,
            cas_energies=cas,
            ci_solver=solver,
            ci_tol=tol,
            ci_max_cycle=cycles,
            ci_info=direct.info if direct is not None else None,
        )

    @property
    def e_tot(self):
        """Energies in spin request order, sorted within each spin."""
        return np.asarray([s.energy for s in self.states])

    @property
    def excitation_ev(self):
        """Energy differences from the lowest returned eigenstate in eV."""
        energies = self.e_tot
        return (energies - energies.min()) * HARTREE2EV


def _real(x, name):
    return real_array(np, host(x), name)


def _orbitals(mc, frozen):
    mol = mc.mol
    if hasattr(mol, "lattice_vectors"):
        raise NotImplementedError("MR-EOM is molecular only")
    if not np.all(getattr(mc, "converged", True)) or mc.ci is None:
        raise ValueError("Converge the CAS reference before MR-EOM")
    c = _real(mc.mo_coeff, "orbitals")
    if c.ndim != 2 or c.shape[0] != mol.nao:
        raise NotImplementedError("MR-EOM requires one restricted spatial orbital set")
    if (
        not isinstance(mc.ncore, Integral)
        or not isinstance(mc.ncas, Integral)
        or mc.ncore < 0
        or mc.ncas <= 0
        or mc.ncore + mc.ncas > c.shape[1]
        or len(mc.nelecas) != 2
        or any(not isinstance(x, Integral) or not 0 <= x <= mc.ncas for x in mc.nelecas)
        or 2 * mc.ncore + sum(mc.nelecas) != mol.nelectron
    ):
        raise ValueError(
            "The CAS electron count and orbital window must match the molecule"
        )
    if (
        not isinstance(frozen, Integral)
        or isinstance(frozen, bool)
        or not 0 <= frozen <= mc.ncore
    ):
        raise ValueError(
            "frozen must count a leading subset of doubly occupied orbitals"
        )
    if not np.allclose(
        c.T @ mol.intor_symmetric("int1e_ovlp") @ c,
        np.eye(c.shape[1]),
        atol=1e-8,
        rtol=0.0,
    ):
        raise ValueError("Reference MOs are not orthonormal")
    return c


def _core_hamiltonian(mc, c, frozen):
    mol = mc.mol
    h = _real(mc.get_hcore(), "core Hamiltonian")
    if h.shape != (mol.nao, mol.nao) or not np.allclose(h, h.T, rtol=0.0, atol=1e-9):
        raise ValueError("Need a real symmetric spatial core Hamiltonian")
    e = float(mol.energy_nuc())
    if frozen:
        d = 2 * c[:, :frozen] @ c[:, :frozen].T
        j, k = scf.hf.get_jk(mol, d)
        v = j - 0.5 * k
        e += np.sum(d * (h + 0.5 * v))
        h = h + v
    return e, h


def _solver_memory(n, nao, no, ncas, algebra):
    """Array budget in bytes for the transform, independent of the EOM space."""
    # Count spin-conserving rank-j coefficients. A spectator map from i to j
    # has at most binom(j,i)^2 ways to strip spectators from each row.
    # Reserve 8-byte values + 4-byte indices, including assembly temporaries.
    budget = 12 * 8 * nao**2
    if algebra == "spatial":
        # Integrals, density, step results, masks and Jacobi work arrays.
        # Intermediate contractions are bounded separately in _path.
        return budget + 8 * (40 * n**4 + 32 * n**2)
    if algebra == "traced":
        # Several triples vectors, at most two expanded spin blocks, and
        # working memory for the direct traces and sparse sector products.
        size = [
            sum((comb(n, k) * comb(n, j - k)) ** 2 for k in range(j + 1))
            for j in range(4)
        ]
        budget += 8 * (24 * sum(size) + 4 * n**6 + 100 * n**4)
        budget += 4 * comb(2 * n, 3) ** 2
        # Sparse spectator maps through rank three with a diagonal core,
        # dense active density and empty virtuals. Allow COO construction.
        d = 2 * (no - ncas + ncas**2)
        pair = no**4 + 2 * comb(no, 2) ** 2
        budget += 32 * (
            (2 * n + d) * (size[1] + size[2]) + (comb(2 * n, 2) + pair) * size[1]
        )
        return budget
    for j in range(1, 5):
        size = sum((comb(n, k) * comb(n, j - k)) ** 2 for k in range(j + 1))
        neighbors = [comb(j, i) ** 2 for i in range(1, j)]
        budget += 4 * comb(2 * n, j) ** 2
        budget += size * (8 * 32 + 12 * sum(neighbors) + 32 * max(neighbors, default=0))
    return budget


def _backend(n, algebra):
    if algebra not in ("auto", "traced", "explicit", "spatial"):
        raise ValueError("algebra must be 'auto', 'traced', 'explicit' or 'spatial'")
    if n < 2 or (n > 31 and algebra in ("traced", "explicit")):
        raise ValueError(
            f"MR-EOM requires 2 to 31 unfrozen MOs for 64-bit strings, got {n}"
        )
    if algebra == "explicit" and n > 7:
        raise ValueError(
            f"Explicit rank-four MR-EOM supports at most 7 unfrozen orbitals, got {n}"
        )
    if algebra == "auto":
        if n > 16:
            return "spatial"
        return "explicit" if n <= 6 else "traced"
    return algebra


def _integrals(
    mc,
    frozen,
    selected=None,
    algebra="auto",
    *,
    history=0,
    iterative=(),
    newton=(),
    krylov=(),
    krylov_space=48,
):
    c = _orbitals(mc, frozen) if selected is None else selected
    n = c.shape[1] - frozen
    algebra = _backend(n, algebra)
    nc, na = mc.ncore - frozen, mc.ncas
    no = nc + na
    nv = n - no
    memory = _solver_memory(n, mc.mol.nao, no, na, algebra)
    if newton or krylov:
        from ._mr_eom_newton import workspace

        memory += workspace(n, nc, no, newton, krylov, krylov_space)
    if history:
        # Largest packed residual, two history arrays, stacking and the
        # least-squares work arrays. No history spans multiple steps.
        counts = {
            "T": nv * no * (1 + nv * no),
            "SXD": 2 * nv * na * (no**2 - na**2),
            "U": na**2 * nc**2,
        }
        size = max((counts[name] for name in iterative), default=0)
        memory += 8 * 8 * history * size
    memory /= 1e6
    if not memory <= mc.max_memory:
        kind = "rank-four and Newton" if newton or krylov else "rank-four"
        raise MemoryError(
            f"MR-EOM {algebra} {kind} array budget is {memory:.2f} MB for {n} MOs, "
            f"max_memory is {mc.max_memory} MB"
        )
    e, h = _core_hamiltonian(mc, c, frozen)
    c = c[:, frozen:]
    eri = ao2mo.restore(1, ao2mo.kernel(mc.mol, c, max_memory=mc.max_memory), n)
    return e, c.T @ h @ c, eri.transpose(0, 2, 1, 3)


def _electron_counts(shape, ncas, nelecas):
    """State-average mixes can have different M_S for the same spatial CAS."""
    n = sum(nelecas)
    options = [nelecas] + [(n - i, i) for i in range(n // 2 + 1) if n - i <= ncas]
    for na, nb in options:
        if shape == (comb(ncas, na), comb(ncas, nb)):
            return int(na), int(nb)
    raise ValueError("Need full alpha/beta determinant CI tensors for the stated CAS")


def _ensemble(mc, h, w, nc, no):
    """Construct the spin-free RDMs and check each root against the CAS Hamiltonian."""
    ncas = mc.ncas
    if not 0 < sum(mc.nelecas) < 2 * ncas:
        raise ValueError("Need an active space with both electrons and holes")
    ci = list(mc.ci) if isinstance(mc.ci, (list, tuple)) else [mc.ci]
    weights = _real(getattr(mc, "weights", [1.0]), "state weights")
    if (
        weights.shape != (len(ci),)
        or np.any(weights < 0.0)
        or abs(weights.sum() - 1.0) > 1e-9
    ):
        raise ValueError("Need normalized nonnegative weights for all reference roots")
    a = slice(nc, no)
    f = h + 2 * np.einsum("piqi->pq", w[:, :nc, :, :nc])
    f -= np.einsum("piiq->pq", w[:, :nc, :nc, :])
    eri = w[a, a, a, a].transpose(0, 2, 1, 3)
    d = np.zeros_like(h)
    d[:nc, :nc] = np.eye(nc) * 2.0
    pair = np.zeros_like(eri)
    for weight, root in zip(weights, ci):
        x = _real(root, "CAS vector")
        ne = _electron_counts(x.shape, ncas, mc.nelecas)
        if abs(np.linalg.norm(x) - 1) > 1e-8:
            raise ValueError("Each reference CI vector must have unit norm")
        h2 = fci.direct_spin1.absorb_h1e(f[a, a], eri, ncas, ne, 0.5)
        sigma = fci.direct_spin1.contract_2e(h2, x, ncas, ne)
        if np.linalg.norm(sigma - np.vdot(x, sigma) * x) > 1e-6:
            raise ValueError(
                "Reference is not a CAS eigenstate of the supplied orbitals"
            )
        d1, d2 = fci.direct_spin1.make_rdm12(x, ncas, ne)
        d[a, a] += weight * d1
        pair += weight * d2
    dm2 = np.einsum("pr,qs->pqrs", d, d) - 0.5 * np.einsum("ps,qr->pqrs", d, d)
    dm2[a, a, a, a] = pair.transpose(0, 2, 1, 3)
    return d, dm2


def _check_energy(mc, value):
    ref = _real(mc.e_tot, "CAS energy")
    if ref.ndim or not np.isfinite(value) or abs(value - float(ref)) > 1e-6:
        raise ValueError(
            "The CAS energy does not match the conventional-integral Hamiltonian"
        )


def select_orbitals(mc, *, frozen=0, core_threshold=0.0, virtual_threshold=1.0):
    """Inspect first-order core and virtual selection before the rank-four solve.

    Each percentage limits discarded cumulative density weight. The initial
    frozen prefix and active columns are preserved. The returned MO array
    starts with all frozen orbitals, including the newly discarded core.
    """
    c = _orbitals(mc, frozen)
    nc, na = mc.ncore, mc.ncas
    thresholds = core_threshold, virtual_threshold
    check_space(
        mc.mol.nao, nc - frozen, na, c.shape[1] - nc - na, thresholds, mc.max_memory
    )
    e, core_h = _core_hamiltonian(mc, c, nc)
    ca = c[:, nc : nc + na]
    h = ca.T @ core_h @ ca
    eri = ao2mo.restore(1, ao2mo.kernel(mc.mol, ca, max_memory=mc.max_memory), na)
    w = eri.transpose(0, 2, 1, 3)
    dm, pair = _ensemble(mc, h, w, 0, na)
    _check_energy(mc, e + np.sum(h * dm) + 0.5 * np.sum(w * pair))
    return choose(mc, c, frozen, core_h, dm, pair, w, thresholds)


def _classes(level, spin, excitations):
    if excitations is None:
        return _CLASSES[level]
    if isinstance(excitations, dict):
        if spin not in excitations:
            return _CLASSES[level]
        excitations = excitations[spin]
    if not isinstance(excitations, (list, tuple)) or any(
        not isinstance(key, str) or key not in _EXCITATIONS for key in excitations
    ):
        raise ValueError(
            f"Use a list or tuple of excitations from {tuple(_EXCITATIONS)}"
        )
    if len(set(excitations)) != len(excitations):
        raise ValueError("Duplicate excitation class")
    # Keep the CAS first and the same ordering as the default spaces.
    return ((0, 0),) + tuple(v for k, v in _EXCITATIONS.items() if k in excitations)


def _direct(solver, nc, no, tol, cycles):
    if solver not in ("dense", "direct", "direct-cuda"):
        raise ValueError("ci_solver must be 'dense', 'direct' or 'direct-cuda'")
    options = DirectCI(nc, no, tol, cycles, gpu=solver == "direct-cuda")
    return options if solver != "dense" else None


def _spaces(n, nc, no, ne, roots, level, max_memory, excitations=None, *, direct=None):
    """Enumerate the selected classes and build spin projectors once."""
    if not isinstance(roots, dict) or not roots:
        raise ValueError("roots must be a nonempty {spin: count} mapping")
    if excitations is not None and level == "U":
        raise ValueError("Custom excitations require level T or SXD")
    if isinstance(excitations, dict) and any(
        isinstance(s, bool) or s not in roots for s in excitations
    ):
        raise ValueError("Excitations must refer to a requested spin")
    for spin, nr in roots.items():
        if (
            not isinstance(spin, Real)
            or isinstance(spin, bool)
            or not np.isfinite(spin)
            or not 0 <= spin <= min(ne, 2 * n - ne) * 0.5
            or (ne * 0.5 - spin) % 1
        ):
            raise ValueError(f"Spin {spin} is incompatible with the electron count")
        if not isinstance(nr, Integral) or isinstance(nr, bool) or nr <= 0:
            raise ValueError("Each requested root count must be a positive integer")
        na, nb = int(ne * 0.5 + spin), int(ne * 0.5 - spin)
        classes = _classes(level, spin, excitations)
        det, masks, u, ref = project(
            n,
            nc,
            no,
            na,
            nb,
            classes,
            max_memory,
            direct_roots=int(nr) if direct is not None else None,
        )
        if nr > u.shape[1]:
            raise ValueError(
                f"Requested {nr} roots for spin {spin}, only {u.shape[1]} available"
            )
        yield spin, nr, det, masks, u, ref


def _diagonalize(spaces, constant, h1, eri, direct=None):
    states, dimensions, cas = [], {}, {}
    for spin, nr, det, masks, u, reference_dim in spaces:
        if direct is not None:
            e, coeff, reference = direct.solve(
                spin, nr, det, masks, u, reference_dim, h1, eri
            )
        else:
            if len(h1) > 31:
                h = _wide_hamiltonian(det, len(h1), h1, eri)
                sub = u.T @ (h @ u)
            else:
                h = _internal_matrix(det, len(h1), h1, eri)
                sub = (u.T @ (h @ u)).toarray()
            reference = np.linalg.eigvalsh(sub[:reference_dim, :reference_dim])
            e, v = np.linalg.eigh(sub)
            coeff = u @ v[:, :nr]
        dimensions[spin] = u.shape[1]
        cas[spin] = reference + constant
        for i, x in enumerate(coeff.T):
            weights = {k: float(x[m] @ x[m]) for k, m in masks.items()}
            states.append(
                State(float(spin), i, float(e[i] + constant), det, x, weights)
            )
    return tuple(states), dimensions, cas


def kernel(
    mc,
    roots,
    *,
    level="U",
    ccpt=False,
    frozen=0,
    tol=1e-8,
    max_cycle=100,
    singular_pt=0.0,
    u_threshold=0.05,
    ccpt_singles="orca7",
    sxd_equations="km",
    orbital_selection=None,
    algebra="auto",
    excitations=None,
    u_vertex=None,
    diis_space=14,
    solver="diis",
    krylov_space=48,
    krylov_rtol=0.1,
    ci_solver="dense",
    ci_tol=1e-9,
    ci_max_cycle=100,
):
    """Compute state-universal MR-EOM spectra from a solved CAS reference.

    level='T', 'SXD', 'U' stops after T|Td, T|Td|SXD or T|Td|SXD|U.
    At T or SXD, excitations overrides the final CI classes. Supply a list
    or tuple of '1h', '1p', '2h', '1h1p', '2h1p' or a dict mapping spins to
    such lists. Omitted spins retain the default. An empty tuple keeps CAS only.
    ccpt=True estimates T and SXD perturbatively. U remains iterative.
    ccpt_singles='ekt' uses only the EKT term for active singles.
    sxd_equations='orca7' selects an empirical alternative to the default
    KM equations for the SXD step. With CCPT this changes the
    transformed Hamiltonian at fixed amplitudes. The SXD step reports
    the unmodified residual in its km_residual field.
    u_vertex="midpoint" averages the active exchange block before and
    after U, whereas "outgoing" uses the final block. At level U the
    default is midpoint for the orca7 equations and outgoing for km.
    diis_space limits the number of Jacobi updates retained for mixing.
    Use 1 for plain Jacobi. A larger space can help slowly converging SXD.
    solver='diis' uses those updates. 'newton' takes full dense Newton
    steps and 'newton-line' minimizes the scaled residual on each ray.
    'newton-krylov' applies the analytic tangent without the dense Jacobian
    and minimizes the residual along the inexact step. krylov_space limits
    the number of GMRES directions retained between restarts. krylov_rtol
    caps the adaptive inner tolerance, either globally (default 0.1)
    or by stage, e.g. {'SXD': 1e-6} to tighten only SXD. Use
    'newton-krylov-cuda' for double-precision CuPy products and Arnoldi
    vectors or 'newton-krylov-graph' for CUDA PyTorch with graph replay
    in T and SXD. Nonlinear residuals and line minimizations run on CPU.
    Set e.g. solver={'T':'newton-line', 'SXD':'newton'} to override only
    selected iterative stages. Different choices can reach different roots.
    ci_solver="direct" replaces the final dense eigensolve with spin-projected
    block Davidson. ci_tol bounds every determinant residual in Hartree.
    ci_max_cycle limits its iterations. See result.ci_info per spin.
    ci_solver="direct-cuda" keeps the Davidson vectors and actions on a
    CuPy device and verifies the final residuals on the host.
    singular_pt>0 holds low-occupation active T pairs at a projected EKT estimate.
    u_threshold selects active hole pairs for U. The default algebra uses
    explicit sectors for 2 to 6 correlated MOs, direct rank-four traces
    for 7 to 16 and spatial tensor products above 16. Force 'explicit'
    (up to 7 MOs), 'traced' or 'spatial' for cross-checks.
    orbital_selection=(core_percent, virtual_percent) enables the first-order
    selection before the transform and EOM memory checks.
    """
    if level not in _CLASSES:
        raise ValueError("level must be T, SXD or U")
    if not isinstance(ccpt, bool) or ccpt_singles not in ("orca7", "ekt"):
        raise ValueError("Use ccpt=True or False and ccpt_singles='orca7' or 'ekt'")
    if (
        not isinstance(max_cycle, Integral)
        or isinstance(max_cycle, bool)
        or max_cycle <= 0
        or not isinstance(tol, Real)
        or isinstance(tol, bool)
        or not np.isfinite(tol)
        or tol <= 0
    ):
        raise ValueError("tol and max_cycle must be positive")
    if not (0 <= singular_pt <= 1 and 0 < u_threshold <= 1):
        raise ValueError(
            "singular_pt and u_threshold must lie in [0,1], u_threshold > 0"
        )
    if (
        not isinstance(diis_space, Integral)
        or isinstance(diis_space, bool)
        or diis_space <= 0
    ):
        raise ValueError("diis_space must be a positive integer")
    if ccpt and singular_pt:
        raise ValueError("singular_pt is only defined for iterative T")
    if sxd_equations not in ("km", "orca7"):
        raise ValueError("sxd_equations must be 'km' or 'orca7'")
    if sxd_equations == "orca7" and level == "T":
        raise ValueError("sxd_equations='orca7' requires SXD")
    if u_vertex is not None and (
        level != "U" or u_vertex not in ("outgoing", "midpoint")
    ):
        raise ValueError("u_vertex requires level U and 'outgoing' or 'midpoint'")
    if level == "U" and u_vertex is None:
        u_vertex = "midpoint" if sxd_equations == "orca7" else "outgoing"
    selection = None
    if orbital_selection is not None:
        if (
            not isinstance(orbital_selection, (tuple, list))
            or len(orbital_selection) != 2
        ):
            raise ValueError(
                "orbital_selection must contain core and virtual percentages"
            )
        selection = select_orbitals(
            mc,
            frozen=frozen,
            core_threshold=orbital_selection[0],
            virtual_threshold=orbital_selection[1],
        )
        frozen = selection.frozen
    order = tuple(_CLASSES)
    stages = order[: order.index(level) + 1]
    iterative = tuple(name for name in stages if not ccpt or name == "U")
    if (
        not isinstance(krylov_space, Integral)
        or isinstance(krylov_space, bool)
        or krylov_space < 1
    ):
        raise ValueError("krylov_space must be a positive integer")
    krylov_space = int(krylov_space)
    methods = (
        "diis",
        "newton",
        "newton-line",
        "newton-krylov",
        "newton-krylov-cuda",
        "newton-krylov-graph",
    )
    if isinstance(solver, dict):
        if not solver.keys() <= set(iterative):
            raise ValueError("solver keys must refer to iterative MR-EOM stages")
        options = solver
    else:
        if not isinstance(solver, str) or solver not in methods:
            raise ValueError(f"solver must be one of {methods} or a dict")
        if not iterative and solver != "diis":
            raise ValueError("No iterative MR-EOM stage available for Newton")
        options = dict.fromkeys(iterative, solver)
    if any(not isinstance(v, str) or v not in methods for v in options.values()):
        raise ValueError(f"solver values must be one of {methods}")
    newton = tuple(
        name for name in iterative if options.get(name) in ("newton", "newton-line")
    )
    krylov = tuple(
        name for name in iterative if options.get(name, "").startswith("newton-krylov")
    )
    if isinstance(krylov_rtol, dict):
        if not krylov_rtol.keys() <= set(krylov):
            raise ValueError("krylov_rtol keys must refer to Newton-Krylov stages")
        limits = krylov_rtol
    else:
        limits = dict.fromkeys(stages, krylov_rtol)
    if any(
        not isinstance(v, Real) or isinstance(v, bool) or not 0 < v <= 0.1
        for v in limits.values()
    ):
        raise ValueError("krylov_rtol must be in (0, 0.1]")
    history = min(int(diis_space), int(max_cycle) - 1)
    e, h, w = _integrals(
        mc,
        frozen,
        selection.mo_coeff if selection else None,
        algebra,
        history=history,
        iterative=tuple(
            name for name in iterative if options.get(name, "diis") == "diis"
        ),
        newton=newton,
        krylov=krylov,
        krylov_space=krylov_space,
    )
    n, nc = len(h), mc.ncore - frozen
    no = nc + mc.ncas
    ne = 2 * nc + sum(mc.nelecas)
    algebra = _backend(n, algebra)
    direct = _direct(ci_solver, nc, no, ci_tol, ci_max_cycle)
    spaces = list(
        _spaces(n, nc, no, ne, roots, level, mc.max_memory, excitations, direct=direct)
    )
    d, pair = _ensemble(mc, h, w, nc, no)
    if algebra == "spatial":
        g = SpatialAlgebra(n, d, pair, nc, no)
    elif algebra == "traced":
        g = TracedAlgebra(n, d, pair, no)
    else:
        g = Algebra(n, d, pair)
    km = g.normal([np.array([e]), g.one(h), g.two(w)])
    reference = float(km[0][0])
    _check_energy(mc, reference)
    t = Transform(g, km, nc, no)
    steps = []
    u_input = None
    for name in stages:
        if name == "U":
            km = t.symmetrize(km, "SXD")
            if u_vertex == "midpoint":
                u_input = km
        km, step = t.solve(
            km,
            name,
            name in iterative,
            tol,
            max_cycle,
            singular_pt,
            u_threshold,
            ccpt_singles,
            sxd_equations,
            diis_space,
            options.get(name, "diis"),
            krylov_space,
            limits.get(name, 0.1),
        )
        steps.append(step)
        if name == "T":
            km = t.adjoint(km, step)
    bare = g.bare(t.symmetrize(km, level, u_input=u_input))
    constant = float(bare[0][0])
    h1 = g.spatial_one(bare[1])
    eri = g.spatial_two(bare[2]).transpose(0, 2, 1, 3)
    del g, t
    states, dimensions, cas = _diagonalize(spaces, constant, h1, eri, direct)
    return Result(
        level,
        ccpt,
        reference,
        tuple(steps),
        states,
        dimensions,
        cas,
        constant,
        h1,
        eri,
        selection,
        mc.mol,
        selection.mo_coeff if selection else _real(mc.mo_coeff, "orbitals").copy(),
        frozen,
        mc.max_memory,
        algebra,
        nc,
        mc.ncas,
        u_vertex,
        ci_solver,
        ci_tol,
        ci_max_cycle,
        direct.info if direct is not None else None,
    )
