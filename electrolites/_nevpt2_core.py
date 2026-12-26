"""Optional chemical partition of the doubly occupied DLPNO-NEVPT2 space."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf.data import elements
from scipy.linalg import solve_triangular

from .dlpno.setup import count_frozen_core


@dataclass(frozen=True)
class CoreOptions:
    """Choose a frozen subspace and a separately localized correlated core.

    freeze=True freezes all explicit chemical core orbitals, False correlates
    them all, and an integer freezes that many spatial orbitals. core_electrons
    optionally overrides the chemical table per atom, including ECP electrons.
    Each entry is an even integer or None to retain the table value.
    semicore controls the remaining Sc through Zn 3s/3p shell only.
    min_gap is in hartree. min_weight is a squared subspace projection.
    """

    freeze: bool | int = True
    semicore: str = "valence"
    core_electrons: tuple[int | None, ...] | None = None
    min_weight: float = 0.9
    min_gap: float = 1e-6

    def __post_init__(self):
        if not isinstance(self.freeze, Integral) or self.freeze < 0:
            raise ValueError(
                "freeze must be a bool or nonnegative spatial orbital count"
            )
        if self.semicore not in ("valence", "correlated", "frozen"):
            raise ValueError("semicore must be 'valence', 'correlated' or 'frozen'")
        if self.core_electrons is not None:
            if not isinstance(self.core_electrons, tuple) or any(
                k is not None
                and (
                    not isinstance(k, Integral) or isinstance(k, bool) or k < 0 or k % 2
                )
                for k in self.core_electrons
            ):
                raise ValueError(
                    "core_electrons must be a tuple of even nonnegative integers or None"
                )
        for key in ("min_weight", "min_gap"):
            x = getattr(self, key)
            if (
                isinstance(x, bool)
                or not isinstance(x, Real)
                or not np.isfinite(x)
                or x <= 0
            ):
                raise ValueError(f"{key} must be positive and finite")
        if self.min_weight > 1:
            raise ValueError("min_weight must be at most one")


@dataclass(frozen=True)
class CoreAtom:
    """Electron counts include the ECP. Orbital counts exclude it."""

    symbol: str
    nuclear_charge: int
    ecp_electrons: int
    core_electrons: int
    deep: int
    semicore: int


@dataclass(frozen=True)
class CoreReport:
    """Indices refer to the energy-sorted inactive orbitals before selection."""

    atoms: tuple[CoreAtom, ...]
    nfrozen: int
    correlated_core: int
    deep: tuple[int, ...]
    semicore: tuple[int, ...]
    order: tuple[int, ...]
    energies: tuple[float, ...]
    deep_weights: tuple[float | None, ...]
    semicore_weights: tuple[float | None, ...]
    boundary_gap: float | None
    active_gap: float | None

    @property
    def reordered(self):
        return self.order != tuple(range(len(self.order)))


def atomic_cores(mol, options=CoreOptions()):
    """Return the chemical partition per atom, without solving a reference."""
    if not isinstance(options, CoreOptions):
        raise TypeError("core must be a CoreOptions instance")
    overrides = options.core_electrons
    if overrides is None:
        overrides = (None,) * mol.natm
    if len(overrides) != mol.natm:
        raise ValueError("core_electrons must have one entry per atom")
    atoms = []
    for i, override in enumerate(overrides):
        symbol = mol.atom_symbol(i)
        z = elements.charge(symbol)
        ecp = int(mol.atom_nelec_core(i))
        if ecp < 0 or ecp % 2 or ecp > z or mol.atom_charge(i) != z - ecp:
            raise ValueError(f"cannot infer a closed-shell ECP for atom {i} ({symbol})")
        if override is None:
            # ORCA 7 Table 2.127 differs from PySCF for Nh through Og.
            target = 100 if z >= 113 else int(2 * elements.chemcore_atm[z])
        else:
            target = int(override)
        if target > z:
            raise ValueError(f"chemical core exceeds nuclear charge on atom {i}")
        deep = max(0, target - ecp) // 2
        semi = 0
        if 21 <= z <= 30:
            if target < 10 and options.semicore != "valence":
                raise ValueError(
                    "3s/3p selection requires the complete 1s through 2p core"
                )
            semi = max(0, 18 - max(target, ecp, 10)) // 2
        atoms.append(CoreAtom(symbol, z, ecp, target, deep, semi))
    if all(k is None for k in overrides) and all(a.nuclear_charge < 113 for a in atoms):
        if sum(a.deep for a in atoms) != count_frozen_core(mol):
            raise ValueError(
                "chemical core count disagrees with the shared molecular count"
            )
    return tuple(atoms)


def _select(indices, counts, projected, min_weight, label):
    """Check a low-energy span, then try a localized crossing repair."""
    size = sum(counts)
    if size > len(indices):
        raise ValueError(f"{label} exceeds the available inactive space")
    if not size:
        return (), (None,) * len(counts)

    def check(selected):
        weights = []
        for i, count in enumerate(counts):
            if not count:
                weights.append(None)
                continue
            singular = np.linalg.svd(projected[i][:, selected], compute_uv=False)
            if count > len(singular) or singular[count - 1] ** 2 < min_weight:
                return None
            weights.append(float(singular[count - 1] ** 2))
        return tuple(weights)

    selected = indices[:size]
    weights = check(selected)
    if weights is None:
        # A chemically deep orbital can be above another atom's valence.
        # Require the lowest individually localized candidates on each atom
        # to be disjoint and verify the entire selected span again.
        found = []
        for i, count in enumerate(counts):
            if count:
                population = np.sum(projected[i] ** 2, axis=0)
                found.extend(
                    [k for k in indices if population[k] >= min_weight][:count]
                )
        selected = tuple(sorted(set(found)))
        if len(selected) == size:
            weights = check(selected)
    if weights is None:
        raise ValueError(
            f"ambiguous {label} assignment by atomic projection, supply explicit orbital blocks"
        )
    return selected, weights


def _resolve_degenerate(c, sc, eps):
    """Anchor exactly degenerate spans to deterministic AO projections."""
    if not eps.size:
        return
    tol = 64 * np.finfo(float).eps * max(1, abs(eps).max()) * len(eps)
    edges = np.r_[0, np.flatnonzero(np.diff(eps) > tol) + 1, len(eps)]
    for lo, hi in zip(edges, edges[1:]):
        if hi - lo < 2:
            continue
        # Project an AO with maximum residual norm, using the first of
        # numerically tied pivots. Reorthogonalize in the MO metric.
        sub = sc[:, lo:hi]
        q = np.empty((hi - lo, hi - lo))
        for k in range(hi - lo):
            prev = q[:, :k]
            residual = sub - (sub @ prev) @ prev.T
            norm = np.sum(residual**2, axis=1)
            idx = np.flatnonzero(norm >= norm.max() * (1 - 1e-10))[0]
            v = residual[idx] - prev @ (prev.T @ residual[idx])
            q[:, k] = v / np.linalg.norm(v)
        c[:, lo:hi] = c[:, lo:hi] @ q
        sc[:, lo:hi] = sub @ q


def partition_core(mol, inactive, active, fock, overlap, options):
    """Order only inactive MOs. Preserve the active and external subspaces."""
    atoms = atomic_cores(mol, options)
    deep_counts = tuple(a.deep for a in atoms)
    semi_counts = tuple(
        a.semicore if options.semicore != "valence" else 0 for a in atoms
    )
    n = sum(deep_counts)
    frozen = (
        (n if options.freeze else 0)
        if isinstance(options.freeze, bool)
        else int(options.freeze)
    )
    if frozen > n:
        raise ValueError("freeze exceeds the number of chemical core orbitals")
    if options.semicore == "frozen":
        if frozen != n:
            raise ValueError("frozen semicore requires a fully frozen chemical core")
        frozen += sum(semi_counts)
    f = inactive.T @ fock @ inactive
    eps, u = np.linalg.eigh((f + f.T) * 0.5)
    c = inactive @ u
    sc = overlap @ c
    _resolve_degenerate(c, sc, eps)
    projected = {}
    for i, (_, _, x, y) in enumerate(mol.aoslice_by_atom()):
        if deep_counts[i] or semi_counts[i]:
            # Project onto the whole AO span of atom i. The kth singular
            # value tests whether k independent core directions are present.
            chol = np.linalg.cholesky(overlap[x:y, x:y])
            projected[i] = solve_triangular(chol, sc[x:y], lower=True)
    indices = tuple(range(len(eps)))
    deep, wd = _select(
        indices, deep_counts, projected, options.min_weight, "chemical core"
    )
    deep_set = set(deep)
    remaining = tuple(k for k in indices if k not in deep_set)
    semi, ws = _select(
        remaining, semi_counts, projected, options.min_weight, "semicore"
    )
    selected = deep + semi
    active_gap = None
    if selected and active.shape[1]:
        fa = active.T @ fock @ active
        active_gap = float(
            np.linalg.eigvalsh(0.5 * (fa + fa.T))[0] - max(eps[k] for k in selected)
        )
        if active_gap < options.min_gap:
            raise ValueError("the selected core overlaps the active energy range")
    # Reject any numerical degeneracy straddling the frozen, core,
    # semicore or ordinary inactive boundary, including after a repair.
    labels = np.zeros(len(eps), dtype=int)
    labels[list(deep)] = 1
    labels[list(semi)] = 2
    labels[list(selected[:frozen])] = 3
    gaps = np.diff(eps)[np.diff(labels) != 0]
    gap = float(gaps.min()) if gaps.size else None
    if gap is not None and gap < options.min_gap:
        raise ValueError(
            "degenerate inactive orbitals straddle the requested core boundary"
        )
    semi_set = set(semi)
    order = selected + tuple(k for k in remaining if k not in semi_set)
    report = CoreReport(
        atoms,
        frozen,
        len(selected) - frozen,
        deep,
        semi,
        order,
        tuple(float(x) for x in eps),
        wd,
        ws,
        gap,
        active_gap,
    )
    return c[:, order], report
