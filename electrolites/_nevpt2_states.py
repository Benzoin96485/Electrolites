"""State selection for independent Dyall solves on a common CAS reference."""

from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
from pyscf.fci import spin_op
from pyscf.mcscf.addons import StateAverageFCISolver, StateAverageMixFCISolver

if TYPE_CHECKING:
    from ._nevpt2_denominators import DenominatorReport
    from .dlpno_nevpt2 import CanonicalRIResult, LocalNEVPT2Result


@dataclass(frozen=True)
class RootEnergy:
    """One eigenstate in PySCF solver order. All energies are in hartree."""

    index: int
    block: int
    root: int
    nelecas: tuple[int, int]
    multiplicity: int
    symmetry: int | str | None
    weight: float | None
    inactive_root: int
    spin_removed: float
    ci_residual: float
    e_ref: float
    e_class: dict[str, float]
    result: "LocalNEVPT2Result | CanonicalRIResult | None" = field(repr=False)
    denominators: dict[str, "DenominatorReport"] = field(
        default_factory=dict, repr=False
    )

    @property
    def e_corr(self):
        return sum(self.e_class.values())

    @property
    def e_tot(self):
        return self.e_ref + self.e_corr


@dataclass(frozen=True)
class StateEnergies:
    """Independent state-specific energies, without an effective Hamiltonian."""

    states: tuple[RootEnergy, ...]
    nroots: int

    @property
    def weighted_total(self):
        """Return a mean only for a complete state-averaged reference."""
        if len(self.states) != self.nroots or self.states[0].weight is None:
            return None
        return sum(s.weight * s.e_tot for s in self.states)

    def by_index(self, index):
        """Look up a selected root by its global index in the input CI list."""
        for state in self.states:
            if state.index == index:
                return state
        raise KeyError(index)

    def gap(self, initial, final):
        """Signed final minus initial corrected energy in hartree."""
        return self.by_index(final).e_tot - self.by_index(initial).e_tot


def _vectors(mc):
    ci = mc.ci
    if isinstance(ci, (tuple, list)) or getattr(ci, "ndim", None) == 3:
        return ci
    return (ci,)


def _blocks(mc):
    """Match PySCF's flattening of a mixed solver into a CI vector list."""
    solver = getattr(mc, "fcisolver", None)
    ne = tuple(int(x) for x in mc.nelecas)
    count = len(_vectors(mc))
    if not isinstance(solver, StateAverageMixFCISolver):
        return ((solver, ne, count),)
    blocks = []
    for child in solver.fcisolvers:
        spin = child.spin
        if spin is not None and (
            not isinstance(spin, Integral) or (sum(ne) - spin) % 2
        ):
            raise ValueError("inconsistent spin in a state-average solver block")
        pair = tuple(int(x) for x in solver._get_nelec(child, ne))
        if sum(pair) != sum(ne) or min(pair) < 0 or max(pair) > mc.ncas:
            raise ValueError(
                "inconsistent electron counts in a state-average solver block"
            )
        blocks.append((child, pair, int(child.nroots)))
    if any(k < 1 for _, _, k in blocks) or sum(k for _, _, k in blocks) != count:
        raise ValueError("state-average block sizes disagree with the CI list")
    return tuple(blocks)


def root_sector(mc, index):
    """Active alpha/beta pair for a global root, without transferring the CI vector."""
    vectors = _vectors(mc)
    if not 0 <= index < len(vectors) or vectors[index] is None:
        raise ValueError("the requested CASCI root is unavailable")
    offset = 0
    for _, ne, count in _blocks(mc):
        if index < offset + count:
            return ne
        offset += count
    raise ValueError("the requested CASCI root is unavailable")


def root_vector(mc, index):
    """Resolve the determinant sector for a single global root index."""
    ne = root_sector(mc, index)
    return np.asarray(_vectors(mc)[index]), ne


def _indices(values, limit, kind):
    if isinstance(values, (Set, str, bytes)):
        raise ValueError(f"expected an ordered sequence of {kind} indices")
    try:
        values = tuple(values)
    except TypeError as exc:
        raise ValueError(f"expected a sequence of {kind} indices") from exc
    if not values or any(
        not isinstance(k, Integral) or isinstance(k, bool) or not 0 <= k < limit
        for k in values
    ):
        raise ValueError(f"empty selection or invalid {kind} index")
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {kind} index")
    return tuple(map(int, values))


def _selection(blocks, roots, selected_roots):
    count = sum(n for _, _, n in blocks)
    if selected_roots is None:
        return _indices(range(count) if roots is None else roots, count, "root")
    if roots is not None:
        raise ValueError("roots and selected_roots are mutually exclusive")
    if not isinstance(selected_roots, Mapping):
        raise ValueError("selected_roots must map solver blocks to root indices")
    order = _indices(selected_roots, len(blocks), "block")
    offsets = np.cumsum([0] + [n for _, _, n in blocks])
    return tuple(
        int(offsets[k]) + i
        for k in order
        for i in _indices(selected_roots[k], blocks[k][2], "root")
    )


class StateBatch:
    """Private, single-call cache of the root-independent CAS integrals."""

    def __init__(self, mc, reference, reuse):
        self.mc = mc
        self.reference = reference
        self.reuse = reuse
        self.inactive = None
        self.fixed = None
        self.checked = []
        self.diagnostics = None

    def spin(self, index, ci, ne):
        """Reject a badly mixed input before its Löwdin projector is applied."""
        n = int(self.mc.ncas)
        ss = spin_op.contract_ss(ci, n, ne)
        value = float(np.vdot(ci, ss))
        ms = abs(ne[0] - ne[1]) / 2
        highest = min(sum(ne), 2 * n - sum(ne)) / 2
        if not np.isfinite(value) or value < -1e-9:
            raise ValueError(f"invalid spin expectation for root {index}")
        spin = ms + round((np.sqrt(1 + 4 * value) - 1) / 2 - ms)
        # If less than 1e-5 of the norm is outside this sector then this
        # residual cannot exceed 1e-5 times the spectral span of S^2.
        span = highest * (highest + 1) - ms * (ms + 1)
        residual = np.linalg.norm(ss - spin * (spin + 1) * ci)
        if not ms <= spin <= highest or residual > 1e-5 * span + 1e-9:
            raise ValueError(f"root {index} has appreciable spin contamination")
        return spin

    def check(self, index, ci, ne, spin, removed, residual, e_ref):
        """Check spin, orthogonality and identity before the local solve."""
        if not np.isfinite(removed) or removed > 1e-5:
            raise ValueError(f"root {index} has appreciable spin contamination")
        for previous, pair in self.checked:
            if ne == pair:
                raw = _vectors(self.mc)[previous]
                if abs(np.vdot(ci, raw)) > 1e-6 * np.linalg.norm(raw):
                    raise ValueError(f"roots {previous} and {index} are not orthogonal")
        self.checked.append((index, ne))
        if abs(e_ref - self.reference[index]) > 1e-6:
            raise ValueError(f"root {index} energy disagrees with the CAS reference")
        self.diagnostics = int(2 * spin + 1), float(removed), float(residual)


def unwrap(mc):
    return (mc.mc, mc) if isinstance(mc, StateBatch) else (mc, None)


def solve_states(
    mc,
    driver,
    reuse,
    /,
    *,
    roots=None,
    selected_roots=None,
    keep_results=False,
    **kwargs,
):
    """Evaluate selected eigenstates serially in the requested order."""
    if "root" in kwargs:
        raise ValueError("use roots or selected_roots for a state batch")
    if not isinstance(keep_results, bool):
        raise ValueError("keep_results must be boolean")
    if kwargs.get("return_spaces") and not keep_results:
        raise ValueError("return_spaces requires keep_results=True")
    if kwargs.get("density") is not None and not keep_results:
        raise ValueError("a state density requires keep_results=True")
    if not np.all(getattr(mc, "converged", False)):
        raise ValueError("a converged CASCI or CASSCF reference is required")
    blocks = _blocks(mc)
    indices = _selection(blocks, roots, selected_roots)
    count = sum(n for _, _, n in blocks)
    solver = mc.fcisolver
    if not np.all(getattr(solver, "converged", True)):
        raise ValueError("a converged CAS solver is required")
    averaged = isinstance(solver, StateAverageFCISolver)
    weights = None
    if averaged:
        weights = np.asarray(solver.weights, dtype=float)
        if (
            weights.shape != (count,)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or abs(weights.sum() - 1) > 1e-8
        ):
            raise ValueError("expected one nonnegative normalized weight per CAS root")
    raw = np.atleast_1d(mc.e_states if averaged else mc.e_tot)
    if raw.shape != (count,) or np.iscomplexobj(raw) or not np.isfinite(raw).all():
        raise ValueError("expected one real reference energy per CAS root")
    if averaged and not np.isclose(mc.e_tot, weights @ raw, rtol=0, atol=1e-6):
        raise ValueError("the weighted energy disagrees with the CAS reference")
    batch = StateBatch(mc, raw, reuse)
    labels = [
        (i, j, ne, getattr(child, "wfnsym", None))
        for i, (child, ne, size) in enumerate(blocks)
        for j in range(size)
    ]
    rows = []
    for index in indices:
        block, root, ne, symmetry = labels[index]
        result = driver(batch, root=index, **kwargs)
        mult, removed, residual = batch.diagnostics
        rows.append(
            RootEnergy(
                index,
                block,
                root,
                ne,
                mult,
                symmetry,
                None if weights is None else float(weights[index]),
                indices[0] if reuse else index,
                removed,
                residual,
                result.e_ref,
                dict(result.e_class),
                result if keep_results else None,
                result.denominators,
            )
        )
        del result
    return StateEnergies(tuple(rows), count)
