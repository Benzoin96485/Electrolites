"""Quasi-degenerate perturbation theory on a selected R2016 Hamiltonian.

Neville and Schuurman, J. Chem. Phys. (2022), DOI 10.1063/5.0118285,
Eqs. (18)–(29). All energies are in hartree. The external CSF diagonal
depends on the spin coupling tree. Use genealogical spin functions.
"""

from dataclasses import dataclass
from math import comb
from numbers import Integral, Real

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import dftmrci as ci

__all__ = ["Refinement", "Result", "kernel"]


@dataclass(frozen=True)
class Refinement:
    """Dynamic reference selection using the external amplitude norm per state."""

    max_cycles: int = 3
    target_weight: float = 0.9025
    minimum: float = 0.015
    maximum: float = 0.055
    mu: float = 3.3

    def __post_init__(self):
        if (
            not isinstance(self.max_cycles, Integral)
            or isinstance(self.max_cycles, bool)
            or self.max_cycles < 2
            or not 0 < self.target_weight <= 1
            or not 0 < self.minimum <= self.maximum <= 1
            or not 0 <= self.mu < np.inf
        ):
            raise ValueError("invalid perturbative refinement settings")


@dataclass(kw_only=True)
class Result(ci.Result):
    """Energies and symmetrically orthonormalized first-order wavefunctions.

    The residuals refer to the effective Hamiltonian. Its diagonal includes
    the BHLYP anchor energy. Model energies and Q norms include their full
    precision before the requested states are orthonormalized. Intruders
    are indices into configs, where the same occupation may have several
    distinct strongly damped CSFs.
    """

    effective: np.ndarray
    mixing: np.ndarray
    model_energies: np.ndarray
    q_norm: np.ndarray
    thresholds: np.ndarray
    intruders: np.ndarray
    damped_csf: np.ndarray
    coupling_nnz: int

    @property
    def ncsf(self):
        return len(self.space.csf_id)

    @property
    def raw_reference_weight(self):
        """The norm ratio before Löwdin orthonormalization."""
        return 1 / (1 + self.q_norm**2)


def _effective(e0, diag, coupling, regularizer, regfac, maximum, *, xp=np):
    """Symmetrize the two EN denominators for each pair of model states."""
    gap = e0[None, :] - diag[:, None]
    if regularizer == "isa":
        inverse = gap / (gap**2 + regfac)
    else:
        # sigma^2 with its continuous limit at an exact degeneracy.
        inverse = -xp.expm1(-xp.square(gap / regfac)) / xp.where(gap == 0, 1.0, gap)
    first = coupling * inverse
    # Use a cross product so an exactly degenerate, coupled CSF is
    # promoted, while zero coupling at zero gap is harmless.
    intruder = xp.any(
        (xp.abs(coupling) >= maximum * xp.abs(gap))
        & (coupling != 0)
        & (xp.abs(first) < maximum),
        axis=1,
    )
    corr = coupling.T @ first
    return xp.diag(e0) + 0.5 * (corr + corr.T), first, intruder


def _contract(qr, c0, e0, diag, regularizer, regfac, maximum, backend):
    if backend == "cpu" or len(diag) == 0:
        return _effective(e0, diag, qr @ c0, regularizer, regfac, maximum)
    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix

    coupling = csr_matrix(qr) @ cp.asarray(c0)
    result = _effective(
        cp.asarray(e0), cp.asarray(diag), coupling, regularizer, regfac, maximum, xp=cp
    )
    return tuple(cp.asnumpy(x) for x in result)


def _external(data, configs, anchor, spin, param, max_det, backend, ref, *, densities=True):
    """Build only external CSF diagonals and couplings to reference CSFs."""
    from . import _dftmrci_links as links

    active = np.flatnonzero(np.any(configs != anchor, axis=0))
    occ, base = configs[:, active], anchor[active]
    if len(active) > 128:
        raise ValueError(
            "more than 128 changing orbitals, reduce nmo or the selection window"
        )
    count = sum(
        comb(int(k), int(k) // 2 - spin) for k in np.count_nonzero(occ == 1, axis=1)
    )
    if count > max_det:
        raise ValueError(f"{count} selected determinants exceed max_det={max_det}")
    diag, qr, phase, codes, u, csf_id, singles = links.perturbative(
        occ,
        base,
        data.mo_energy[active],
        ci._gram(data, active, backend),
        spin,
        param,
        ci._correction,
        ref,
        active,
        densities=densities,
    )
    return diag, qr, phase, ci._Space(None, codes, u, csf_id, active, singles)


def _lowdin(raw):
    # Normalize each root before mixing them. Symmetric orthogonalization
    # alone is sensitive to the norms of the input columns.
    raw = raw / np.linalg.norm(raw, axis=0)
    values, vec = np.linalg.eigh(raw.T @ raw)
    if values.min() <= 1e-12 * values.max():
        raise RuntimeError("ill-conditioned first-order model functions")
    return raw @ ((vec / np.sqrt(values)) @ vec.T)


def _solve(
    data,
    ref,
    anchor,
    spin,
    param,
    max_det,
    backend,
    nroots,
    window,
    tol,
    frozen,
    nmo,
    ddci2,
    rank,
    nbuffer,
    regularizer,
    regfac,
    settings,
):
    reference = ci._build(data, ref, anchor, spin, param, max_det, backend, "links")
    nmodel = min(nroots + nbuffer, len(reference.csf_id))
    if nmodel < nroots:
        raise ValueError("DFT/MRCI(2) needs at least nroots reference CSFs")
    e0, c0, _ = ci._diagonalize(reference.matrix, nmodel, backend, tol)
    # Buffer states improve the effective Hamiltonian only. The orbital
    # selection window is tied to the highest requested reference state.
    cutoff = float(e0[nroots - 1] + window)
    configs = ci._select(
        ref, anchor, data.mo_energy, spin, frozen, nmo, cutoff, max_det, ddci2, rank
    )
    if len(configs) == len(ref):
        space = reference
        effective = np.diag(e0)
        first = np.empty((0, nmodel))
        strong = np.empty(0, dtype=bool)
        nnz = 0
    else:
        diag, qr, phase, space = _external(
            data, configs, anchor, spin, param, max_det, backend, reference
        )
        c0 = phase[:, None] * c0
        effective, first, strong = _contract(
            qr, c0, e0, diag, regularizer, regfac, settings.maximum, backend
        )
        nnz = qr.nnz
    energies, x = np.linalg.eigh(effective)
    energies, x = energies[:nroots], x[:, :nroots]
    residual = np.linalg.norm(effective @ x - x * energies, axis=0)
    if not np.all(residual <= max(1e-9, 50 * tol)):
        raise RuntimeError("DFT/MRCI(2) effective Hamiltonian residual too large")
    q = first @ x
    q_norm = np.linalg.norm(q, axis=0)
    coeff = _lowdin(np.vstack((c0 @ x, q)))
    threshold = np.maximum(
        settings.minimum,
        settings.maximum / np.cosh(np.minimum(50, settings.mu * q_norm)) ** 2,
    )
    damped = len(c0) + np.flatnonzero(strong)
    intruders = np.unique(space.csf_id[damped])
    effective[np.diag_indices(nmodel)] += data.e_tot
    return Result(
        data,
        spin,
        param,
        energies + data.e_tot,
        e0[:nroots] + data.e_tot,
        cutoff,
        configs,
        len(ref),
        residual,
        coeff,
        space,
        effective=effective,
        mixing=x,
        model_energies=e0 + data.e_tot,
        q_norm=q_norm,
        thresholds=threshold,
        intruders=intruders,
        damped_csf=damped,
        coupling_nnz=nnz,
    )


def _update(result):
    """Promote suppressed strong perturbers even after denominator damping."""
    counts = np.bincount(result.space.csf_id)
    score = np.zeros(len(counts))
    relative = np.max(abs(result.coefficients) / result.thresholds, axis=1)
    np.maximum.at(score, result.space.csf_id, relative)
    score[result.intruders] = np.inf
    scale = 1.0
    while counts[score >= scale].sum() < len(result.model_energies):
        scale *= 0.95
        if scale < 1e-4:
            # Exact symmetry can make entire columns zero. Preserve buffer
            # capacity using the old references in this case.
            score[: result.nref] = np.inf
            break
    return result.configs[score >= scale]


def kernel(
    source,
    ncas,
    nelecas,
    *,
    spin=0,
    nroots=1,
    refs=None,
    model="r2016",
    auxbasis=None,
    frozen=0,
    nmo=None,
    window=None,
    ddci2=False,
    max_det=8000,
    backend="cpu",
    tol=1e-10,
    max_rank=None,
    nbuffer=10,
    regularizer="isa",
    regfac=None,
    refinement=None,
):
    """Compute DFT/MRCI(2) with selected SD configurations and an EN partition.

    The BHLYP, R2016 and orbital options follow dftmrci.kernel. Install the
    selected-ci extra. Up to nbuffer additional reference eigenvectors are
    included. Use 'isa' (b=0.005 in squared atomic units) or 'sigmap'
    (p=2, width 0.025 Eh). Both have zero inverse at zero gap. The GPU
    option uses CuPy for integral Gram matrices, reference diagonalization
    and the contracted perturbative correction.

    The default is one pass. Pass Refinement() for dynamic re-selection.
    Inspect stop_reason, history, q_norm and reference_weight. Energies
    are perturbative even when the small eigensolver residual is tiny.
    """
    if not isinstance(nbuffer, Integral) or isinstance(nbuffer, bool) or nbuffer < 0:
        raise ValueError("nbuffer must be a nonnegative integer")
    if regularizer not in ("isa", "sigmap"):
        raise ValueError("regularizer must be 'isa' or 'sigmap'")
    if regfac is None:
        regfac = 0.005 if regularizer == "isa" else 0.025
    if (
        not isinstance(regfac, Real)
        or isinstance(regfac, bool)
        or not 0 < regfac < np.inf
    ):
        raise ValueError("regfac must be finite and positive")
    if refinement is not None and not isinstance(refinement, Refinement):
        raise ValueError("expected dftmrci2.Refinement or None")
    settings = refinement or Refinement()
    data, anchor, ref, param, nmo, window, rank = ci._prepare_inputs(
        source,
        ncas,
        nelecas,
        spin,
        nroots,
        refs,
        model,
        auxbasis,
        frozen,
        nmo,
        window,
        ddci2,
        max_det,
        backend,
        tol,
        max_rank,
    )
    history = []
    visited = set()
    previous = None
    while True:
        visited.add(ci._key(ref))
        result = _solve(
            data,
            ref,
            anchor,
            spin,
            param,
            max_det,
            backend,
            nroots,
            window,
            tol,
            frozen,
            nmo,
            ddci2,
            rank,
            nbuffer,
            regularizer,
            regfac,
            settings,
        )
        if refinement is None:
            return result
        current = ci._expansion(result)
        overlap = assignment = None
        if previous is not None:
            overlap = ci._overlap(previous, current)
            assignment = linear_sum_assignment(-(overlap**2))[1]
        weight = result.reference_weight
        history.append(
            ci.Iteration(
                result.nref,
                result.ncsf,
                result.ndet,
                result.e_ref,
                result.e_tot,
                result.residuals,
                weight,
                overlap,
                assignment,
            )
        )
        if previous is not None and weight.min() >= settings.target_weight:
            result.stop_reason = "target_weight"
            break
        if len(history) == settings.max_cycles:
            result.stop_reason = "max_cycles"
            break
        updated = _update(result)
        if ci._key(updated) in visited:
            result.stop_reason = (
                "stationary" if ci._key(updated) == ci._key(ref) else "repeated"
            )
            break
        previous, ref = current, updated
        del result
    result.history = tuple(history)
    return result
