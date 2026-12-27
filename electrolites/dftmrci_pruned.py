"""p-DFT/MRCI. Retain a prescribed fraction of first-order EN amplitudes.

Neville and Schuurman, JCTC (2021), DOI 10.1021/acs.jctc.1c00959,
Eqs. (6)-(11). This solver uses the R2016 Hamiltonian and an explicit CAS
or a list of starting configurations. All energies are in hartree.
"""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import dftmrci as ci, dftmrci2 as pt

__all__ = ["Result", "Screening", "kernel"]


@dataclass(frozen=True)
class Screening:
    """Unpruned dimensions and EN estimates in reference-eigenvector order.

    The index arrays name configurations in the original SD selection.
    Fractions measure the squared first-order norm, excluding the reference.
    They need only reach the requested threshold for the screening roots.
    """

    nconfigs: int
    ncsf: int
    ndet: int
    kept: np.ndarray
    damped: np.ndarray
    roots: np.ndarray
    model_energies: np.ndarray
    second_order: np.ndarray
    norm: np.ndarray
    fraction: np.ndarray
    discarded: np.ndarray


@dataclass(kw_only=True)
class Result(ci.Result):
    """Pruned eigenstates with optional corrections from discarded CSFs.

    All state-resolved arrays follow the final energy order. Residuals and
    transition densities refer to the variational problem in the retained
    space. reference_overlap includes all buffer columns.
    """

    screening: Screening
    variational: np.ndarray
    correction: np.ndarray
    reference_root: np.ndarray
    reference_overlap: np.ndarray

    @property
    def matched_weight(self):
        """Squared projection on the model state supplying each correction."""
        return (
            self.reference_overlap[np.arange(len(self.e_tot)), self.reference_root] ** 2
        )


def _amplitudes(e0, diag, h, shift, *, xp=np):
    gap = e0[None, :] - diag[:, None]
    if shift == 0:
        if bool(xp.any((gap == 0) & (h != 0))):
            raise ValueError(
                "zero EN denominator with nonzero coupling, expand the reference or set regfac"
            )
        a = h / xp.where(gap == 0, 1.0, gap)
        damped = xp.zeros(len(diag), dtype=bool)
    else:
        a = h * gap / (gap**2 + shift)
        damped = xp.any(
            (xp.abs(h) >= 0.055 * xp.abs(gap)) & (h != 0) & (xp.abs(a) < 0.055), axis=1
        )
    # The unshifted expression is h**2 / gap. With ISA use h*a for
    # the preliminary ranking and a**2 * gap in the discarded sector.
    return a**2, (a * h).sum(axis=0), damped


def _estimate(e0, diag, qr, c0, shift, backend):
    if backend == "cpu":
        return _amplitudes(e0, diag, qr @ c0, shift)
    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix

    h = csr_matrix(qr) @ cp.asarray(c0)
    out = _amplitudes(cp.asarray(e0), cp.asarray(diag), h, shift, xp=cp)
    return tuple(cp.asnumpy(x) for x in out)


def _choose(ids, weights, roots, target, keep, criterion):
    """Union of per-root norm selections, always retaining whole spin blocks."""
    if target == 1:
        keep[:] = True
        return
    for root in roots:
        w = weights[:, root]
        if criterion == "configuration":
            w = np.bincount(ids, w, minlength=len(keep))
        total = w.sum()
        if total == 0:
            continue
        order = np.argsort(-w, kind="stable")
        at = min(np.searchsorted(np.cumsum(w[order]), target * total), len(w) - 1)
        # Include exact ties to avoid an arbitrary choice of one equal term.
        chosen = np.flatnonzero(w >= w[order[at]])
        keep[chosen if criterion == "configuration" else ids[chosen]] = True


def _screen(
    data,
    configs,
    anchor,
    spin,
    param,
    max_det,
    backend,
    refspace,
    e0,
    c0,
    nroots,
    keep,
    threshold,
    criterion,
    shift,
    promote,
):
    diag, qr, phase, allspace = pt._external(
        data, configs, anchor, spin, param, max_det, backend, refspace, densities=False
    )
    ids = allspace.csf_id[len(c0) :]
    ndet = len(allspace.codes)
    del allspace
    weights, second, flags = _estimate(
        e0, diag, qr, phase[:, None] * c0, shift, backend
    )
    if not (np.isfinite(weights).all() and np.isfinite(second).all()):
        raise ValueError(
            "nonfinite EN amplitudes, check the reference and denominators"
        )
    chosen = np.argsort(e0 + second, kind="stable")[:nroots]
    _choose(ids, weights, chosen, threshold, keep, criterion)
    damped = np.unique(ids[flags])
    if promote:
        keep[damped] = True
    mask = keep[ids]
    total = weights.sum(axis=0)
    missed = weights[~mask]
    remaining = np.divide(
        missed.sum(axis=0), total, out=np.zeros_like(total), where=total > 0
    )
    correction = np.sum(missed * (e0[None, :] - diag[~mask, None]), axis=0)
    return Screening(
        len(configs),
        len(c0) + len(diag),
        ndet,
        np.flatnonzero(keep),
        damped,
        chosen,
        e0 + data.e_tot,
        second,
        np.sqrt(total),
        1.0 - remaining,
        correction,
    )


def _cycle(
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
    threshold,
    criterion,
    nbuffer,
    shift,
    promote,
    correct,
    matching,
    retained,
):
    refspace = ci._build(data, ref, anchor, spin, param, max_det, backend, "links")
    nmodel = min(nroots + nbuffer, len(refspace.csf_id))
    if nmodel < nroots:
        raise ValueError("pruning requires at least nroots reference CSFs")
    e0, c0, _ = ci._diagonalize(refspace.matrix, nmodel, backend, tol)
    cutoff = float(e0[nroots - 1] + window)
    configs = ci._select(
        ref, anchor, data.mo_energy, spin, frozen, nmo, cutoff, max_det, ddci2, rank
    )
    if retained is not None:
        previous = ci._key(retained)
        seen = ci._key(configs)
        extra = [row for row in retained if row.tobytes() not in seen]
        if extra:
            configs = np.vstack((configs, extra))
        keep = np.array([row.tobytes() in previous for row in configs])
    else:
        keep = np.zeros(len(configs), bool)
    keep[: len(ref)] = True
    if len(configs) == len(ref):
        report = Screening(
            len(ref),
            len(c0),
            len(refspace.codes),
            np.arange(len(ref)),
            np.empty(0, dtype=int),
            np.arange(nroots),
            e0 + data.e_tot,
            np.zeros(nmodel),
            np.zeros(nmodel),
            np.ones(nmodel),
            np.zeros(nmodel),
        )
    else:
        report = _screen(
            data,
            configs,
            anchor,
            spin,
            param,
            max_det,
            backend,
            refspace,
            e0,
            c0,
            nroots,
            keep,
            threshold,
            criterion,
            shift,
            promote,
        )
    configs = configs[keep]
    if len(configs) == len(ref):
        space = refspace
        v = c0
    else:
        from ._dftmrci_links import _parity

        space = ci._build(
            data, configs, anchor, spin, param, max_det, backend, "links", refspace
        )
        active = space.active
        phase, _ = _parity(refspace, active, configs[:, active], anchor[active])
        v = c0 * phase[refspace.csf_id, None]
    energy, coeff, residuals = ci._diagonalize(space.matrix, nroots, backend, tol)
    ov = coeff[: len(c0)].T @ v
    roots = (
        linear_sum_assignment(-(ov**2))[1]
        if matching == "unique"
        else np.argmax(abs(ov), axis=1)
    )
    shifts = report.discarded[roots] if correct else np.zeros(nroots)
    order = np.argsort(energy + shifts, kind="stable")
    return Result(
        data,
        spin,
        param,
        (energy + shifts)[order] + data.e_tot,
        e0[:nroots] + data.e_tot,
        cutoff,
        configs,
        len(ref),
        residuals[order],
        coeff[:, order],
        space,
        screening=report,
        variational=energy[order] + data.e_tot,
        correction=shifts[order],
        reference_root=roots[order],
        reference_overlap=ov[order],
    )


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
    refinement=None,
    threshold=0.9,
    criterion="configuration",
    nbuffer=10,
    regfac=0.0,
    promote=True,
    correct=True,
    matching="unique",
):
    """Estimate importance, solve in the retained space and add discarded EN terms.

    The usual BHLYP, reference, SD selection and refinement settings follow
    dftmrci.kernel, with the selected-ci extra. max_det applies before pruning.
    threshold is a fraction of the squared external first-order norm. Rank
    configurations by their total weight or choose individual CSFs first with
    criterion='csf'. Either selection includes all spin couplings of each
    retained configuration. threshold=1 keeps all configurations.

    regfac>0 uses an ISA shift (in squared hartree). promote retains damped
    strong perturbers. correct=False returns uncorrected variational energies.
    With matching='unique' the reference-to-retained assignment maximizes
    total squared overlap. 'nearest' allows the same reference to be used
    multiple times. Inspect matched_weight before interpreting corrected roots.
    """
    if (
        not isinstance(threshold, Real)
        or isinstance(threshold, bool)
        or not 0 < threshold <= 1
    ):
        raise ValueError("threshold must be in (0,1]")
    if not isinstance(nbuffer, Integral) or isinstance(nbuffer, bool) or nbuffer < 0:
        raise ValueError("nbuffer must be a nonnegative integer")
    if (
        not isinstance(regfac, Real)
        or isinstance(regfac, bool)
        or not 0 <= regfac < np.inf
    ):
        raise ValueError("regfac must be finite and nonnegative")
    if not isinstance(correct, bool) or not isinstance(promote, bool):
        raise ValueError("correct and promote must be boolean")
    if criterion not in ("configuration", "csf") or matching not in (
        "unique",
        "nearest",
    ):
        raise ValueError(
            "expected criterion='configuration' or 'csf' and matching='unique' or 'nearest'"
        )
    if refinement is not None and not isinstance(refinement, ci.Refinement):
        raise ValueError("expected dftmrci.Refinement or None")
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

    def solve(current, retained):
        return _cycle(
            data,
            current,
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
            threshold,
            criterion,
            nbuffer,
            regfac,
            promote,
            correct,
            matching,
            retained,
        )

    return ci._refine(solve, ref, refinement)
