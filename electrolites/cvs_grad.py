"""Analytic nuclear gradients and state following for CVS-EE/IP-EOM-CCSD.

Use active, occupied columns of the full CC reference, as in cvs.space.
The ground-state CC equations are never CVS projected. See docs/M3_CVS_GRAD.md.
"""

from dataclasses import dataclass

import numpy as np
from pyscf import gto

from . import _cvs_roots as roots
from . import cvs
from . import eom_charged_grad as common
from ._charged_tracking import _TwoSidedTracker


@dataclass(frozen=True)
class Result(common.Result):
    """One isolated CVS root. Energies are in Eh and gradients in Eh/Bohr.

    omega = E(target) - E(CCSD). gradient and dm1 refer to the total
    state. relative_gradient and difference_dm1 subtract the reference
    when relative=True. Residuals refer to the projected problem, whereas
    outside_norm is ||(1-P) J R|| / ||R||. core_columns lists the matched
    full column indices per spin. core_overlap is the smallest principal
    cosine to the previous core subspace, or None on the first step.
    """

    core_columns: tuple
    core_overlap: float | None
    outside_norm: float

    @property
    def excitation(self):
        """Same EE energy convention as eom_grad.Result. None for IP."""
        if self.sector == 'EE':
            return self.omega


class Tracker(_TwoSidedTracker):
    """Follow canonical core subspaces, then a two-sided EE or IP root.

    Give kernel the same initial core selection and an explicit nroots
    window at every point. A core permutation may change result.core_columns.
    Keep the same atoms and frame. Both references advance only on success.
    """

    def __init__(self, index=0, *, threshold=.5, core_threshold=.7):
        super().__init__(index, threshold=threshold)
        if not 0 < core_threshold <= 1:
            raise ValueError('core_threshold must be in (0,1]')
        self.core_threshold = float(core_threshold)
        self._core_reference = None


def _match(c, old, cross, threshold):
    """Find canonical columns with largest weights in the previous subspace."""
    k = old.shape[1]
    if not k:
        return np.empty(0, dtype=int), 1.
    if c.shape[1] < k:
        raise ValueError('too few active occupied orbitals for the tracked core')
    a = c.T @ cross @ old
    weight = np.einsum('ij,ij->i', a, a)
    idx = np.argsort(-weight)
    if k < len(idx) and weight[idx[k-1]] - weight[idx[k]] < 1e-10:
        raise RuntimeError('CVS core tracking found an ambiguous orbital assignment')
    idx = np.sort(idx[:k])
    overlap = float(np.linalg.svd(a[idx], compute_uv=False).min())
    if not np.isfinite(overlap) or overlap < threshold:
        raise RuntimeError('CVS core tracking rejected the new occupied subspace')
    return idx, min(1., overlap)


def _projector(mc, u, core, tracker):
    """Return spin-resolved core/valence splits and a provisional reference."""
    seed = tuple(tuple(sorted(c)) for c in cvs._selections(core, u))
    old = None if tracker is None else tracker._core_reference
    overlap = None
    if old is not None:
        old_seed, mol, old_mo = old
        if (seed != old_seed or mol.nelec != mc.mol.nelec
                or not np.array_equal(mol.atom_charges(), mc.mol.atom_charges())):
            raise ValueError('keep the initial core columns, atoms, charge and spin fixed')
        cross = gto.intor_cross('int1e_ovlp', mc.mol, mol)
        overlap = 1.
    masks, coeff, occ = mc.get_frozen_mask(), mc.mo_coeff, mc.nocc
    if not u:
        masks, coeff, occ = (masks,), (coeff,), (occ,)
    split, mo = [], []
    for s, (mask, c, no) in enumerate(zip(masks, coeff, occ)):
        active = np.flatnonzero(mask)[:no]
        if old is None:
            selected = cvs._holes(mask, no, seed[s])
        else:
            idx, score = _match(c[:, active], old_mo[s], cross, tracker.core_threshold)
            overlap = min(overlap, score)
            selected = np.isin(np.arange(no), idx)
        split.append((active[selected], active[~selected]))
        mo.append(c[:, active[selected]].copy())
    reference = None if tracker is None else (seed, mc.mol.copy(), mo)
    return split, overlap, reference


def kernel(cc, core, sector='EE', index=None, *, spin=None, nroots=None, tracker=None,
           conv_tol=1e-12, z_tol=1e-9, relative=True):
    """Compute one analytic CVS-EE or CVS-IP gradient and relaxed density.

    Accept a converged PySCF CCSD/UCCSD or Electrolites DFCCSD/DFUCCSD.
    EE means singlet on RHF and spin conserving on UHF or high-spin ROHF.
    For unrestricted IP, spin optionally selects net alpha or beta removal.
    core is an integer, sequence or unrestricted spin mapping, as in
    cvs.space. Roots are indexed from zero. Use Tracker and an explicit
    nroots instead of index to follow a state through geometry changes.
    """
    sector, index, nroots = common._options(
        sector, index, nroots, spin, tracker, conv_tol, z_tol, relative,
        sectors=('EE', 'IP'), tracker_type=Tracker,
    )
    mc, u, gpu = common._reference(cc)
    split, overlap, next_core = _projector(mc, u, core, tracker)
    columns = tuple(tuple(map(int, i)) for i, _ in split)
    selected = dict(zip(('alpha', 'beta'), columns)) if u else columns[0]
    p = cvs.space(mc, selected, sector, spin)
    if gpu:
        from . import _charged_device as backend
        eris = None
    else:
        from . import _charged_host as backend
        eris = mc.ao2mo()
    pairs = roots.solve(mc, u, gpu, selected, p, nroots, conv_tol, eris)
    selection = None
    if tracker is not None:
        selection, reference = tracker._propose(mc, u, sector, spin, pairs, nroots)
        if not selection.accepted:
            raise RuntimeError('CVS state tracking rejected the step, check window and geometry')
        index = selection.index
    omega = float(pairs.energy[index])
    gap = float(np.min(abs(np.delete(pairs.energy, index) - omega), initial=np.inf))
    if gap <= 1e-8:
        raise ValueError('the gradient requires an isolated CVS root')
    rn, ln = float(pairs.right_residual[index]), float(pairs.left_residual[index])
    outside, jr1 = float(pairs.outside[index]), pairs.jr1[index]
    right, left = pairs.right[index], pairs.left[index]
    if not gpu or sector == 'IP':
        right = roots.unpack(mc, u, sector, right)
        left = roots.unpack(mc, u, sector, left)
    del pairs
    de, dm, err, g0, d0 = common._responses(
        backend, mc, eris, u, sector, right, left, omega, z_tol, relative,
        jr1=jr1, core=split,
    )
    result = Result(
        sector, spin, index, float(mc.e_tot) + omega, omega, de, dm, g0, d0, selection,
        err, rn, ln, gap, columns, overlap, outside,
    )
    if tracker is not None:
        tracker._commit(selection, reference)
        tracker._core_reference = next_core
    return result


class Scanner(common.Scanner):
    """PySCF scanner for tracked total CVS energies and nuclear gradients.

    The HF object determines the host or GPU backend. The most recent
    accepted step is scanner.result. Pass core only once at initialization.
    """

    _sectors = ('EE', 'IP')

    def __init__(self, mf, core, sector='EE', index=0, *, spin=None, nroots=None,
                 threshold=.5, core_threshold=.7, frozen=None, auxbasis=None,
                 conv_tol=1e-12, z_tol=1e-9, relative=True):
        super().__init__(mf, sector, index, spin=spin, nroots=nroots, threshold=threshold,
                         frozen=frozen, auxbasis=auxbasis, conv_tol=conv_tol, z_tol=z_tol,
                         relative=relative)
        self.tracker = Tracker(index, threshold=threshold, core_threshold=core_threshold)
        u = mf.istype('UHF') or mf.istype('ROHF')
        selected = cvs._selections(core, u)
        self.core = dict(zip(('alpha', 'beta'), selected)) if u else selected[0]

    def _evaluate(self, mc):
        nroots = self.nroots
        if self._auto_window:
            nroots = min(nroots, cvs.space(mc, self.core, self.sector, self.spin).size)
        return kernel(mc, self.core, self.sector, spin=self.spin, nroots=nroots,
                      tracker=self.tracker, conv_tol=self.conv_tol, z_tol=self.z_tol,
                      relative=self.relative)
