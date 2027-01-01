"""Tracked CVS-EE-ADC(2) centroid surfaces and vibrational responses.

See docs/M3_ADC_CVS_VIBRATION.md. Cartesian derivatives use bohr.
"""
from copy import copy
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from pyscf import gto

from . import adc_ee, adc_vibration as av, radc_grad, uadc_grad
from ._population import array_module, host
from ._vibronic_ht import normal_displacements
from .adc_tracking import RADCTracker
from .uadc_tracking import UADCTracker

__all__ = ['Scanner', 'Point', 'Sample', 'Derivatives']


def _assign(overlap, old, candidates):
    """Choose a canonical subspace by its projection onto the old span."""
    if not len(old) or overlap is None:
        return tuple(old), 1.
    matrix = overlap[np.ix_(old, candidates)]
    weights = np.sum(matrix**2, axis=0)
    count = len(old)
    order = np.argsort(-weights)
    if count < len(order) and weights[order[count-1]]-weights[order[count]] <= 1.e-8:
        raise RuntimeError('ambiguous core or frozen orbital assignment')
    chosen = order[:count]
    cosine = np.linalg.svd(matrix[:, chosen], compute_uv=False)[-1]
    return tuple(sorted(map(int, candidates[chosen]))), float(cosine)


def _boundaries(energies, *groups):
    for group in groups:
        if group:
            included = np.zeros(len(energies), dtype=bool)
            included[list(group)] = True
            if np.min(abs(energies[included, None]-energies[~included])) <= 1.e-7:
                raise ValueError('a core or frozen boundary cuts a degenerate orbital group')


def _transport(previous, current, core, frozen, uhf):
    """Remap the core, occupied frozen and virtual frozen spaces independently."""
    cross = gto.intor_cross('int1e_ovlp', previous.mol, current.mol) if previous.converged else None
    new_core, new_frozen, scores = [], [], [1.]
    choices = zip(core, frozen, strict=True) if uhf else ((core, frozen),)
    for spin, (holes, inactive) in enumerate(choices):
        n = current.mol.nelec[spin]
        energies = current.mo_energy[spin] if uhf else current.mo_energy
        occ = np.arange(n)
        vir = np.arange(n, len(energies))
        occ_frozen = tuple(i for i in inactive if i < n)
        vir_frozen = tuple(i for i in inactive if i >= n)
        overlap = None
        if cross is not None:
            # The first call may already be at a displaced geometry.
            # A split pair at the new point cannot identify an arbitrary
            # member of an exact degeneracy in the supplied orbitals.
            old_e = previous.mo_energy[spin] if uhf else previous.mo_energy
            _boundaries(old_e, holes, occ_frozen, vir_frozen)
            left = previous.mo_coeff[spin] if uhf else previous.mo_coeff
            right = current.mo_coeff[spin] if uhf else current.mo_coeff
            overlap = left.T @ cross @ right
            scores.append(np.linalg.svd(overlap[:n, :n], compute_uv=False)[-1])
        c, a = _assign(overlap, holes, occ)
        o, b = _assign(overlap, occ_frozen, occ)
        v, d = _assign(overlap, vir_frozen, vir)
        if set(c).intersection(o):
            raise RuntimeError('core and frozen orbital assignments overlap')
        _boundaries(energies, c, o, v)
        new_core.append(c)
        new_frozen.append(o+v)
        scores.extend((a, b, d))
    if uhf:
        return tuple(new_core), tuple(new_frozen), float(min(scores))
    return new_core[0], new_frozen[0], float(min(scores))


@dataclass(frozen=True)
class Point(av.Point):
    """One complete tracked set. index and phase are None for multiple states."""

    index: int | None
    phase: float | None
    core_orbitals: tuple
    frozen: tuple
    rotation: np.ndarray
    strength_tensor: np.ndarray
    window_sizes: tuple
    groups: tuple
    next_energy: float

    @property
    def indices(self):
        return self.response.indices

    @property
    def oscillator_strength(self):
        """Sum of length-gauge oscillator strengths over the selected states."""
        return float(np.trace(self.strength_tensor))


@dataclass(frozen=True)
class Sample(av.Sample):
    """Tracked root and orbital assignments for one independent displacement."""

    index: int | None
    phase: float | None
    indices: tuple
    rotation: np.ndarray
    core_orbitals: tuple
    frozen: tuple
    window_sizes: tuple


def _moments(tracker, selected, energies, origin, restricted):
    """Aligned length moments and the unnormalized sum of strength tensors."""
    frame = tracker._reference
    density = frame.moments.sum(axis=1)
    xp = array_module(density)
    with frame.mol.with_common_orig(origin):
        r = xp.asarray(frame.mol.intor_symmetric('int1e_r', comp=3))
    mu = host(xp.einsum('xpq,kpq->kx', r, density))
    if restricted:
        mu *= np.sqrt(2.)
    # Alignment rotates rows of the moments. Rotate the energy operator
    # as well, since a split multiplet need no longer have equal weights.
    raw = selected.rotation @ mu
    tensor = (2./3.) * raw.T @ (energies[list(selected.indices), None]*raw)
    if not np.isfinite(tensor).all():
        raise ArithmeticError('nonfinite CVS transition moment')
    return mu[0] if len(mu) == 1 else mu, tensor


class Scanner(av.Scanner):
    """Follow an isolated core excitation or an equal-weight set of states.

    Select original occupied indices with ncvs or core_orbitals. The
    first point uses nstates consecutive roots starting at index. Stepping
    follows their AO transition-density span. The return value is total
    energy and gradient of the centroid, with additional data in result.
    The full candidate window always undergoes a spectral count.
    """

    _sector = 'CVS-EE'

    def __init__(self, mf, index=0, *, nstates=1, nroots=None, ncvs=None, core_orbitals=None,
                 correlate_core=False, include_double_core=False, reference='solver',
                 triplet=False, solver='auto', backend='gpu', frozen=None, auxbasis=None,
                 threshold=.8, ambiguity_tol=.05, min_weight=.001, orbital_threshold=.8,
                 degeneracy_tol=1.e-6, root_tol=1.e-9, z_tol=1.e-10, origin=(0., 0., 0.)):
        if (isinstance(index, bool) or not isinstance(index, Integral) or index < 0
                or isinstance(nstates, bool) or not isinstance(nstates, Integral) or nstates < 1):
            raise ValueError('choose a nonnegative index and positive integer nstates')
        if nroots is None:
            nroots = index+nstates+1
        if not isinstance(nroots, Integral) or nroots < index+nstates+1:
            raise ValueError('include a buffer root above the entire selected group')
        if (ncvs is None) == (core_orbitals is None):
            raise ValueError('specify either ncvs or core_orbitals')
        if not all(isinstance(x, (bool, np.bool_))
                   for x in (correlate_core, include_double_core, triplet)):
            raise ValueError('core switches and triplet must be boolean')
        if reference not in ('solver', 'all-active'):
            raise ValueError("reference must be 'solver' or 'all-active'")
        self.correlate_core = correlate_core
        self.include_double_core = include_double_core
        self.triplet, self.reference, self.solver = triplet, reference, solver
        self.core_orbitals = None
        super().__init__(mf, index, nroots=nroots, backend=backend, frozen=frozen,
                         auxbasis=auxbasis, threshold=threshold, ambiguity_tol=ambiguity_tol,
                         min_weight=min_weight, orbital_threshold=orbital_threshold,
                         degeneracy_tol=degeneracy_tol, root_tol=root_tol, z_tol=z_tol,
                         origin=origin, verify_count=True)
        if self.uhf and triplet:
            raise ValueError('triplet projection requires an RHF reference')
        if ncvs is not None:
            if isinstance(ncvs, bool) or not isinstance(ncvs, Integral) or not 1 <= ncvs <= min(self.mol.nelec):
                raise ValueError('ncvs must be a positive occupied count')
            occupied = tuple(range(ncvs))
            core_orbitals = (occupied, occupied) if self.uhf else occupied
        self.core_orbitals = av._core_selection(core_orbitals, self.uhf, self.frozen, self.mol.nelec)
        tracker = UADCTracker if self.uhf or triplet else RADCTracker
        self._tracker = tracker(indices=tuple(range(index, index+nstates)), subspace=nstates > 1,
                                threshold=threshold, ambiguity_tol=ambiguity_tol,
                                min_weight=min_weight, degeneracy_tol=degeneracy_tol,
                                core_threshold=orbital_threshold)
        self._settings = self._model_key()

    def _model_key(self):
        return (*super()._model_key(), self.core_orbitals, self.correlate_core,
                self.include_double_core, self.triplet, self.reference, self.verify_count)

    def _window(self, mf, core, frozen):
        if not frozen or (self.uhf and not any(frozen)):
            frozen = None
        return adc_ee.solve(mf, self.nroots, gpu=self.backend == 'gpu', triplet=self.triplet,
                            core_orbitals=core, frozen=frozen, auxbasis=self.auxbasis,
                            correlate_core=self.correlate_core,
                            include_double_core=self.include_double_core,
                            tol_residual=self.root_tol, margin=.5*self._tracker.degeneracy_tol,
                            solver=self.solver, verify_count=True)

    def _trial(self, mol_or_geom, *, gradient):
        """Validate a displaced frame before evaluating or publishing its response."""
        if self._settings != self._model_key():
            raise ValueError('start a new scanner after changing the electronic model or origin')
        mf = av._reference(self.base, mol_or_geom)
        old = self.result or self
        core, frozen, score = _transport(self.base, mf, old.core_orbitals, old.frozen, self.uhf)
        if score < self.orbital_threshold:
            raise RuntimeError(f'occupied, frozen or core HF space changed (minimum cosine {score:.6g})')
        adc = self._window(mf, core, frozen)
        if not adc.rank_check['complete']:
            raise RuntimeError('incomplete CVS candidate window')
        tracker = copy(self._tracker)
        selected = tracker.update(adc)
        if not selected.accepted:
            raise RuntimeError(f'CVS-EE tracking failed ({selected.reason})')
        indices, energies = selected.indices, adc.E.copy()
        if indices[-1]+1 >= len(energies):
            raise RuntimeError('tracked set reached the buffer root, increase nroots')
        if energies[indices[0]] <= tracker.degeneracy_tol:
            raise ValueError('require positive core excitation energies')
        overlap = 1.
        if selected.principal_cosines is not None:
            overlap = float(selected.principal_cosines[-1])
        elif selected.scores is not None:
            second, overlap = np.sort(selected.scores[0])[-2:]
            if overlap-second <= tracker.ambiguity_tol:
                raise RuntimeError('ambiguous CVS-EE overlap, reduce the geometry step')
        spin_blocks = self.uhf or self.triplet
        engine = uadc_grad if spin_blocks else radc_grad
        problem = engine._prepare(
            adc, indices[0], gradient, self.origin, tracker.subspace, tracker.degeneracy_tol,
            self.root_tol, self.z_tol, self.reference,
            tracked=indices if tracker.subspace else None)
        mu, tensor = _moments(tracker, selected, energies, self.origin, not spin_blocks)
        if not np.isclose(tensor.trace(), adc.P[list(indices)].sum(), atol=1.e-8, rtol=1.e-7):
            raise ArithmeticError('tracked transition moments disagree with oscillator strengths')
        spin = float(mf.spin_square()[0]) if self.uhf else 0.
        phase = None if tracker.subspace else float(selected.rotation[0, 0])
        weight = float(np.linalg.eigvalsh(tracker._reference.gram)[0])
        groups = tuple(tuple(range(i, j)) for i, j in adc.rank_check['observed'])
        fields = dict(index=selected.index, energies=energies, overlap=float(overlap), phase=phase,
                      weight=weight, orbital_overlap=score, spin_square=spin, transition_dipole=mu,
                      _path=self._path, core_orbitals=core, frozen=frozen,
                      rotation=selected.rotation.copy(), strength_tensor=tensor,
                      window_sizes=adc.window_sizes, groups=groups, next_energy=adc.next_energy)
        return mf, tracker, problem, fields

    def __call__(self, mol_or_geom):
        self._converged = False
        mf, tracker, problem, fields = self._trial(mol_or_geom, gradient=True)
        response = problem.centroid()
        gradient = response.gradient
        if self.atmlst is not None:
            gradient = gradient[list(self.atmlst)]
        # Publish the remapped orbital labels and transported frame together.
        self.result = Point(response, **fields)
        self.base, self.mol, self._tracker = mf, mf.mol.copy(), tracker
        self._converged = True
        return self.e_tot, gradient.copy()

    @staticmethod
    def _stencil_key(point):
        return point.indices

    def quadratic(self, directions=None, *, step=.004, order=4, min_overlap=.98,
                  gradient_check=False):
        """Fit the transported energy matrix and compute directional branch curvatures."""
        from .adc_cvs_quadratic import kernel
        return kernel(self, directions, step=step, order=order, min_overlap=min_overlap,
                      gradient_check=gradient_check)

    def _differentiate(self, directions, step, order, min_overlap, cartesian):
        strength = np.zeros((len(directions), 3, 3))
        labels = []

        def collect(j, scale, p):
            strength[j] += scale*p.strength_tensor
            labels.append(dict(indices=p.indices, rotation=p.rotation, core_orbitals=p.core_orbitals,
                               frozen=p.frozen, window_sizes=p.window_sizes))

        result = super()._differentiate(directions, step, order, min_overlap, cartesian, collect)
        data = vars(result).copy() if cartesian else result
        data['samples'] = tuple(Sample(**vars(s), **label) for s, label in
                                zip(data['samples'], labels, strict=True))
        if not cartesian:
            return dict(**data, strength_derivative=strength[0])
        return Derivatives(**data, strength_derivative=strength.reshape(-1, 3, 3, 3))


@dataclass(frozen=True)
class Derivatives(av.Derivatives):
    """Cartesian response of the centroid and the summed strength tensor."""

    strength_derivative: np.ndarray

    def ir(self, *, reference=False, mass=None, cutoff=0., stationarity_tol=1.e-4):
        """IR and transition and strength derivatives in dimensionless normal modes."""
        out = av._Derivatives.ir(self, reference=reference, mass=mass, cutoff=cutoff,
                                 stationarity_tol=stationarity_tol)
        dx = normal_displacements(out['frequency'], out['modes'])
        out['transition_derivative'] = np.einsum('max,ax...->m...', dx, self.transition_derivative)
        out['strength_derivative'] = np.einsum('max,axij->mij', dx, self.strength_derivative)
        return out

    def vibronic(self, excited=None, **kwargs):
        """Use the single-surface model only for isolated tracked states."""
        if len(self.point.indices) != 1:
            raise ValueError('single-surface vibronic spectra require an isolated state')
        return super().vibronic(excited, **kwargs)
