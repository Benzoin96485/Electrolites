"""Tracked valence EE-ADC(2) gradients, semianalytic Hessians, IR and HT.

See docs/M3_ADC_VIBRATION.md. Use Scanner as a PySCF gradient scanner
or call scanner.hessian() at its last accepted point. Energies are in
hartree and Cartesian derivatives use bohr. All indices start at zero.
"""
from copy import copy, deepcopy
from dataclasses import dataclass
from numbers import Integral
from types import MethodType

import numpy as np
from pyscf import gto, lib, scf
from pyscf.adc import radc, radc_ee, uadc, uadc_ee

from . import _adc_symmetric, _uadc_ee, radc_grad, uadc_grad, vibrations
from ._population import array_module, host, real_array
from ._radc_space import _Space
from ._vibronic_ht import normal_displacements
from .adc_tracking import RADCTracker
from .uadc_tracking import UADCTracker

__all__ = ['Scanner', 'Point', 'Sample', 'Derivatives']


def _frozen(spec, nocc, nmo):
    """Resolve one spin or spatial selection in the original MO numbering."""
    if spec is None:
        return ()
    if isinstance(spec, Integral) and not isinstance(spec, bool):
        if not 0 <= spec < nocc:
            raise ValueError('frozen core count must leave an occupied orbital')
        return tuple(range(spec))
    if (not isinstance(spec, (tuple, list, np.ndarray)) or np.ndim(spec) != 1
            or any(isinstance(i, bool) or not isinstance(i, Integral)
                   or not 0 <= i < nmo for i in spec) or len(set(spec)) != len(spec)):
        raise ValueError('use distinct frozen orbital indices in the original MO range')
    if len([i for i in spec if i < nocc]) >= nocc or len([i for i in spec if i >= nocc]) >= nmo-nocc:
        raise ValueError('leave occupied and virtual orbitals active')
    return tuple(sorted(map(int, spec)))


class _EE:
    """PySCF amplitudes, sigma and full moments in a physical EE space."""
    def compute_amplitudes(self, eris):
        # PySCF 2.13 can misread the first axis as a triangular virtual
        # pair. Bind the last-axis version only on local ADC instances.
        fn = super().compute_amplitudes.__func__
        return _uadc_ee._bound(fn, eris)(self, eris)

    def ee_adc(self, nroots, guess, eris):
        es = self.excited(self)
        es.matvec = MethodType(_uadc_ee._bound(es.matvec.__func__, eris), es)
        _eigenpairs(es, nroots, eris, isinstance(self, uadc.UADC))
        es.P, es.X = es.get_properties(nroots)
        return es.E, es.U, es.P, es.X, es


class _RADC(_EE, radc.RADC):
    excited = radc_ee.RADCEE


class _UADC(_EE, uadc.UADC):
    excited = uadc_ee.UADCEE


def _eigenpairs(es, nroots, eris, uhf):
    sigma, diag = es.gen_matvec(eris=eris)
    occ, vir = es._nocc, es._nvir
    ns = int(np.dot(occ, vir))
    if uhf:
        i, j = occ
        a, b = vir
        blocks = (i*a, j*b, i*(i-1)*a*(a-1)//4, i*j*a*b, j*(j-1)*b*(b-1)//4)
        action = sigma
    else:
        space = _Space.valence('ee', occ, vir)
        diag = np.concatenate((diag[space.singles], diag[space.first]))
        blocks = (ns, len(space.first))

        def action(v):
            return space.reduce(sigma(space.expand(v)))

    if nroots > len(diag):
        raise ValueError(f'nroots exceeds the physical EE dimension {len(diag)}')
    count = min(nroots+2, len(diag))
    e, v, conv, res = _adc_symmetric.solve_block(
        es, action, diag, count, None, blocks, xp=np, nsingles=ns)
    if not np.all(conv) or not np.all(res < es.tol_residual):
        raise RuntimeError('incomplete or unconverged EE root window')
    es.E = e[:nroots]
    es.U = v[:nroots].T if uhf else np.column_stack([space.expand(x) for x in v[:nroots]])
    # Tracking recomputes the residual in the original coordinates for every candidate.


def _solve(mf, uhf, frozen, nroots, backend, auxbasis, root_tol):
    if backend == 'cpu':
        adc = (_UADC if uhf else _RADC)(mf, frozen=frozen)
    else:
        from . import adc_gpu, uadc_gpu
        adc = (uadc_gpu.UADC if uhf else adc_gpu.RADC)(mf, frozen=frozen)
    adc.method_type = 'ee'
    adc.compute_properties, adc.approx_trans_moments = True, False
    adc.tol_residual, adc.conv_tol = root_tol, min(1.e-12, root_tol)
    adc.max_cycle, adc.max_space = 160, max(80, 4*nroots)
    if auxbasis is not None:
        adc.density_fit(auxbasis=auxbasis)
    if backend == 'cpu' and auxbasis is None and getattr(mf, 'with_df', None) is not None:
        # With eris=None PySCF would inherit the J/K fit for correlation.
        # Pass conventional integrals explicitly and use the same transform
        # for residual checks. Preserve the fitted HF object for response.
        from pyscf.adc import radc_ao2mo, uadc_ao2mo
        transform = (uadc_ao2mo if uhf else radc_ao2mo).transform_integrals_outcore
        adc.transform_integrals = MethodType(transform, adc)
        adc.kernel(nroots=nroots, eris=adc.transform_integrals())
    else:
        adc.kernel(nroots=nroots)
    es = adc._adc_es
    energies = host(es.E)
    if (energies.shape != (nroots,) or not np.isfinite(energies).all()
            or np.any(np.diff(energies) < 0.) or not np.all(getattr(es, 'guard_converged', True))):
        raise RuntimeError('incomplete, unordered or unconverged EE root window')
    if (adc.with_df is not None) != (auxbasis is not None):
        raise RuntimeError('the calculated ADC fit differs from the requested fit')
    return adc


def _space_overlap(previous, current, frozen, uhf):
    """Smallest principal cosine for occupied and any frozen spaces."""
    cross = gto.intor_cross('int1e_ovlp', previous.mol, current.mol) if previous.converged else None
    worst = 1.
    for s, spec in enumerate(frozen if uhf else (frozen,)):
        n = current.mol.nelec[s]
        e = current.mo_energy[s] if uhf else current.mo_energy
        c = current.mo_coeff[s] if uhf else current.mo_coeff
        inactive = np.zeros(len(e), dtype=bool)
        inactive[list(spec)] = True
        if np.any(inactive) and np.min(abs(e[inactive, None] - e[~inactive])) <= 1.e-7:
            raise ValueError('a frozen boundary cuts a degenerate orbital group')
        if cross is None:
            continue
        c0 = previous.mo_coeff[s] if uhf else previous.mo_coeff
        occ = np.arange(len(e)) < n
        for space in (occ, inactive & occ, inactive & ~occ):
            if space.any():
                overlap = c0[:, space].T @ cross @ c[:, space]
                score = np.linalg.svd(overlap, compute_uv=False)[-1]
                worst = min(worst, float(score))
    return worst


def _model(mol):
    return (tuple(mol.atom_symbol(i) for i in range(mol.natm)), mol.nelec, mol.cart,
            repr(mol._basis), repr(mol._ecp), repr(mol.pseudo), mol.omega)


def _verify_count(adc, energies, i):
    """Count all lower restricted roots and check the selected interval."""
    from . import radc_count

    lo = .5*(energies[i-1] + energies[i]) if i else 0.
    hi = .5*(energies[i] + energies[i+1])
    count = radc_count.below(adc, [lo, hi])['count']
    if not np.array_equal(count, [i, i+1]):
        raise RuntimeError(f'inconsistent restricted EE root count {count}, increase nroots')


def _reference(mf, geometry):
    from ._raman import _polish

    if isinstance(geometry, gto.MoleBase):
        mol = geometry.copy()
    else:
        mol = mf.mol.set_geom_(geometry, inplace=False)
    if mol.symmetry or _model(mol) != _model(mf.mol):
        raise ValueError('keep atoms, basis, charge and spin fixed and disable symmetry')
    # reset may discard integral caches. Never share mutable DF objects
    # or the checkpoint file between scanner branches.
    trial = mf.copy()
    trial.chkfile = None
    trial.scf_summary = {}
    if getattr(mf, 'with_df', None) is not None:
        trial.with_df = copy(mf.with_df)
    trial.reset(mol)
    trial.conv_tol = min(mf.conv_tol, 1.e-12)
    trial.conv_tol_grad = min(mf.conv_tol_grad or 2.e-8, 2.e-8)
    trial.max_cycle = max(160, mf.max_cycle)
    trial.kernel(dm0=mf.make_rdm1() if mf.converged else None)
    if not trial.converged:
        raise RuntimeError('HF did not converge at the new geometry')
    # Near convergence an unscaled DIIS history can lose rank. Tighten
    # the orbital commutator separately, before differencing responses.
    try:
        _polish(trial, np, trial.get_hcore(), trial.get_ovlp(), 5.e-13)
    except RuntimeError as exc:
        raise RuntimeError('HF orbital refinement failed at the new geometry') from exc
    trial.e_tot = trial.energy_tot(dm=trial.make_rdm1())
    return trial


@dataclass(frozen=True)
class Point:
    """An accepted point. response is the full radc_grad or uadc_grad result."""

    response: radc_grad.Result | uadc_grad.Result
    index: int
    energies: np.ndarray
    overlap: float
    phase: float
    weight: float
    orbital_overlap: float
    spin_square: float
    transition_dipole: np.ndarray
    _path: object

    @property
    def mol(self):
        return self.response.mol

    @property
    def gradient(self):
        return self.response.gradient

    @property
    def energy(self):
        return self.response.energy


class Scanner(lib.GradScanner):
    """Follow one isolated spatial singlet or spin-conserving UHF EE state.

    Supply a molecular HF object. The host reconverges HF at each step.
    backend selects the ADC and gradient backend. Supply auxbasis explicitly
    to fit the correlation integrals, independently of the HF J/K fit.
    The first call selects index in ascending energy order.
    Subsequent calls select by transition-density overlap and retain the
    signed phase. Always request at least one higher root.

    Each successful call returns (total energy, gradient) and sets result
    to a Point. PySCF geometry optimizers can use the scanner directly.
    For RHF, verify_count=True also checks the physical root count on
    either side of the selected energy using Schur complements.
    """
    def __init__(self, mf, index=0, *, nroots=None, backend='gpu', frozen=None,
                 auxbasis=None, threshold=.8, ambiguity_tol=.05, min_weight=1.e-3,
                 orbital_threshold=.8, degeneracy_tol=1.e-6, root_tol=1.e-9,
                 z_tol=1.e-10, origin=(0., 0., 0.), verify_count=False):
        if getattr(mf, 'device', 'cpu') == 'gpu':
            mf = mf.to_cpu()
        if (not isinstance(mf, (scf.hf.RHF, scf.uhf.UHF))
                or mf.istype('ROHF') or mf.istype('KohnShamDFT')
                or hasattr(mf.mol, 'lattice_vectors') or mf.mol.symmetry
                or mf.mol.natm < 2 or mf.mol.nelec != getattr(mf, 'nelec', mf.mol.nelec)):
            raise NotImplementedError('use molecular RHF or UHF with symmetry disabled')
        if auxbasis is not None and (not isinstance(auxbasis, (str, dict, list, tuple))
                                     or not auxbasis):
            raise ValueError('use a nonempty ADC auxiliary basis specification')
        if backend not in ('gpu', 'cpu'):
            raise ValueError('backend must be cpu or gpu')
        if not isinstance(index, Integral) or isinstance(index, bool) or index < 0:
            raise ValueError('use a nonnegative integer index')
        if nroots is None:
            nroots = index+2
        if not isinstance(nroots, Integral) or nroots < index+2:
            raise ValueError('include at least one buffer root above the initial index')
        self.uhf = isinstance(mf, scf.uhf.UHF)
        if not isinstance(verify_count, (bool, np.bool_)):
            raise TypeError('verify_count must be boolean')
        if verify_count and self.uhf:
            raise NotImplementedError('independent EE counts require RHF')
        self.verify_count = verify_count
        self._tracker = (UADCTracker if self.uhf else RADCTracker)(
            indices=(index,), threshold=threshold, ambiguity_tol=ambiguity_tol,
            min_weight=min_weight, degeneracy_tol=vibrations._positive(degeneracy_tol, 'degeneracy_tol'))
        self.orbital_threshold = vibrations._positive(orbital_threshold, 'orbital_threshold')
        if self.orbital_threshold > 1:
            raise ValueError('orbital_threshold must be at most 1')
        self.root_tol = vibrations._positive(root_tol, 'root_tol')
        self.z_tol = vibrations._positive(z_tol, 'z_tol')
        if np.shape(origin) != (3,):
            raise ValueError('use a fixed three-component origin in bohr')
        self.origin = real_array(np, origin, 'fixed dipole origin').copy()
        mol = mf.mol
        if not all(0 < n < mol.nao for n in mol.nelec):
            raise ValueError('each spin needs occupied and virtual orbitals')
        if self.uhf:
            if frozen is None or isinstance(frozen, Integral):
                frozen = (frozen, frozen)
            if not isinstance(frozen, (list, tuple)) or len(frozen) != 2:
                raise ValueError('use a core count or a pair of UHF frozen selections')
            self.frozen = tuple(_frozen(f, n, mol.nao) for f, n in zip(frozen, mol.nelec))
        else:
            self.frozen = _frozen(frozen, mol.nelec[0], mol.nao)
        self.backend, self.auxbasis, self.nroots = backend, deepcopy(auxbasis), int(nroots)
        self.mol, self.base = mol.copy(), mf.copy()
        self.base.mol = mol.copy()
        if getattr(mf, 'with_df', None) is not None:
            self.base.with_df = copy(mf.with_df)
        self.verbose, self.stdout, self.atmlst = mf.verbose, mf.stdout, None
        self._settings = self._model_key()
        self._converged = False
        self._path = object()
        self.result = None

    def _model_key(self):
        fit = getattr(self.base, 'with_df', None)
        return (_model(self.base.mol), self.uhf, self.frozen, self.backend, tuple(self.origin),
                repr(self.auxbasis), fit is not None, repr(getattr(fit, 'auxbasis', None)))

    @property
    def converged(self):
        return self._converged

    @property
    def e_tot(self):
        return None if self.result is None else self.result.energy

    def __call__(self, mol_or_geom):
        self._converged = False
        if self._settings != self._model_key():
            raise ValueError('start a new scanner after changing the electronic model or origin')
        mf = _reference(self.base, mol_or_geom)
        score = _space_overlap(self.base, mf, self.frozen, self.uhf)
        if score < self.orbital_threshold:
            raise RuntimeError(f'occupied or frozen HF space changed (minimum cosine {score:.6g})')
        spin = float(mf.spin_square()[0]) if self.uhf else 0.
        frozen = self.frozen or None
        if self.uhf and not any(self.frozen):
            frozen = None
        adc = _solve(mf, self.uhf, frozen, self.nroots, self.backend, self.auxbasis, self.root_tol)
        # A fork owns its next reference. Commit only after the gradient,
        # phase and candidate checks have all succeeded.
        tracker = copy(self._tracker)
        selected = tracker.update(adc)
        if not selected.accepted:
            raise RuntimeError(f'EE tracking failed ({selected.reason})')
        i = selected.index
        if i+1 >= self.nroots:
            raise RuntimeError('tracked state reached the buffer root, increase nroots')
        if selected.scores is not None:
            best_two = np.sort(selected.scores[0])[-2:]
            if best_two[1] - best_two[0] <= tracker.ambiguity_tol:
                raise RuntimeError('ambiguous EE overlap, reduce the geometry step')
        energies = host(adc._adc_es.E).copy()
        if energies[i] <= tracker.degeneracy_tol:
            raise ValueError('require a positive isolated excitation above the reference')
        if self.verify_count:
            _verify_count(adc, energies, i)
        grad = uadc_grad if self.uhf else radc_grad
        response = grad.kernel(adc, index=i, origin=self.origin, root_tol=self.root_tol,
                               z_tol=self.z_tol, degeneracy_tol=tracker.degeneracy_tol)
        # The saved directed density is already phase aligned. It holds two
        # spin blocks for UHF or one sqrt(2)-scaled spin block for RHF.
        density = tracker._reference.moments[0].sum(axis=0)
        xp = array_module(density)
        with mf.mol.with_common_orig(self.origin):
            r = xp.asarray(mf.mol.intor_symmetric('int1e_r', comp=3))
        mu = host(xp.einsum('xpq,pq->x', r, density))
        if not self.uhf:
            mu *= np.sqrt(2.)
        if not np.isfinite(mu).all():
            raise ArithmeticError('nonfinite tracked transition moment')
        overlap = 1. if selected.scores is None else float(selected.scores[0, i])
        gradient = response.gradient
        if self.atmlst is not None:
            # PySCF optimizers can request an atom subset. Resolve it
            # before committing the point, including tuple selections.
            gradient = gradient[list(self.atmlst)]
        self.result = Point(response, i, energies, overlap, float(selected.rotation[0, 0]),
                            float(selected.weights[i]), score, spin, mu, self._path)
        self.base, self.mol, self._tracker = mf, mf.mol.copy(), tracker
        self._converged = True
        return self.e_tot, gradient.copy()

    def directional(self, direction, *, step=.002, order=2, min_overlap=.98):
        """Differentiate along R + t*direction, with t in bohr. No normalization."""
        v = real_array(np, direction, 'displacement direction')
        if v.shape != (self.mol.natm, 3) or not v.any():
            raise ValueError('use a nonzero (atom, xyz) direction')
        return self._differentiate(v[None], step, order, min_overlap, False)

    def hessian(self, *, step=.002, order=2, min_overlap=.98):
        """Cartesian central differences at the last accepted or initial geometry.

        The step is in bohr. order=2 uses ±step and order=4 also uses
        ±2*step. Each independent displacement tracks directly from the
        center. A crossing, poor tracking or failed gradient aborts the
        result and leaves the scanner at the accepted center.
        """
        n = self.mol.natm
        return self._differentiate(np.eye(3*n).reshape(-1, n, 3), step, order, min_overlap, True)

    def _differentiate(self, directions, step, order, min_overlap, cartesian):
        step = vibrations._positive(step, 'step')
        threshold = vibrations._positive(min_overlap, 'min_overlap')
        if threshold > 1 or not isinstance(order, Integral) or order not in (2, 4):
            raise ValueError('use order 2 or 4 and min_overlap in (0, 1]')
        if self.result is None:
            self(self.mol)
        if not self.converged:
            raise RuntimeError('retry the failed scanner step before computing derivatives')
        center = self.result
        coords = center.mol.atom_coords()
        weights = (.5,) if order == 2 else (2./3, -1./12)
        samples = []
        n = len(coords)
        hess = np.zeros((len(directions), 2, n, 3))
        dip = np.zeros((len(directions), 3, 3))
        for j, vector in enumerate(directions):
            for multiplier, weight in enumerate(weights, start=1):
                for sign in (-1, 1):
                    t = sign*multiplier*step
                    moved = center.mol.set_geom_(coords + t*vector, unit='Bohr', inplace=False)
                    trial = copy(self)
                    try:
                        trial(moved)
                    except Exception as exc:
                        raise RuntimeError(f'EE displacement {j}, t={t:g} bohr failed ({exc})') from exc
                    p = trial.result
                    if p.index != center.index:
                        raise RuntimeError('EE crossing in the stencil, reduce the displacement step')
                    if min(p.overlap, p.orbital_overlap) < threshold:
                        raise RuntimeError(f'poor EE or HF overlap at displacement {j}, t={t:g} bohr')
                    r = p.response
                    samples.append(Sample(j, t, p.index, p.overlap, p.phase, p.weight, p.orbital_overlap,
                                          p.spin_square, r.gap, r.energy, r.reference_energy,
                                          r.root_residual, r.z_residual))
                    hess[j] += (sign*weight/step)*np.stack((r.gradient, r.reference_gradient))
                    dip[j] += (sign*weight/step)*np.stack((r.dipole, r.reference_dipole,
                                                         p.transition_dipole))
        if not cartesian:
            return dict(gradient_derivative=hess[0, 0], reference_gradient_derivative=hess[0, 1],
                        dipole_derivative=dip[0, 0], reference_dipole_derivative=dip[0, 1],
                        transition_derivative=dip[0, 2], samples=tuple(samples))
        # Check both raw Hessians before averaging mixed partials.
        h, h0 = (vibrations._inputs(center.mol, a.reshape(3*n, 3*n), None)
                 for a in hess.transpose(1, 0, 2, 3))
        apt, apt0, transition = dip.transpose(1, 0, 2).reshape(3, n, 3, 3)
        return Derivatives(center, h[0], h0[0], h[2], h0[2], apt, apt0, transition,
                           step, order, tuple(samples))


@dataclass(frozen=True)
class Sample:
    """Audit one displaced branch. direction is 3*atom + axis for a Hessian."""

    direction: int
    displacement: float
    index: int
    overlap: float
    phase: float
    weight: float
    orbital_overlap: float
    spin_square: float
    gap: float
    energy: float
    reference_energy: float
    root_residual: float
    z_residual: float


def _stationary(gradient, tol):
    if np.max(abs(gradient)) > vibrations._positive(tol, 'stationarity_tol'):
        raise ValueError('the chosen surface is not stationary, check the total gradient')


def _normal(frequency, modes, transition):
    dx = normal_displacements(frequency, modes)
    return np.einsum('max,axy->my', dx, transition)


@dataclass(frozen=True)
class Derivatives:
    """Total and reference Hessians, static atomic polar tensors and HT data.

    Hessians use (atom, atom, xyz, xyz) in hartree/bohr². All dipole
    derivatives use (atom, displacement, Cartesian component) in e.
    reference denotes the matched MP2 ground surface. transition_derivative
    differentiates the ISR length moment in the phase of the central Point.
    """

    point: Point
    hessian: np.ndarray
    reference_hessian: np.ndarray
    asymmetry: float
    reference_asymmetry: float
    apt: np.ndarray
    reference_apt: np.ndarray
    transition_derivative: np.ndarray
    step: float
    order: int
    samples: tuple

    @property
    def relative_hessian(self):
        return self.hessian - self.reference_hessian

    @property
    def relative_apt(self):
        return self.apt - self.reference_apt

    def ir(self, *, reference=False, mass=None, cutoff=0., stationarity_tol=1.e-4):
        """Harmonic frequencies and IR intensities of the state or MP2 reference.

        Use masses in amu and a lower frequency cutoff in cm^-1. Supply
        stationarity_tol=None only to inspect a nonstationary point.
        transition_derivative is in the returned dimensionless normal modes.
        """
        if not isinstance(reference, (bool, np.bool_)):
            raise TypeError('reference must be boolean')
        if stationarity_tol is not None:
            _stationary(self.point.response.reference_gradient if reference else self.point.gradient,
                        stationarity_tol)
        h, apt = (self.reference_hessian, self.reference_apt) if reference else (self.hessian, self.apt)
        out = vibrations.ir_modes(self.point.mol, h, apt, mass=mass, cutoff=cutoff)
        out['hessian_asymmetry'] = self.reference_asymmetry if reference else self.asymmetry
        out['transition_derivative'] = _normal(out['frequency'], out['modes'], self.transition_derivative)
        return out

    def vibronic(self, excited=None, *, grid, ht=True, mass=None, temperature=298.15, gamma=50.,
                 sigma=0., stationarity_tol=1.e-4, backend='cpu'):
        """Absorption from the MP2 minimum. Optional second tracked minimum.

        With a single geometry use the vertical gradient model. Supply a
        second Derivatives from the same path for the adiabatic Hessian
        model. Both use the ground-frame ISR moment and, when ht=True,
        its derivative in the same dimensionless ground coordinates.
        """
        from . import _vibronic, vibronic

        vibronic._check_backend(backend)
        if not isinstance(ht, (bool, np.bool_)):
            raise TypeError('ht must be boolean')
        p = self.point
        _stationary(p.response.reference_gradient, stationarity_tol)
        if excited is None:
            model, info = _vibronic.gradient_model(
                p.mol, self.reference_hessian, p.response.omega, p.gradient, p.transition_dipole,
                mass, 0.)
        else:
            if not isinstance(excited, Derivatives) or excited.point._path is not p._path:
                raise ValueError('use two Hessians from the same tracked scanner')
            _stationary(excited.point.gradient, stationarity_tol)
            gap = excited.point.energy - p.response.reference_energy
            model, info = _vibronic.adiabatic_model(
                p.mol, self.reference_hessian, excited.point.mol, excited.hessian,
                gap, p.transition_dipole, mass)
            info['excited_hessian_asymmetry'] = excited.asymmetry
        info['hessian_asymmetry'] = self.reference_asymmetry
        d = _normal(model['frequency'], info['modes'], self.transition_derivative) if ht else None
        return vibronic._evaluate(model, info, grid, temperature, gamma, sigma, d, 'ground', backend)
