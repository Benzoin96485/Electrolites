"""Local second-order energy matrices in a transported CVS-EE-ADC(2) frame.

The nuclear coordinates are Cartesian displacements in bohr or linear
combinations of user-supplied Cartesian directions. See
docs/M3_ADC_CVS_QUADRATIC.md for the gauge and branch derivatives.
"""
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral

import numpy as np

from . import adc_cvs_vibration as cv, vibrations

__all__ = ['kernel', 'Model', 'Branches', 'Sample']


def _clusters(values, tolerance):
    boundaries = np.nonzero(np.diff(values) > tolerance)[0]+1
    for group in np.split(np.arange(len(values)), boundaries):
        if np.ptp(values[group]) > tolerance:
            raise ValueError('ambiguous chained degeneracy, refine the energy or slope tolerance')
        yield group


@dataclass(frozen=True)
class Branches:
    """Local derivatives along one line, ordered by energy, slope and curvature.

    Columns of vectors give the corresponding electronic basis at the
    center. A still-degenerate set of columns spans a subspace.
    """

    energies: np.ndarray
    slopes: np.ndarray
    curvatures: np.ndarray
    vectors: np.ndarray


def _branches(h, a, b, energy_tol, slope_tol):
    """Perturb H + t A + t² B/2 through second order, including outside poles."""
    e, u = np.linalg.eigh(h)
    a, b = u.T @ a @ u, u.T @ b @ u
    energies, slopes, curvatures = np.empty((3, len(e)))
    columns = np.empty_like(u)
    for block in _clusters(e, energy_tol):
        energy = e[block].mean()
        part = np.ix_(block, block)
        slope, v = np.linalg.eigh(a[part])
        # The complement is confined to the transported electronic model.
        # States outside it have already affected the sampled surfaces.
        outside = np.setdiff1d(np.arange(len(e)), block)
        link = a[np.ix_(outside, block)]
        effective = b[part]+2.*link.T @ (link/(energy-e[outside])[:, None])
        for same in _clusters(slope, slope_tol):
            q = v[:, same]
            curvature, z = np.linalg.eigh(q.T @ effective @ q)
            rows = block[same]
            energies[rows] = energy
            slopes[rows] = slope[same].mean()
            curvatures[rows] = curvature
            columns[:, rows] = u[:, block] @ q @ z
    return Branches(energies, slopes, curvatures, columns)


def _finite(values, shape, label):
    values = np.asarray(values)
    if (values.dtype.kind not in 'fiu' or values.shape != shape
            or not np.isfinite(values).all()):
        raise ValueError(f'provide finite real {label} of shape {shape}')
    return values.astype(float, copy=False)


@dataclass(frozen=True)
class Sample(cv.Sample):
    """A displaced group, its aligned moments and raw excitation energies."""

    z_residual: float | None
    energies: tuple
    transition_dipole: np.ndarray


@dataclass(frozen=True)
class Model:
    """Matrix Taylor coefficients, reference surface and independent centroid checks.

    Each direction has shape (atom, xyz). Matrix fields have the state
    axes last. The reference fields belong to the matched MP2 surface.
    The centroid derivatives are obtained from analytic total gradients.
    """

    point: cv.Point
    directions: np.ndarray
    excitation: np.ndarray
    linear: np.ndarray
    quadratic: np.ndarray
    reference_linear: np.ndarray
    reference_quadratic: np.ndarray
    centroid_gradient: np.ndarray
    centroid_hessian: np.ndarray | None
    reference_gradient: np.ndarray
    reference_hessian: np.ndarray | None
    transition_linear: np.ndarray
    step: float
    order: int
    stencil: np.ndarray
    samples: tuple

    def _coefficients(self, vector):
        return _finite(vector, (len(self.directions),), 'coordinate coefficients')

    def matrix(self, coordinates, *, relative=False):
        """Evaluate the local total or excitation energy matrix in hartree."""
        if not isinstance(relative, (bool, np.bool_)):
            raise TypeError('relative must be boolean')
        q = self._coefficients(coordinates)
        result = self.excitation+np.einsum('i,iab->ab', q, self.linear)
        result += .5*np.einsum('i,j,ijab->ab', q, q, self.quadratic)
        if not relative:
            base = (self.point.response.reference_energy + q @ self.reference_linear
                    + .5*q @ self.reference_quadratic @ q)
            result += base*np.eye(len(result))
        return result

    def moments(self, coordinates):
        """Linear length-gauge transition dipoles in the center frame."""
        center = np.reshape(self.point.transition_dipole, (-1, 3))
        return center+np.einsum('i,iab->ab', self._coefficients(coordinates), self.transition_linear)

    def branches(self, direction, *, relative=False, energy_tol=1.e-8, slope_tol=1.e-7):
        """Return the derivatives of each adiabatic branch along q=t*direction.

        Apply slope_tol to a unit vector in coefficient space, so changing
        the length of the line parameter cannot merge distinct slopes.
        """
        if not isinstance(relative, (bool, np.bool_)):
            raise TypeError('relative must be boolean')
        d = self._coefficients(direction)
        if not d.any():
            raise ValueError('specify a nonzero direction')
        energy_tol = vibrations._positive(energy_tol, 'energy_tol')
        slope_tol = vibrations._positive(slope_tol, 'slope_tol')
        scale = np.hypot.reduce(d)
        unit = d/scale
        a = np.einsum('i,iab->ab', unit, self.linear)
        b = np.einsum('i,j,ijab->ab', unit, unit, self.quadratic)
        result = _branches(self.excitation, a, b, energy_tol, slope_tol)
        energies = result.energies
        slopes = scale*result.slopes
        curvatures = scale**2*result.curvatures
        if not relative:
            energies = energies+self.point.response.reference_energy
            slopes += d @ self.reference_linear
            curvatures += d @ self.reference_quadratic @ d
        return Branches(energies, slopes, curvatures, result.vectors)


def _directions(mol, directions):
    if directions is None:
        return np.eye(3*mol.natm).reshape(-1, mol.natm, 3)
    values = np.asarray(directions)
    if values.ndim == 2:
        values = values[None]
    if values.ndim != 3 or not len(values):
        raise ValueError('provide at least one Cartesian direction')
    values = _finite(values, (len(values), mol.natm, 3), 'Cartesian directions')
    if not np.all(np.any(values, axis=(1, 2))):
        raise ValueError('specify nonzero Cartesian directions')
    return values.copy()


def _energy(energies, q):
    """Transport the excitation matrix to the same frame as the moments."""
    omega = np.asarray(energies)
    # A common scalar shift reduces roundoff at exact degeneracies.
    base = omega.mean()
    value = q.T @ ((omega-base)[:, None]*q)
    return np.eye(len(q))*base + .5*(value+value.T)


def _stencil(directions):
    """Polarize curvature using (x+y)/sqrt(2) and (x-y)/sqrt(2)."""
    paths = list(directions)
    terms = [(j, j, 1.) for j in range(len(directions))]
    for j, k in combinations(range(len(directions)), 2):
        for sign in (1., -1.):
            v = (directions[j]+sign*directions[k])/np.sqrt(2.)
            if v.any():
                terms.append((j, k, .5*sign))
                paths.append(v)
    return np.asarray(paths), terms


def _sample(scanner, j, displacement, mol, check):
    """Keep only the small observables after a validated ADC solve."""
    _, _, problem, fields = scanner._trial(mol, gradient=check)
    response = problem.centroid() if check else None
    selected = problem.indices
    energies = tuple(map(float, fields['energies'][list(selected)]))
    copied = ('index', 'overlap', 'phase', 'weight', 'orbital_overlap', 'spin_square',
              'rotation', 'core_orbitals', 'frozen', 'window_sizes', 'transition_dipole')
    sample = Sample(direction=j, displacement=displacement, indices=selected, energies=energies,
                    gap=problem.gap, root_residual=problem.root_residual,
                    reference_energy=problem.reference_energy,
                    energy=float(problem.reference_energy+np.mean(energies)),
                    z_residual=response.z_residual if check else None,
                    **{key: fields[key] for key in copied})
    return sample, response


def kernel(scanner, directions=None, *, step=.004, order=4, min_overlap=.98,
           gradient_check=False):
    """Build a local quadratic model at the accepted or initial geometry.

    directions is one real (atom, xyz) displacement or a stack of them,
    used without normalization. The default is all Cartesian axes.
    Order 2 uses ±step and order 4 also uses ±2*step on each path.
    Displacements always start from the same accepted scanner frame.
    A crossing of the selected boundary or a failed tracking step aborts.
    gradient_check=True also differences analytic gradients on the input
    directions for an independent centroid and reference Hessian check.
    """
    if not isinstance(scanner, cv.Scanner):
        raise TypeError('use an adc_cvs_vibration.Scanner')
    step = vibrations._positive(step, 'step')
    threshold = vibrations._positive(min_overlap, 'min_overlap')
    if threshold > 1. or not isinstance(order, Integral) or order not in (2, 4):
        raise ValueError('use order 2 or 4 and min_overlap in (0, 1]')
    if not isinstance(gradient_check, (bool, np.bool_)):
        raise TypeError('gradient_check must be boolean')
    basis = _directions(scanner.mol, directions)
    if scanner.result is None:
        scanner(scanner.mol)
    if not scanner.converged:
        raise RuntimeError('retry the failed scanner step before computing a quadratic model')
    center = scanner.result
    paths, terms = _stencil(basis)
    zero = _energy(center.energies[list(center.indices)], center.rotation)
    count, n = len(basis), len(zero)
    mu = np.reshape(center.transition_dipole, (n, 3))
    linear = np.zeros((count, n, n))
    quadratic = np.zeros((count, count, n, n))
    dmu = np.zeros((count, n, 3))
    ref_linear = np.zeros(count)
    ref_quadratic = np.zeros((count, count))
    centroid, reference = np.zeros((2, count, count)) if gradient_check else (None, None)
    e0 = center.response.reference_energy
    origin = center.mol.atom_coords()
    samples = []

    def project(gradient):
        return np.einsum('iat,at->i', basis, gradient)

    # The reference gradient at the center is always evaluated. Avoid
    # displaced response solves unless requested for the centroid check.
    weights = ((.5, 1.),) if order == 2 else ((2./3., 4./3.), (-1./12., -1./12.))
    for path, (direction, (j, k, factor)) in enumerate(zip(paths, terms, strict=True)):
        for size, (first, second) in enumerate(weights, start=1):
            for sign in (-1, 1):
                t = sign*size*step
                mol = center.mol.set_geom_(origin+t*direction, unit='Bohr', inplace=False)
                try:
                    sample, response = _sample(scanner, path, t, mol, gradient_check and j == k)
                except Exception as exc:
                    raise RuntimeError(f'CVS-EE displacement {path}, t={t:g} bohr failed ({exc})') from exc
                if sample.indices != center.indices:
                    raise RuntimeError('CVS-EE crossing in the stencil, reduce the displacement step')
                if min(sample.overlap, sample.orbital_overlap) < threshold:
                    raise RuntimeError(f'poor CVS-EE or HF overlap at displacement {path}, t={t:g} bohr')
                w = _energy(sample.energies, sample.rotation)-zero
                e = sample.reference_energy-e0
                if j == k:
                    scale = sign*first/step
                    linear[j] += scale*w
                    ref_linear[j] += scale*e
                    dmu[j] += scale*(np.reshape(sample.transition_dipole, mu.shape)-mu)
                    if gradient_check:
                        centroid[j] += scale*project(response.gradient)
                        reference[j] += scale*project(response.reference_gradient)
                weight = second*factor/step**2
                quadratic[j, k] += weight*w
                ref_quadratic[j, k] += weight*e
                samples.append(sample)
    for j, k in combinations(range(count), 2):
        quadratic[k, j] = quadratic[j, k]
        ref_quadratic[k, j] = ref_quadratic[j, k]
    values = (linear, quadratic, ref_linear, ref_quadratic, centroid, reference, dmu)
    if not all(np.isfinite(x).all() for x in values if x is not None):
        raise ArithmeticError('nonfinite CVS energy or moment derivatives')
    return Model(center, basis, zero, linear, quadratic, ref_linear, ref_quadratic,
                 project(center.response.gradient), centroid,
                 project(center.response.reference_gradient), reference,
                 dmu, step, int(order), paths, tuple(samples))
