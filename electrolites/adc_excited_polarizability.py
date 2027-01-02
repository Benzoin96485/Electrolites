"""Excited-state electric response and Stark shifts in singlet EE-ADC(2).

See docs/M3_ADC_EXCITED_POLARIZABILITY.md for the complete projected
intermediate space, signed absorption, degeneracies and author controls.
"""
from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
from pyscf.data.nist import ALPHA

from . import _adc_ee_dipole, adc_mcd_b as mcd, adc_polarizability as ap
from . import adc_two_photon as tpa
from ._population import host

__all__ = ['analyze', 'Response']


@dataclass
class Response:
    """Tensors in bohr^3 with leading axes frequency and initial group.

    positive and negative include the excited intermediates for the
    two time orderings. ground contains both ground-state terms. For
    a degenerate group all tensors are equal-population averages.
    """
    freq: np.ndarray
    groups: tuple
    energy: np.ndarray
    positive: np.ndarray
    negative: np.ndarray
    ground: np.ndarray
    residual: np.ndarray
    overlap: np.ndarray
    retained_doubles: np.ndarray
    initial_residual: np.ndarray
    metadata: dict

    @property
    def backend(self):
        return self.metadata['backend']

    @property
    def tensor(self):
        return self.positive+self.negative+self.ground

    @property
    def isotropic(self):
        return np.trace(self.tensor, axis1=-1, axis2=-2)/3.

    def _component(self, polarization, *, static=False):
        if polarization is None:
            return self.isotropic
        p = np.asarray(polarization)
        if (p.shape != (3,) or p.dtype.kind not in 'iufc' or not np.isfinite(p).all()
                or abs(np.linalg.norm(p)-1.) > 1.e-9 or (static and p.imag.any())):
            raise ValueError('supply a unit polarization, real for a static field')
        return p.conj() @ self.tensor @ p

    def cross_section(self, polarization=None):
        """Net absorption in bohr^2. Stimulated emission has negative sign."""
        if np.any(self.freq.real < 0.) or np.any(self.freq.imag <= 0.):
            raise ValueError('cross sections require nonnegative energies and positive damping')
        return 4.*np.pi*ALPHA*self.freq.real[:, None]*self._component(polarization).imag

    def stark(self, field, polarization=None):
        """Quadratic energy shift in Eh for a peak field in atomic units.

        Each positive frequency describes a sinusoidal field. An exact
        zero describes a DC field. Return the initial level shift, or
        the centroid shift of a complete multiplet. Omit linear terms.
        """
        if (not isinstance(field, Real) or isinstance(field, bool)
                or not np.isfinite(field) or field < 0.):
            raise ValueError('use a finite nonnegative field amplitude')
        if np.any((self.freq.real <= 0.) & (self.freq != 0.)):
            raise ValueError('Stark shifts require DC or positive driving frequencies')
        dc = self.freq == 0.
        value = self._component(polarization, static=dc.any())
        return -np.where(dc[:, None], .5, .25)*field**2*value.real


def _group(system, operator, roots, energy, freq, budget):
    """Solve all 3k right-hand sides with k physical orthogonality constraints."""
    xp = operator.xp
    n, k = len(system.singles), len(roots)
    shape = system.doubles.shape[:-1]
    width = 3*k
    # F_0f uses the same metric as the projected excited response.
    ground = roots[:, :n] @ system.singles
    d = roots[:, n:].reshape((k,)+shape)
    ground += mcd._metric(d).reshape(k, -1) @ system.doubles.reshape(-1, 3)
    gram = host(ground.T @ ground)/k
    source = operator.apply(roots).reshape(width, -1)
    singles = source[:, :n].T
    doubles = source[:, n:].T.reshape(shape+(width,))
    driven = replace(system, singles=singles, doubles=doubles)
    dual = source.copy()
    dual[:, n:] = mcd._metric(source[:, n:].reshape((width,)+shape)).reshape(width, -1)
    # For z = 0 or repeated input frequencies solve each distinct system once.
    shifts, pos = np.unique(np.r_[freq, -freq], return_inverse=True)
    terms = np.empty((len(shifts), 3, 3), dtype=complex)
    errors = np.empty(len(shifts))
    overlaps = np.empty(len(shifts))
    retained = np.empty(len(shifts), dtype=int)
    for j, shift in enumerate(shifts):
        point = energy+shift
        if abs(point) <= 1.e-9:
            raise ValueError('move the frequency away from the ground-state pole')
        if point.imag == 0.:
            point = float(point.real)
        y, _, errors[j], overlaps[j], retained[j] = mcd._projected(
            driven, point, roots, budget, check_pole=True)
        # Each initial ket contracts only against its own bra. Average
        # after the contractions so no phase coherence is imposed.
        terms[j] = host(xp.einsum('fan,fbn->ab', dual.reshape(k, 3, -1),
                                  y.reshape(k, 3, -1)))/k
    first, second = pos.reshape(2, len(freq))
    factor = -1./(energy+freq)-1./(energy-freq)
    info = pos.reshape(2, len(freq)).T
    return (terms[first], terms[second].swapaxes(1, 2), factor[:, None, None]*gram,
            errors[info], overlaps[info], retained[info])


def analyze(adc, indices=None, *, freq=0., origin='charge', degeneracy_tol=1.e-8,
            block_size=16, batch_size=4, max_memory=None):
    """Compute polarizabilities of initial states from adc_ee.solve.

    Select complete zero-based groups of valence RHF singlets. Supply
    frequencies in Eh, with a nonnegative imaginary part equal to the
    half width. The entire initial group is excluded at both shifts.
    Every other singlet and the ground state participate, including
    states below the chosen energy. origin is in bohr.
    """
    z = ap._frequencies(freq)
    data, levels, tol = tpa._states(adc, indices, degeneracy_tol)
    energy = np.array([levels[sl].mean() for sl in data.slices])
    xp = data.xp
    n = data.es._nocc*data.es._nvir
    k = max(map(len, data.groups))
    # 3k sources and duals, recovered complex vectors, bordered matrices,
    # SVD workspace and host outputs over all initial groups and shifts.
    extra = 8.e-6*(24*k*n*(n+1)+12*(n+k)**2+128*len(z)*len(energy))
    system, vectors, initial, report = tpa._system(
        adc, data, levels, tol, len(energy), origin, block_size, batch_size, max_memory,
        extra_mb=extra)
    system.check(np.array([0.]))
    budget = adc._scf.max_memory if max_memory is None else max_memory
    c = xp.asarray(system.es.mo_coeff)
    with system.es.mol.with_common_orig(system.info['origin']):
        mu = -c.T @ xp.asarray(system.es.mol.intor_symmetric('int1e_r', comp=3)) @ c
    op = _adc_ee_dipole.Operator(system.es, mu)
    results = [_group(system, op, xp.asarray(vectors[sl]), e, z, budget)
               for sl, e in zip(data.slices, energy, strict=True)]
    arrays = [np.stack(items, axis=1) for items in zip(*results, strict=True)]
    if any(not np.isfinite(a).all() for a in arrays):
        raise ArithmeticError('nonfinite excited-state polarizability')
    info = dict(system.info, rank_check=report, degeneracy_tol=tol)
    info['workspace_mb'] += info['retained_mb']
    return Response(z, data.groups, energy, *arrays, initial, info)
