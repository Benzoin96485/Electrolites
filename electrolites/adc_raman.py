"""Frequency-dependent harmonic Raman scattering from the ADC(2) polarizability.

See docs/M3_ADC_RAMAN.md for the Placzek approximation, frequency
choices, normal coordinates and absolute photon cross sections.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import _vibronic as vib, adc_ee, adc_polarizability as ap, adc_rixs
from . import adc_vibration, ops, rocis_rixs, vibrations
from ._population import host

__all__ = ['run', 'project', 'Response', 'Branch']

_WN = nist.HARTREE2WAVENUMBER


@dataclass
class Branch:
    """One Raman branch with leading wavelength and selected mode axes.

    shift is the signed photon loss in cm^-1. derivative is d(alpha)/dQ
    in bohr^2/sqrt(amu), transition the unit-quantum matrix element in
    bohr^3 and activity the conventional value in angstrom^4/amu.
    occupation contains the Bose factor for this branch.
    """
    laser_nm: np.ndarray
    shift: np.ndarray
    groups: tuple
    electronic_frequency: np.ndarray
    derivative: np.ndarray
    occupation: np.ndarray
    backend: str

    @property
    def scattered_wn(self):
        """Signed scattered wave numbers. Only positive values carry photons."""
        return 1.e7/self.laser_nm[:, None]-self.shift

    @property
    def transition(self):
        scale = np.sqrt(_WN/(2.*nist.AMU2AU*abs(self.shift)))
        return self.derivative*scale[:, None, None]

    def _sum(self, values):
        starts = np.cumsum([0]+list(map(len, self.groups[:-1])))
        return np.add.reduceat(values, starts, axis=1)

    def _invariants(self):
        t = self.derivative*nist.BOHR**2
        mean = np.trace(t, axis1=-2, axis2=-1)/3.
        diff = t-mean[:, :, None, None]*np.eye(3)
        return 45.*abs(mean)**2, 1.5*np.sum(abs(diff)**2, axis=(-2, -1))

    @property
    def activity(self):
        a, g = self._invariants()
        return a+7.*g

    @property
    def grouped_activity(self):
        return self._sum(self.activity)

    def _ratio(self, grouped):
        a, g = self._invariants()
        if grouped:
            a, g = self._sum(a), self._sum(g)
        den = a+4.*g
        return np.divide(3.*g, den, out=np.zeros_like(g), where=den > 0.)

    @property
    def depolarization(self):
        return self._ratio(False)

    @property
    def grouped_depolarization(self):
        return self._ratio(True)

    def lines(self, *, polarization=None, orientational_average=False, angle_deg=None,
              device='auto'):
        """Absolute line cross sections and ratios of scattered to incident power.

        Use a molecular (incoming, outgoing) analyzer, an orientationally
        averaged pair, or angle_deg between the incident polarization and
        the detector. Default is random orientations and all directions.
        """
        pol, angle = adc_rixs._analyzer(
            dict(pol=rocis_rixs._polarization(polarization)), orientational_average, angle_deg)
        backend, xp = rocis_rixs._module(device, self.backend)
        t = xp.asarray(self.transition)
        if angle is not None or (pol is not None and orientational_average):
            basis = xp.asarray(adc_rixs._average(pol, angle))
            power = abs(t.reshape(*t.shape[:2], 9) @ basis.T)**2
            strength = power.sum(axis=-1)
        elif pol is not None:
            p, q = xp.asarray(pol)
            strength = abs(q.conj() @ t @ p)**2
        else:
            strength = (8.*np.pi/9.)*(abs(t)**2).sum(axis=(-1, -2))
        x = 1.e7/self.laser_nm[:, None]/_WN
        y = np.maximum(self.scattered_wn, 0.)/_WN
        cross = nist.ALPHA**4*x*y**3*self.occupation*host(strength)
        energy = (y/x)*cross
        if not np.isfinite(energy).all() or not np.isfinite(cross).all():
            raise ArithmeticError('nonfinite Raman cross section')
        return dict(backend=backend, laser_nm=self.laser_nm, shift=self.shift,
                    scattered_wn=self.scattered_wn, groups=self.groups,
                    cross_section=cross, power_cross_section=energy,
                    grouped=self._sum(cross), grouped_power=self._sum(energy),
                    polarization=pol, angle_deg=angle,
                    orientational_average=orientational_average or pol is None,
                    units='a0^2' if pol is None and angle is None else 'a0^2/sr')


@dataclass
class Response:
    """Harmonic normal modes and both signs of vibrational photon loss."""
    frequency: np.ndarray
    modes: np.ndarray
    mass: np.ndarray
    indices: np.ndarray
    stokes: Branch
    anti_stokes: Branch
    metadata: dict

    @property
    def backend(self):
        return self.stokes.backend

    def spectrum(self, shift, *, fwhm, **geometry):
        """Unit-area Gaussian broadening on the signed loss grid in cm^-1."""
        a = self.stokes.lines(**geometry)
        b = self.anti_stokes.lines(**geometry)
        centers = np.r_[a['shift'], b['shift']]

        def broaden(key):
            sticks = np.concatenate((a[key], b[key]), axis=1)
            return vibrations.broaden(centers, sticks.T, shift, fwhm).T

        return dict(laser_nm=a['laser_nm'], shift=host(shift), fwhm=fwhm,
                    photons=broaden('cross_section'), power=broaden('power_cross_section'),
                    units=a['units']+'/(cm^-1)')


@dataclass
class _Selection:
    laser: np.ndarray
    frequency: np.ndarray
    modes: np.ndarray
    mass: np.ndarray
    indices: np.ndarray
    groups: tuple
    centers: np.ndarray
    temp: float
    asymmetry: float


def _select(mol, hessian, mass, laser_nm, temperature, cutoff, indices, degeneracy_tol):
    laser = np.atleast_1d(host(laser_nm))
    if (laser.ndim != 1 or laser.dtype.kind not in 'iuf' or not laser.size
            or not np.isfinite(laser).all() or np.any(laser <= 0.)):
        raise ValueError('use positive finite laser wavelengths in nm')
    laser = laser.astype(float)
    temp = vib._nonnegative(temperature, 'temperature')
    tol = vib._nonnegative(degeneracy_tol, 'degeneracy_tol')
    cutoff = vib._nonnegative(cutoff, 'cutoff')
    h, mass, asymmetry = vibrations._inputs(mol, hessian, mass)
    freq, modes = vibrations._modes(mol, h, mass)
    if not cutoff and np.any(freq <= 0.):
        raise ValueError('unstable modes, check the minimum or specify a positive cutoff')
    if indices is None:
        indices = np.flatnonzero(freq > cutoff)
    try:
        indices = tuple(indices)
    except TypeError as exc:
        raise ValueError('supply a sequence of mode indices') from exc
    if (not indices or any(isinstance(i, bool) or not isinstance(i, Integral)
                           or not 0 <= i < len(freq) or freq[i] <= cutoff for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('select distinct zero-based mode indices above the cutoff')
    groups = {}
    for block in np.split(np.arange(len(freq)), np.flatnonzero(np.diff(freq) > tol)+1):
        group = tuple(map(int, block))
        if set(indices).intersection(group) and not set(indices).issuperset(group):
            raise ValueError(f'include every member of degenerate mode group {group}')
        groups.update(dict.fromkeys(group, group))
    groups = tuple(dict.fromkeys(groups[i] for i in indices))
    centers = np.repeat([freq[list(g)].mean() for g in groups], list(map(len, groups)))
    return _Selection(laser, freq, modes, mass, np.concatenate(groups),
                      groups, centers, temp, asymmetry)


def _shifts(selection, convention, gamma_ev):
    x = 1.e7/selection.laser[:, None]
    shift = np.stack((selection.centers, -selection.centers))
    if convention == 'midpoint':
        omega = x-shift[:, None, :]/2.
    elif convention in ('incident', 'static'):
        omega = np.broadcast_to(x, (2, len(x), len(selection.indices)))
        if convention == 'static':
            if gamma_ev:
                raise ValueError('static polarizability requires zero damping')
            omega = np.zeros_like(omega)
    else:
        raise ValueError('choose incident, midpoint or static for convention')
    return omega/_WN+.5j*gamma_ev/nist.HARTREE2EV


def _result(selection, z, derivative, backend, info):
    a = selection
    if a.temp == 0.:
        n = np.zeros_like(a.centers)
    else:
        ratio = a.centers*nist.PLANCK*nist.LIGHT_SPEED_SI*100./(nist.BOLTZMANN*a.temp)
        n = np.exp(-ratio)/(-np.expm1(-ratio))
    if not np.isfinite(derivative).all() or not np.isfinite(n).all():
        raise ArithmeticError('nonfinite Raman derivative or thermal factor')
    stokes = Branch(a.laser, a.centers, a.groups, z[0], derivative[0], n+1., backend)
    anti = Branch(a.laser, -a.centers, a.groups, z[1], derivative[1], n, backend)
    info = dict(info, temperature=a.temp, hessian_asymmetry=a.asymmetry)
    return Response(a.frequency, a.modes, a.mass, a.indices, stokes, anti, info)


def project(mol, hessian, derivative, *, laser_nm, temperature=298.15, mass=None,
            indices=None, cutoff=0., degeneracy_tol=.001, convention='static', gamma_ev=0.):
    """Project supplied Cartesian d(alpha)/dR in bohr^2 onto harmonic modes.

    Use a static array (atom, xyz, field, field) or one incident response
    per wavelength (laser, atom, xyz, field, field) with convention='incident'.
    This can reuse external derivatives and force constants for isotopes.
    """
    sel = _select(mol, hessian, mass, laser_nm, temperature, cutoff, indices, degeneracy_tol)
    if convention not in ('static', 'incident'):
        raise ValueError('Cartesian data require static or incident convention')
    gamma_ev = vib._nonnegative(gamma_ev, 'gamma_ev')
    z = _shifts(sel, convention, gamma_ev)
    d = host(derivative)
    shape = (mol.natm, 3, 3, 3)
    if convention == 'incident':
        shape = (len(sel.laser),)+shape
    if (d.shape != shape or d.dtype.kind not in 'fciu' or not np.isfinite(d).all()
            or not np.allclose(d, d.swapaxes(-1, -2), atol=1.e-9, rtol=0.)):
        raise ValueError(f'expected symmetric finite Cartesian derivatives of shape {shape}')
    if convention == 'static':
        if np.any(d.imag):
            raise ValueError('static Cartesian derivatives must be real')
        d = np.broadcast_to(d, (len(sel.laser),)+shape)
    tensors = np.einsum('ladij,mad->lmij', d, sel.modes[sel.indices])
    return _result(sel, z, (tensors, tensors), 'cpu',
                   dict(source='cartesian', convention=convention, gamma_ev=gamma_ev))


def _trial(center, direction, displacement, shifts, params, counts, min_overlap):
    xyz = center.mol.atom_coords()+displacement*direction
    mol = center.mol.set_geom_(xyz, unit='Bohr', inplace=False)
    mf = adc_vibration._reference(center, mol)
    overlap = adc_vibration._space_overlap(center, mf, params['frozen'], False)
    if not overlap >= min_overlap:
        raise ValueError('occupied or frozen orbital overlap is too small at displacement')
    response = ap.run(mf, shifts, **params)
    if any(counts[z] != count for z, count in response.metadata['pole_counts'].items()):
        raise ValueError('an ADC pole crosses the displacement stencil, reduce step or detune')
    return response.tensor, overlap, np.max(response.residual)


def run(mf, hessian=None, *, laser_nm, temperature=298.15, convention='incident',
        gamma_ev=0., mass=None, indices=None, cutoff=0., degeneracy_tol=.001,
        step=.01, extrapolate=True, min_overlap=.95, origin='charge', frozen=None,
        auxbasis=None, gpu=False, block_size=16, batch_size=8, max_memory=None):
    """Clamped-nuclei ADC(2) polarizability slopes in ground normal coordinates.

    Give a reference Hessian in hartree/bohr^2 or use the RHF Hessian by
    default. Laser wavelengths are in nm. Use static, incident or midpoint
    electronic frequencies. gamma_ev is an electronic full width in eV.
    Supply masses in amu and temperature in kelvin. indices selects complete
    groups of zero-based positive modes. cutoff and degeneracy_tol are in
    cm^-1. The differentiation step is in bohr sqrt(amu). Displaced SCF
    calculations run on the CPU. gpu=True uses CUDA for the ADC response.
    """
    step = ap._positive(step, 'step')
    min_overlap = ap._positive(min_overlap, 'min_overlap')
    if min_overlap > 1.:
        raise ValueError('min_overlap cannot exceed one')
    if not isinstance(extrapolate, (bool, np.bool_)):
        raise ValueError('extrapolate must be boolean')
    gamma_ev = vib._nonnegative(gamma_ev, 'gamma_ev')
    if getattr(mf, 'device', 'cpu') == 'gpu':
        mf = mf.to_cpu()
    ap.cvs._rhf(mf)
    ap.cvs._molecule(mf)
    frozen, _ = adc_ee._reference(mf, False, frozen, False)
    if mf.mol.symmetry:
        raise ValueError('disable molecular symmetry before displacing modes')
    if origin is not None and not isinstance(origin, str):
        position = host(origin)
        if position.shape != (3,) or position.dtype.kind not in 'iuf':
            raise ValueError('supply a real origin vector in bohr')
    center = adc_vibration._reference(mf, mf.mol)
    frozen = frozen or ()
    if not adc_vibration._space_overlap(mf, center, frozen, False) >= min_overlap:
        raise ValueError('occupied or frozen orbital overlap is too small at reference')
    supplied = hessian is not None
    if not supplied:
        hessian = center.Hessian().kernel()
    sel = _select(center.mol, hessian, mass, laser_nm, temperature, cutoff,
                  indices, degeneracy_tol)
    z = _shifts(sel, convention, gamma_ev)
    point = ops._origin(center.mol, origin, False, False, 110)
    params = dict(origin=point, frozen=frozen, auxbasis=auxbasis, gpu=gpu,
                  block_size=block_size, batch_size=batch_size, max_memory=max_memory)
    base = ap.run(center, np.unique(z), **params)
    counts = base.metadata['pole_counts']
    derivative = np.empty(z.shape+(3, 3), complex)
    correction = np.zeros_like(derivative) if extrapolate else None
    overlaps, residuals = [], []
    for k, r in enumerate(sel.indices):
        shifts, pos = np.unique(z[:, :, k].ravel(), return_inverse=True)

        def displaced(h):
            tensor, score, error = _trial(center, sel.modes[r], h, shifts, params,
                                          counts, min_overlap)
            overlaps.append(score)
            residuals.append(error)
            return tensor

        slope = (displaced(step)-displaced(-step))/(2.*step)
        if extrapolate:
            fine = (displaced(.5*step)-displaced(-.5*step))/step
            delta = (fine-slope)/3.
            slope = fine+delta
            correction[:, :, k] = delta[pos].reshape(2, -1, 3, 3)
        derivative[:, :, k] = slope[pos].reshape(2, -1, 3, 3)
    info = dict(base.metadata, source='ADC(2)', convention=convention,
                hessian='supplied' if supplied else 'RHF', gamma_ev=gamma_ev, step=step,
                min_overlap=min(overlaps), correction=correction, geometries=1+len(overlaps),
                residual=max(np.max(base.residual), max(residuals)))
    return _result(sel, z, derivative, base.backend, info)
