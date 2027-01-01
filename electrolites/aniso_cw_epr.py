"""Weak-drive continuous-wave EPR for a finite spin-orbit manifold.

Field in T, frequency and Lorentzian half width in GHz, temperature in K.
See docs/M3_ANISO_CW_EPR.md for polarization and normalization.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np
from pyscf.data import nist

from .aniso import KB_CM, MUB_CM, _orientations, _real_grid, _vector
from .aniso_zeem import _blocks, _check_real
from .aniso_zeeman import _divided

GHZ_PER_CM = nist.LIGHT_SPEED_SI*1.e-7
KB_GHZ = KB_CM*GHZ_PER_CM
MUB_GHZ = MUB_CM*GHZ_PER_CM


@dataclass(frozen=True)
class Lines:
    """Transitions between distinct energy blocks at one field and direction."""
    initial: np.ndarray
    final: np.ndarray
    sizes: np.ndarray
    frequency_ghz: np.ndarray
    strength_mu_b2: np.ndarray
    population_difference: np.ndarray

    @property
    def weight_mu_b2(self):
        return self.strength_mu_b2*self.population_difference


@dataclass(frozen=True)
class Spectrum:
    """Results indexed by field then frequency, including scalar inputs."""
    fields_t: np.ndarray
    frequencies_ghz: np.ndarray
    absorption: np.ndarray
    field_derivative: np.ndarray | None


def _temperature(model, temperature):
    if len(model.parts) != 1 or model.parts[0][0] != 1:
        raise ValueError('supply a single canonical manifold, e.g. couple(..., excited=False)')
    _check_real(temperature)
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    return KB_GHZ*temperature


def _probe(moment, n, polarization, average):
    if isinstance(polarization, str):
        if polarization == 'parallel':
            return np.einsum('a,aij->ij', n, moment)[None]
        if polarization != 'transverse':
            raise ValueError("use 'transverse', 'parallel', an angle in degrees or a direction")
        c = 0.
    elif isinstance(polarization, Real):
        _check_real(polarization)
        c = abs(np.cos(np.deg2rad(polarization)))
    else:
        if average:
            raise ValueError('a fixed microwave direction requires a single crystal')
        e = _orientations(polarization, 3)[0][0]
        return np.einsum('a,aij->ij', e, moment)[None]
    # The squared norm after this transformation is the exact azimuthal
    # average for linear B1 at a fixed angle to the static field.
    axis = np.outer(n, n)
    p = c*axis + np.sqrt(max(0., 1.-c*c)/2)*(np.eye(3)-axis)
    return np.einsum('ab,bij->aij', p, moment)


def _drive(model, drive):
    return model.moment if drive is None else _vector(drive, len(model.energies_cm), 'drive')


def lines(model, field, temperature, *, orientation, polarization='transverse', drive=None):
    """Positive-frequency sticks at one signed field and one crystal direction.

    polarization is the microwave magnetic direction, 'parallel',
    'transverse' (mean over two transverse polarizations), or the angle
    in degrees between the fields with an azimuthal average.
    drive optionally replaces the oscillating Zeeman coefficient only.
    Give three Hermitian operators in mu_B in the zero-field basis.
    """
    _check_real(field)
    kt = _temperature(model, temperature)
    if isinstance(orientation, str):
        raise ValueError('give a single field direction for sticks')
    n = _orientations(orientation, 3)[0][0]
    probe = _probe(_drive(model, drive), n, polarization, False)
    k = MUB_CM*np.einsum('a,aij->ij', n, model.moment)
    e, u = np.linalg.eigh(np.diag(model.energies_cm)+field*k)
    tol = 16*np.finfo(float).eps*max(1., abs(e).max())
    groups = list(_blocks(e, tol))
    starts = np.array([s.start for s in groups])
    sizes = np.array([s.stop-s.start for s in groups])
    levels = np.array([e[s].mean() for s in groups])*GHZ_PER_CM
    p = np.exp((levels[0]-levels)/kt)
    p /= p @ sizes
    strength = (abs(u.conj().T @ probe @ u)**2).sum(axis=0)
    strength = np.add.reduceat(np.add.reduceat(strength, starts, axis=0), starts, axis=1)
    i, j = np.triu_indices(len(groups), 1)
    gap = levels[j]-levels[i]
    return Lines(starts[i], starts[j], np.stack((sizes[i], sizes[j]), axis=1),
                 gap, strength[i, j], -p[i]*np.expm1(-gap/kt))


def _add(signal, slope, e0, k, probe, fields, freq, kt, gamma, w):
    """One grain and field batch. The derivative uses a resolvent identity."""
    e, u = np.linalg.eigh(np.diag(e0)+fields[:, None, None]*k)
    uh = u.conj().swapaxes(-1, -2)
    m = uh[:, None] @ probe @ u[:, None]
    p = np.exp((e[:, :1]-e)/kt)
    p /= p.sum(axis=-1, keepdims=True)
    gap = e[:, :, None]-e[:, None, :]
    # dp_ij = p_j-p_i. The divided difference has a finite degenerate limit.
    dd = np.maximum(p[:, :, None], p[:, None, :])*_divided(abs(gap), kt)
    dp = gap*dd
    weights = (abs(m)**2).sum(axis=1)*dp*gap
    if slope is not None:
        k = uh @ k @ u
        mean = np.einsum('bi,bii->b', p, k).real
        rho_prime = -dd*k
        ii = np.arange(e.shape[1])
        rho_prime[:, ii, ii] += p*mean[:, None]/kt
        source = dp[:, None]*m
        source_prime = m @ rho_prime[:, None]-rho_prime[:, None] @ m
    # Keep temporary arrays bounded in the number of fields and frequencies.
    step = max(1, 2**18//m.size)
    for start in range(0, len(freq), step):
        sl = slice(start, start+step)
        nu = freq[sl, None, None, None]
        # Combine positive and negative poles algebraically to avoid losing
        # the odd response near zero. Each unordered pair occurs twice.
        den = ((nu-gap)**2+gamma**2)*((nu+gap)**2+gamma**2)
        signal[:, sl] += (2*w*gamma/np.pi*(nu*weights/den).sum(axis=(-1, -2))).T
        if slope is not None:
            g = (1./(nu+1j*gamma-gap))[:, :, None]
            y = g*source
            dy = g*(source_prime + k[:, None] @ y - y @ k[:, None])
            slope[:, sl] -= w/np.pi*np.einsum('bcij,fbcij->bf', m.conj(), dy).imag


def spectrum(model, fields, frequencies, temperature, *, hwhm_ghz, orientation='powder',
             polarization='transverse', order=29, derivative=True, drive=None):
    """Reduced absorption and analytic derivative d/dB at fixed frequency.

    The shape is fields.shape + frequencies.shape. Absorption is in
    mu_B^2/GHz and its derivative in mu_B^2/(GHz T). Use scalar inputs
    for a single point or one sweep axis. The width is constant in
    frequency. orientation is one direction, 'powder' or 'xyz'. For
    powders, specify a polarization angle or a mode, not a crystal vector.
    drive is a field-independent oscillating operator as in lines().
    """
    kt = _temperature(model, temperature)
    _check_real(hwhm_ghz)
    if hwhm_ghz <= 0:
        raise ValueError('the Lorentzian half width must be positive')
    b, f = _real_grid(fields), _real_grid(frequencies)
    if (f < 0).any():
        raise ValueError('frequencies must be nonnegative')
    dirs, w, label = _orientations(orientation, order)
    if (w < 0).any():
        raise ValueError('use positive powder weights, e.g. Lebedev order 29')
    signal = np.zeros((b.size, f.size))
    slope = np.zeros_like(signal) if derivative else None
    e0 = model.energies_cm*GHZ_PER_CM
    m = model.moment
    oscillating = _drive(model, drive)
    for n, weight in zip(dirs, w/w.sum()):
        probe = _probe(oscillating, n, polarization, isinstance(label, str))
        k = MUB_GHZ*np.einsum('a,aij->ij', n, m)
        step = max(1, 2**16//probe.size)
        for start in range(0, b.size, step):
            sl = slice(start, start+step)
            deriv = slope[sl] if derivative else None
            _add(signal[sl], deriv, e0, k, probe, b.ravel()[sl], f.ravel(), kt, hwhm_ghz, weight)
    if derivative:
        slope[:, f.ravel() == 0.] = 0.  # odd absorptive response
    shape = b.shape+f.shape
    return Spectrum(b, f, signal.reshape(shape), slope.reshape(shape) if derivative else None)


def first_harmonic(model, fields, frequencies, temperature, *, modulation_t, hwhm_ghz, points=32,
                   orientation='powder', polarization='transverse', order=29, drive=None):
    """Quasistatic in-phase first harmonic normalized to the peak modulation.

    For zero modulation return the analytic derivative. At finite amplitude
    increase the number of phase samples to check convergence.
    """
    _check_real(modulation_t)
    if modulation_t < 0:
        raise ValueError('modulation_t must be nonnegative')
    if not isinstance(points, (int, np.integer)) or points < 2:
        raise ValueError('need at least two phase samples on the half-cycle')
    options = dict(hwhm_ghz=hwhm_ghz, orientation=orientation, polarization=polarization,
                   order=order, drive=drive)
    if modulation_t == 0.:
        return spectrum(model, fields, frequencies, temperature, derivative=True, **options).field_derivative
    b = _real_grid(fields)
    # Pair opposite perturbations to eliminate the field-independent baseline.
    c = np.cos(np.pi*(np.arange(points//2)+.5)/points)
    dx = modulation_t*c.reshape((-1,)+(1,)*b.ndim)
    y = spectrum(model, np.stack((b+dx, b-dx)), frequencies, temperature,
                 derivative=False, **options).absorption
    return (2/(points*modulation_t))*np.tensordot(c, y[0]-y[1], axes=1)
