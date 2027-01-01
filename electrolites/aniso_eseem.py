"""Coherent electron spin echo envelope modulation and HYSCORE.

Use a resolved two-band aniso_endor.Spectrometer. Frequencies in MHz,
times in microseconds, phases in radians. See docs/M3_ANISO_ESEEM.md.
"""
from dataclasses import dataclass

import numpy as np

from . import aniso
from .aniso_endor import MUB_MHZ_T, Spectrometer, _act, _scalar


@dataclass(frozen=True)
class Spectrum:
    """Signed FFT axes, with positive frequency for exp(-2 pi i f t)."""
    frequency_mhz: tuple[np.ndarray, ...]
    amplitude: np.ndarray


@dataclass(frozen=True)
class Trace:
    """Complex echo on the Cartesian product of the delay axes.

    reference is the same phase-selected echo with all free delays set
    to zero, including any fixed tau. bandwidth_mhz bounds every axis.
    """
    delays_us: tuple[np.ndarray, ...]
    echo: np.ndarray
    reference: complex
    bandwidth_mhz: float

    @property
    def normalized(self):
        if abs(self.reference) < 1.e-13:
            raise ValueError('zero-delay echo too small to normalize')
        return self.echo/self.reference

    def spectrum(self, *, padding=1, window='hann', remove_mean=True, check_alias=True):
        """Complex Fourier amplitudes, optionally demeaning each delay axis.

        Demeaning both axes of a 2D trace suppresses offsets and
        one-dimensional ridges. The default conservatively checks
        every intraband frequency against the Nyquist frequency.
        """
        if not isinstance(padding, (int, np.integer)) or isinstance(padding, bool) or padding < 1:
            raise ValueError('padding must be a positive integer multiplier')
        if window not in (None, 'hann', 'hamming'):
            raise ValueError('window must be hann, hamming or None')
        axes = []
        phase = 1.
        x = self.echo.copy()
        for k, t in enumerate(self.delays_us):
            if len(t) < (3 if window else 2):
                raise ValueError('insufficient samples for the requested window')
            dt = t[1]-t[0]
            if dt <= 0. or not np.allclose(np.diff(t), dt, rtol=1.e-10, atol=1.e-13*dt):
                raise ValueError('FFT requires a uniformly increasing delay grid')
            if check_alias and 2*self.bandwidth_mhz*dt >= 1.:
                raise ValueError('Nyquist frequency too low for all intraband transitions')
            f = np.fft.fftshift(np.fft.fftfreq(len(t)*padding, d=dt))
            axes.append(f)
            shape = [1]*x.ndim
            shape[k] = -1
            if remove_mean:
                x -= x.mean(axis=k, keepdims=True)
            win = {None: np.ones, 'hann': np.hanning, 'hamming': np.hamming}
            w = win[window](len(t))
            x *= (w/w.sum()).reshape(shape)
            phase = phase*np.exp(2j*np.pi*f*t[0]).reshape(shape)
        size = tuple(map(len, axes))
        y = np.fft.ifftn(x, s=size, axes=tuple(range(x.ndim)), norm='forward')
        return Spectrum(tuple(axes), np.fft.fftshift(y)*phase)


def _times(values):
    t = np.atleast_1d(aniso._real_grid(values))
    if t.ndim != 1 or np.any(t < 0.):
        raise ValueError('supply a nonnegative delay vector in microseconds')
    return t


def _pulse_train(s, phases, angles, widths, calibration_mhz_t):
    if not isinstance(s, Spectrometer):
        raise TypeError('supply an aniso_endor.Spectrometer')
    phases = aniso._real_grid(phases)
    if phases.shape != (len(angles),):
        raise ValueError('supply one microwave phase in radians per pulse')
    v = s._scale if calibration_mhz_t is None else _scalar(
        calibration_mhz_t, 'microwave calibration', positive=True)
    pulses = [s._pulse(angle*s._scale/v, dt, phi)
              for angle, dt, phi in zip(angles, widths, phases, strict=True)]
    # Coefficients for a sum of elementwise products with rho, no
    # conjugation. Propagate the observable backwards from detection.
    read = np.zeros_like(pulses[0])
    read[:s.band_size, s.band_size:] = s.mw_interband_mhz_t.T/v
    rho = _act(pulses[0], s._initial)*(s._order == 1)
    delta = s._rot[:, None]-s._rot
    span = np.ptp(s.energies_mhz.reshape(2, s.band_size), axis=1)
    return pulses, rho, read, delta, span


def _back(u, coefficients):
    return u.T @ coefficients @ u.conj()


def _batch(n):
    return max(1, 131072//(n*n))


def hahn(s, tau_us, *, pi_us=0., phases=(0., 0.), calibration_mhz_t=None):
    """Two pulses, pi/2 -- tau -- pi -- tau, with echo orders +1,-1."""
    t = _times(tau_us)
    width = _scalar(pi_us, 'pi duration', nonnegative=True)
    pulses, rho, read, delta, span = _pulse_train(
        s, phases, (np.pi/2, np.pi), (width/2, width), calibration_mhz_t)
    v = pulses[1]
    n = s.band_size
    # Retain only the (+1 -> -1) transfer. The microwave carrier
    # cancels between free intervals, including for finite pulses.
    source, receive = rho[n:, :n], read[:n, n:]
    left, right = v[:n, n:], v[n:, :n].conj().T
    ref = np.sum(receive*(left @ source @ right))
    echo = np.empty(len(t), complex)
    for j in range(0, len(t), _batch(n)):
        sl = slice(j, j+_batch(n))
        phase = np.exp(-2j*np.pi*t[sl, None, None]*delta[n:, :n])
        final = left @ (source*phase) @ right
        echo[sl] = np.einsum('ij,kji,kij->k', receive, phase.conj(), final)
    return Trace((t,), echo, complex(ref), float(span.sum()))


def _nuclear(s, tau_us, pi2_us, mix_us, phases, calibration):
    tau = _scalar(tau_us, 'echo delay', nonnegative=True)
    half = _scalar(pi2_us, 'pi/2 duration', nonnegative=True)
    angles = [np.pi/2]*3
    widths = [half]*3
    if mix_us is not None:
        angles.insert(2, np.pi)
        widths.insert(2, mix_us)
    p, rho, read, delta, span = _pulse_train(s, phases, angles, widths, calibration)
    mask = s._order == 0

    def prepare(phase):
        # The leading pulse pair creates intraband nuclear coherences.
        before = _act(p[1], rho*phase)*mask
        after = _back(p[-1], read*phase)*mask
        return before, after

    first, last = prepare(1.)
    ref = np.sum(last*(first if mix_us is None else _act(p[2], first)))
    first, last = prepare(np.exp(-2j*np.pi*tau*delta))
    return p[2], first, last, delta, mask, complex(ref), float(span.max())


def stimulated(s, t_us, *, tau_us, pi2_us=0., phases=(0., 0., 0.), calibration_mhz_t=None):
    """Three pi/2 pulses, separated by tau and t, with orders +1,0,-1."""
    t = _times(t_us)
    _, first, last, delta, mask, ref, span = _nuclear(
        s, tau_us, pi2_us, None, phases, calibration_mhz_t)
    amplitude = first[mask]*last[mask]
    echo = np.empty(len(t), complex)
    for i in range(0, len(t), _batch(len(mask))):
        sl = slice(i, i+_batch(len(mask)))
        echo[sl] = np.exp(-2j*np.pi*t[sl, None]*delta[mask]) @ amplitude
    return Trace((t,), echo, ref, span)


def hyscore(s, t1_us, t2_us, *, tau_us, pi2_us=0., mix_us=None,
            phases=(0., 0., 0., 0.), calibration_mhz_t=None):
    """pi/2 -- tau -- pi/2 -- t1 -- pi -- t2 -- pi/2 -- tau.

    Select orders +1,0,0,-1. mix_us defaults to twice pi2_us.
    The first and second delay axes are independent.
    """
    a, b = _times(t1_us), _times(t2_us)
    if mix_us is None:
        mix_us = 2*_scalar(pi2_us, 'pi/2 duration', nonnegative=True)
    u, first, last, delta, mask, ref, span = _nuclear(
        s, tau_us, pi2_us, mix_us, phases, calibration_mhz_t)
    # Split at the mixing pulse and contract the two sides. There is
    # no density matrix per (t1,t2) point or rank-four propagator.
    step = _batch(len(mask))
    echo = np.empty((len(a), len(b)), complex)
    for i in range(0, len(a), step):
        rows = slice(i, i+step)
        x = first*np.exp(-2j*np.pi*a[rows, None, None]*delta)
        y = _act(u, x)[:, mask]
        for j in range(0, len(b), step):
            cols = slice(j, j+step)
            z = last[mask]*np.exp(-2j*np.pi*b[cols, None]*delta[mask])
            echo[rows, cols] = y @ z.T
    return Trace((a, b), echo, ref, span)


def powder(system, field_t, microwave_mhz, temperature, experiment, *, order=11, azimuths=4,
           calibration_mhz_t=MUB_MHZ_T, **options):
    """Orientational average of the complex transverse echo at fixed pulse power.

    experiment is hahn, stimulated or hyscore. Pass its delays and pulse
    arguments as keywords. The default pulse calibration is g=2.
    """
    if experiment not in (hahn, stimulated, hyscore):
        raise ValueError('choose hahn, stimulated or hyscore')
    if (not isinstance(azimuths, (int, np.integer)) or isinstance(azimuths, bool)
            or azimuths < 1):
        raise ValueError('azimuths must be a positive integer')
    field = _scalar(field_t, 'field magnitude', positive=True)
    v = _scalar(calibration_mhz_t, 'microwave calibration', positive=True)
    directions, weights = aniso._sphere(order)
    angles = np.arange(azimuths)*(np.pi/azimuths)
    echo = 0.j
    ref = 0.j
    span = 0.
    for n, weight in zip(directions, weights, strict=True):
        x = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        x /= np.linalg.norm(x)
        y = np.cross(n, x)
        for angle in angles:
            pol = np.cos(angle)*x+np.sin(angle)*y
            s = Spectrometer(system, field*n, microwave_mhz, temperature, microwave_axis=pol)
            trace = experiment(s, calibration_mhz_t=v, **options)
            echo += (weight/azimuths)*trace.echo
            ref += (weight/azimuths)*trace.reference
            span = max(span, trace.bandwidth_mhz)
    return Trace(trace.delays_us, echo, complex(ref), span)
