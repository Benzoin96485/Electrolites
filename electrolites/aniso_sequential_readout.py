"""Sequential optical AC sensing with a running signal and a reset sensor.

Frequencies are MHz for the applied tone, Hz for the acquired spectrum.
Durations are µs. See docs/M3_ANISO_SEQUENTIAL_READOUT.md for calibration.
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .aniso_dd_sensing import Magnetometer, Train
from .aniso_endor import _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import _integer


def _advance(frequency_mhz, repeat_us):
    # Treat decimal clock settings as entered. Avoid inventing a tiny drift
    # at exact commensurability, especially for long acquisitions.
    f = _scalar(frequency_mhz, 'signal frequency', nonnegative=True)
    dt = _scalar(repeat_us, 'repetition time', positive=True)
    cycles = Fraction(str(f))*Fraction(str(dt))
    return (cycles+Fraction(1, 2)) % 1-Fraction(1, 2)


def alias_hz(frequency_mhz, repeat_us):
    """Signed beat in [-sample_rate/2, sample_rate/2)."""
    return float(_advance(frequency_mhz, repeat_us))*1.e6/float(repeat_us)


def _phases(frequency_mhz, repeat_us, shots, phase_rad):
    advance = _advance(frequency_mhz, repeat_us)
    start = _scalar(phase_rad, 'initial phase') % (2*np.pi)
    den = advance.denominator
    num = advance.numerator
    n = min(den, _integer(shots, 'shots'))
    if abs(num)*n < 2**63 and den < 2**63:
        cycles = (np.arange(n, dtype=np.int64)*num % den)/den
    else:
        cycles = np.remainder(np.arange(n, dtype=np.longdouble)*float(advance), 1.)
    return np.asarray((start+2*np.pi*cycles) % (2*np.pi), float)


@dataclass(frozen=True)
class Spectrum:
    """Rectangular, unpadded single-sided RMS amplitudes, including DC."""
    frequency_hz: np.ndarray
    amplitude: np.ndarray
    resolution_hz: float
    shots: int

    def sensitivity(self, rms_t, tone_bin, noise_bins):
        """Measured RMS noise / RMS calibration line, converted to T/√Hz.

        Use a bin-centred line and supply a boolean mask of interior noise
        bins excluding the calibration line, harmonics and known artefacts.
        """
        ref = _scalar(rms_t, 'calibration field', positive=True)
        k = _integer(tone_bin, 'calibration bin')
        mask = np.asarray(noise_bins)
        stop = (self.shots+1)//2
        if k >= stop or self.amplitude[k] <= 0.:
            raise ValueError('supply a nonzero interior calibration line')
        if (mask.dtype.kind != 'b' or mask.shape != self.amplitude.shape or not mask.any()
                or mask[k] or mask[0] or mask[stop:].any()):
            raise ValueError('select interior noise bins excluding the reference')
        rms = np.mean(self.amplitude[mask]**2)**.5
        return ref*rms/self.amplitude[k]/np.sqrt(self.resolution_hz)


def spectrum(signal, repeat_us):
    """Unwindowed real samples. Sum of squared amplitudes equals mean square."""
    values = _real(signal, 'record')
    if values.ndim != 1 or len(values) < 2:
        raise ValueError('expected at least two real samples')
    dt = _scalar(repeat_us, 'repetition time', positive=True)*1.e-6
    n = len(values)
    amp = abs(np.fft.rfft(values))/n
    amp[1:(n+1)//2] *= np.sqrt(2.)
    return Spectrum(np.fft.rfftfreq(n, dt), amp, 1./(n*dt), n)


@dataclass(frozen=True)
class Record:
    """One analyzer, one gate per shot, with independent optical resets."""
    repeat_us: float
    alias_hz: float
    phases_rad: np.ndarray
    photons: np.ndarray
    omitted_ratio: float

    def counts(self, scale, *, background=0., seed=None):
        """Independent Poisson counts with collection × emitter multiplicity."""
        mu = _scalar(scale, 'effective collection', nonnegative=True)*self.photons
        mu += _scalar(background, 'background', nonnegative=True)
        return np.random.default_rng(seed).poisson(mu)

    def spectrum(self):
        return spectrum(self.photons, self.repeat_us)


class SequentialReadout:
    """Fixed clock and spin sequence with independent initialization each shot.

    overhead_us reserves time for the optical gate, repolarization and
    switching, in addition to both pi/2 pulses and the sensing train.
    Supply a realistic budget for the chosen optical protocol.
    """
    def __init__(self, sensor: Magnetometer, train: Train, gap_us, repeat_us, *,
                 overhead_us, readout='Y'):
        self.sensor = sensor
        self.train = train
        self.gap = _scalar(gap_us, 'free gap', nonnegative=True)
        self.repeat_us = _scalar(repeat_us, 'repetition time', positive=True)
        self.overhead_us = _scalar(overhead_us, 'optical overhead', positive=True)
        if self.overhead_us < sensor.minimum_overhead_us:
            raise ValueError('overhead must include the optical gate and dark wait')
        duration = len(train.axes)*(self.gap+train.width_us)
        if duration+sensor.pi+self.overhead_us > self.repeat_us*(1.+1.e-14):
            raise ValueError('pulses and optical overhead exceed repetition time')
        if readout not in ('X', 'Y'):
            raise ValueError('select X or Y readout')
        self.readout = readout

    def ideal(self, frequency_mhz, peak_t, shots, slope_mhz_t, *, phase_rad=0.):
        """Signed switching-function result with no optical scale or offset."""
        phases = _phases(frequency_mhz, self.repeat_us, shots, phase_rad)
        b = _scalar(peak_t, 'peak field', nonnegative=True)
        angle = self.train.phase(self.gap, frequency_mhz, b, phases, slope_mhz_t)
        return np.resize(self.train.ideal(angle, readout=self.readout), shots)

    def run(self, frequency_mhz, peak_t, shots, *, phase_rad=0., during_pulses=True,
            steps_per_cycle=32, splits_per_pi=16, dephasing_per_us=0.,
            backend='cpu', batch_size=256):
        """Compute single-gate fluorescence. Reuse only exact phase repeats.

        The tone advances through all dead time. Phase zero refers to the
        end of the first X preparation. The microwave source is retriggered
        with the same initial phase each shot.
        """
        phases = _phases(frequency_mhz, self.repeat_us, shots, phase_rad)
        b = _scalar(peak_t, 'peak field', nonnegative=True)
        signal = np.empty(len(phases))
        omitted = 0.
        size = _integer(batch_size, 'batch size')
        for start in range(0, len(phases), size):
            sl = slice(start, start+size)
            out = self.sensor.run(
                self.train, self.gap, frequency_mhz, b, phases[sl], readout=self.readout,
                three_half=False, during_pulses=during_pulses, steps_per_cycle=steps_per_cycle,
                splits_per_pi=splits_per_pi, dephasing_per_us=dephasing_per_us,
                backend=backend, batch_size=size)
            signal[sl] = out.photons
            omitted = max(omitted, np.max(out.omitted_ratio))
        beat = alias_hz(frequency_mhz, self.repeat_us)
        return Record(self.repeat_us, beat, np.resize(phases, shots),
                      np.resize(np.maximum(signal, 0.), shots), float(omitted))
