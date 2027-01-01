"""Finite-width dynamical decoupling for phase-synchronous AC sensing.

This module provides a switching-function model and a laboratory-frame
microwave calculation with a secular AC field and optical readout. See
docs/M3_ANISO_DD_SENSING.md for signs, approximations and calibration.
"""
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

from ._population import host
from .aniso_endor import _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import _integer
from .aniso_pulsed_odmr import PulsedODMR, _Carrier
from .aniso_zeem import _blocks
from .aniso_zulf import _adjoint, _axis


def _grid(value, name, *, signed=False):
    a = np.atleast_1d(_real(value, name))
    if a.ndim != 1 or (not signed and np.any(a < 0.)):
        raise ValueError(f'invalid {name} scan')
    return a


def _timing(gap_us, frequency_mhz):
    return np.broadcast_arrays(_grid(gap_us, 'free gap'), _grid(frequency_mhz, 'AC frequency'))


@dataclass(frozen=True)
class Train:
    """X/Y refocusing word and common pulse width, in microseconds.

    The gap excludes each pulse. There are half gaps at the ends.
    Both outer pi/2 analysis pulses are excluded from the sensing time.
    """
    axes: str
    width_us: float

    def __post_init__(self):
        if not isinstance(self.axes, str) or not self.axes or set(self.axes)-set('XY'):
            raise ValueError('supply a nonempty word of X and Y axes')
        _scalar(self.width_us, 'refocusing duration', nonnegative=True)

    @classmethod
    def cpmg(cls, count, width_us=0.):
        """CPMG with an initial X pi/2. Count one gives a Hahn echo."""
        return cls('Y'*_integer(count, 'refocusing count'), width_us)

    @classmethod
    def xy8(cls, blocks, width_us=0.):
        return cls('XYXYYXYX'*_integer(blocks, 'XY8 blocks'), width_us)

    def response(self, gap_us, frequency_mhz):
        """Integral in µs of the signed switching function times exp(-2πi f t).

        The sensor is blind during each refocusing pulse. This form stays
        regular at zero frequency and exact resonance for odd or even N.
        """
        gap, freq = _timing(gap_us, frequency_mhz)
        n = len(self.axes)
        period = gap+self.width_us
        if np.max(n*period*freq) > 1.e9:
            raise ValueError('too many AC cycles for reliable phase')
        # First and last half intervals plus n-1 full intervals centered at jT.
        half = .5*gap*np.sinc(.5*freq*gap)
        c = -2j*np.pi*freq
        result = half*(np.exp(c*.25*gap)+(-1)**n*np.exp(c*(n*period-.25*gap)))
        full = gap*np.sinc(freq*gap)
        # Geometric sum in a one-cycle interval, including the exact
        # commensurate limit through normalized sinc functions.
        q = .5-freq*period
        q -= np.rint(q)
        result += full*(n-1)*np.exp(1j*np.pi*n*q)*np.sinc((n-1)*q)/np.sinc(q)
        return np.where(freq == 0., 0., result)

    def phase(self, gap_us, frequency_mhz, peak_t, phase_rad, slope_mhz_t):
        """Accumulated angle for a longitudinal cosine at the given phase."""
        b = _grid(peak_t, 'AC field')
        phase = _grid(phase_rad, 'AC phase', signed=True)
        slope = _scalar(slope_mhz_t, 'frequency slope')
        return 2*np.pi*slope*b*(self.response(gap_us, frequency_mhz)*np.exp(-1j*phase)).real

    def ideal(self, angle_rad, *, readout='Y'):
        """Normalized signed signal for an ideal pair of analysis pulses."""
        phase = _grid(angle_rad, 'accumulated phase', signed=True)
        if readout not in ('X', 'Y'):
            raise ValueError('select X or Y readout')
        sign = (-1)**(self.axes.count(readout)+1)
        return sign*(np.cos(phase) if readout == 'X' else np.sin(phase))


@dataclass(frozen=True)
class Signal:
    """Gated photons for both analysis pulses and the common pre-readout state.

    The density is in the input ground-state basis. Sensing time is elapsed
    time from the end of preparation to the start of the analysis pulses.
    """
    photons: np.ndarray
    opposite: np.ndarray
    before_readout: np.ndarray
    sensing_us: np.ndarray
    omitted_ratio: np.ndarray

    @property
    def contrast(self):
        total = self.photons+self.opposite
        if np.any(total <= 1.e-12):
            raise ArithmeticError('insufficient photons for phase cycling')
        return (self.photons-self.opposite)/total


def _secular(h, coupling):
    """Simultaneous basis for H and the AC projection onto its eigenspaces."""
    e, v = np.linalg.eigh(np.asarray(h, dtype=complex))
    tol = 32*np.finfo(float).eps*max(1., max(abs(e)))
    slopes = np.empty_like(e)
    blocks = list(_blocks(e, tol))
    for block in blocks:
        sub = v[:, block]
        slopes[block], rotate = np.linalg.eigh(_adjoint(sub) @ coupling @ sub)
        v[:, block] = sub @ rotate
        e[block] = e[block].mean()
    # Off-block norms keep the diagnostic invariant even if the secular
    # field itself leaves some slopes degenerate.
    matrix = _adjoint(v) @ coupling @ v
    discarded = np.zeros(matrix.shape)
    for j, right in enumerate(blocks):
        for left in blocks[:j]:
            discarded[left.start, right.start] = np.linalg.norm(matrix[left, right], 2)
    return e, slopes, v, discarded


def _angle(axis):
    if axis not in ('X', 'Y'):
        raise ValueError('select X or Y')
    # The bright state is the lower level of the calibrated transition.
    # A negative laboratory phase gives a positive Pauli-Y rotation.
    return 0. if axis == 'X' else -.25


def _chronological(u):
    """Multiply the first index in chronological order by binary reduction."""
    while len(u) > 1:
        pairs = u[1::2] @ u[:len(u)-1:2]
        if len(u) % 2:
            pairs[-1] = u[-1] @ pairs[-1]
        u = pairs
    return u[0]


class Magnetometer:
    """Keep all ground triplet and nuclear states through a microwave train.

    The probe AC field is secular in the static eigenbasis. By default it
    acts through electronic Zeeman slopes along ac_axis. ac_operator_mhz_t
    can replace that derivative by a full Hermitian ground-state operator.
    Carrier, pulse strength and pi duration are independent controls.
    """
    def __init__(self, study: PulsedODMR, carrier_mhz, microwave_t, pi_us, *,
                 polarization=(1., 0., 0.), ac_axis=(0., 0., 1.), ac_operator_mhz_t=None):
        self.minimum_overhead_us = study.minimum_overhead_us
        self.carrier = _scalar(carrier_mhz, 'carrier', positive=True)
        self.pi = _scalar(pi_us, 'pi duration', positive=True)
        b1 = _scalar(microwave_t, 'microwave peak', nonnegative=True)
        coupling = np.einsum('i,ijk->jk', _axis(ac_axis), study._drive)
        if ac_operator_mhz_t is not None:
            a = np.asarray(ac_operator_mhz_t)
            if (a.shape != coupling.shape or a.dtype.kind not in 'ifcu' or not np.isfinite(a).all()
                    or np.max(abs(a-_adjoint(a))) > 1.e-10):
                raise ValueError('expected a Hermitian AC operator in MHz/T')
            coupling = .5*(a+_adjoint(a))
        e, slopes, v, omitted = _secular(study.h_mhz, coupling)
        self.energies_mhz = e
        self.slopes_mhz_t = slopes
        self._omitted = omitted
        self._v = v
        mw = b1*np.einsum('i,ijk->jk', _axis(polarization), study._drive)
        self._drive = _adjoint(v) @ mw @ v
        self._initial = _adjoint(v) @ study.initial @ v
        self._gate = _adjoint(v) @ study.gate @ v

    def _ratio(self, freq, amp):
        # A perturbative warning indicator, not a long-time error bound.
        result = np.zeros_like(freq)
        e = self.energies_mhz
        cutoff = 64*len(e)*np.finfo(float).eps*max(1., self._omitted.max(),
                                                 np.max(abs(self.slopes_mhz_t)))
        for i, j in zip(*np.nonzero(np.triu(self._omitted, 1) > cutoff), strict=True):
            detuning = abs(e[j]-e[i]-freq)
            if np.any((detuning < 1.e-10) & (amp > 0.)):
                raise ValueError('resonant AC transitions violate the secular approximation')
            result = np.maximum(result, self._omitted[i, j]*amp/np.where(amp > 0., detuning, 1.))
        return result

    def run(self, train: Train, gap_us, frequency_mhz, peak_t, phase_rad=0., *,
            preparation='X', readout='Y', three_half=True, during_pulses=True,
            steps_per_cycle=32, splits_per_pi=16, dephasing_per_us=0.,
            backend='cpu', batch_size=256):
        """Scan gap, tone frequency, amplitude and phase by broadcasting.

        The tone begins just after preparation and ends before readout.
        The microwave clock runs continuously. Set during_pulses=False to
        suppress the tone during each refocusing pulse, keeping its clock.
        The second analyzer uses a 3pi/2 pulse, or a phase-reversed pi/2
        when three_half=False. Optional dephasing acts only in free gaps.
        """
        if train.width_us <= 0.:
            raise ValueError('laboratory propagation needs a finite pulse width')
        prep, read = _angle(preparation), _angle(readout)
        gap, freq, amp, phase = np.broadcast_arrays(
            *_timing(gap_us, frequency_mhz), _grid(peak_t, 'AC field'),
            _grid(phase_rad, 'AC phase', signed=True))
        steps = _integer(steps_per_cycle, 'carrier steps', 4)
        splits = _integer(splits_per_pi, 'AC splits')
        decay = _scalar(dephasing_per_us, 'dephasing', nonnegative=True)
        if backend == 'gpu':
            import cupy as xp
            import cupyx
            guard = cupyx.errstate(linalg='raise')
        elif backend == 'cpu':
            xp = np
            guard = nullcontext()
        else:
            raise ValueError('choose cpu or gpu backend')
        width = train.width_us
        duration = len(train.axes)*(gap+width)
        if (np.max((duration+2*self.pi)*self.carrier) > 1.e9 or np.max(duration*freq) > 1.e9):
            raise ValueError('too many cycles for reliable phase')
        omitted = self._ratio(freq, amp)
        d = len(self.energies_mhz)
        ns = max(1, round(splits*width/self.pi)) if during_pulses and np.any(amp) else 1
        if ns*d*d > 2**19:
            raise ValueError('pulse splitting too large for dense propagation')
        chunk = min(_integer(batch_size, 'batch size'), max(1, 2**17//(ns*d*d)))
        clock = _Carrier(np.diag(self.energies_mhz), self._drive, self.carrier, steps)
        counts = np.empty((2, len(gap)))
        before = np.empty((len(gap), d, d), complex)
        with guard:
            e = xp.asarray(self.energies_mhz)
            different = e[:, None] != e
            slopes = xp.asarray(self.slopes_mhz_t)
            gate = xp.asarray(self._gate)
            start = clock.pulse(np.array([prep]), np.array([.5*self.pi*self.carrier]), xp)
            initial = start @ xp.asarray(self._initial) @ _adjoint(start)

            for i in range(0, len(gap), chunk):
                sl = slice(i, i+chunk)
                fr, strength, phi = (xp.asarray(x[sl]) for x in (freq, amp, phase))

                def tone(begin, length):
                    # Phase integral of the secular field, analytic even for DC.
                    mid = xp.asarray(begin)+.5*length
                    area = strength*length*xp.sinc(fr*length)*xp.cos(2*np.pi*fr*mid+phi)
                    return xp.exp(-2j*np.pi*area[..., None]*slopes)

                def microwave(begin, length, angle):
                    cycles = self.carrier*(begin+.5*self.pi)+angle
                    u = clock.pulse(cycles.ravel(), np.full(cycles.size, length*self.carrier), xp)
                    return u.reshape(*cycles.shape, d, d)

                rho = initial
                elapsed = np.zeros_like(gap[sl])
                for j in range(len(train.axes)+1):
                    dt = gap[sl]*(.5 if j in (0, len(train.axes)) else 1.)
                    t = xp.asarray(dt)
                    u = tone(elapsed, t)*xp.exp(-2j*np.pi*t[:, None]*e)
                    rho = u[:, :, None]*rho*u.conj()[:, None, :]
                    if decay:
                        rho *= xp.exp(-decay*t[:, None, None]*different)
                    elapsed += dt
                    if j == len(train.axes):
                        break
                    step = width/ns
                    pos = elapsed[None]+np.arange(ns)[:, None]*step
                    u = microwave(pos, step, _angle(train.axes[j]))
                    if during_pulses:
                        first = tone(pos, .5*step)
                        last = tone(pos+.5*step, .5*step)
                        u = last[..., :, None]*u*first[..., None, :]
                    u = _chronological(u)
                    rho = u @ rho @ _adjoint(u)
                    elapsed += width
                before[sl] = host(xp.asarray(self._v) @ rho @ xp.asarray(_adjoint(self._v)))
                other = (1.5*self.pi, read) if three_half else (.5*self.pi, read+.5)
                for k, (length, angle) in enumerate(((.5*self.pi, read), other)):
                    u = microwave(elapsed, length, angle)
                    final = u @ rho @ _adjoint(u)
                    counts[k, sl] = host(xp.trace(gate @ final, axis1=1, axis2=2)).real
        tr = np.trace(before, axis1=1, axis2=2)
        if (not np.isfinite(counts).all() or np.min(counts) < -1.e-9
                or not np.all(abs(tr-1.) < 1.e-7)):
            raise ArithmeticError('unphysical propagation, check durations and resolution')
        return Signal(*counts, before, duration, omitted)
