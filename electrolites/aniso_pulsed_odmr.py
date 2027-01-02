"""Finite laboratory-frame microwave sequences and gated triplet fluorescence.

See docs/M3_ANISO_PULSED_ODMR.md for the carrier phase, optical preparation
and free-evolution assumptions.
"""
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from ._population import host
from .aniso_endor import _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import _integer
from .aniso_odmr import ODMR
from .aniso_zeem import _blocks
from .aniso_zulf import _axis, _adjoint


@dataclass(frozen=True)
class Pulse:
    """Real peak field times cos(2 pi f t + phase) using one common clock."""
    duration_us: object
    peak_t: float
    phase_rad: float = 0.
    polarization: object = (1., 0., 0.)


@dataclass(frozen=True)
class Signal:
    """Expected photon count in the gate, before collection losses."""
    photons: np.ndarray
    reference: float
    duration_us: np.ndarray

    @property
    def contrast(self):
        return 1.-self.photons/self.reference


def _step(h, drive, comm, rate, u, du, xp):
    """Fourth-order two-node Magnus step. u and du are in carrier cycles."""
    dt = du/rate
    phase = 2*np.pi*(u+.5*du)
    half = np.pi*du/np.sqrt(3.)
    left, right = xp.cos(phase-half), xp.cos(phase+half)
    avg = .5*(left+right)
    factor = (np.sqrt(3.)*2j*np.pi/12)*dt*(right-left)
    effective = h+avg[..., None, None]*drive+factor[..., None, None]*comm
    e, v = xp.linalg.eigh(effective)
    p = xp.exp(-2j*np.pi*dt[..., None]*e)
    return (v*p[..., None, :]) @ _adjoint(v)


class _Carrier:
    """One period plus fractional endpoints at arbitrary drive phases."""

    def __init__(self, h, drive, rate, steps):
        self.steps = steps
        self.rate = rate
        self.h = h
        self.drive = drive
        self.comm = h @ drive-drive @ h
        self.path = np.empty((steps+1, len(h), len(h)), complex)
        self.path[0] = np.eye(len(h))
        factors = _step(h, drive, self.comm, rate, np.arange(steps)/steps,
                        np.full(steps, 1./steps), np)
        for i, matrix in enumerate(factors):
            self.path[i+1] = matrix @ self.path[i]

    def _part(self, phases, xp):
        j = np.floor(phases*self.steps).astype(int)
        start = xp.asarray(j/self.steps)
        end = xp.asarray(phases)
        delta = _step(xp.asarray(self.h), xp.asarray(self.drive), xp.asarray(self.comm),
                      self.rate, start, end-start, xp)
        return delta @ xp.asarray(self.path[j])

    def pulse(self, start, duration, xp):
        start = start % 1.
        end = start+duration
        cycles = np.floor(end).astype(np.int64)
        u = self._part(start, xp)
        # Exponentiate the one-cycle propagator with a shared table of squares.
        power = xp.asarray(self.path[-1])
        result = _adjoint(u)
        while cycles.max():
            result = xp.where(xp.asarray(cycles % 2)[:, None, None], power @ result, result)
            cycles //= 2
            if cycles.max():
                power = power @ power
        return self._part(end % 1., xp) @ result


def _gate(model, rate, gate_us):
    gate = _real(gate_us, 'gate')
    if gate.shape != (2,) or not 0. <= gate[0] < gate[1]:
        raise ValueError('supply a rising nonnegative gate interval in microseconds')
    # Integrate the emission observable by appending a single count variable.
    liouvillian = model._dark+rate*model._pump
    m = np.zeros((len(liouvillian)+1, len(liouvillian)+1), complex)
    m[:-1, :-1] = liouvillian
    m[-1, :-1] = model._light
    row = expm(m*(gate[1]-gate[0]))[-1, :-1]
    if gate[0] > 0.:
        row = row @ expm(liouvillian*gate[0])
    d = model._dims[0]
    op = row[:d*d].reshape(d, d).T
    if np.max(abs(op-_adjoint(op))) > 1.e-8 or np.linalg.eigvalsh(op).min() < -1.e-8:
        raise ArithmeticError('ill-conditioned optical gate')
    return .5*(op+_adjoint(op))


def _prepared(model, rate, wait):
    s = model.steady(rate)
    vec = np.concatenate([v.ravel() for v in (s.ground, s.excited, s.shelf)])
    g = model._state(expm(model._dark*wait) @ vec).ground
    p = np.trace(g).real
    if p <= 1.e-10:
        raise ArithmeticError('too little prepared ground population')
    return g/p, float(p)


def _time(t):
    a = np.atleast_1d(_real(t, 'duration'))
    if a.ndim != 1 or np.min(a) < 0.:
        raise ValueError('supply scalar or vector nonnegative durations')
    return a


class PulsedODMR:
    """Initialize with steady light and condition on the ground manifold.

    Turn off light for wait_us after optical preparation. All optical rates,
    including any nuclear reset, apply during preparation, wait and readout.
    During the microwave sequence use isolated ground-state spins, with
    optional pure dephasing between distinct energies during free delays.
    After the final pulse immediately turn light back on for gated readout.
    """

    def __init__(self, model: ODMR, pump_per_us, gate_us, *, wait_us=10.,
                 readout_per_us=None, initial=None):
        pump = _scalar(pump_per_us, 'pump', positive=True)
        wait = _scalar(wait_us, 'dark wait', nonnegative=True)
        readout = pump if readout_per_us is None else _scalar(readout_per_us, 'readout', positive=True)
        self.h_mhz = model._ground_mhz.copy()
        self._drive = model._drive
        self.gate = _gate(model, readout, gate_us)
        # A repeated experiment needs at least the complete readout gate
        # and, for the default preparation, the requested dark interval.
        self.minimum_overhead_us = float(gate_us[1])+(wait if initial is None else 0.)
        if initial is None:
            self.initial, self.ground_probability = _prepared(model, pump, wait)
        else:
            a = np.asarray(initial)
            if (a.shape != self.h_mhz.shape or a.dtype.kind not in 'ifcu'
                    or not np.isfinite(a).all() or abs(a.trace()-1.) > 1.e-9
                    or np.max(abs(a-_adjoint(a))) > 1.e-9 or np.linalg.eigvalsh(a).min() < -1.e-9):
                raise ValueError('expected a positive Hermitian initial ground state of trace one')
            self.initial = .5*(a+_adjoint(a))
            self.ground_probability = 1.
        self.reference = float(np.trace(self.gate @ self.initial).real)
        if self.reference <= 1.e-12:
            raise ArithmeticError('insufficient reference photons for contrast')

    def run(self, frequency_mhz, pulses, delays_us=(), *, steps_per_cycle=32,
            dephasing_per_us=0., backend='cpu', batch_size=256):
        """Apply pulses with a delay between each adjacent pair, all times in µs.

        Scalar durations broadcast over a common scan vector. Every pulse
        phase is relative to a continuously running carrier. Compare two
        resolutions to check convergence, especially for long/strong pulses.
        """
        f = _scalar(frequency_mhz, 'carrier', positive=True)
        steps = _integer(steps_per_cycle, 'steps_per_cycle', 4)
        rate = _scalar(dephasing_per_us, 'free dephasing', nonnegative=True)
        chunk = min(_integer(batch_size, 'batch size'), max(1, 2**17//len(self.h_mhz)**2))
        pulses, delays = tuple(pulses), tuple(delays_us)
        if not pulses or len(delays) != len(pulses)-1:
            raise ValueError('supply a pulse train with a delay between each pair')
        times = np.broadcast_arrays(*[_time(x.duration_us) for x in pulses],
                                    *[_time(t) for t in delays])
        total = np.sum(times, axis=0)
        if np.max(total)*f > 1.e9:
            raise ValueError('too many carrier cycles for reliable phase or propagation')
        if backend == 'gpu':
            import cupy as xp
            import cupyx
            guard = cupyx.errstate(linalg='raise')
        elif backend == 'cpu':
            xp = np
            guard = nullcontext()
        else:
            raise ValueError('choose cpu or gpu backend')
        cache = {}
        train = []
        for p in pulses:
            a = _scalar(p.peak_t, 'peak field', nonnegative=True)*_axis(p.polarization)
            phase = _scalar(p.phase_rad, 'phase')/(2*np.pi)
            if tuple(a) not in cache:
                b = np.einsum('i,ijk->jk', a, self._drive)
                cache[tuple(a)] = _Carrier(self.h_mhz, b, f, steps)
            train.append((cache[tuple(a)], phase))
        e, v = np.linalg.eigh(self.h_mhz)
        tol = 32*np.finfo(float).eps*max(1., max(abs(e)))
        decay = np.full((len(e), len(e)), rate)
        for block in _blocks(e, tol):
            decay[block, block] = 0.
        generator = xp.asarray(-2j*np.pi*(e[:, None]-e)-decay)
        vec = xp.asarray(v)
        gate = xp.asarray(self.gate)
        counts = np.empty_like(total)
        with guard:
            for j in range(0, len(total), chunk):
                sl = slice(j, j+chunk)
                rho = xp.asarray(self.initial)
                start = np.zeros_like(total[sl])
                for k, (carrier, phase) in enumerate(train):
                    width = times[k][sl]
                    u = carrier.pulse(f*start+phase, f*width, xp)
                    rho = u @ rho @ _adjoint(u)
                    start += width
                    if k < len(delays):
                        delay = times[len(train)+k][sl]
                        factor = xp.exp(xp.asarray(delay)[:, None, None]*generator)
                        rho = vec @ (factor*(_adjoint(vec) @ rho @ vec)) @ _adjoint(vec)
                        start += delay
                traces = host(xp.trace(rho, axis1=1, axis2=2))
                if not np.all(np.abs(traces-1.) < 1.e-7):
                    raise ArithmeticError('loss of normalization, check microwave duration')
                counts[sl] = host(xp.trace(gate @ rho, axis1=1, axis2=2)).real
        if not np.isfinite(counts).all() or np.min(counts) < -1.e-9:
            raise ArithmeticError('unphysical gated readout')
        return Signal(counts, self.reference, total)
