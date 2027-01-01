"""Nuclear free induction detected by a second optical pulse.

Triplet and shelving states all evolve through the dark time. See
docs/M3_ANISO_OPTICAL_FID.md for conventions, assumptions and validation.
"""
from contextlib import nullcontext
from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.linalg import expm

from ._population import host
from .aniso_endor import _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import _integer
from .aniso_optical_polarization import Polarizer, Pumped, _field


def _uniform(t):
    if len(t) < 2 or t[-1] <= t[0]:
        return False
    return np.max(abs(t-np.linspace(t[0], t[-1], len(t)))) <= 8*np.spacing(t[-1])


@dataclass(frozen=True)
class FID:
    """Counts per shot before collection losses, indexed by field, then delay.

    The prepared state is evaluated after the fixed dark wait and before
    varying the delay. The signal contains any remaining shelf transient.
    """
    delay_us: np.ndarray
    photons: np.ndarray
    prepared: Pumped
    shelf_probability: np.ndarray

    def spectrum(self, *, nfft=None):
        """Return MHz and 4 times the mean-subtracted FFT magnitude over DC.

        The factor four yields peak-to-peak contrast in interior bins of a
        bin-centered sinusoid. DC is removed prior to any zero padding.
        """
        t = self.delay_us
        if not _uniform(t):
            raise ValueError('spectrum needs at least two uniformly increasing times')
        n = len(t) if nfft is None else _integer(nfft, 'nfft', len(t))
        y = self.photons
        dc = y.sum(axis=1, keepdims=True)
        if np.any(dc <= 1.e-12):
            raise ArithmeticError('insufficient photons for contrast')
        amp = abs(np.fft.rfft(y-y.mean(axis=1, keepdims=True), n=n))
        factor = np.full(amp.shape[1], 4.)
        if n % 2 == 0:
            factor[-1] = 2.  # Nyquist component has no negative-frequency partner.
        return np.fft.rfftfreq(n, (t[-1]-t[0])/(len(t)-1)), amp*factor/dc


# Coefficients of the diagonal [13/13] Padé approximant, normalized at zero.
_PADE = tuple(factorial(26-k)*factorial(13)/(factorial(26)*factorial(k)*factorial(13-k))
              for k in range(14))


def _exponential(a, xp):
    if xp is np:
        return expm(a)
    # Batched scaling and squaring on device. Use ||A||_1 <= 4 for every
    # scaled matrix, conservatively within the order-13 double precision bound.
    norm = float(xp.max(xp.sum(xp.abs(a), axis=1)))
    scale = int(np.ceil(np.log2(max(1., norm/4.))))
    a = a*2.**(-scale)
    b = _PADE
    eye = xp.eye(a.shape[-1])
    a2 = a @ a
    a4 = a2 @ a2
    a6 = a4 @ a2
    odd = a6 @ (b[13]*a6+b[11]*a4+b[9]*a2)+b[7]*a6+b[5]*a4+b[3]*a2+b[1]*eye
    even = a6 @ (b[12]*a6+b[10]*a4+b[8]*a2)+b[6]*a6+b[4]*a4+b[2]*a2+b[0]*eye
    odd = a @ odd
    result = xp.linalg.solve(even-odd, even+odd)
    for _ in range(scale):
        result = result @ result
    return result


def _count_row(generator, emission, gate, xp):
    """Integrated readout effect, including all excited and shelf transients."""
    start, end = gate
    n, d = generator.shape[:2]
    aug = xp.zeros((n, d+1, d+1), complex)
    aug[:, :d, :d] = generator
    aug[:, d, :d] = emission
    row = _exponential((end-start)*aug, xp)[:, -1:, :-1]
    if start:
        row = row @ _exponential(start*generator, xp)
    return row


def _delayed(dark, x, row, t, xp):
    """Stream repeated powers to avoid nonnormal eigenvector inversions."""
    if not _uniform(t):
        return xp.concatenate([row @ (_exponential(s*dark, xp) @ x) for s in t], axis=2)[:, 0]
    if t[0]:
        x = _exponential(t[0]*dark, xp) @ x
    step = _exponential(((t[-1]-t[0])/(len(t)-1))*dark, xp)
    # Extend a sequence of m states by m more using exp(m * dt * dark).
    limit = max(1, 2**20//(x.shape[0]*x.shape[1]))
    block = min(len(t), 1 << (limit.bit_length()-1))
    states = xp.empty((*x.shape[:2], block), complex)
    states[:, :, :1] = x
    span = 1
    advance = step
    while span < block:
        width = min(span, block-span)
        states[:, :, span:span+width] = advance @ states[:, :, :width]
        span *= 2
        if span < len(t):
            advance = advance @ advance
    signal = xp.empty((len(x), len(t)), complex)
    for start in range(0, len(t), block):
        if start:
            # Move this whole block forward by its length in time.
            states = advance @ states
        width = min(block, len(t)-start)
        signal[:, start:start+width] = (row @ states[:, :, :width])[:, 0]
    return signal


class OpticalFID:
    """Finite illumination, dark evolution and a second gated optical pulse.

    Each shot starts afresh with the specified ground state. Fields at
    preparation and readout default to the dark field. Changes are sudden,
    in one laboratory frame. During the fixed wait the dark field applies.
    """
    def __init__(self, model: Polarizer, pump_per_us, initialize_us, gate_us, *,
                 wait_us=0., readout_per_us=None):
        self.model = model
        self.pump = _scalar(pump_per_us, 'pump', positive=True)
        self.readout = (self.pump if readout_per_us is None else
                        _scalar(readout_per_us, 'readout', positive=True))
        self.init = _scalar(initialize_us, 'initialization', nonnegative=True)
        self.wait = _scalar(wait_us, 'dark wait', nonnegative=True)
        self.gate = _real(gate_us, 'gate')
        if self.gate.shape != (2,) or not 0. <= self.gate[0] < self.gate[1]:
            raise ValueError('supply a rising nonnegative gate interval in microseconds')

    def run(self, field_t, delay_us, *, pump_field_t=None, readout_field_t=None,
            initial=None, backend='cpu', batch_size=32):
        """Broadcast Cartesian fields, then apply each free delay to every shot.

        Delays may be nonuniform. An increasing regular grid is faster.
        Use an initial ground density matrix or the maximally mixed default.
        """
        t = np.atleast_1d(_real(delay_us, 'delay'))
        if t.ndim != 1 or np.min(t) < 0.:
            raise ValueError('supply scalar or vector nonnegative delays')
        b = _field(field_t)
        dark, pump, read = np.broadcast_arrays(b, b if pump_field_t is None else _field(pump_field_t),
                                               b if readout_field_t is None else _field(readout_field_t))
        model = self.model
        x = model._initial(initial)
        d = len(x)
        chunk = min(_integer(batch_size, 'batch size'), max(1, 2**19//(d+1)**2))
        if backend == 'cpu':
            xp = np
            guard = nullcontext()
        elif backend == 'gpu':
            import cupy as xp
            import cupyx
            guard = cupyx.errstate(linalg='raise')
        else:
            raise ValueError('choose cpu or gpu backend')
        prepared = np.empty((len(dark), d), complex)
        signal = np.empty((len(dark), len(t)), complex)
        with guard:
            weights = xp.asarray(model._operators.reshape(5, -1))
            emission = xp.asarray(model._model._light)

            def generator(fields, rate):
                n = len(fields)
                w = np.column_stack([np.ones(n), fields, np.full(n, rate)])
                return (xp.asarray(w) @ weights).reshape(n, d, d)

            for i in range(0, len(dark), chunk):
                sl = slice(i, i+chunk)
                state = _exponential(self.init*generator(pump[sl], self.pump), xp) @ xp.asarray(x[:, None])
                free = generator(dark[sl], 0.)
                if self.wait:
                    state = _exponential(self.wait*free, xp) @ state
                prepared[sl] = host(state[:, :, 0])
                readout = generator(read[sl], self.readout)
                row = _count_row(readout, emission, self.gate, xp)
                signal[sl] = host(_delayed(free, state, row, t, xp))
        result = model._read(prepared)
        shelf = prepared[:, model._model._blocks[-1]]
        shelf = np.trace(shelf.reshape(-1, model._n, model._n), axis1=1, axis2=2).real
        if (not np.isfinite(signal).all() or np.max(abs(signal.imag)) > 1.e-7
                or signal.real.min() < -1.e-8):
            raise ArithmeticError('unphysical photon count, check dark time and rates')
        return FID(t, signal.real, result, shelf)
