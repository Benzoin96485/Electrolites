"""Photoluminescence and optically detected magnetic resonance of a triplet.

An incoherent seven-level optical cycle with coherent spin dynamics and a
linearly polarized ground-state microwave drive. See docs/M3_ANISO_ODMR.md.
"""
from dataclasses import dataclass
from math import prod

import numpy as np
from scipy.linalg import expm

from . import aniso_hyperfine_epr as hf
from ._odmr_lindblad import Triplet, Rates, commutator, fixed_point, generator, harmonics
from .aniso_endor import _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import _integer
from .aniso_zulf import _axis

__all__ = ['Triplet', 'Rates', 'ODMR', 'Steady', 'Sweep', 'Fluorescence']


@dataclass(frozen=True)
class Steady:
    """Unnormalized ground, excited and shelf densities. Total trace one."""
    ground: np.ndarray
    excited: np.ndarray
    shelf: np.ndarray
    emission_per_us: float


@dataclass(frozen=True)
class Sweep:
    """Cycle-averaged fluorescence with the undriven optical reference."""
    frequency_mhz: np.ndarray
    emission_per_us: np.ndarray
    reference_per_us: float
    omitted_drive_per_us: np.ndarray

    @property
    def contrast(self):
        return (self.reference_per_us-self.emission_per_us)/self.reference_per_us


@dataclass(frozen=True)
class Fluorescence:
    """Periodic delta-pulse readout with the pre-pulse state and per-cycle count."""
    time_us: np.ndarray
    emission_per_us: np.ndarray
    photons_per_cycle: float
    before: Steady


class ODMR:
    """One triplet in each optical manifold, plus a metastable singlet.

    d_cm, g and hyperfine tensors follow aniso_hyperfine_epr.from_tensors.
    Both manifolds use the same ordered nuclei and optical spin axis.
    The singlet inherits ground nuclear Zeeman and quadrupole terms.
    Nuclear relaxation, if specified, resets all nuclei to maximally mixed
    while retaining each electronic block. Pure ground-state dephasing
    refers to the 0,±1 coherences along the optical axis.
    """

    def __init__(self, ground, excited, rates, field_t, *, optical_axis=(0., 0., 1.),
                 dephasing_per_us=0., nuclear_reset_per_us=0., max_nuclear_states=3):
        self.rates = rates
        field = _real(field_t, 'field')
        if field.shape != (3,):
            raise ValueError('supply a Cartesian magnetic field in tesla')
        dims = [hf._dimension(site.spin) for site in ground.nuclei]
        n = prod(dims)
        if n > _integer(max_nuclear_states, 'max_nuclear_states'):
            raise ValueError('nuclear dimension exceeds max_nuclear_states')
        if (len(ground.nuclei) != len(excited.nuclei)
                or any(i.spin != j.spin or i.g_n != j.g_n
                       for i, j in zip(ground.nuclei, excited.nuclei, strict=True))):
            raise ValueError('supply the same ordered nuclei in ground and excited states')
        reset = _scalar(nuclear_reset_per_us, 'nuclear reset', nonnegative=True)
        dephasing = _scalar(dephasing_per_us, 'dephasing', nonnegative=True)
        self._dims = [3*n, 3*n, n]
        self._dark, self._pump, self._drive, self._blocks, self._trace, self._ground_mhz = generator(
            ground, excited, field, _axis(optical_axis), rates, dims, reset, dephasing)
        self._light = np.zeros_like(self._trace)
        e = self._blocks[1]
        self._light[e] = rates.radiative*self._trace[e]

    def _unpack(self, density):
        if (not np.isfinite(density).all()
                or np.max(abs(density @ self._trace-1.)) > 1.e-7):
            raise ArithmeticError('ill-conditioned photodynamic steady state')
        out = []
        for block, size in zip(self._blocks, self._dims, strict=True):
            a = density[..., block].reshape(*density.shape[:-1], size, size)
            if (np.max(abs(a.conj().swapaxes(-1, -2)-a)) > 1.e-7
                    or np.linalg.eigvalsh(a).min() < -1.e-7):
                raise ArithmeticError('unphysical density, check rates and harmonic convergence')
            out.append(a)
        return out

    def _state(self, density):
        return Steady(*self._unpack(density), float((density @ self._light).real))

    def steady(self, pump_per_us):
        """Stationary state under continuous optical pumping alone."""
        rate = _scalar(pump_per_us, 'optical pump', positive=True)
        return self._state(fixed_point(self._dark+rate*self._pump, self._trace))

    def pulsed(self, time_us, *, period_us, excitation_probability):
        """Repeated impulsive excitation. Times run from 0+ through period-.

        The optical pulse promotes the stated fraction of ground population
        with spin-resolved, nuclear-spin-preserving incoherent transfers.
        """
        t = np.atleast_1d(_real(time_us, 'time'))
        period = _scalar(period_us, 'period', positive=True)
        prob = _scalar(excitation_probability, 'excitation probability', positive=True)
        if t.ndim != 1 or t.min() < 0. or t.max() > period or prob > 1.:
            raise ValueError('supply a probability <=1 and times within one period')
        eye = np.eye(len(self._dark))
        pulse = eye+prob*self._pump
        step = expm(period*self._dark) @ pulse
        before = fixed_point(step-eye, self._trace)
        after = pulse @ before
        self._unpack(after)
        # During the dark interval the excited block only loses population.
        e = self._blocks[1]
        decay = self._dark[e, e]
        photons = self._light[e]
        count = photons @ np.linalg.solve(decay, before[e]-after[e])
        y = np.array([photons @ expm(x*decay) @ after[e] for x in t])
        if np.max(abs(y.imag)) > 1.e-7 or np.min(y.real) < -1.e-7:
            raise ArithmeticError('ill-conditioned emission transient')
        return Fluorescence(t, y.real, float(count.real), self._state(before))

    def sweep(self, frequency_mhz, peak_t, polarization, *, pump_per_us,
              order=2, backend='cpu', batch_size=32):
        """Long-time fluorescence with a real cosine microwave on the ground triplet.

        Supply the peak field in tesla. order counts positive Fourier harmonics.
        Check convergence by increasing it, especially at strong drive or low
        frequency. The omitted forcing is a diagnostic, not an error estimate.
        """
        frequency = np.atleast_1d(_real(frequency_mhz, 'microwave frequency'))
        if frequency.ndim != 1 or frequency.min() <= 0.:
            raise ValueError('supply positive microwave frequencies')
        pump = _scalar(pump_per_us, 'optical pump', positive=True)
        peak = _scalar(peak_t, 'peak field', nonnegative=True)
        limit = _integer(order, 'harmonic order')
        chunk = min(_integer(batch_size, 'batch size'),
                    max(1, 2**21//len(self._dark)**2), max(1, 2**23//(limit*self._dims[0]**4)))
        amplitude = peak*np.einsum('i,ijk->jk', _axis(polarization), self._drive)
        coupling = .5*commutator(amplitude)
        if backend == 'gpu':
            import cupy as xp
            import cupyx
            guard = cupyx.errstate(linalg='raise')
        elif backend == 'cpu':
            from contextlib import nullcontext
            xp = np
            guard = nullcontext()
        else:
            raise ValueError('choose cpu or gpu backend')
        base = self._dark+pump*self._pump
        reference = self.steady(pump).emission_per_us
        if reference <= 1.e-12:
            raise ArithmeticError('reference intensity too small to report contrast')
        emitted = np.empty_like(frequency)
        leak = np.empty_like(frequency)
        with guard:
            for first in range(0, len(frequency), chunk):
                sl = slice(first, first+chunk)
                state, leak[sl] = harmonics(base, coupling, frequency[sl], self._trace, limit, xp)
                self._unpack(state)
                emitted[sl] = (state @ self._light).real
        return Sweep(frequency, emitted, reference, leak)
