"""Rotating-frame magnetometry with a swept microwave and an RF probe.

Ordinary frequencies are in MHz, durations in µs, peak fields in tesla.
The analytical response takes effective nutation rates. The optical
solver takes real laboratory peak fields. See docs/M3_ANISO_SPIN_LOCK.md.
"""
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import roots_hermitenorm

from ._population import host
from .aniso_dd_sensing import _chronological, _grid
from .aniso_endor import _scalar
from .aniso_nuclear_bath import _integer
from .aniso_pulsed_odmr import PulsedODMR, _step
from .aniso_zulf import _adjoint, _axis


def _line(t, rabi, rf, nutation, detuning, project):
    dressed = np.hypot(rabi, detuning)
    transverse = nutation*(rabi/dressed) if project else nutation
    return (np.pi*transverse*t*np.sinc(t*np.hypot(transverse, rf-dressed)))**2


def coherent(duration_us, rabi_mhz, rf_mhz, nutation_mhz, *, detuning_mhz=0.,
             sigma_mhz=0., nodes=None, project=True):
    """Probability of a dressed-state flip in the weak near-resonant RF RWA.

    nutation_mhz is the effective on-resonance RF nutation frequency.
    detuning_mhz and sigma_mhz are the mean and standard deviation of
    static microwave detuning. Project a longitudinal probe by the tilt
    of the lock axis. Set project=False for fixed transverse coupling.
    Automatic quadrature resolves long, narrow scans adaptively. A fixed
    Gauss-Hermite order may be specified via nodes for convergence studies.
    """
    t, rabi, rf, nutation, detuning = np.broadcast_arrays(
        _grid(duration_us, 'duration'), _grid(rabi_mhz, 'Rabi rate'),
        _grid(rf_mhz, 'RF frequency'), _grid(nutation_mhz, 'nutation rate'),
        _grid(detuning_mhz, 'microwave detuning', signed=True))
    if np.any(rabi <= 0.) or np.any(rf <= 0.):
        raise ValueError('expected positive lock and RF frequencies')
    sigma = _scalar(sigma_mhz, 'detuning deviation', nonnegative=True)
    n = None if nodes is None else _integer(nodes, 'quadrature order')
    if not sigma:
        return _line(t, rabi, rf, nutation, detuning, project)
    if n is None:
        def integrand(z):
            y = _line(t, rabi, rf, nutation, detuning+sigma*z, project)
            return np.exp(-.5*z*z)*y/np.sqrt(2.*np.pi)

        # The probability is bounded by 1, so discarded Gaussian tails
        # contribute less than 3e-19. Split at the density maximum.
        value, _, info = quad_vec(integrand, -9., 9., points=[0.], norm='max',
                                  epsabs=1.e-10, epsrel=1.e-9, full_output=True)
        if not info.success:
            raise ArithmeticError('Gaussian quadrature did not converge')
        return value
    x, w = roots_hermitenorm(n)
    out = np.zeros_like(t)
    for xi, wi in zip(x, w, strict=True):
        out += wi*_line(t, rabi, rf, nutation, detuning+sigma*xi, project)
    return out/np.sqrt(2*np.pi)


def quasistatic(duration_us, mean_mhz, sigma_mhz):
    """Resonant response averaged over a signed Gaussian RF amplitude."""
    t = _grid(duration_us, 'duration')
    mu = _grid(mean_mhz, 'nutation', signed=True)
    sd = _grid(sigma_mhz, 'amplitude deviation')
    return .5*(1.-np.exp(-2.*(np.pi*sd*t)**2)*np.cos(2*np.pi*t*mu))


def relaxation(duration_us, t1rho_us, *, ceiling=.5):
    """Zero-to-ceiling exponential in the absence of a coherent probe."""
    t = _grid(duration_us, 'duration')
    tau = _grid(t1rho_us, 'relaxation time')
    p = _scalar(ceiling, 'asymptote', nonnegative=True)
    if p > 1. or np.any(tau <= 0.):
        raise ValueError('expected positive time constants and probabilities in [0,1]')
    return -p*np.expm1(-t/tau)


def noise_density(t1rho_us, slope_mhz_t, *, t1_us=None):
    """RF field amplitude spectral density in T/√Hz in the Loretz convention.

    Assume equal transverse noise at the electron Larmor frequency when
    inferring that contribution from T1. Omitting T1 gives an upper bound.
    """
    tau = _grid(t1rho_us, 'rotating relaxation time')
    slope = _scalar(slope_mhz_t, 'absolute slope', positive=True)
    if np.any(tau <= 0.):
        raise ValueError('expected positive relaxation times')
    rate = 4./tau
    if t1_us is not None:
        t1 = _grid(t1_us, 'laboratory relaxation time')
        if np.any(t1 <= 0.):
            raise ValueError('expected positive relaxation times')
        rate = rate-2./t1
        if np.any(rate < 0.):
            raise ValueError('inconsistent relaxation rates imply negative RF spectral density')
    return np.sqrt(rate*1.e6)/(2*np.pi*slope*1.e6)


def detection_limit(duration_us, sigma_p, contrast, nutation_mhz_t):
    """Small-signal, on-resonance field in T for a unit signal/noise ratio.

    contrast is the maximum observable transition probability. sigma_p
    is its absolute uncertainty for this acquisition. nutation_mhz_t
    converts the chosen field convention to an RF nutation frequency.
    """
    t = _grid(duration_us, 'duration')
    uncertainty = _grid(sigma_p, 'baseline noise')
    p = _grid(contrast, 'contrast')
    slope = _scalar(nutation_mhz_t, 'nutation slope', positive=True)
    if np.any(t <= 0.) or np.any((p <= 0.) | (p > 1.)):
        raise ValueError('expected positive time and contrast in (0,1]')
    return np.sqrt(uncertainty/p)/(np.pi*slope*t)


@dataclass(frozen=True)
class Passage:
    """Three equal linear ramps before the lock, traversed in reverse after it.

    At positive frequency offset, raise the MW amplitude to peak_t.
    Sweep the offset to zero, then change the amplitude to the lock value.
    """
    peak_t: float
    offset_mhz: float = 20.
    segment_us: float = 1.

    def __post_init__(self):
        _scalar(self.peak_t, 'passage peak', positive=True)
        _scalar(self.offset_mhz, 'sweep offset', positive=True)
        _scalar(self.segment_us, 'ramp duration', positive=True)


@dataclass(frozen=True)
class Readout:
    """Single optical gate and lab-frame density after reverse passage."""
    photons: np.ndarray
    reference: float
    density: np.ndarray

    @property
    def contrast(self):
        return 1.-self.photons/self.reference


def _evolve(matrix, duration, xp):
    e, u = xp.linalg.eigh(matrix)
    return (u*xp.exp(-2j*np.pi*duration*e)[..., None, :]) @ _adjoint(u)


def _ramp(left, right, duration, steps, xp):
    """Fourth-order Magnus integration for a linear Hamiltonian."""
    d = right-left
    comm = left @ d-d @ left
    u = (xp.arange(steps)+.5)/steps
    h = left+u[:, None, None, None]*d+(1j*np.pi*duration/(6.*steps**2))*comm
    return _chronological(_evolve(h, duration/steps, xp))


def _locked(h, drive, freq, phase, duration, steps, xp):
    """Monodromy of one RF period and a residual interval at the same phase."""
    cycles = freq*duration
    whole = np.floor(cycles).astype(np.int64)
    comm = h @ drive-drive @ h
    phi = xp.asarray((phase/(2*np.pi)) % 1.)
    rate = xp.asarray(np.where(freq == 0., 1., freq))

    def period(length):
        du = xp.asarray(length)[None, :]/steps
        start = phi+xp.arange(steps)[:, None]*du
        return _chronological(_step(h, drive, comm, rate, start, du, xp))

    u = period(cycles-whole)
    if np.any(whole):
        power = period(np.ones_like(cycles))
        while whole.max():
            u = xp.where(xp.asarray(whole % 2)[:, None, None], u @ power, u)
            whole //= 2
            if whole.max():
                power = power @ power
    if np.any(freq == 0.):
        static = h+xp.cos(2*np.pi*phi)[:, None, None]*drive
        dc = _evolve(static, xp.asarray(duration)[:, None], xp)
        u = xp.where(xp.asarray(freq == 0.)[:, None, None], dc, u)
    return u


class SpinLock:
    """Adiabatic spin-lock magnetometry with a microwave rotating-wave model.

    Use energy-sorted integer photon bands, by default the nearest
    multiple of the carrier above the lowest energy. Keep adjacent-band
    microwave couplings and all within-band probe couplings. Both fields
    are linear laboratory cosines. RF phase starts at the lock plateau.
    """
    def __init__(self, study: PulsedODMR, carrier_mhz, passage: Passage, *,
                 polarization=(1., 0., 0.), rf_axis=(0., 0., 1.), bands=None,
                 rf_operator_mhz_t=None):
        self.carrier = _scalar(carrier_mhz, 'carrier frequency', positive=True)
        self.passage = passage
        e, v = np.linalg.eigh(study.h_mhz)
        e -= e[0]
        if bands is None:
            bands = np.rint(e/self.carrier).astype(int)
        m = np.asarray(bands)
        if (m.shape != e.shape or m.dtype.kind not in 'iu' or m[0] != 0 or np.any(m > 2**31)
                or np.any(m[1:] < m[:-1]) or not np.any(m)):
            raise ValueError('supply ordered integer photon bands starting at zero')
        m = m.astype(int)
        if np.any((np.diff(e) <= 64*np.finfo(float).eps*max(1., max(e))) & (np.diff(m) != 0)):
            raise ValueError('cannot split a degenerate energy across bands')
        mw = np.einsum('i,ijk->jk', _axis(polarization), study._drive)
        rf = np.einsum('i,ijk->jk', _axis(rf_axis), study._drive)
        if rf_operator_mhz_t is not None:
            a = np.asarray(rf_operator_mhz_t)
            if (a.shape != rf.shape or a.dtype.kind not in 'fciu' or not np.isfinite(a).all()
                    or np.max(abs(a-_adjoint(a))) > 1.e-10):
                raise ValueError('expected a Hermitian RF operator in MHz/T')
            rf = (a+_adjoint(a))*.5
        delta = abs(m[:, None]-m[None, :])
        self.energies_mhz = e
        self.bands = m
        self._v = v
        self._initial = _adjoint(v) @ study.initial @ v
        self._reference = study.reference
        self._gate = study.gate
        self._mw = .5*(_adjoint(v) @ mw @ v)*(delta == 1)
        self._rf = (_adjoint(v) @ rf @ v)*(delta == 0)

    def run(self, duration_us, microwave_t, rf_mhz, rf_peak_t, *, phase_rad=0.,
            detuning_mhz=0., ramp_steps=128, rf_steps=128, backend='cpu', batch_size=64):
        """Scan lock time, MW peak, RF frequency, RF peak, phase or offset.

        detuning_mhz increases the carrier across the entire sequence.
        The probe is gated to the plateau. RF propagation retains both
        rotating components. Neither relaxation nor reset acts in the dark.
        """
        times, mw, freq, amp, phase, offset = np.broadcast_arrays(
            _grid(duration_us, 'duration'), _grid(microwave_t, 'lock peak'),
            _grid(rf_mhz, 'probe frequency'), _grid(rf_peak_t, 'probe peak'),
            _grid(phase_rad, 'RF phase', signed=True),
            _grid(detuning_mhz, 'carrier offset', signed=True))
        p = self.passage
        carriers = self.carrier+offset
        clock = carriers*(times+6*p.segment_us)+3*p.segment_us*p.offset_mhz
        if np.any(carriers <= 0.) or max(max(clock)*max(self.bands), max(freq*times)) > 1.e9:
            raise ValueError('check carrier and number of cycles')
        nr = _integer(ramp_steps, 'ramp steps', 2)
        nf = _integer(rf_steps, 'RF steps', 4)
        d = len(self.bands)
        size = d*d*max(nr, nf)
        if size > 2**20:
            raise ValueError('step count too large for dense propagation')
        chunk = min(_integer(batch_size, 'batch size'), max(1, 2**18//size))
        if backend == 'gpu':
            import cupy as xp
            import cupyx
            guard = cupyx.errstate(linalg='raise')
        elif backend == 'cpu':
            xp = np
            guard = nullcontext()
        else:
            raise ValueError('select cpu or gpu')
        states = np.empty((len(times), d, d), complex)
        with guard:
            v = xp.asarray(self._v)
            mix = xp.asarray(self._mw)
            slope = xp.asarray(self._rf)
            bands = xp.asarray(np.diag(self.bands))
            for j in range(0, len(times), chunk):
                sl = slice(j, j+chunk)
                h = xp.asarray(np.diag(self.energies_mhz))-xp.asarray(carriers[sl])[:, None, None]*bands
                start = h-p.offset_mhz*bands
                full = p.peak_t*mix
                lock = h+xp.asarray(mw[sl])[:, None, None]*mix
                path = (start, start+full, h+full, lock)
                u = xp.eye(d, dtype=complex)
                for a, b in zip(path[:-1], path[1:], strict=True):
                    u = _ramp(a, b, p.segment_us, nr, xp) @ u
                probe = xp.asarray(amp[sl])[:, None, None]*slope
                u = _locked(lock, probe, freq[sl], phase[sl], times[sl], nf, xp) @ u
                for a, b in zip(path[:0:-1], path[-2::-1], strict=True):
                    u = _ramp(a, b, p.segment_us, nr, xp) @ u
                # Undo the carrier frame before contracting with the actual
                # optical gate. Retain coherences even for a tilted bias.
                phases = xp.asarray((clock[sl] % 1.)[:, None]*self.bands)
                u = v @ (xp.exp(-2j*np.pi*phases)[:, :, None]*u)
                states[sl] = host(u @ xp.asarray(self._initial) @ _adjoint(u))
        tr = np.trace(states, axis1=1, axis2=2)
        photons = np.einsum('ij,bji->b', self._gate, states).real
        if (not np.isfinite(photons).all() or min(photons) < -1.e-9
                or not np.all(abs(tr-1.) < 1.e-7)):
            raise ArithmeticError('unphysical propagation, check number of steps')
        return Readout(photons, self._reference, states)
