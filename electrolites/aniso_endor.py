"""Phase-selected pulsed ENDOR for two electronic Zeeman manifolds.

Fields in T, ordinary frequencies in MHz, times in microseconds.
The static Hamiltonian includes hyperfine and quadrupole mixing.
See docs/M3_ANISO_ENDOR.md for the band and pulse approximations.
"""
from dataclasses import dataclass

import numpy as np

from . import aniso
from .aniso_hyperfine_epr import MHZ_PER_CM, System

MUB_MHZ_T = aniso.MUB_CM*MHZ_PER_CM


def _scalar(x, name, *, positive=False, nonnegative=False):
    x = np.asarray(x)
    if (x.ndim or x.dtype.kind not in 'fiu' or not np.isfinite(x)
            or (positive and x <= 0.) or (nonnegative and x < 0.)):
        raise ValueError(f'invalid {name}')
    return float(x)


def _axis(v):
    if isinstance(v, str):
        raise ValueError('supply a Cartesian polarization vector')
    return aniso._orientations(v, 3)[0][0]


def _exp(a):
    """Unitary exp(-i a), a Hermitian, with arbitrary leading axes."""
    e, u = np.linalg.eigh(a)
    return (u*np.exp(-1j*e)[..., None, :]) @ u.conj().swapaxes(-1, -2)


def _act(u, rho):
    return u @ rho @ u.conj().swapaxes(-1, -2)


def _diagonal_phase(e, t):
    return np.diag(np.exp(-2j*np.pi*t*e))


def _powers(u, exponent):
    """Batched nonnegative matrix powers by squaring."""
    result = np.broadcast_to(np.eye(u.shape[-1]), u.shape).astype(complex)
    while np.any(exponent):
        mask = exponent % 2 == 1
        result[mask] = u[mask] @ result[mask]
        exponent = exponent//2
        if np.any(exponent):
            u = u @ u
    return result


def _rf_propagator(energies, drive, b1, frequencies, phase, duration, steps):
    """RF evolution in the two diagonal blocks without a nuclear RWA.

    Propagate one complete carrier period and the fractional remainder
    using fourth-order commutator-free integration. Blocks may drop
    independent scalar shifts because their coherence order is zero.
    """
    h0 = np.array([np.diag(e-e.mean()) for e in energies])
    x = drive.copy()
    x -= np.trace(x, axis1=-2, axis2=-1)[:, None, None]*np.eye(len(x[0]))/len(x[0])
    x *= 2*b1
    cycles = frequencies*duration
    if not np.isfinite(cycles).all() or np.max(cycles) > 1.e9:
        raise ValueError('too many RF cycles for controlled phase accumulation')
    whole = np.floor(cycles).astype(np.int64)
    period = 1./frequencies
    tail = (cycles-whole)*period
    span = np.max(np.ptp(energies, axis=1))+2*np.max(np.linalg.norm(x, ord=2, axis=(1, 2)))
    count = max(steps, int(np.ceil(8*span*min(period.max(), duration))))
    if count > 16384:
        raise ValueError('RF bandwidth requires too many steps per period')
    root = np.sqrt(3)/6
    a, b = .25-root, .25+root

    def integrate(length):
        u = np.broadcast_to(np.eye(h0.shape[-1]), (len(length), *h0.shape)).astype(complex)
        if not np.any(length):
            return u
        dt = length/count
        scale = 2*np.pi*dt[:, None, None, None]
        angle = 2*np.pi*frequencies*dt
        for j in range(count):
            left = np.cos(angle*(j+.5-root)+phase)[:, None, None, None]
            right = np.cos(angle*(j+.5+root)+phase)[:, None, None, None]
            early = _exp(scale*(.5*h0+(b*left+a*right)*x))
            late = _exp(scale*(.5*h0+(a*left+b*right)*x))
            u = late @ early @ u
        return u

    u = integrate(tail)
    if np.any(whole):
        period_u = integrate(np.where(whole > 0, period, 0.))
        u = u @ _powers(period_u, whole)
        err = np.abs(u.conj().swapaxes(-2, -1) @ u-np.eye(u.shape[-1])).max()
        if not np.isfinite(err) or err > 1.e-8:
            raise ArithmeticError('accumulated RF propagator lost unitarity')
    return u


@dataclass(frozen=True)
class Echo:
    """One complex phase-selected echo per RF frequency and a matched RF-off echo."""
    rf_mhz: np.ndarray
    echo: np.ndarray
    reference: complex

    @property
    def difference(self):
        return self.reference-self.echo

    @property
    def contrast(self):
        """Signed RF-induced fractional attenuation in the reference phase."""
        if abs(self.reference) < 1.e-13:
            raise ValueError('RF-off echo too small to normalize')
        return (self.difference/self.reference).real


class Spectrometer:
    """Two separated electron manifolds with resolved nuclear dynamics.

    Start from an aniso_hyperfine_epr.System. The microwave drive acts
    through the electronic Zeeman term. The RF drive defaults to the
    full Zeeman term. Supply rf_drive=system.nuclear[k] to restrict it.
    """

    def __init__(self, system, field_t, microwave_mhz, temperature, *,
                 microwave_axis=(1., 0., 0.), rf_axis=(1., 0., 0.), rf_drive=None,
                 min_band_overlap=.9):
        if not isinstance(system, System):
            raise TypeError('supply an electron-nuclear System')
        self.temperature = _scalar(temperature, 'temperature', positive=True)
        self.microwave_mhz = _scalar(microwave_mhz, 'microwave frequency', positive=True)
        overlap = _scalar(min_band_overlap, 'minimum band overlap')
        if not .5 < overlap <= 1.:
            raise ValueError('minimum band overlap must be above 1/2 and at most one')
        self.field_t = aniso._field(aniso._real_grid(field_t))
        direction = _axis(self.field_t)
        self.microwave_axis = _axis(microwave_axis)
        self.rf_axis = _axis(rf_axis)
        m = system.model
        n = len(m.energies_cm)//2
        if n < 2 or 2*n != len(m.energies_cm):
            raise ValueError('need two electron manifolds of equal dimension')
        self.band_size = n
        # Check the number of electronic Zeeman slopes and overlap of
        # entire subspaces. Individual degenerate vectors have no label.
        z, v = np.linalg.eigh(np.einsum('a,aij->ij', direction, system.electron))
        width = max(np.ptp(z[:n]), np.ptp(z[n:]))
        if z[n]-z[n-1] <= max(1.e-10, 1.e6*width):
            raise ValueError('need two resolved electronic Zeeman slopes')
        h = np.diag(m.energies_cm)*MHZ_PER_CM
        h = h+MUB_MHZ_T*np.einsum('a,aij->ij', self.field_t, m.moment)
        e, u = np.linalg.eigh(h)
        sub = v[:, :n].conj().T @ u[:, :n]
        self.band_overlap = float(np.linalg.svd(sub, compute_uv=False)[-1]**2)
        self.gap_mhz = float(e[n]-e[n-1])
        if self.band_overlap+1.e-12 < overlap or self.gap_mhz <= 1.e-9:
            raise ValueError('electron bands overlap or mix too strongly')
        self.energies_mhz = e-e[0]
        self._rot = self.energies_mhz.copy()
        self._rot[n:] -= self.microwave_mhz
        span = max(self.energies_mhz[-1]-self.microwave_mhz, self.microwave_mhz-self.gap_mhz)
        if span > .25*self.microwave_mhz:
            raise ValueError('microwave carrier too far from the interband transitions')
        mw = np.einsum('a,aij->ij', self.microwave_axis, system.electron)
        self.mw_interband_mhz_t = MUB_MHZ_T*(u[:, n:].conj().T @ mw @ u[:, :n])
        self._scale = float(np.linalg.norm(self.mw_interband_mhz_t, 2))
        if self._scale <= 1.e-10:
            raise ValueError('microwave polarization has no transition strength')
        drive = m.moment if rf_drive is None else aniso._vector(rf_drive, 2*n, 'RF drive')
        rf = np.einsum('a,aij->ij', self.rf_axis, drive)
        self.rf_operator_mhz_t = MUB_MHZ_T*(u.conj().T @ rf @ u)
        self._rf = np.stack([self.rf_operator_mhz_t[:n, :n], self.rf_operator_mhz_t[n:, n:]])
        self._leakage = np.linalg.norm(self.rf_operator_mhz_t[n:, :n], 2)
        p = np.exp(-self.energies_mhz/(aniso.KB_CM*MHZ_PER_CM*self.temperature))
        p /= p.sum()
        self.populations = p
        self._initial = np.diag(p-1./len(p))
        labels = np.repeat([0, 1], n)
        self._order = labels[:, None]-labels

    def rf_pi_t(self, i, j, duration_us):
        """Rotating component B1 for an isolated resonant nuclear pi pulse."""
        t = _scalar(duration_us, 'pulse duration', positive=True)
        if (any(not isinstance(k, (int, np.integer)) or isinstance(k, bool)
                or not 0 <= k < 2*self.band_size for k in (i, j)) or i == j or self._order[i, j]):
            raise ValueError('choose two distinct states in one electron band')
        amp = abs(self.rf_operator_mhz_t[i, j])
        if any(np.count_nonzero(abs(self.energies_mhz-self.energies_mhz[k]) < 1.e-9) > 1
               for k in (i, j)):
            raise ValueError('single-transition calibration requires nondegenerate levels')
        if amp <= 1.e-12:
            raise ValueError('forbidden or unresolved nuclear transition')
        return 1./(4*amp*t)

    def microwave_pi_t(self, duration_us):
        """Rotating B1 amplitude for the reference electronic pi pulse."""
        return 1./(4*self._scale*_scalar(duration_us, 'pulse duration', positive=True))

    def _pulse(self, angle, duration, phase):
        t = _scalar(duration, 'pulse duration', nonnegative=True)
        n = self.band_size
        if t and abs(angle)/(2*np.pi*t) > .1*self.microwave_mhz:
            raise ValueError('microwave Rabi frequency too large for the rotating-wave model')
        x = np.diag(2*np.pi*t*self._rot).astype(complex)
        x[n:, :n] = (angle/(2*self._scale))*np.exp(-1j*phase)*self.mw_interband_mhz_t
        x[:n, n:] = x[n:, :n].conj().T
        return _exp(x)

    def _sequence(self, rf_mhz, tau_us, rf_us, rf_b1_t, widths, mims, phases, rf_phase, steps):
        f = np.atleast_1d(aniso._real_grid(rf_mhz))
        if f.ndim != 1 or np.any(f <= 0.) or np.max(f) >= .25*self.gap_mhz:
            raise ValueError('give positive RF frequencies well below the electronic gap')
        t = _scalar(rf_us, 'RF duration', positive=True)
        b1 = _scalar(rf_b1_t, 'RF amplitude', nonnegative=True)
        tau = _scalar(tau_us, 'echo delay', nonnegative=True)
        phase = _scalar(rf_phase, 'RF phase')
        if 2*b1*self._leakage > .05*self.gap_mhz:
            raise ValueError('RF coupling too large for a band-diagonal drive')
        phases = aniso._real_grid(phases)
        if phases.shape != (3,):
            raise ValueError('supply three microwave phases in radians')
        if (not isinstance(steps, (int, np.integer)) or isinstance(steps, bool)
                or not 8 <= steps <= 16384):
            raise ValueError('steps must be an integer from 8 to 16384')
        half = np.pi/2
        angles = (half, half, half) if mims else (np.pi, half, np.pi)
        u, v, w = [self._pulse(x, d, p) for x, d, p in zip(angles, widths, phases, strict=True)]
        free = _diagonal_phase(self._rot, tau)
        # Explicit coherence order selection is the Fourier coefficient
        # of the corresponding microwave phase cycle.
        rho = _act(u, self._initial)
        if mims:
            rho = _act(v @ free, rho*(self._order == 1))
        n = self.band_size
        blocks = np.stack([rho[:n, :n], rho[n:, n:]])

        def detect(diagonal):
            shape = (*diagonal.shape[:-3], 2*n, 2*n)
            x = np.zeros(shape, dtype=complex)
            x[..., :n, :n], x[..., n:, n:] = diagonal[..., 0, :, :], diagonal[..., 1, :, :]
            if not mims:
                x = _act(v, x)*(self._order == 1)
                x = _act(free, x)
            x = _act(free @ w, x)
            return np.einsum('ij,...ji->...', self.mw_interband_mhz_t/self._scale, x[..., :n, n:])

        levels = self.energies_mhz.reshape(2, n)
        off = np.stack([_diagonal_phase(e-e.mean(), t) for e in levels])
        reference = complex(detect(_act(off, blocks)))
        response = np.empty(len(f), complex)
        if not b1:
            response.fill(reference)
        else:
            batch = max(1, 65536//(2*n*n))
            for start in range(0, len(f), batch):
                s = slice(start, start+batch)
                gate = _rf_propagator(levels, self._rf, b1, f[s], phase, t, steps)
                response[s] = detect(_act(gate, blocks))
        return Echo(f.copy(), response, reference)

    def mims(self, rf_mhz, *, tau_us, rf_us, rf_b1_t, pi2_us=0.,
             phases=(0., 0., 0.), rf_phase=0., steps=32):
        """Stimulated echo, pi/2 -- tau -- pi/2 -- RF -- pi/2 -- tau."""
        return self._sequence(rf_mhz, tau_us, rf_us, rf_b1_t, (pi2_us,)*3,
                              True, phases, rf_phase, steps)

    def davies(self, rf_mhz, *, tau_us, rf_us, rf_b1_t, prep_us, echo_pi_us,
               phases=(0., 0., 0.), rf_phase=0., steps=32):
        """Inversion recovery read by a Hahn echo, pi -- RF -- pi/2 -- tau -- pi -- tau."""
        width = _scalar(echo_pi_us, 'echo pi duration', nonnegative=True)
        return self._sequence(rf_mhz, tau_us, rf_us, rf_b1_t, (prep_us, width/2, width),
                              False, phases, rf_phase, steps)
