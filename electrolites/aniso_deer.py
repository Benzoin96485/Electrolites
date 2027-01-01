"""Four-pulse DEER for two resolved doublets, plus an ideal powder kernel.

Use nm for distances, microseconds for times and MHz for cyclic frequencies.
See docs/M3_ANISO_DEER.md for the pulse and weak-coupling assumptions.
"""
from dataclasses import dataclass
from functools import reduce

import numpy as np
from pyscf.data import nist
from scipy.optimize import least_squares
from scipy.special import fresnel, roots_legendre

from . import aniso
from .aniso_endor import _scalar, MUB_MHZ_T, _exp, _act
from .aniso_hyperfine_epr import MHZ_PER_CM
from .aniso_ins import _real

D_MHZ_NM3 = aniso.DIPOLAR*aniso.GE**2*MHZ_PER_CM*(nist.BOHR/10.)**3


def _grid(values, name):
    v = np.atleast_1d(_real(values, name))
    if v.ndim != 1:
        raise ValueError(f'give a one-dimensional {name} grid')
    return v


def kernel(time_us, distance_nm):
    """Ideal isotropic powder echo for g_e, axes (time, distance).

    Full inversion, no exchange, zero phase, no background. Multiply the
    distance columns by probability masses or quadrature weights times
    the distance density.
    """
    t = _grid(time_us, 'time')
    r = _grid(distance_nm, 'distance')
    if np.any(r <= 0.):
        raise ValueError('distances must be positive')
    a = (2*np.pi*D_MHZ_NM3)*abs(t[:, None])/r**3
    z = np.sqrt(6*a/np.pi)
    s, c = fresnel(z)
    return np.divide(np.cos(a)*c+np.sin(a)*s, z, out=np.ones_like(a), where=z > 0.)


@dataclass(frozen=True)
class RulerFit:
    """Local single-peak fit. Width is physical model width, not uncertainty."""
    distance_nm: float
    width_nm: float
    depth: float
    decay_per_us: float
    refocus_us: float
    amplitude: complex
    predicted: np.ndarray
    relative_rms: float


def fit_ruler(time_us, signal, *, distance_nm, refocus_us=0., window_us=.04,
              width_nm=.04, points=257):
    """Fit a narrow Gaussian ruler or a point distance (width_nm=0).

    A local optimizer needs approximate distance and refocusing time.
    Project out one complex receiver gain and jointly fit the modulation
    and exponential background. This assumes the elementary powder kernel.
    """
    t = _grid(time_us, 'time')
    y = np.asarray(signal)
    if (y.shape != t.shape or len(t) < 8 or np.any(np.diff(t) <= 0.)
            or y.dtype.kind not in 'fiuc' or not np.isfinite(y).all() or not np.any(y)):
        raise ValueError('give a nonzero finite trace on at least eight increasing times')
    r = _scalar(distance_nm, 'starting distance', positive=True)
    w = _scalar(width_nm, 'starting width', nonnegative=True)
    t0 = _scalar(refocus_us, 'initial refocusing time')
    window = _scalar(window_us, 'refocusing window', positive=True)
    if w > .15*r or not isinstance(points, (int, np.integer)) or points < 16:
        raise ValueError('relative width must be <= 0.15 and quadrature order >= 16')
    x, weights = roots_legendre(points)
    x *= 5.
    weights *= np.exp(-.5*x*x)
    weights /= weights.sum()
    norm = np.max(abs(y))
    y = y/norm

    def evaluate(p):
        d, depth, rate, offset, *fraction = p
        dt = t-offset
        if fraction:
            echo = kernel(dt, d*(1.+x*fraction[0])) @ weights
        else:
            echo = kernel(dt, d)[:, 0]
        f = np.exp(-rate*abs(dt))*(1.+depth*(echo-1.))
        power = f @ f
        if not power:
            raise ArithmeticError('background vanishes on the entire time grid')
        gain = (f @ y)/power
        return gain*f, gain

    def errors(p):
        v = evaluate(p)[0]-y
        return np.concatenate((v.real, v.imag))

    initial = [r, .3, .05, t0]
    lower = [.5*r, 0., 0., t0-window]
    upper = [2*r, 1., np.inf, t0+window]
    if w:
        initial.append(w/r)
        lower.append(0.)
        upper.append(.15)
    fit = least_squares(errors, initial, bounds=(lower, upper), x_scale='jac',
                        ftol=1.e-9, gtol=1.e-9, xtol=1.e-9)
    if not fit.success:
        raise ArithmeticError(f'ruler fit failed: {fit.message}')
    d, depth, rate, offset = fit.x[:4]
    fitted, gain = evaluate(fit.x)
    return RulerFit(d, d*fit.x[4] if w else 0., depth, rate, offset,
                    gain*norm, fitted*norm, np.sqrt(np.mean(abs(fitted-y)**2)))


# Product basis ++,+-,-+,-- in decreasing order of local Zeeman energy.
_ZA = np.array([.5, .5, -.5, -.5])
_ZB = np.array([.5, -.5, .5, -.5])
_Z = np.stack((_ZA, _ZB))
_X = np.array([np.kron(aniso._spin(.5)[0], np.eye(2)),
               np.kron(np.eye(2), aniso._spin(.5)[0])])
_COH = (_ZA[:, None]-_ZA)*(_ZB[:, None] == _ZB)


@dataclass(frozen=True)
class Packet:
    """Resolved Zeeman splittings and secular coupling at one orientation."""
    frequencies_mhz: np.ndarray
    coupling_mhz: float
    transition_mu_b: np.ndarray
    mixing_ratio: float


def _local(center):
    if not isinstance(center, aniso.Center) or center.nstates != 2:
        raise ValueError('supply two-state magnetic centers')
    if len(center.model.parts) != 1 or center.model.parts[0][0] != 1:
        raise ValueError("choose a local manifold without thermodynamic corrections")
    model = center.model.truncated(2)
    if model.energies_cm[1] > 1.e-7:
        raise ValueError('a degenerate local doublet is required')
    x = model.spin if center.exchange is None else aniso._vector(center.exchange, 2, 'exchange')
    ops = np.concatenate((model.moment, x))
    if np.max(abs(np.trace(ops, axis1=-1, axis2=-2))) > 1.e-7:
        raise ValueError('expected traceless operators of an isolated doublet')
    return ops


class Pair:
    """An ordered pair of magnetic centers, observer A and pump B.

    Use aniso.Center positions in bohr, exchange in cm^-1 for -X_A.J.X_B.
    The point-dipole interaction acts on the projected physical moments.
    """

    def __init__(self, observer, pump, *, exchange=0.):
        self.ops = (_local(observer), _local(pump))
        self.dipole = aniso._dipolar_tensor(observer, pump)
        self.exchange = aniso._tensor(_real(exchange, 'exchange'))
        self.distance_nm = np.linalg.norm(np.subtract(observer.position, pump.position))*nist.BOHR/10.

    def packet(self, field_t, microwave_axis, *, offsets_mhz=(0., 0.)):
        """Project along the actual Zeeman axes, including noncollinear g."""
        field = aniso._field(_real(field_t, 'field'))
        axis = aniso._field(_real(microwave_axis, 'microwave axis'))
        if (not np.any(field) or not np.any(axis)
                or abs(axis @ field) > 1.e-10*np.linalg.norm(axis)*np.linalg.norm(field)):
            raise ValueError('give a nonzero field and a transverse microwave axis')
        axis /= np.linalg.norm(axis)
        frequencies = _real(offsets_mhz, 'packet offsets').copy()
        if frequencies.shape != (2,):
            raise ValueError('give two packet offsets')
        local = []
        drive = []
        for i, v in enumerate(self.ops):
            e, u = np.linalg.eigh(np.einsum('a,aij->ij', field, v[:3]))
            if e[1]-e[0] <= 1.e-10:
                raise ValueError('unresolved Zeeman axis')
            frequencies[i] += MUB_MHZ_T*(e[1]-e[0])
            u = u[:, ::-1]
            local.append(u.conj().T @ v @ u)
            drive.append(abs(axis @ local[-1][:3, 0, 1]))
        if np.any(frequencies <= 0.):
            raise ValueError('offsets must leave positive packet frequencies')
        a, b = local
        v = np.einsum('xij,xy,ykl->ikjl', a[:3], self.dipole, b[:3])
        v -= np.einsum('xij,xy,ykl->ikjl', a[3:], self.exchange, b[3:])
        v = v.reshape(4, 4)*MHZ_PER_CM
        coupling = np.diag(v).real @ (4*_ZA*_ZB)
        # Size of the neglected rotation in first-order perturbation theory.
        i, j = np.triu_indices(4, 1)
        energy = frequencies @ _Z+v.diagonal().real
        gap = abs(energy[i]-energy[j])
        omitted = abs(v[i, j])
        ratio = np.max(omitted/np.maximum(gap, 1.e-10))
        return Packet(frequencies, float(coupling), np.array(drive), float(ratio))


@dataclass(frozen=True)
class Pulse:
    """Nominal nutation angle in radians at reference_g.

    Duration zero applies an ideal selective flip of the specified angle.
    A finite duration gives a rectangular pulse, or a truncated Gaussian
    with the indicated amplitude FWHM. Both have the same integrated area.
    """
    angle: float
    duration_us: float = 0.
    fwhm_us: float | None = None
    reference_g: float = aniso.GE
    steps: int = 32

    def __post_init__(self):
        _scalar(self.angle, 'flip angle')
        _scalar(self.duration_us, 'pulse duration', nonnegative=True)
        _scalar(self.reference_g, 'calibration g', positive=True)
        if self.fwhm_us is not None:
            width = _scalar(self.fwhm_us, 'amplitude width', positive=True)
            if (not isinstance(self.steps, (int, np.integer)) or self.steps < 2
                    or not self.duration_us or self.steps*width < 2*self.duration_us):
                raise ValueError('resolve the Gaussian envelope on a nonzero pulse interval')

    def _unitary(self, energies, site, transition):
        scale = 2*transition/self.reference_g if self.duration_us else 1.
        if self.fwhm_us is None:
            fractions = np.ones(1)
        else:
            dt = self.duration_us/self.steps
            # Fourth-order commutator-free pair at the Gauss nodes.
            root = np.sqrt(3.)/6
            mid = np.arange(self.steps)-.5*(self.steps-1)
            u = (mid[:, None]+[-root, root])*dt/self.fwhm_us
            envelope = np.exp(-4*np.log(2)*u*u)
            a, b = .25+root, .25-root
            fractions = (envelope @ [[a, b], [b, a]]).ravel()
            fractions /= fractions.sum()
        h = 2*np.pi*self.duration_us/len(fractions)*np.diag(energies)
        step = _exp(h+fractions[:, None, None]*self.angle*scale*_X[site])
        return reduce(np.matmul, step[::-1])


@dataclass(frozen=True)
class Echo:
    """Receiver signal and the corresponding no-pump echo."""
    time_us: np.ndarray
    signal: np.ndarray
    reference: complex
    max_mixing: float
    max_leakage: float

    @property
    def normalized(self):
        if abs(self.reference) < 1.e-14:
            raise ArithmeticError('observer echo is too small to normalize')
        return self.signal/self.reference


class Experiment:
    """Selective 4-pulse DEER in two rotating frames, one per spin packet."""

    def __init__(self, observer_mhz, pump_mhz, tau1_us, tau2_us, temperature, *,
                 first=Pulse(np.pi/2), refocus=Pulse(np.pi), pump=Pulse(np.pi),
                 mixing_limit=.05):
        self.carriers = np.array([_scalar(v, 'microwave frequency', positive=True)
                                  for v in (observer_mhz, pump_mhz)])
        if self.carriers[0] == self.carriers[1]:
            raise ValueError('give distinct observer and pump frequencies')
        self.tau1 = _scalar(tau1_us, 'first delay', positive=True)
        self.tau2 = _scalar(tau2_us, 'second delay', positive=True)
        self.temperature = _scalar(temperature, 'temperature', positive=True)
        self.mixing_limit = _scalar(mixing_limit, 'mixing limit', positive=True)
        if not all(isinstance(p, Pulse) for p in (first, refocus, pump)):
            raise TypeError('specify microwave pulses')
        self.first, self.refocus, self.pump = first, refocus, pump

    def _delays(self, t):
        a, b, p = (pulse.duration_us/2 for pulse in (self.first, self.refocus, self.pump))
        lengths = self.tau1-a-b, self.tau1+t-b-p, self.tau2-t-p-b, self.tau2-b
        if min(np.min(d) for d in lengths) < -1.e-12:
            raise ValueError('pulse intervals overlap or extend outside the sequence')
        return lengths

    def _response(self, packet, delays):
        if packet.mixing_ratio > self.mixing_limit:
            raise ValueError(f'weak coupling invalid, mixing ratio {packet.mixing_ratio:.6g}')
        freq, drives = packet.frequencies_mhz, packet.transition_mu_b
        zz = packet.coupling_mhz*_ZA*_ZB
        e = freq @ _Z+zz
        p = np.exp(-(e-e.min())/(aniso.KB_CM*MHZ_PER_CM*self.temperature))
        energies = (freq-self.carriers) @ _Z+zz
        u = []
        leakage = 0.
        for pulse, site in [(self.first, 0), (self.refocus, 0), (self.pump, 1)]:
            u.append(pulse._unitary(energies, site, drives[site]))
            # Isolated wrong-spin inversion, conditional on the spectator.
            # Diagnostic only. Cross-excitation is absent in the actual model.
            if pulse.duration_us:
                j = 1-site
                wrong = (freq[j]-self.carriers[site])*_Z[j]+zz
                v = pulse._unitary(wrong, j, drives[j])
                leakage = max(leakage, np.max(abs(v[_Z[j][:, None] != _Z[j]])**2))

        def evolve(rho, dt):
            phase = np.exp(-2j*np.pi*np.asarray(dt)[..., None]*energies)
            return phase[..., :, None]*rho*phase[..., None, :].conj()

        d1, d2, d3, d4 = delays
        r = _act(u[0], np.diag(p/p.sum()))*(_COH == 1)
        r = _act(u[1], evolve(r, d1))*(_COH == -1)

        def detect(before):
            rho = _act(u[1], before)*(_COH == 1)
            return 1j*drives[0]*evolve(rho, d4).sum(axis=(-1, -2))

        ref = detect(evolve(r, self.tau1+self.tau2-self.refocus.duration_us))
        pumped = _act(u[2], evolve(r, d2))*(_COH == -1)
        return detect(evolve(pumped, d3)), ref, leakage

    def crystal(self, pair, time_us, field_t, microwave_axis, *, offsets_mhz=(0., 0.)):
        """One field and transverse microwave direction in the molecular frame."""
        t = _grid(time_us, 'time')
        packet = pair.packet(field_t, microwave_axis, offsets_mhz=offsets_mhz)
        echo, ref, leak = self._response(packet, self._delays(t))
        return Echo(t, echo, ref, packet.mixing_ratio, leak)

    def powder(self, pair, time_us, field_t, *, offsets_mhz=(0., 0.), order=35, rolls=3):
        """Average complex signals over field and linear polarization first."""
        b = _scalar(field_t, 'field magnitude', positive=True)
        if not isinstance(rolls, (int, np.integer)) or isinstance(rolls, bool) or rolls < 1:
            raise ValueError('give a positive integer number of polarization angles')
        t = _grid(time_us, 'time')
        delays = self._delays(t)
        echo = np.zeros_like(t, complex)
        ref, mixing, leakage = 0.j, 0., 0.
        axes = np.arange(rolls)*np.pi/rolls
        for n, weight in zip(*aniso._sphere(order), strict=True):
            x = np.cross(n, np.eye(3)[np.argmin(abs(n))])
            x /= np.linalg.norm(x)
            y = np.cross(n, x)
            for a in axes:
                packet = pair.packet(b*n, np.cos(a)*x+np.sin(a)*y, offsets_mhz=offsets_mhz)
                response, reference, leak = self._response(packet, delays)
                echo += (weight/rolls)*response
                ref += (weight/rolls)*reference
                mixing = max(mixing, packet.mixing_ratio)
                leakage = max(leakage, leak)
        return Echo(t, echo, ref, mixing, leakage)
