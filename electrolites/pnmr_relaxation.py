"""Paramagnetic nuclear spin relaxation in two distinct regimes.

Fixed-site, spin-half nuclear rates use quantum electronic correlations.
Solution rates use high-temperature dipolar and scalar Solomon equations.
Fields in tesla, time constants in seconds and hyperfine couplings in MHz.
See docs/M3_PNMR_RELAXATION.md for the units and validity checks.
"""
from dataclasses import dataclass

import numpy as np
from scipy.constants import Avogadro, hbar, mu_0, physical_constants

from . import aniso, magrelax
from ._magrelax_secular import ANGULAR
from .aniso_endor import _scalar
from .aniso_ins import _real

MU_B = physical_constants['Bohr magneton'][0]
MU_N = physical_constants['nuclear magneton'][0]
PROTON_G = physical_constants['proton g factor'][0]
_RAD_MHZ = 2*np.pi*1.e6


def _positive(x, name, *, zero=False):
    v = _real(x, name)
    if np.any(v < 0.) or (not zero and not v.all()):
        raise ValueError(f'invalid {name}')
    return v


def _spin(spin):
    s = _scalar(spin, 'spin', positive=True)
    if 2*s != round(2*s):
        raise ValueError('spin must be a positive integer or half-integer')
    return s*(s+1.)


def _gamma(nuclear_g):
    g = _scalar(nuclear_g, 'nuclear g')
    if not g:
        raise ValueError('give a nonzero nuclear g factor')
    return g*MU_N/hbar


def _omegas(field_t, g, nuclear_g):
    b = _positive(field_t, 'field', zero=True)
    g = _scalar(g, 'electron g', positive=True)
    return _gamma(nuclear_g)*b, (g*MU_B/hbar)*b


@dataclass(frozen=True)
class ElectronTimes:
    t1_s: np.ndarray
    t2_s: np.ndarray


def transient_zfs(field_t, spin, *, delta2_s2, tau_v_s, g=aniso.GE):
    """Bloembergen–Morgan electron times for an isotropic transient ZFS.

    delta2_s2 is the mean squared splitting parameter in rad^2 s^-2.
    """
    _, omega = _omegas(field_t, g, PROTON_G)
    t = _positive(tau_v_s, 'ZFS correlation time')
    x = (omega*t)**2
    scale = _positive(delta2_s2, 'ZFS variance')*(4*_spin(spin)-3.)*t/50.
    if spin <= .5:
        raise ValueError('ZFS requires electron spin greater than one half')
    r1 = 2*scale*(1/(1+x)+4/(1+4*x))
    r2 = scale*(3+5/(1+x)+2/(1+4*x))
    return ElectronTimes(1/r1, 1/r2)


@dataclass(frozen=True)
class Relaxation:
    """Longitudinal and transverse rates, s^-1 or mM^-1 s^-1 for relaxivities."""
    r1: np.ndarray
    r2: np.ndarray


@dataclass(frozen=True)
class Solution:
    """High-temperature relaxation of a bound nucleus. All rates in s^-1."""
    dipolar: Relaxation
    contact: Relaxation
    residence_s: float | None

    @property
    def r1(self):
        return self.dipolar.r1+self.contact.r1

    @property
    def r2(self):
        return self.dipolar.r2+self.contact.r2

    def inner_sphere(self, hydration, *, water_molar=55.5, shift_hz=0.):
        """Water relaxivities per mM of solute for dilute two-site exchange."""
        if self.residence_s is None:
            raise ValueError('specify a residence time for exchanging solvent')
        t = self.residence_s
        water = _scalar(water_molar, 'water molarity', positive=True)
        fraction = _scalar(hydration, 'hydration', nonnegative=True)/(1000.*water)
        shift = 2*np.pi*_real(shift_hz, 'bound frequency shift')
        z = self.r2+1j*shift
        return Relaxation(fraction*self.r1/(1.+t*self.r1), fraction*(z/(1.+t*z)).real)


def _dipole_scale(g, nuclear_g, spin):
    return (mu_0/(4*np.pi)*_gamma(nuclear_g)*g*MU_B)**2*_spin(spin)


def solomon(field_t, spin, *, distance_angstrom, rotation_s, electron, residence_s=None,
            contact_mhz=0., g=aniso.GE, nuclear_g=PROTON_G, sidebands=True):
    """Isotropic solution, independent rank-two rotation and electronic decay.

    electron is ElectronTimes, with field-dependent values allowed. Set
    sidebands=False to replace electron sidebands by the electron frequency.
    The contact term is the isotropic coefficient of S.I in cyclic MHz.
    """
    if not isinstance(sidebands, (bool, np.bool_)):
        raise ValueError('sidebands must be boolean')
    wi, we = _omegas(field_t, g, nuclear_g)
    r = _positive(distance_angstrom, 'distance')*1.e-10
    tau = _positive(rotation_s, 'rotational time')
    if residence_s is not None:
        residence_s = _scalar(residence_s, 'residence time', positive=True)
    exchange = 0. if residence_s is None else 1./residence_s
    a = _real(contact_mhz, 'contact')*_RAD_MHZ
    t1 = 1./(1./_positive(electron.t1_s, 'electron T1')+exchange)
    t2 = 1./(1./_positive(electron.t2_s, 'electron T2')+exchange)
    c1 = 1./(1./t1+1./tau)
    c2 = 1./(1./t2+1./tau)
    plus, minus = (we+wi, we-wi) if sidebands else (we, we)

    def j(t, omega):
        return t/(1.+(t*omega)**2)

    pref = _dipole_scale(g, nuclear_g, spin)/(15*r**6)
    dd1 = 2*pref*(3*j(c1, wi)+j(c2, plus)+6*j(c2, minus))
    dd2 = .5*dd1+pref*(4*c1+6*j(c2, we))
    isotropic = _spin(spin)*a**2/3
    fc1 = 2*isotropic*j(t2, plus)
    fc2 = .5*fc1+isotropic*t1
    return Solution(Relaxation(dd1, dd2), Relaxation(fc1, fc2), residence_s)


def outer_sphere(field_t, spin, *, closest_angstrom, diffusion_m2_s, electron,
                 g=aniso.GE, nuclear_g=PROTON_G):
    """Reflecting hard-sphere relative diffusion. Units mM^-1 s^-1.

    Include electron decay in all spectral densities, including zero.
    The electron sidebands use the common electron frequency.
    """
    wi, we = _omegas(field_t, g, nuclear_g)
    a = _positive(closest_angstrom, 'closest approach')*1.e-10
    diffusion = _positive(diffusion_m2_s, 'relative diffusion')
    t1 = _positive(electron.t1_s, 'electron T1')
    t2 = _positive(electron.t2_s, 'electron T2')
    td = a*a/diffusion

    def j(omega, t):
        z = np.sqrt(td*(1/t+1j*omega))
        return ((1.+.25*z)/(1.+z+(4.+z)*z**2/9.)).real

    # One mM corresponds to one mole per cubic metre.
    c = 32*np.pi/405*_dipole_scale(g, nuclear_g, spin)*Avogadro/(a*diffusion)
    ji, je = j(wi, t1), j(we, t2)
    return Relaxation(c*(3*ji+7*je), c*(2*j(0., t1)+1.5*ji+6.5*je))


def _center(operators, probability):
    n = len(probability)
    a = magrelax._operators(operators, (3, n, n), 'hyperfine_mhz')
    idx = np.arange(n)
    shift = a[:, 0, 0].real.copy()
    a[:, idx, idx] -= shift[:, None]
    mean = (a[:, idx, idx] @ probability).real
    a[:, idx, idx] -= mean[:, None]
    return (shift+mean)*_RAD_MHZ, a*_RAD_MHZ


def _transform(model, field):
    if model.moment is None:
        raise ValueError('a magnetic moment operator is required')
    h = np.diag(model.energies_cm)+aniso.MUB_CM*np.einsum('a,aij->ij', field, model.moment)
    return np.linalg.eigh(h)


@dataclass(frozen=True)
class NuclearRates:
    """Weak-probe spin-1/2 rates in s^-1. The quantization axis includes the mean field."""
    axis: np.ndarray
    frequency_hz: float
    down: float
    up: float
    dephasing: float
    mixing: float
    secular_ratio: float

    @property
    def r1(self):
        return self.down+self.up

    @property
    def r2(self):
        return self.r1/2+self.dephasing


@dataclass(frozen=True)
class ElectronicNoise:
    """Centered hyperfine noise modes in the lab frame, angular frequencies in rad/s."""
    field_t: np.ndarray
    mean_rad_s: np.ndarray
    frequency_rad_s: np.ndarray
    decay_per_s: np.ndarray
    amplitudes_rad_s: np.ndarray

    @classmethod
    def from_secular(cls, source, hyperfine_mhz, *, decorrelation_s=None):
        """Apply quantum regression to the full secular electronic generator.

        Supply the hyperfine matrices in the field basis of source. A finite
        decorrelation_s multiplies each correlation by exp(-t/decorrelation_s).
        """
        if not isinstance(source, magrelax.Secular):
            raise TypeError('give a secular electronic solution')
        p = source.equilibrium
        mean, a = _center(hyperfine_mhz, p)
        shift = (0. if decorrelation_s is None else
                 1./_scalar(decorrelation_s, 'additional correlation time', positive=True))
        decay, omega, amplitudes = [], [], []
        for sector in source.sectors:
            r, c = sector.row, sector.col
            f = (a[:, r, c]*np.sqrt(p[c])).T
            amplitudes.append(sector.vectors.conj().T @ f)
            decay.extend(sector.decay_rates+shift)
            omega.extend([sector.frequency_cm*ANGULAR]*len(r))
        return cls(source.field, mean, np.asarray(omega), np.asarray(decay), np.vstack(amplitudes))

    @classmethod
    def from_spin_phonon(cls, model, hyperfine_mhz, temperature, field_t, *,
                         decorrelation_s=None, **bath):
        """Use zero-field hyperfine matrices and direct or symmetric Raman kinetics."""
        if not isinstance(model, magrelax.SpinPhononModel):
            raise TypeError('give a SpinPhononModel')
        field = aniso._field(_real(field_t, 'field'))
        if np.any(field):
            _, u = _transform(model, field)
            hyperfine_mhz = u.conj().T @ hyperfine_mhz @ u
        source = model.secular(temperature, field=field, **bath)
        return cls.from_secular(source, hyperfine_mhz, decorrelation_s=decorrelation_s)

    @classmethod
    def exponential(cls, model, hyperfine_mhz, temperature, field_t, *, correlation_s):
        """One prescribed decorrelation time for every electronic matrix element."""
        if not isinstance(model, aniso.SpinOrbitModel) or len(model.parts) != 1:
            raise TypeError('give a single SpinOrbitModel manifold')
        field = aniso._field(_real(field_t, 'field'))
        tau = _scalar(correlation_s, 'correlation time', positive=True)
        t = _scalar(temperature, 'temperature', positive=True)
        e, u = _transform(model, field)
        p = np.exp(-(e-e.min())/(aniso.KB_CM*t))
        p /= p.sum()
        mean, a = _center(u.conj().T @ hyperfine_mhz @ u, p)
        omega = (e[:, None]-e)*ANGULAR
        return cls(field, mean, omega.ravel(), np.full(e.size**2, 1./tau),
                   (a*np.sqrt(p)).reshape(3, -1).T)

    def _active(self):
        keep = self.decay_per_s > 0.
        power = np.sum(abs(self.amplitudes_rad_s)**2, axis=1)
        if power[~keep].sum() > 1.e-24*power.sum():
            raise ValueError('undamped hyperfine fluctuations require a finite correlation time')
        return self.frequency_rad_s[keep], self.decay_per_s[keep], self.amplitudes_rad_s[keep]

    def spectrum(self, frequency_hz):
        """Two-sided unsymmetrized spectral tensor. The last axes are Cartesian."""
        w = _real(frequency_hz, 'frequency')*2*np.pi
        omega, rate, v = self._active()
        factors = 2*rate/(rate**2+(w[..., None]-omega)**2)
        return np.einsum('...m,ma,mb->...ab', factors, v.conj(), v)

    def rates(self, nuclear_g, *, limit=.1):
        """Relaxation of a single weakly coupled spin-1/2 nuclear probe."""
        limit = _scalar(limit, 'weak-coupling limit', positive=True)
        w = _gamma(nuclear_g)*self.field_t-self.mean_rad_s
        gap = np.linalg.norm(w)
        if not gap:
            raise ValueError('nuclear splitting is zero')
        z = w/gap
        x = np.cross(z, np.eye(3)[np.argmin(abs(z))])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        plus = (x-1j*y)/2
        omega, rate, v = self._active()

        def component(op, frequency):
            admixture = abs(v @ op)**2/(rate**2+(frequency-omega)**2)
            return float(2*rate @ admixture), float(np.sqrt(admixture.sum()))

        down, a = component(plus, gap)
        up, b = component(plus.conj(), -gap)
        longitudinal, c = component(z, 0.)
        mixing = max(a, b, c)
        secular = max(down+up, (down+up+longitudinal)/2)/gap
        if max(mixing, secular) > limit:
            raise ValueError(f'weak nuclear probe invalid, mixing {mixing:.6g}, rate/gap {secular:.6g}')
        return NuclearRates(z, gap/(2*np.pi), down, up, longitudinal/2, mixing, secular)


def point_dipole(moment, vector_angstrom, nuclear_g=PROTON_G):
    """Far-field hyperfine operators in MHz for moment = L + g_e S."""
    r = aniso._field(_real(vector_angstrom, 'displacement'))*1.e-10
    distance = np.linalg.norm(r)
    if not distance:
        raise ValueError('supply a nonzero displacement')
    m = np.asarray(moment)
    if m.ndim != 3:
        raise ValueError('expected three electronic moment matrices')
    op = aniso._vector(m, m.shape[1], 'moment')
    n = r/distance
    coefficient = mu_0/(4*np.pi)*MU_B*_gamma(nuclear_g)/distance**3/_RAD_MHZ
    return coefficient*np.einsum('ij,jkl->ikl', 3*np.outer(n, n)-np.eye(3), op)
