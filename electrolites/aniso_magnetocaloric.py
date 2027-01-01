"""Canonical magnetic entropy and reversible field changes.

Thermodynamics per mole of independent copies of one finite manifold.
A powder has fixed grain orientations at a common temperature. See
docs/M3_ANISO_MAGNETOCALORIC.md for assumptions and validation.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, xlogy

from .aniso import KB_CM, MUB_CM, _orientations, _real_grid
from .aniso_data import _grid
from .aniso_torque import J_MOL

R = J_MOL * KB_CM/MUB_CM


def _positive(x):
    x = _real_grid(x)
    if x.ndim or x <= 0.:
        raise ValueError('give positive scalar lattice parameters')
    return float(x)


@dataclass(frozen=True)
class CubicLattice:
    """Low-temperature field-independent C = beta T^3, beta in J/(mol K^4)."""
    beta: float

    def __post_init__(self):
        object.__setattr__(self, 'beta', _positive(self.beta))

    def _thermal(self, t):
        c = self.beta*t**3
        return c/3, c, c*t/4

    def _log_entropy(self, t):
        return np.log(self.beta/(3*R))+3*np.log(t)


@lru_cache(maxsize=1)
def _quadrature():
    node, weight = np.polynomial.legendre.leggauss(48)
    return (node+1)/2, weight/2


@dataclass(frozen=True)
class Debye:
    """Debye spectrum with exactly 'modes' vibrations per molecular formula unit.

    theta is in K. The high-temperature lattice heat capacity is modes*R.
    Zero-point energy is excluded.
    """
    theta: float
    modes: float = 3.

    def __post_init__(self):
        object.__setattr__(self, 'theta', _positive(self.theta))
        object.__setattr__(self, 'modes', _positive(self.modes))

    def _thermal(self, t):
        # Integral of 3*y^2 times the single oscillator energy on [0, 1].
        # For x >= 48 the omitted tail is below 3e-17 in relative units.
        x = self.theta/np.asarray(t)
        y, w = _quadrature()
        z = np.minimum(x, 48.)
        f = z[..., None]*y
        debye = (f/np.expm1(f)) @ (3*w*y**2)
        debye = np.where(x < 48., debye, (np.pi**4/5)*(1/np.maximum(48., x))**3)
        factor = self.modes*R
        s = factor*(4*debye/3-np.log(-np.expm1(-x)))
        c = factor*(4*debye-3*np.where(x < 48., z/np.expm1(z), 0.))
        return s, c, factor*t*debye

    def _log_entropy(self, t):
        if t <= self.theta/48.:
            return np.log(4*self.modes*np.pi**4/15)+3*(np.log(t)-np.log(self.theta))
        return np.log(self._thermal(t)[0]/R)


def _background(lattice, t):
    if lattice is None:
        return (np.zeros_like(t),)*3
    if not isinstance(lattice, (CubicLattice, Debye)):
        raise ValueError('lattice must be a CubicLattice or Debye model')
    return lattice._thermal(t)


@dataclass(frozen=True)
class Thermodynamics:
    """Static thermodynamics. Entropy, heat capacity and energy include the lattice."""
    temperature: np.ndarray
    field_t: np.ndarray
    orientation: tuple | str
    magnetic_entropy_j_mol_k: np.ndarray
    magnetic_heat_capacity_j_mol_k: np.ndarray
    magnetic_energy_j_mol: np.ndarray
    moment_mu_b: np.ndarray
    dm_dt_mu_b_k: np.ndarray
    residual_entropy_j_mol_k: np.ndarray
    lattice_entropy_j_mol_k: np.ndarray
    lattice_heat_capacity_j_mol_k: np.ndarray
    lattice_energy_j_mol: np.ndarray

    @property
    def entropy_j_mol_k(self):
        return self.magnetic_entropy_j_mol_k + self.lattice_entropy_j_mol_k

    @property
    def heat_capacity_j_mol_k(self):
        return self.magnetic_heat_capacity_j_mol_k + self.lattice_heat_capacity_j_mol_k

    @property
    def internal_energy_j_mol(self):
        return self.magnetic_energy_j_mol + self.lattice_energy_j_mol

    @property
    def free_energy_j_mol(self):
        return self.internal_energy_j_mol - self.temperature*self.entropy_j_mol_k

    @property
    def isentropic_slope_k_t(self):
        """dT/dB at constant entropy. Undefined if the heat capacity vanishes."""
        c = self.heat_capacity_j_mol_k
        return np.divide(-self.temperature*J_MOL*self.dm_dt_mu_b_k, c,
                         out=np.full(c.shape, np.nan), where=c > 0.)


@dataclass(frozen=True)
class Adiabatic:
    """Only finite unique roots have a final temperature. Check status otherwise."""
    initial_temperature: np.ndarray
    initial_field_t: np.ndarray
    final_field_t: np.ndarray
    final_temperature: np.ndarray
    status: np.ndarray
    target_entropy_j_mol_k: np.ndarray
    final_residual_entropy_j_mol_k: np.ndarray
    entropy_error_j_mol_k: np.ndarray

    @property
    def delta_temperature(self):
        return self.final_temperature-self.initial_temperature


@dataclass
class _Spectrum:
    """One fixed field. Entropy functions here work in units of R."""
    weights: np.ndarray
    ground: np.ndarray
    gaps: np.ndarray
    moment: np.ndarray
    multiplicity: np.ndarray

    @property
    def floor(self):
        return self.weights @ np.log(self.multiplicity)

    @property
    def flat(self):
        return np.all(self.gaps == 0.)

    def _scaled(self, temperature):
        with np.errstate(over='ignore'):
            return np.minimum(self.gaps/(KB_CM*temperature), 1.e300)

    def evaluate(self, temperature):
        x = self._scaled(temperature)
        p = np.exp(-x)
        z = p.sum(axis=1)
        p /= z[:, None]
        mean = (p*x).sum(axis=1)
        m = (p*self.moment).sum(axis=1)
        dx = x-mean[:, None]
        entropy = self.weights @ (np.log(z)+mean)
        capacity = self.weights @ (p*dx*dx).sum(axis=1)
        u = self.weights @ (self.ground/KB_CM+temperature*mean)
        dm = self.weights @ (p*dx*(self.moment-m[:, None])).sum(axis=1)/temperature
        return entropy*R, capacity*R, u*R, self.weights @ m, dm, self.floor*R

    def log_rise(self, t, lattice=None):
        """log((S(T)-S(0))/R) without rounding the Boltzmann tail away."""
        x = self._scaled(t)
        with np.errstate(divide='ignore'):
            log_x = np.log(x)
        excited = np.where(self.gaps > 0., -x, -np.inf)
        log_g = np.log(self.multiplicity)
        tail = logsumexp(excited, axis=1)
        log_z = np.logaddexp(log_g, tail)
        y = tail-log_g
        # log(log(1+exp(y))) equals y to double precision below -37.
        with np.errstate(divide='ignore'):
            first = np.where(y < -37., y, np.log(np.logaddexp(0., y)))
        second = logsumexp(log_x-x, axis=1)-log_z
        result = logsumexp(np.logaddexp(first, second), b=self.weights)
        if lattice is not None:
            result = np.logaddexp(result, lattice._log_entropy(t))
        return result

    def deficit(self, t):
        """(S(infinity)-S(T))/R as relative entropy against the uniform state."""
        x = self._scaled(t)
        r = np.expm1(-x)
        avg = r.mean(axis=1, keepdims=True)
        u = (r-avg)/(1.+avg)  # n*p - 1
        # Subtract the linear term analytically. Its sum is zero.
        small = u*u*(.5+u*(-1/6+u*(1/12+u*(-1/20+u/30))))
        value = np.where(abs(u) < .001, small, xlogy(1.+u, 1.+u)-u)
        return self.weights @ value.mean(axis=1)


def _spectra(model, orientation, order):
    if len(model.parts) != 1 or model.parts[0][0] != 1:
        raise ValueError('supply one canonical manifold, e.g. couple(..., excited=False)')
    dirs, w, label = _orientations(orientation, order)
    if np.any(w < 0.):
        raise ValueError('entropy averaging requires positive weights, e.g. Lebedev order 29')
    w = w/w.sum()
    e0, op = model.energies_cm, model.moment
    n = len(e0)
    chunk = max(1, 2**18 // n**2)

    @lru_cache(maxsize=4)
    def evaluate(field):
        if field == 0.:
            e = e0.astype(float)[None, :]
            m = -(w @ dirs) @ op.diagonal(axis1=1, axis2=2).real
            if label == 'powder':
                m = np.zeros_like(m)
            moment, weights = m[None, :], np.ones(1)
        else:
            weights = w
            e = np.empty((len(w), n))
            moment = np.empty_like(e)
            for start in range(0, len(w), chunk):
                sl = slice(start, start+chunk)
                a = np.einsum('da,aij->dij', dirs[sl], op)
                e[sl], u = np.linalg.eigh(np.diag(e0)+field*MUB_CM*a)
                moment[sl] = -np.einsum('dij,dij->dj', u.conj(), a @ u).real
        gaps = e-e[:, :1]
        tol = 16*np.finfo(float).eps*np.maximum(1., abs(e).max(axis=1))
        gaps[gaps <= tol[:, None]] = 0.
        return _Spectrum(weights, e[:, 0], gaps, moment, (gaps == 0.).sum(axis=1))

    return label, evaluate


def thermodynamics(model, temperature, field, *, orientation='powder', order=29, lattice=None):
    """Magnetic entropy, Schottky heat capacity and moment derivatives.

    Positive temperatures (K) and signed fields (T) broadcast. A field-
    independent Debye or cubic lattice heat capacity is optional.
    """
    t, b = _grid(temperature, field)
    background = _background(lattice, t)
    label, levels = _spectra(model, orientation, order)
    output = np.empty((6, t.size))
    for bias in np.unique(b):
        spectrum = levels(bias)
        for i in np.flatnonzero(b == bias):
            output[:, i] = spectrum.evaluate(t.flat[i])
    return Thermodynamics(t, b, label, *(v.reshape(t.shape) for v in output), *background)


def _process(model, temperature, initial_field, final_field, orientation, final_orientation, order):
    t, first = _grid(temperature, initial_field)
    t, first, last = np.broadcast_arrays(t, first, _real_grid(final_field))
    label, start = _spectra(model, orientation, order)
    if final_orientation is None:
        end = start
    else:
        if isinstance(label, str) or isinstance(final_orientation, str):
            raise ValueError('a rotation needs two specific crystal directions')
        _, end = _spectra(model, final_orientation, order)
    return t, first, last, start, end


def isothermal(model, temperature, initial_field, final_field, *, orientation='powder',
               final_orientation=None, order=29):
    """Signed S_final - S_initial in J/(mol K) at the same temperature.

    An orientation change is supported for single crystals. A field-
    independent lattice contribution cancels.
    """
    t, first, last, start, end = _process(model, temperature, initial_field, final_field,
                                          orientation, final_orientation, order)
    ds = np.empty(t.shape)
    for i in np.ndindex(t.shape):
        a, b = start(first[i]), end(last[i])
        if np.max(a.gaps) + np.max(b.gaps) < KB_CM*t[i]:
            ds[i] = R*(a.deficit(t[i])-b.deficit(t[i]))
        else:
            ds[i] = R*(b.floor-a.floor + np.exp(b.log_rise(t[i]))-np.exp(a.log_rise(t[i])))
    return ds


def _isentropic_root(a, b, ti, lattice):
    # A nonflat finite partition has positive heat capacity at finite T.
    # A positive lattice background also makes the entropy strictly increasing.
    if lattice is None and (a.flat or b.flat):
        if a.flat and b.flat:
            return np.nan, 'nonunique'
        return np.nan, 'infinite_limit' if a.flat else 'below_floor'
    if a is b:
        return ti, 'ok'

    # Match distances to the nearer entropy limit to retain information
    # when both entropies round to the same value.
    gap = a.deficit(ti)
    if lattice is None and gap < .5*(np.log(b.gaps.shape[1])-b.floor):
        if gap <= 0.:
            return np.nan, 'out_of_range'

        def residual(log_t):
            d = b.deficit(np.exp(log_t))
            return np.log(gap)-np.log(d) if d > 0. else np.inf
    else:
        shift = a.floor-b.floor
        rise = a.log_rise(ti, lattice)
        if abs(shift) < 16*np.finfo(float).eps:
            target = rise
        elif shift > 0:
            target = np.logaddexp(np.log(shift), rise)
        else:
            diff = rise-np.log(-shift)
            if abs(diff) < 32*np.finfo(float).eps:
                return np.nan, 'zero_limit'
            if diff < 0.:
                return np.nan, 'below_floor'
            target = rise+np.log(-np.expm1(-diff))

        def residual(log_t):
            return b.log_rise(np.exp(log_t), lattice)-target

    x = np.log(ti)
    y = residual(x)
    if y == 0.:
        return ti, 'ok'
    step = -np.copysign(np.log(2.), y)
    for _ in range(12):
        other = np.clip(x+step, -700., 700.)
        if np.sign(residual(other)) != np.sign(y):
            lo, hi = sorted((x, other))
            return np.exp(brentq(residual, lo, hi, xtol=2.e-13)), 'ok'
        step *= 2.
    return np.nan, 'out_of_range'


def adiabatic(model, temperature, initial_field, final_field, *, orientation='powder',
              final_orientation=None, order=29, lattice=None):
    """Find one common final temperature by matching total equilibrium entropy.

    Degenerate endpoints can give no finite solution. The returned status
    distinguishes below_floor, zero_limit, infinite_limit, nonunique,
    out_of_range and ok. See docs/M3_ANISO_MAGNETOCALORIC.md.
    """
    t, first, last, start, end = _process(model, temperature, initial_field, final_field,
                                          orientation, final_orientation, order)
    tf, target, floor, error = (np.full(t.shape, np.nan) for _ in range(4))
    status = np.empty(t.shape, dtype='U16')
    initial_lattice = _background(lattice, t)[0]
    for i in np.ndindex(t.shape):
        a, b = start(first[i]), end(last[i])
        target[i] = a.evaluate(t[i])[0]+initial_lattice[i]
        floor[i] = R*b.floor
        tf[i], status[i] = _isentropic_root(a, b, t[i], lattice)
        if status[i] == 'ok':
            error[i] = b.evaluate(tf[i])[0]+_background(lattice, tf[i])[0]-target[i]
    return Adiabatic(t, first, last, tf, status, target, floor, error)
