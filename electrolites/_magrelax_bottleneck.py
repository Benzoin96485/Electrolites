"""Fixed-field spin populations exchanging energy with finite resonant phonons."""
from dataclasses import dataclass

import numpy as np
from scipy.constants import c
from scipy.integrate import solve_ivp
from scipy.sparse import coo_matrix
from scipy.special import xlogy

from .aniso import KB_CM
from ._magrelax_kinetics import Correlation, Population, _real_array, _scalar


def _profile(x, gaps, name, *, allow_zero=False):
    if callable(x):
        x = x(gaps.copy())
    x = _real_array(x, name)
    if x.ndim == 0:
        x = np.full_like(gaps, x)
    if x.shape != gaps.shape or np.any(x < 0.) or (not allow_zero and np.any(x == 0.)):
        condition = 'nonnegative' if allow_zero else 'positive'
        raise ValueError(f'{name} must be {condition}, scalar or one value per distinct gap')
    return x.copy()


def acoustic_mode_count(gaps_cm, volume_angstrom3, speed_m_s, linewidth_cm):
    """3D acoustic mode counts per molecule in nonoverlapping resonant windows.

    Give the volume per magnetic molecule, one speed shared by the three
    polarizations or three sound speeds, and full window widths in cm^-1.
    """
    gaps = _real_array(gaps_cm, 'resonant energies')
    if gaps.ndim != 1 or not len(gaps) or np.any(gaps <= 0.):
        raise ValueError('give positive gaps in ascending order')
    volume = _scalar(volume_angstrom3, 'volume')*1.e-30
    v = _profile(speed_m_s, np.ones(3), 'sound speed')
    width = _profile(linewidth_cm, gaps, 'linewidth')
    if np.any(gaps <= width/2) or np.any(np.diff(gaps) < (width[1:]+width[:-1])/2):
        raise ValueError('use disjoint positive-frequency windows in ascending order')
    scale = 2*np.pi*c*100
    return volume*scale**3*np.sum(v**-3)*width*(gaps**2+width**2/12)/(2*np.pi**2)


@dataclass(frozen=True)
class Recovery:
    """Powers integrated from t=0. Heat is positive into spins plus resonant phonons."""
    times_s: np.ndarray
    populations: np.ndarray
    occupations: np.ndarray
    moment_mu_b: np.ndarray | None
    spin_energy_cm: np.ndarray
    phonon_energy_cm: np.ndarray
    heat_cm: np.ndarray
    entropy_production_kb: np.ndarray

    @property
    def first_law_error_cm(self):
        energy = self.spin_energy_cm+self.phonon_energy_cm
        return energy-energy[0]-self.heat_cm


@dataclass(frozen=True)
class BottleneckModes:
    """Equilibrium fluctuations of spins and phonon occupations."""
    rates: np.ndarray
    vectors: np.ndarray
    equilibrium: np.ndarray

    @property
    def stationary_count(self):
        return self.vectors.shape[0]-len(self.rates)

    @property
    def gap_rate(self):
        return float(self.rates[0]) if self.stationary_count == 1 else 0.

    def correlation(self, values):
        """Linearized spin autocovariance, including any conserved component."""
        x = _real_array(values, 'observable')
        p = self.equilibrium
        if x.shape != p.shape:
            raise ValueError('supply a value for each spin level')
        x = x-x[0]
        z = np.zeros(len(self.vectors))
        z[:len(p)] = np.sqrt(p)*(x-p @ x)
        coeff = z @ self.vectors
        plateau = 0.
        if self.stationary_count > 1:
            rest = z-self.vectors @ coeff
            plateau = float(rest @ rest)
            if plateau < 1.e-25*(z @ z):
                plateau = 0.
        return Correlation(self.rates, coeff**2, plateau)


class PhononBottleneck:
    """One resonant packet per distinct one-phonon gap at a fixed field.

    direct is a thermal Population. modes_per_molecule gives the number
    of modes in each packet per spin center. escape_rate is in s^-1 and
    may be zero. Both accept scalars, arrays or functions of packet_cm.
    A bypass Population (e.g. Raman) remains at the external temperature.
    See docs/M3_MAGRELAX_PHONON_BOTTLENECK.md.
    """

    def __init__(self, direct, modes_per_molecule, escape_rate, *, bypass=None,
                 magnetic_moments=None, degeneracy_cm=1.e-8):
        if not isinstance(direct, Population):
            raise TypeError('supply a thermal one-phonon Population')
        self.energies_cm = e = direct.energies_cm.copy()
        tol = _scalar(degeneracy_cm, 'degeneracy tolerance', zero=True)
        if np.any(np.diff(e) <= tol):
            raise ValueError('a population bottleneck requires nondegenerate spin levels')
        self.temperature = direct.temperature
        self.equilibrium = direct.equilibrium.copy()
        self.magnetic_moments = None
        if magnetic_moments is not None:
            m = _real_array(magnetic_moments, 'magnetic moments')
            if m.shape != (3, len(e)):
                raise ValueError('supply moments of shape (3, levels)')
            self.magnetic_moments = m.copy()
        if bypass is None:
            self._bypass = np.zeros_like(direct.generator)
        elif (not isinstance(bypass, Population) or bypass.temperature != self.temperature
              or not np.array_equal(bypass.energies_cm, e)):
            raise ValueError('bypass must have the same energy levels and bath temperature')
        else:
            self._bypass = bypass.generator.copy()
        self._power = e @ self._bypass
        self.lower, self.upper = lo, hi = np.where(np.triu(direct.generator, 1) > 0.)
        if not len(lo):
            raise ValueError('need at least one direct spin transition')
        self.packet_cm, self.packet = np.unique(e[hi]-e[lo], return_inverse=True)
        self.modes_per_molecule = _profile(modes_per_molecule, self.packet_cm, 'mode count')
        self.escape_rate = _profile(escape_rate, self.packet_cm, 'escape rate', allow_zero=True)
        self._energies = self.packet_cm*self.modes_per_molecule
        self._leak = self.escape_rate*self._energies
        gap = self.packet_cm/(KB_CM*self.temperature)
        with np.errstate(over='ignore'):
            self.equilibrium_n = 1./np.expm1(gap)
        self._down = direct.generator[lo, hi].copy()
        self._up = direct.generator[hi, lo].copy()
        self.spontaneous = self._down*(-np.expm1(-gap[self.packet]))
        self._imbalance = self.equilibrium[lo]*np.expm1(-gap[self.packet])
        if not np.all(np.isfinite(np.r_[self.equilibrium_n, self._leak, self._energies])):
            raise ValueError('phonon energy or occupation outside floating-point range')

    @classmethod
    def from_relaxation(cls, relaxation, modes_per_molecule, escape_rate, **options):
        """Retain all direct edges and leave any Raman channel in the thermal bath."""
        from .magrelax import Relaxation

        if not isinstance(relaxation, Relaxation):
            raise TypeError('supply a Relaxation from SpinPhononModel.rates')
        return cls(relaxation.one_phonon, modes_per_molecule, escape_rate,
                   bypass=relaxation.two_phonon, magnetic_moments=relaxation.magnetic_moments,
                   **options)

    def _rhs(self, _, y):
        # Deviations from equilibrium make the thermal fixed point exact
        # even when the forward and reverse fluxes are both large.
        lo, hi, k = self.lower, self.upper, self.packet
        n, m = len(self.equilibrium), len(self.packet_cm)
        p, x = y[:n], y[n:-1]
        flux = (self._down*p[hi]-self._up*p[lo]
                + self.spontaneous*x[k]*(self._imbalance+p[hi]-p[lo]))
        dp = self._bypass @ p+np.bincount(lo, flux, n)-np.bincount(hi, flux, n)
        dx = np.bincount(k, flux, m)/self.modes_per_molecule-self.escape_rate*x
        return np.r_[dp, dx, self._power @ p-self._leak @ x]

    def _jac(self, _, y):
        lo, hi, k = self.lower, self.upper, self.packet
        n, m = len(self.equilibrium), len(self.packet_cm)
        p, x = y[:n], y[n:-1]
        shift = self.spontaneous*x[k]
        vec = np.r_[-self._up-shift, self._down+shift,
                    self.spontaneous*(self._imbalance+p[hi]-p[lo])]
        i, j = np.nonzero(self._bypass)
        size = n+m+1
        packets = n+np.arange(m)
        row = np.r_[np.tile(lo, 3), np.tile(hi, 3), np.tile(n+k, 3),
                    packets, i, np.full(n+m, size-1)]
        col = np.r_[np.tile(np.r_[lo, hi, n+k], 3), packets, j, np.arange(n+m)]
        data = np.r_[vec, -vec, vec/np.tile(self.modes_per_molecule[k], 3),
                     -self.escape_rate, self._bypass[i, j], self._power, -self._leak]
        return coo_matrix((data, (row, col)), shape=(size, size)).tocsc()

    def run(self, times_s, *, populations=None, occupations=None, rtol=1.e-9, atol=1.e-12):
        """Nonlinear recovery after preparation of any spin and/or phonon state."""
        times = _real_array(times_s, 'times')
        if times.ndim != 1 or len(times) < 2 or times[0] != 0. or np.any(np.diff(times) <= 0.):
            raise ValueError('give increasing times in seconds starting at zero')
        p = self.equilibrium if populations is None else _real_array(populations, 'populations')
        x = self.equilibrium_n if occupations is None else _real_array(occupations, 'occupations')
        if p.shape != self.equilibrium.shape or np.any(p < 0.) or abs(p.sum()-1.) > 1.e-12:
            raise ValueError('give a normalized nonnegative spin population')
        if x.shape != self.packet_cm.shape or np.any(x < 0.):
            raise ValueError('give a nonnegative occupation per packet')
        rtol, atol = _scalar(rtol, 'rtol'), _scalar(atol, 'atol')
        initial = np.r_[p-self.equilibrium, x-self.equilibrium_n, 0.]
        out = solve_ivp(self._rhs, (0., times[-1]), initial, method='Radau', jac=self._jac,
                        rtol=rtol, atol=atol, t_eval=times)
        if not out.success or not np.isfinite(out.y).all():
            raise RuntimeError(f'phonon recovery failed: {out.message}')
        n = len(p)
        p = out.y[:n].T+self.equilibrium
        x = out.y[n:-1].T+self.equilibrium_n
        tol = min(1.e-8, max(100*atol, 1.e-13))
        if min(p.min(), x.min()) < -tol or np.max(abs(p.sum(axis=1)-1.)) > tol:
            raise ArithmeticError('population or occupation lost positivity or normalization')
        p, x = np.maximum(p, 0.), np.maximum(x, 0.)
        heat = out.y[-1]
        moment = None if self.magnetic_moments is None else p @ self.magnetic_moments.T
        inv = 1./np.maximum(x, np.finfo(float).tiny)
        sb = np.log1p(x)+x*np.log1p(inv)
        entropy = sb @ self.modes_per_molecule-xlogy(p, p).sum(axis=1)
        produced = entropy-entropy[0]-heat/(KB_CM*self.temperature)
        return Recovery(times, p, x, moment, p @ self.energies_cm, x @ self._energies,
                        heat, produced)

    def linearized(self, *, memory_mb=512):
        """Decay spectrum near thermal equilibrium including phonon feedback.

        The weighted flux matrix has one column per reversible process.
        Determine its rank from the unweighted stoichiometry, then use
        singular values rather than subtracting eigenvalues of a stiff
        rate matrix. Very poorly separated numerical scales are rejected.
        """
        lo, hi, k = self.lower, self.upper, self.packet
        a, b = np.where(np.triu(self._bypass, 1) > 0.)
        escapes = np.flatnonzero(self.escape_rate)
        n = len(self.equilibrium)
        rows = n+len(self.packet_cm)
        cols = len(lo)+len(a)+len(escapes)
        if 8*rows*cols*6 > _scalar(memory_mb, 'memory budget')*1.e6:
            raise MemoryError('dense bottleneck factor exceeds memory budget')
        if np.any(self.equilibrium <= 0.) or np.any(self.equilibrium_n <= 0.):
            raise ArithmeticError('equilibrium underflow in the symmetric linearization')
        edge = np.arange(len(lo))
        other = len(lo)+np.arange(len(a))
        last = len(lo)+len(a)+np.arange(len(escapes))
        f = np.zeros((rows, cols))
        f[lo, edge], f[hi, edge], f[n+k, edge] = 1., -1., 1.
        f[a, other], f[b, other] = 1., -1.
        f[n+escapes, last] = 1.
        rank = np.linalg.matrix_rank(f)
        f[lo, edge], f[hi, edge] = np.sqrt(self._up), -np.sqrt(self._down)
        f[n+k, edge] = np.sqrt(-self.spontaneous*self._imbalance/self.modes_per_molecule[k])
        f[a, other] = np.sqrt(self._bypass[b, a])
        f[b, other] = -np.sqrt(self._bypass[a, b])
        f[n+escapes, last] = np.sqrt(self.escape_rate[escapes])
        u, w, _ = np.linalg.svd(f, full_matrices=False)
        if w[rank-1] <= w[0]*np.finfo(float).eps*max(f.shape):
            raise ArithmeticError('cannot separate the slow decay from stationary modes')
        with np.errstate(over='raise', under='raise'):
            rates = w[:rank][::-1]**2
        return BottleneckModes(rates, u[:, :rank][:, ::-1], self.equilibrium.copy())
