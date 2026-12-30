"""Resolved harmonic electron-addition and removal bands on a signed eV axis."""
from dataclasses import dataclass, field
from itertools import combinations_with_replacement
from math import comb
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import _vibronic as vib, vibronic, vibrations

_WN_PER_EV = nist.HARTREE2WAVENUMBER/nist.HARTREE2EV


def _occupations(n, limit):
    """All products up to total quanta limit, with lower neighbours first."""
    if n == 1:
        rows = np.arange(limit+1)[:, None]
        return rows, np.maximum(rows-1, 0)
    rows = []
    down = []
    index = {}
    for total in range(limit+1):
        for seq in combinations_with_replacement(range(n), total):
            q = np.bincount(seq, minlength=n)
            rows.append(q)
            index[tuple(q)] = len(rows)-1
            neighbors = np.zeros(n, dtype=int)
            for j in np.flatnonzero(q):
                q[j] -= 1
                neighbors[j] = index[tuple(q)]
                q[j] += 1
            down.append(neighbors)
    return np.asarray(rows), np.asarray(down)


def _parallel(i, f, a):
    """Parallel oscillators. Raise the two occupations on each diagonal.

    The same-frequency oscillator integral is an associated Laguerre
    polynomial times a normalization. Recur directly on this normalized
    value at fixed difference between the two occupation numbers.
    """
    out = np.ones((len(i), len(f)))
    for ni, nf, x in zip(i.T, f.T, a, strict=True):
        if x == 0.:
            out *= np.equal.outer(ni, nf)
            continue
        m, n = int(ni.max()), int(nf.max())
        h = x*x
        vacuum = np.exp(-.5*h)
        t = np.zeros((m+1, n+1))
        t[:, 0] = np.cumprod(np.r_[vacuum, x/np.sqrt(np.arange(1, m+1))])
        t[0, :] = np.cumprod(np.r_[vacuum, -x/np.sqrt(np.arange(1, n+1))])
        for step in range(1, min(m, n)+1):
            left = np.r_[np.arange(step, m+1), np.full(n-step, step)]
            right = np.r_[np.full(m-step+1, step), np.arange(step+1, n+1)]
            prev = (left+right-1-h)*t[left-1, right-1]
            back = 0. if step == 1 else np.sqrt((left-1)*(right-1))*t[left-2, right-2]
            t[left, right] = (prev-back)/np.sqrt(left*right)
        out *= t[ni[:, None], nf]
    return out


def _raise_element(t, r, c, last, si, sf, pi, pf, a, a2, cross):
    """Raise one quantum in an occupied mode of product r."""
    j = last[r]
    p = pi[r, j]
    u = a[j]*t[p, c]
    u += np.einsum('ij,ij,ij->i', a2[j], si[p], t[pi[p], c[:, None]])
    u += np.einsum('ij,ij,ij->i', cross[j], sf[c], t[p[:, None], pf[c]])
    return si[r, j], u


def _mixed(i, f, si, sf, pi, pf, overlap):
    """Build in order of total quanta using both raising identities."""
    a2, cross, d2, a, b, log_c2 = overlap
    t = np.zeros((len(i), len(f)))
    t[0, 0] = np.exp(.5*log_c2)
    total = np.add.outer(i.sum(axis=1), f.sum(axis=1)).ravel()
    li, lf = np.argmax(i, axis=1), np.argmax(f, axis=1)
    order = total.argsort(kind='stable')
    block = max(1, 262144//len(a))
    start = 1
    for count in np.bincount(total)[1:]:
        stop = start + count
        for pos in range(start, stop, block):
            r, c = np.divmod(order[pos:min(pos+block, stop)], len(f))
            v, ri = _raise_element(t, r, c, li, si, sf, pi, pf, a, a2, cross)
            w, rf = _raise_element(t.T, c, r, lf, sf, si, pf, pi, b, d2, cross.T)
            # Solve the two identities v*T=ri and w*T=rf together. A
            # vacuum contributes only the other oscillator's equation.
            u = (v*ri + w*rf)/(v*v + w*w)
            t[r, c] = u
            if np.any((v != 0.) & (abs(v*u-ri) > 1.e-8)) or np.any((w != 0.) & (abs(w*u-rf) > 1.e-8)):
                raise ArithmeticError('inconsistent raising identities, use the thermal spectrum instead')
        start = stop
    return t


def _overlaps(modes, initial, final, *, linear):
    """Normalized oscillator overlaps from the Hermite generating function.

    For g(z) = C exp(b.z + z.A.z/2), the coefficients of z^n/sqrt(n!)
    obey sqrt(n_i+1) F[n+e_i] = b_i F[n] + sum_j A_ij sqrt(n_j) F[n-e_j].
    Raising only one oscillator through all final states amplifies
    rounding errors at high initial quanta and large displacements.
    Use both recurrences, or the parallel-mode Laguerre identity.
    """
    ground, _, k, overlap = modes
    if overlap is None:
        a, log_c2 = k/np.sqrt(2.), -.5*(k @ k)
    else:
        a2, cross, _, a, _, log_c2 = overlap
    if log_c2 < -1300.:
        raise ArithmeticError('vanishing vacuum amplitude, use the thermal spectrum instead')
    i, pi = initial
    f, pf = final
    si, sf = np.sqrt(i), np.sqrt(f)
    t = _parallel(i, f, a) if overlap is None else _mixed(i, f, si, sf, pi, pf, overlap)
    if not np.isfinite(t).all() or np.max(np.abs(t)) > 1.+1.e-8:
        raise ArithmeticError('unstable oscillator recurrence, use the thermal spectrum instead')
    if not linear:
        return t.ravel(), None
    # Insert x_i = (d/dz_i + z_i)/sqrt(2) on the initial oscillator.
    x = t[:, :, None]*a
    left = si[:, None, :]*t[pi, :].transpose(0, 2, 1)
    right = sf[None, :, :]*t[:, pf]
    if overlap is None:
        x += left+right
    else:
        x += left @ (np.eye(len(ground)) + a2).T + right @ cross.T
    return t.ravel(), x.reshape(t.size, -1)/np.sqrt(2.)


def _copy(a):
    a = a.copy()
    a.flags.writeable = False
    return a


def _gram_factors(gram, n, pole):
    """Scale to unit norms before diagonalization to preserve weak poles.

    A direct eigensolve can contaminate a tiny central amplitude by an
    absolute rounding error on the scale of the largest derivative.
    A zero diagonal belongs to an identically zero row and column.
    """
    if (gram.shape != (n+1,)*2 or np.any(gram.diagonal() < 0.)
            or not np.isclose(gram[0, 0], pole, atol=0., rtol=1.e-8)):
        raise ValueError('expected a positive semidefinite Gram matrix with the pole strength at (0, 0)')
    norm = np.sqrt(gram.diagonal())
    zero = norm == 0.
    if gram[zero].any() or gram[:, zero].any():
        raise ValueError('zero Dyson norms require zero inner products')
    safe = np.where(zero, 1., norm)
    with np.errstate(over='ignore'):
        scaled = gram/safe[:, None]/safe[None, :]
    if np.max(abs(scaled)) > 1.+1.e-9 or not np.allclose(scaled, scaled.T, rtol=0., atol=1.e-9):
        raise ValueError('expected a symmetric positive semidefinite Dyson Gram matrix')
    w, u = np.linalg.eigh(.5*(scaled + scaled.T))
    if w.min() < -1.e-9*max(1., w.max()):
        raise ValueError('Dyson Gram matrix must be positive semidefinite')
    return norm[:, None]*(u*np.sqrt(np.maximum(w, 0.)))


@dataclass(frozen=True)
class Band:
    """One real harmonic IP, EA or CVS-IP spectral band.

    Frequencies are in cm^-1. e00_ev is final minus initial including
    zero-point energy. displacement is dimensionless in the initial
    modes, x_i = sqrt(w_i) J diag(w_f^-1/2) x_f + displacement.
    The optional dyson_gram contains the inner products of the Dyson
    orbital and its derivatives in the initial dimensionless modes.
    See docs/M3_ADC_ION_VIBRATION.md for the spin convention and limits.
    """

    sector: str
    frequency: np.ndarray
    displacement: np.ndarray
    e00_ev: float
    pole_strength: float
    final_frequency: np.ndarray | None = None
    duschinsky: np.ndarray | None = None
    dyson_gram: np.ndarray | None = None
    channel: str = 'both'
    info: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.sector not in ('ip', 'ea', 'cvs-ip') or self.channel not in ('both', 'alpha', 'beta'):
            raise ValueError('invalid charged sector or electron spin channel')
        gap = vibrations._real(self.e00_ev, 'signed 0-0 energy')
        if gap.ndim != 0 or isinstance(self.e00_ev, (bool, np.bool_)):
            raise ValueError('use a scalar signed 0-0 energy in eV')
        pole = vib._nonnegative(self.pole_strength, 'pole strength')
        modes = vib.harmonic_modes(self.frequency, self.displacement, self.final_frequency, self.duschinsky)
        g, f, k, overlap = modes
        for key, val in [('frequency', g), ('final_frequency', f), ('displacement', k)]:
            object.__setattr__(self, key, _copy(val))
        object.__setattr__(self, '_overlap', overlap)
        object.__setattr__(self, 'pole_strength', pole)
        object.__setattr__(self, 'e00_ev', float(gap))
        if self.duschinsky is not None:
            object.__setattr__(self, 'duschinsky', _copy(vibrations._real(self.duschinsky, 'Duschinsky matrix')))
        if self.dyson_gram is not None:
            gram = vibrations._real(self.dyson_gram, 'Dyson Gram matrix')
            factors = _gram_factors(gram, len(k), pole)
            object.__setattr__(self, 'dyson_gram', _copy(gram))
        else:
            factors = np.array([[np.sqrt(pole)]])
        object.__setattr__(self, '_factors', _copy(factors))

    def _thermal(self, temperature):
        temp = vib._nonnegative(temperature, 'temperature')
        kt = vibronic._KT*temp
        w = self.frequency
        q = np.exp(-w/kt) if kt else np.zeros_like(w)
        if np.any(q == 1.):
            raise ValueError('temperature too high for the initial frequencies')
        # Closure over the entire final oscillator basis eliminates J and k.
        weight = self.pole_strength
        if self.dyson_gram is not None:
            with np.errstate(over='ignore'):
                weight += float((.5+q/(1.-q)) @ self.dyson_gram.diagonal()[1:])
            if not np.isfinite(weight):
                raise ArithmeticError('nonfinite thermal weight, check the temperature and derivatives')
        return kt, q, weight

    def _axis(self, axis):
        if axis == 'energy':
            return 1
        if axis == 'affinity' and self.sector == 'ea':
            return -1
        raise ValueError('use energy for signed final minus initial, or affinity for EA only')

    @property
    def _modes(self):
        return self.frequency, self.final_frequency, self.displacement, self._overlap

    def lines(self, max_final=6, *, max_initial=None, temperature=0., axis='energy',
              max_lines=250000):
        """Enumerate products through the stated total initial and final quanta.

        Results are host arrays in initial-major, final-minor product order.
        Thermal probabilities use the full partition function. The result
        is never normalized to the truncated list. Inspect missing_weight.
        """
        sign = self._axis(axis)
        kt, q, total = self._thermal(temperature)
        if max_initial is None:
            if kt:
                raise ValueError('specify max_initial to control thermal hot-band truncation')
            max_initial = 0
        if any(not isinstance(n, Integral) or isinstance(n, bool) or n < 0
               for n in (max_initial, max_final, max_lines)):
            raise ValueError('use nonnegative integer quantum and line limits')
        size = len(self.frequency)
        ni, nf = (comb(size+int(v), size) for v in (max_initial, max_final))
        if ni*nf > max_lines or ni*nf*size > 8_000_000:
            raise MemoryError('line enumeration too large, reduce quanta or use spectrum()')
        initial, final = (_occupations(size, m) for m in (max_initial, max_final))
        amp, x = _overlaps(self._modes, initial, final, linear=self.dyson_gram is not None)
        i, f = initial[0], final[0]
        energy = self.e00_ev + ((f @ self.final_frequency)[None, :]
                                - (i @ self.frequency)[:, None]).ravel()/_WN_PER_EV
        if kt:
            p = np.exp(np.log1p(-q).sum() - (i @ self.frequency)/kt)
        else:
            p = np.eye(1, ni).ravel()
        population = np.repeat(p, nf)
        fc = population*self.pole_strength*amp**2
        weight = fc.copy()
        extra = {}
        if x is not None:
            y = x @ self._factors[1:]
            interference = 2*population*amp*(y @ self._factors[0])
            quadratic = population*np.sum(y*y, axis=1)
            weight = population*np.sum((amp[:, None]*self._factors[0]+y)**2, axis=1)
            extra = dict(coordinate_amplitude=x, interference=interference, quadratic=quadratic)
        missing = total-weight.sum()
        if (not np.isfinite(weight).all() or missing < -1.e-8*max(total, 1.)
                or population @ amp**2 > 1.+1.e-8):
            raise ArithmeticError('unstable oscillator sum, use the thermal spectrum instead')
        return dict(energy_ev=sign*energy, axis=axis, sector=self.sector, channel=self.channel,
                    pole_strength=self.pole_strength, temperature=temperature,
                    initial_quanta=np.repeat(i, nf, axis=0),
                    final_quanta=np.tile(f, (ni, 1)), population=population,
                    initial_probability=float(p.sum()), fc_amplitude=amp, fc_factor=amp**2,
                    fc_weight=fc, weight=weight, total_weight=total, missing_weight=max(0., float(missing)),
                    **extra)

    def spectrum(self, grid_ev, *, temperature=0., gamma_ev=.01, sigma_ev=0.,
                 axis='energy', backend='cpu'):
        """Untruncated thermal trace, broadened to spectral strength per eV.

        Supply increasing signed eV grid points, Lorentz HWHM gamma_ev
        and Gaussian standard deviation sigma_ev. At least one width is
        positive. integrated_weight covers only the requested interval.
        """
        vibronic._check_backend(backend)
        sign = self._axis(axis)
        grid = vibrations._real(grid_ev, 'grid_ev')
        if grid.ndim != 1 or len(grid) < 2 or np.any(np.diff(grid) <= 0.):
            raise ValueError('supply at least two strictly increasing energies in eV')
        gamma, sigma = vib._widths(gamma_ev, sigma_ev)
        kt, _, total = self._thermal(temperature)
        g, f, k, overlap = self._modes
        deriv = self._factors[1:] if self.dyson_gram is not None else None
        # Detune on the host before converting to cm^-1. A constant
        # translation of the spectrum cannot change the required time span.
        detuning = (sign*grid[::sign] - self.e00_ev)*_WN_PER_EV
        density, area, points = vibronic._integrate(
            g, f, k, self._factors[0], overlap, deriv, 0., detuning, kt,
            gamma*_WN_PER_EV, sigma*_WN_PER_EV, backend=backend, unweighted=True)
        with np.errstate(over='ignore', invalid='ignore'):
            signal = density[::sign, 0]*_WN_PER_EV
            fc = signal.copy() if deriv is None else density[::sign, 2]*(self.pole_strength*_WN_PER_EV)
        if not np.isfinite(signal).all() or not np.isfinite(fc).all() or not np.isfinite(area[0]):
            raise ArithmeticError('nonfinite spectrum, check the strengths, derivatives and widths')
        return dict(grid_ev=grid, axis=axis, sector=self.sector, channel=self.channel,
                    pole_strength=self.pole_strength, density=signal, fc_density=fc,
                    integrated_weight=float(area[0]), total_weight=total,
                    temperature=temperature, gamma_ev=gamma, sigma_ev=sigma,
                    quadrature_points=points, spectral_backend=backend)
