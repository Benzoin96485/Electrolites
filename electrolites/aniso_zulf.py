"""Zero- to ultralow-field NMR, including coherent field transfer.

Isotropic liquid-state Hamiltonian, signed gyromagnetic ratios and a
phase-sensitive magnetization trace. Use Hz, seconds, tesla and ppm.
See docs/M3_ANISO_ZULF.md.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from math import prod

import numpy as np
from scipy.constants import h, k
from scipy.linalg import expm

from . import aniso, aniso_hyperfine_epr as hf
from ._population import host
from .aniso_endor import _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import MU_N_MHZ_T, _integer
from .aniso_zeem import _blocks
from .nmr_spectrum import _coupling_matrix

__all__ = ['ZULF', 'Spectrum']


def _axis(axis):
    direction = _real(axis, 'axis')
    length = np.linalg.norm(direction)
    if direction.shape != (3,) or not np.isfinite(length) or length < 1.e-12:
        raise ValueError('supply a nonzero Cartesian axis')
    return direction/length


def _sites(sites, n):
    values = [_integer(i, 'spin index', 0) for i in sites]
    if not values or max(values) >= n or len(set(values)) != len(values):
        raise ValueError('select distinct spins with valid indices')
    return values


def _adjoint(a):
    return a.conj().swapaxes(-1, -2)


def _ordered_product(unitaries, xp):
    # Chronological list, latest operator acts on the left.
    while len(unitaries) > 1:
        n = len(unitaries)//2
        pairs = unitaries[1::2] @ unitaries[:2*n:2]
        if len(unitaries) % 2:
            pairs = xp.concatenate([pairs, unitaries[-1:]])
        unitaries = pairs
    return unitaries[0]


@dataclass(frozen=True)
class Spectrum:
    """DC and signed positive-frequency coefficients in nuclear magnetons."""
    dc: float
    frequency_hz: np.ndarray
    amplitude: np.ndarray

    def trace(self, time_s):
        """Real signal with the convention Re[a exp(-2 pi i f t)]."""
        t = np.atleast_1d(_real(time_s, 'time'))
        if t.ndim != 1:
            raise ValueError('supply one time or a vector of times')
        y = np.empty(len(t))
        batch = max(1, 2**19//max(1, len(self.amplitude)))
        for i in range(0, len(t), batch):
            phase = -2j*np.pi*np.outer(t[i:i+batch], self.frequency_hz)
            y[i:i+batch] = self.dc+(np.exp(phase) @ self.amplitude).real
        return y


class ZULF:
    """Exact scalar J couplings and signed nuclear Zeeman terms.

    spins, g_factors and optional shielding_ppm are ordered by site.
    couplings_hz is a symmetric matrix or a dict mapping pairs of site
    indices to isotropic couplings. All densities are in this same order.
    """
    def __init__(self, spins, g_factors, couplings_hz, *, shielding_ppm=None, max_states=256):
        self._dims = [hf._dimension(spin) for spin in spins]
        self.dimension = prod(self._dims)
        n = len(self._dims)
        if not n or self.dimension > _integer(max_states, 'max_states'):
            raise ValueError('supply spins with combined dimension within max_states')
        g = _real(g_factors, 'g factors')
        sigma = np.zeros(n) if shielding_ppm is None else _real(shielding_ppm, 'shielding')
        if g.shape != (n,) or sigma.shape != (n,):
            raise ValueError('supply one g factor and shielding per nucleus')
        self.g_factors = g.copy()
        self.gamma_hz_t = (1.-1.e-6*sigma)*g*MU_N_MHZ_T*1.e6
        if isinstance(couplings_hz, Mapping):
            for pair, value in couplings_hz.items():
                i, j = pair
                _sites((i, j), n)
                _scalar(value, 'coupling')
        elif couplings_hz is not None:
            _real(couplings_hz, 'couplings')
        self.couplings_hz = _coupling_matrix(couplings_hz, n)
        if np.any(np.diag(self.couplings_hz)):
            raise ValueError('remove diagonal self couplings')
        self._spin = np.array([[aniso._embed(x, [i], self._dims)
                                for x in aniso._spin((d-1)/2)]
                               for i, d in enumerate(self._dims)])
        self._b = -np.einsum('s,saij->aij', self.gamma_hz_t, self._spin)
        self._j = np.zeros((self.dimension, self.dimension), complex)
        for i, j in zip(*np.nonzero(np.triu(self.couplings_hz, k=1)), strict=True):
            self._j += self.couplings_hz[i, j]*np.sum(self._spin[i] @ self._spin[j], axis=0)

    @classmethod
    def from_nmr(cls, result, sites, spins, *, shielding=None, max_states=256):
        """Use nmr.spin_spin and optional nmr.shielding result dictionaries.

        sites are atom indices in the order wanted for the new model.
        All chosen pairs must have been calculated. Supply the nuclear
        spins explicitly for the isotopes used to compute the couplings.
        """
        g = _real(host(result['g_factors']), 'g factors')
        selected = _sites(sites, len(g))
        index = {i: j for j, i in enumerate(selected)}
        data = host(result['J_iso']['total'])
        pairs = {(index[i], index[j]): value
                 for (i, j), value in zip(result['pairs'], data, strict=True)
                 if i in index and j in index}
        if len({tuple(sorted(p)) for p in pairs}) != len(selected)*(len(selected)-1)//2:
            raise ValueError('missing pair in nmr.spin_spin result')
        sigma = None
        if shielding is not None:
            source = dict(zip(shielding['atoms'], host(shielding['isotropic']), strict=True))
            if not set(selected).issubset(source):
                raise ValueError('missing shielding at selected nucleus')
            sigma = [source[i] for i in selected]
        return cls(spins, g[selected], pairs, shielding_ppm=sigma, max_states=max_states)

    def _density(self, density):
        a = np.asarray(density)
        if a.shape != self._j.shape or a.dtype.kind not in 'ifcu' or not np.isfinite(a).all():
            raise ValueError('supply a finite density matrix of the model dimension')
        a = a.astype(complex, copy=False)
        if (np.max(abs(a-_adjoint(a))) > 1.e-9 or a.trace().real > 1.+1.e-9
                or np.linalg.eigvalsh(a)[0] < -1.e-9):
            raise ValueError('expected a positive Hermitian density of trace at most one')
        return .5*(a+_adjoint(a))

    def hamiltonian(self, field_t):
        """Full laboratory-frame Hamiltonian divided by h, in Hz."""
        field = _real(field_t, 'field')
        if field.shape != (3,):
            raise ValueError('use a Cartesian field')
        return self._j+np.einsum('a,aij->ij', field, self._b)

    def thermal(self, field_t, temperature_k):
        """Normalized Boltzmann state including the full scalar coupling."""
        t = _scalar(temperature_k, 'temperature', positive=True)
        e, u = np.linalg.eigh(self.hamiltonian(field_t))
        weight = np.exp(-(e-e[0])*h/(k*t))
        return (u*(weight/weight.sum())) @ _adjoint(u)

    def _singlet(self, i, j):
        i, j = _sites((i, j), len(self._dims))
        if self._dims[i] != 2 or self._dims[j] != 2:
            raise ValueError('singlet preparation requires two spins one half')
        return .25*np.eye(self.dimension)-np.sum(self._spin[i] @ self._spin[j], axis=0)

    def singlet(self, i, j):
        """Singlet on a pair of spin-half nuclei, spectators fully mixed."""
        return self._singlet(i, j)*(4/self.dimension)

    def singlet_order(self, density, i, j):
        """Singlet population minus mean triplet population, retaining yield."""
        rho = self._density(density)
        return float((4*np.einsum('ij,ji->', rho, self._singlet(i, j))-rho.trace()).real/3)

    def moment(self, axis, sites=None):
        """Bare signed moment operator along a unit axis in nuclear magnetons."""
        select = list(range(len(self._dims))) if sites is None else _sites(sites, len(self._dims))
        return np.einsum('s,a,saij->ij', self.g_factors[select], _axis(axis), self._spin[select])

    def pulse(self, density, axis, angle_rad, *, sites=None):
        """Ideal active rotation, with the same angle at each selected spin."""
        rho = self._density(density)
        select = list(range(len(self._dims))) if sites is None else _sites(sites, len(self._dims))
        op = np.einsum('a,saij->ij', _axis(axis), self._spin[select])
        u = expm(-1j*_scalar(angle_rad, 'pulse angle')*op)
        return u @ rho @ _adjoint(u)

    def _eigen(self, field, atol_hz):
        e, u = np.linalg.eigh(self.hamiltonian(field))
        tol = max(_scalar(atol_hz, 'level tolerance', nonnegative=True),
                  8*np.finfo(float).eps*len(e)*max(abs(e)))
        for group in _blocks(e, tol):
            e[group] = e[group].mean()
        return e, u, tol

    def dephase(self, density, field_t, *, atol_hz=0.):
        """Infinite dwell average, preserving coherences inside degenerate spaces."""
        e, u, _ = self._eigen(field_t, atol_hz)
        rho = _adjoint(u) @ self._density(density) @ u
        return u @ np.where(e[:, None] == e, rho, 0.) @ _adjoint(u)

    def spectrum(self, density, field_t, axis, *, sites=None, atol_hz=0., cutoff=0.):
        """Phase-sensitive magnetization lines including degenerate interference."""
        e, u, tol = self._eigen(field_t, atol_hz)
        rho = _adjoint(u) @ self._density(density) @ u
        op = _adjoint(u) @ self.moment(axis, sites) @ u
        coeff = rho*op.T
        gaps = e[:, None]-e
        dc = float(coeff[gaps == 0.].sum().real)
        values = gaps[gaps > 0.]
        order = np.argsort(values)
        frequencies = values[order]
        amplitudes = 2.*coeff[gaps > 0.][order]
        cut = _scalar(cutoff, 'cutoff', nonnegative=True)
        f, a = [], []
        if len(frequencies):
            for sl in _blocks(frequencies, tol):
                value = amplitudes[sl].sum()
                if abs(value) > cut:
                    f.append(frequencies[sl].mean())
                    a.append(value)
        return Spectrum(dc, np.array(f), np.array(a, complex))

    def transfer(self, density, fields_t, durations_s, *, steps=1, backend='cpu', batch_size=512):
        """Evolve through piecewise linear Cartesian field changes.

        N+1 fields and N durations specify consecutive segments. Use
        duplicate fields for constant dwells and zero time for a sudden
        jump. steps is one positive midpoint count or one per segment.
        """
        rho = self._density(density)
        fields = _real(fields_t, 'fields')
        t = np.atleast_1d(_real(durations_s, 'durations'))
        if t.ndim != 1 or np.any(t < 0.) or fields.shape != (len(t)+1, 3):
            raise ValueError('supply N+1 fields and N nonnegative durations')
        counts = np.asarray(steps)
        if counts.ndim == 0:
            counts = np.full(len(t), counts)
        if counts.shape != t.shape or counts.dtype.kind not in 'iu' or min(counts) < 1:
            raise ValueError('supply one positive integer step count per duration')
        chunk = min(_integer(batch_size, 'batch size'), max(1, 2**21//self.dimension**2))
        if backend == 'cpu':
            xp = np
            solve = np.linalg.eigh
        elif backend == 'gpu':
            import cupy as xp
            import cupyx

            def solve(a):
                with cupyx.errstate(linalg='raise'):
                    return xp.linalg.eigh(a)
        else:
            raise ValueError('choose cpu or gpu backend')
        coupling = xp.asarray(self._j)
        zeeman = xp.asarray(self._b).reshape(3, -1)
        unitary = xp.eye(self.dimension, dtype=complex)
        for i, (duration, count) in enumerate(zip(t, counts, strict=True)):
            if not duration:
                continue
            start, stop = fields[i:i+2]
            count = 1 if np.array_equal(start, stop) else int(count)
            for first in range(0, count, chunk):
                index = np.arange(first, min(count, first+chunk))
                mid = start+(stop-start)*((index[:, None]+.5)/count)
                matrix = coupling+(xp.asarray(mid) @ zeeman).reshape(-1, *self._j.shape)
                e, v = solve(matrix)
                phases = xp.exp((-2j*np.pi*duration/count)*e)
                steps_u = (v*phases[:, None, :]) @ _adjoint(v)
                unitary = _ordered_product(steps_u, xp) @ unitary
        u = host(unitary)
        if not np.isfinite(u).all() or np.max(abs(_adjoint(u) @ u-np.eye(len(u)))) > 1.e-9:
            raise ArithmeticError('loss of unitarity during field transfer')
        return u @ rho @ _adjoint(u)
