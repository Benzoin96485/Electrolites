"""Stochastic 57Fe absorption with instantaneous jumps between hyperfine fields.

Rates in s^-1, fields in T, isomer shifts and widths in mm/s. The electronic
process is a finite-state stationary continuous-time Markov chain. Nuclear
coherences survive the jumps in fixed laboratory coordinates.
See docs/M3_MOSSBAUER_DYNAMICS.md.
"""
import numpy as np
from scipy.linalg import block_diag, expm

from . import _mossbauer_nuclear as nm
from ._magrelax_kinetics import Population
from ._population import host


def angular_per_mm_s(isotope=nm.FE57):
    """Angular splitting in rad/s corresponding to one mm/s of Doppler shift."""
    if not isinstance(isotope, nm.Fe57):
        raise TypeError('specify a Fe57 isotope')
    return 2*np.pi*1.e6*isotope.mhz_per_mm_s


def _kinetics(rates, stationary, n):
    q = nm._array(rates, (n, n), 'column generator')
    p = nm._array(stationary, (n,), 'stationary weights')
    if np.any(p < 0.) or abs(p.sum()-1.) > 1.e-10:
        raise ValueError('give normalized, nonnegative stationary probabilities')
    off = q.copy()
    np.fill_diagonal(off, 0.)
    if np.any(off < 0.) or np.any(abs(q.sum(axis=0)) > 1.e-12*abs(q).sum(axis=0)):
        raise ValueError('give a column generator with nonnegative off-diagonal rates')
    if np.any(abs(q @ p) > 1.e-10*(abs(q) @ p)):
        raise ValueError('initial electronic populations must be stationary')
    return q, p/p.sum()


class Switching:
    """Classical electronic configurations with a common nuclear basis.

    Each site is a dictionary from mossbauer.analyze or a dictionary with
    V (EFG in au), field_t, and isomer_shift_mm_s. The column generator
    has entries Q[i,j] for jumps j -> i. Specify the stationary mixture
    explicitly, including the fractions of disconnected classes.
    """

    def __init__(self, sites, generator_per_s, stationary, *, isotope=None, memory_mb=256.):
        sites = tuple(sites)
        n = len(sites)
        if not sites:
            raise ValueError('supply electronic configurations')
        self._memory = int(nm._number(memory_mb, 'memory_mb')*1.e6)
        if self._memory < 16*(8*n)**2*8:
            raise MemoryError('dense stochastic Liouville problem exceeds memory_mb')
        self.generator_per_s, self.stationary = _kinetics(generator_per_s, stationary, n)
        states = [nm._site(s, None, None, isotope) for s in sites]
        self.isotope = states[0][0]['isotope']
        if any(s[0]['isotope'] != self.isotope for s in states):
            raise ValueError('all configurations must describe the same isotope')
        self.field_t = np.stack([b for _, b, _ in states])
        self.efg_au = np.stack([p['V'] for p, _, _ in states])
        self.shifts_mm_s = np.array([c for _, _, c in states])
        self._scale = angular_per_mm_s(self.isotope)
        # Equal nuclear ground populations. The common integrated area
        # 2/3 is divided out for every beam polarization.
        self._read = np.tile(nm._m1().reshape(3, 8).T, (n, 1))
        self._source = .75*np.repeat(self.stationary, 8)[:, None]*self._read
        self._jumps = np.kron(self.generator_per_s/self._scale, np.eye(8))

    @classmethod
    def from_population(cls, sites, population, **options):
        """Attach one nuclear Hamiltonian per electronic population state."""
        if not isinstance(population, Population):
            raise TypeError('give magrelax population dynamics')
        return cls(sites, population.generator, population.equilibrium, **options)

    @classmethod
    def from_hyperfine(cls, site, population, spins, *, a_mhz=None, shift_mm_s=None,
                       applied_field_t=(0., 0., 0.), isotope=None, **options):
        """Construct each field from a diagonal spin expectation and a ground-state A.

        spins has shape (states, 3) in the declared electronic kinetic
        basis. By default read A from a mossbauer.analyze result obtained
        with spin. New fields replace the site's reference field.
        """
        p, applied, center = nm._site(site, applied_field_t, shift_mm_s, isotope)
        if not isinstance(population, Population):
            raise TypeError('give magrelax population dynamics')
        if a_mhz is None:
            if not isinstance(site, dict) or 'hfc' not in site:
                raise ValueError('provide a_mhz or an analyzed site with hfc')
            if p['isotope'] != site.get('isotope', nm.FE57):
                raise ValueError('provide a_mhz for the new isotope')
            a_mhz = site['hfc']['A']
        s = nm._array(spins, (len(population.equilibrium), 3), 'state spin expectations')
        fields = [nm.field_from_hfc(a_mhz, x, isotope=p['isotope']) for x in s]
        sites = [dict(p, field_t=b+applied, isomer_shift_mm_s=center) for b in fields]
        return cls.from_population(sites, population, **options)

    def _liouville(self, external):
        # Stack each 4 by 2 transition coherence in row-major order.
        hg, he = nm._hamiltonians(self.isotope, self.efg_au, self.field_t+external)
        freq = [np.kron(e, np.eye(2))-np.kron(np.eye(4), g.T)
                for g, e in zip(hg, he, strict=True)]
        operator = block_diag(*freq)/self.isotope.mhz_per_mm_s
        operator[np.diag_indices(len(operator))] += np.repeat(self.shifts_mm_s, 8)
        return self._jumps-1j*operator

    def _probe(self, projector):
        return self._read.conj() @ projector

    def coherence(self, time_s, *, direction=None, polarization=None):
        """Unit-normalized correlation before the common lifetime broadening."""
        time = host(time_s)
        t = nm._array(time, time.shape, 'times')
        if np.any(t < 0.) or not t.size:
            raise ValueError('give nonnegative times')
        probe = self._probe(nm._projector(direction, polarization))
        g = self._liouville(np.zeros(3))*self._scale
        values = [np.sum(probe*(expm(g*x) @ self._source)) for x in t.ravel()]
        return np.array(values).reshape(t.shape)

    def _profile(self, x, gamma, external, projector):
        g = self._liouville(external)
        probe = self._probe(projector)
        # Solve directly even at the coalescence of relaxation poles.
        m = len(g)
        count = max(1, min(2048, self._memory//(8*16*m*m)))
        eye = np.eye(m)
        result = np.empty_like(x)
        for start in range(0, len(x), count):
            sl = slice(start, start+count)
            lhs = (gamma-1j*x[sl, None, None])*eye-g
            rhs = np.broadcast_to(self._source, (len(x[sl]), m, 3))
            solved = np.linalg.solve(lhs, rhs)
            result[sl] = np.einsum('ij,nij->n', probe, solved).real/np.pi
        return result

    def spectrum(self, grid_mm_s, *, fwhm_mm_s=.194, direction=None, polarization=None):
        """Thin-absorber density per mm/s. No direction averages a co-rotating powder."""
        x, gamma, _ = nm._profile_grid(grid_mm_s, fwhm_mm_s, 0.)
        p = nm._projector(direction, polarization)
        return self._profile(x, gamma, np.zeros(3), p)

    def powder(self, grid_mm_s, applied_field_t, *, fwhm_mm_s=.194,
               direction=(0., 0., 1.), polarization=None, order=12):
        """Random powder with an extra laboratory-fixed field and beam.

        The applied field acts on the nuclei only. Use precomputed
        orientation-resolved kinetics if it also changes electronic rates.
        """
        x, gamma, _ = nm._profile_grid(grid_mm_s, fwhm_mm_s, 0.)
        b, w, p, _ = nm._orientations(np.zeros(3), applied_field_t, direction, polarization, order)
        out = np.zeros_like(x)
        for v, weight, proj in zip(b, w, p, strict=True):
            out += weight*self._profile(x, gamma, v, proj)
        return out
