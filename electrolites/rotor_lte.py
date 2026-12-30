"""Spontaneous emission and LTE absorption of low-J rotor lines (I13).

Use rotor_lines.spectrum or rotor_lines.band for spin-free line strengths.
See M3_ROTOR_LTE.md for the normalization and unit conventions.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.constants import Boltzmann, Planck, c, e, epsilon_0, physical_constants

from .anharmonic import CM, _number
from .vibrational_average import _array

__all__ = ['einstein_a', 'absorption']

_C = 100*c  # cm/s
_C2 = Planck*_C/Boltzmann  # cm K
_EA0 = e*physical_constants['Bohr radius'][0]  # C m
# NIST E1 rate for a line strength in (e a0)^2 and a wavenumber in cm^-1.
_E1 = 16*np.pi**3*(100**3)*_EA0**2/(3*Planck*epsilon_0)


@dataclass(frozen=True)
class _Lines:
    energy: np.ndarray  # level energies above the lower zero in cm^-1
    degeneracy: np.ndarray  # magnetic projections and multiplet partners
    edge: np.ndarray  # last J in each finite manifold
    nlower: int
    lower: np.ndarray
    upper: np.ndarray
    wavenumber: np.ndarray
    strength: np.ndarray

    def rates(self):
        return _E1*self.wavenumber**3*self.strength/self.degeneracy[self.upper]


def _integers(a, name):
    a = np.asarray(a)
    if (a.ndim != 1 or a.dtype.kind not in 'iu' or np.any(a < 0)
            or np.any(a > np.iinfo(np.intp).max)):
        raise ValueError(f'{name} must be a vector of nonnegative integers')
    return a.astype(np.intp, copy=False)


def _levels(data):
    if not isinstance(data, Mapping):
        raise ValueError('supply the levels returned by rotor_lines')
    j = _integers(data.get('j'), 'j')
    g = _integers(data.get('degeneracy'), 'degeneracy')
    energy = _array(data.get('energy'), 'level energy', j.shape)
    if (g.shape != j.shape or np.any(g < 1) or np.any(energy < 0.)
            or j[0] != 0 or energy[0] != 0.):
        raise ValueError('expected rotor levels with positive degeneracy and a zero ground level')
    return energy, g, j == j.max()


def _lines(s):
    """Concatenate distinct manifolds once, including all dark levels."""
    if not isinstance(s, Mapping):
        raise ValueError('supply a rotor_lines spectrum or band')
    lo = _integers(s.get('lower'), 'lower')
    hi = _integers(s.get('upper'), 'upper')
    if 'levels' in s:
        energy, g, edge = _levels(s['levels'])
        nlower = nupper = energy.size
    else:
        lower = _levels(s.get('lower_levels'))
        upper = _levels(s.get('upper_levels'))
        origin = _number(s.get('origin'), 'origin')
        if not origin:
            raise ValueError('origin must be positive')
        nlower, nupper = lower[0].size, upper[0].size
        energy = np.concatenate([lower[0], upper[0]+origin])
        g, edge = (np.concatenate([a, b]) for a, b in zip(lower[1:], upper[1:]))
    if lo.shape != hi.shape or np.any(lo >= nlower) or np.any(hi >= nupper):
        raise ValueError('invalid transition level indices')
    if nlower != energy.size:
        hi = hi+nlower
    nu = (energy[hi]-energy[lo])*CM
    strength = np.asarray(s.get('strength'))
    if (strength.shape != lo.shape or strength.dtype.kind not in 'iuf'
            or not np.isfinite(strength).all() or np.any(strength < 0.)):
        raise ValueError('expected a finite nonnegative strength for every line')
    w = np.asarray(s.get('wavenumber'))
    if (w.shape != lo.shape or w.dtype.kind not in 'iuf'
            or not np.isfinite(nu).all() or np.any(nu <= 0.)
            or not np.allclose(nu, w, rtol=1.e-12, atol=0.)):
        raise ValueError('positive wavenumbers must agree with the level differences')
    return _Lines(energy*CM, g, edge, nlower, lo, hi, nu, strength)


def einstein_a(lines):
    """Spontaneous E1 decay rate in s^-1, in the order of the absorption lines.

    Averages over the upper multiplet and sums all lower magnetic substates
    and polarizations. A common spin multiplicity cancels from the rate.
    """
    return _lines(lines).rates()


def _exponent(energy, t):
    """c2 E/T for a vector in cm^-1, including the zero-temperature limit."""
    x = np.full((len(t), len(energy)), np.inf)
    x[:, energy == 0.] = 0.
    with np.errstate(over='ignore'):
        return np.divide(_C2*energy, t[:, None], where=t[:, None] > 0., out=x)


def absorption(lines, temperature, *, partition, abundance=1., spin_weight=1,
               energy_offset=0.):
    """Integrated net LTE absorption in cm/molecule for rotor_lines results.

    temperature is a nonnegative scalar or vector in K. Give partition='model'
    for a population conditional on all returned levels, including dark levels.
    Alternatively give a positive external partition sum for each temperature,
    using the same state weights and energy zero. With external sums,
    energy_offset in Eh raises all levels above the partition reference.
    spin_weight is a common positive integer for spectator spins. abundance
    is the isotopologue fraction in [0,1], unity for a pure sample.

    The last axis of intensity follows the line order. lower_population and
    upper_population follow the two level tables (one common table for pure
    rotation). edge_population measures the occupancy of the highest included
    J of each manifold, summed over manifolds. It is not a tail bound.
    """
    data = _lines(lines)
    temperature = _array(temperature, 'temperature')
    if temperature.ndim > 1 or np.any(temperature < 0.):
        raise ValueError('temperature must be a nonnegative scalar or vector in K')
    t = temperature.reshape(-1)
    abundance = _number(abundance, 'abundance')
    if abundance > 1.:
        raise ValueError('abundance must be between zero and one')
    if (isinstance(spin_weight, bool) or not isinstance(spin_weight, Integral)
            or spin_weight < 1):
        raise ValueError('spin_weight must be a positive integer')
    offset = _number(energy_offset, 'energy_offset')
    if isinstance(partition, str) and (partition != 'model' or offset):
        raise ValueError("use partition='model' with zero energy_offset or supply external sums")
    # ExoCross, Eqs. (1)-(2). The lower/upper energy arrays of a band are
    # distinct manifolds. For pure rotation the levels enter the sum once.
    g = data.degeneracy*float(spin_weight)
    weights = g*np.exp(-_exponent(data.energy+offset*CM, t))
    model = weights.sum(axis=1)
    if isinstance(partition, str):
        q = model
    else:
        q = _array(partition, 'partition', temperature.shape).reshape(-1)
        if np.any(q <= 0.) or np.any(q < model*(1.-1.e-10)):
            raise ValueError('external partition must be positive and include all model levels')
    population = weights/q[:, None]
    # Evaluate A/nu^2 directly with the upper degeneracy cancelled. expm1
    # preserves net absorption for h nu << kT.
    stimulated = -np.expm1(-_exponent(data.wavenumber, t))
    per_state = population[:, data.lower]/data.degeneracy[data.lower]
    net = abundance*_E1/(8*np.pi*_C)*data.wavenumber*data.strength*per_state*stimulated

    def rows(values):
        return values.reshape(temperature.shape+(values.shape[-1],))

    return dict(temperature=temperature, einstein_a=data.rates(), intensity=rows(net),
                lower_weight=g[data.lower], upper_weight=g[data.upper],
                lower_population=rows(population[:, :data.nlower]),
                upper_population=rows(population[:, data.nlower:] if data.nlower < g.size
                                      else population),
                partition=q.reshape(temperature.shape),
                model_partition=model.reshape(temperature.shape),
                edge_population=population[:, data.edge].sum(axis=1).reshape(temperature.shape),
                abundance=abundance)
