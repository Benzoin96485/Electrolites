"""Spin configurations in IP-, CVS-IP- and EA-ADC(2) pole groups.

See docs/M3_ADC_ION_CONFIGURATIONS.md for the phase and spin conventions.
"""
from dataclasses import dataclass

import numpy as np

from . import adc_configurations as neutral
from ._population import host
from .adc_configurations import Orbital

__all__ = ['analyze', 'Orbital', 'Configuration', 'Group']


@dataclass(frozen=True)
class Configuration:
    """One ordered spin excitation relative to the reference determinant."""
    holes: tuple
    particles: tuple
    amplitude: float | None
    weight: float

    @property
    def family(self):
        if not self.particles:
            return '1h'
        if not self.holes:
            return '1p'
        return '2h1p' if len(self.holes) == 2 else '2p1h'

    @property
    def spin(self):
        """Net removed or added electron spin."""
        major, minor = (self.holes, self.particles) if len(self.holes) > len(self.particles) else (
            self.particles, self.holes)
        if minor and major[0].spin == minor[0].spin:
            return major[1].spin
        return major[0].spin

    @property
    def channel(self):
        """Main spin, or net spin followed by the spin of the additional pair."""
        if not (self.holes and self.particles):
            return self.spin
        pair = self.holes if len(self.holes) == 1 else self.particles
        return self.spin[0]+pair[0].spin[0]


@dataclass(frozen=True)
class Group:
    """Weights for a complete group. Pole strength includes both RHF partners."""
    indices: tuple
    energies: tuple
    sector: str
    pole_strength: float
    entries: tuple
    channels: dict
    hole_weights: tuple
    particle_weights: tuple

    @property
    def main(self):
        return self.channels['alpha']+self.channels['beta']

    @property
    def satellite(self):
        return sum(self.channels[key] for key in ('aa', 'ab', 'ba', 'bb'))

    @property
    def retained(self):
        return sum((entry.weight for entry in self.entries), 0.)

    @property
    def omitted(self):
        return max(0., self.main+self.satellite-self.retained)


def _blocks(vectors, restricted, main, other, ea):
    """One primary or paired index list and the opposite particle or hole."""
    width = vectors.shape[1]
    cursor = 0

    def take(n, m):
        nonlocal cursor
        stop = cursor+n*m
        data = vectors[cursor:stop].reshape(n, m, width)
        cursor = stop
        return data

    def block(label, pairs, opposite, data):
        # The extra index precedes the pair in the storage of both sectors.
        if ea:
            return label, opposite, pairs, data
        return label, pairs, opposite, data.swapaxes(0, 1)

    def mixed(first):
        x, y = main[first], main[1-first]
        pairs = ((first, np.repeat(x, len(y))), (1-first, np.tile(y, len(x))))
        return pairs if first == 0 else pairs[::-1]

    def like(spin):
        i, j = np.tril_indices(len(main[spin]), -1)
        ordered = ((spin, main[spin][j]), (spin, main[spin][i]))
        return ordered, i, j

    # M_s=+1/2 at the RHF limit removes beta or adds alpha.
    partner = int(not ea)
    for spin, name in enumerate(('alpha', 'beta')):
        if not restricted or spin == partner:
            yield block(name, ((spin, main[spin]),), (), take(1, len(main[spin])))
    if restricted:
        spin, spectator = partner, 1-partner
        n, m = len(main[spin]), len(other[spin])
        tensor = take(m, n*n).reshape(m, n, n, width)
        pairs, i, j = like(spin)
        # Increasing pairs use opposite phases for a created or
        # annihilated pair. The mixed spin tensor has alpha first.
        phase = 1. if ea else -1.
        same = phase*(tensor[:, j, i]-tensor[:, i, j])
        unlike = phase*tensor.reshape(m, n*n, width)
        yield block('aa' if ea else 'bb', pairs, ((spin, other[spin]),), same)
        yield block('ab' if ea else 'ba', mixed(0), ((spectator, other[spectator]),), unlike)
    else:
        for spin, partner, name in ((0, 0, 'aa'), (0, 1, 'ab'), (1, 0, 'ba'), (1, 1, 'bb')):
            if spin == partner:
                pairs, i, _ = like(spin)
                phase = -1. if ea else 1.
            else:
                # PySCF stores the spectator first in IP and last in EA.
                first = spin if ea else partner
                pairs = mixed(first)
                phase = 1. if spin == 0 else -1.
            data = take(len(other[partner]), len(pairs[0][1]))
            yield block(name, pairs, ((partner, other[partner]),), phase*data)
    if cursor != len(vectors):
        raise ValueError('inconsistent active charged dimensions')


def _character(adc, group, restricted, orbitals, minimum):
    occupied, virtual, nmo = orbitals
    ea = adc.method_type == 'ea'
    main, other = (virtual, occupied) if ea else (occupied, virtual)
    blocks = _blocks(adc.U[:, list(group)], restricted, main, other, ea)
    entries, channels, holes, particles = neutral._collect(group, nmo, blocks, minimum, Configuration)
    for key in ('alpha', 'beta', 'aa', 'ab', 'ba', 'bb'):
        channels.setdefault(key, 0.)
    if not restricted:
        for name in ('alpha', 'beta'):
            total = channels[name]+channels[name[0]+'a']+channels[name[0]+'b']
            target = sum(adc.spin_channels[i] == name for i in group)
            if not abs(total-target) < 1.e-7:
                raise ValueError('configuration weights disagree with the charged spin sector')
    k = list(group)
    return Group(group, tuple(map(float, adc.E[k])), adc.method_type, float(sum(adc.P[k])),
                 entries, channels, holes, particles)


def analyze(adc, indices=None, *, min_amplitude=.1):
    """Analyze complete groups returned by adc_charged.solve.

    Select distinct zero-based root indices. A repeated-energy group is
    returned once in order of first request. Its weights are projector
    diagonals summed over its members. An isolated state's coefficient
    is signed in the stored root and MO phases. The cutoff filters the
    displayed entries by square root of weight. Spin and orbital totals
    always cover the full group. RHF represents the M_s=+1/2 member of
    each doublet. Its physical pole strength counts both partners.
    """
    minimum = neutral._threshold(min_amplitude)
    es = getattr(adc, '_adc_es', None)
    if (getattr(es, 'method_type', None) not in ('ip', 'ea')
            or getattr(adc, 'method_type', None) != es.method_type
            or getattr(adc, 'method', '') != 'adc(2)' or getattr(adc, 'rank_check', None) is None
            or not hasattr(adc, 'pole_groups')):
        raise ValueError('provide a completed adc_charged.solve window')
    if (adc.P.shape != adc.E.shape or not np.isfinite(adc.P).all()
            or not np.array_equal(adc.P, host(es.P))):
        raise ValueError('inconsistent charged pole strengths')
    restricted, orbitals, groups = neutral._validated(adc, indices)
    poles = {g.indices: g for g in adc.pole_groups}
    for group in groups:
        if group not in poles or not np.isclose(
                poles[group].pole_strength, adc.P[list(group)].sum(), atol=1.e-8, rtol=0.):
            raise ValueError('inconsistent charged pole groups')
    return tuple(_character(adc, group, restricted, orbitals, minimum) for group in groups)
