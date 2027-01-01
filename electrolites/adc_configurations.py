"""Spin-resolved single and double configurations in neutral ADC(2).

See docs/M3_ADC_CONFIGURATIONS.md for signs, normalization and repeated
levels. The public analysis uses the published host eigenvectors.
"""
from dataclasses import dataclass
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
from pyscf.adc import radc

from . import adc_population, radc_count, uadc_count, uadc_population
from ._population import array_module, host

__all__ = ['analyze', 'Orbital', 'Configuration', 'Group']


class Orbital(NamedTuple):
    """Spin ('alpha' or 'beta') and original zero-based MO index."""
    spin: str
    index: int


@dataclass(frozen=True)
class Configuration:
    """One excitation operator in canonical spin-orbital order."""
    holes: tuple
    particles: tuple
    amplitude: float | None
    weight: float

    @property
    def channel(self):
        if len(self.holes) == 1:
            return self.holes[0].spin
        return ''.join(i.spin[0] for i in self.holes)


@dataclass(frozen=True)
class Group:
    """Projector weights for a complete spectral group, summed over levels."""
    indices: tuple
    energies: tuple
    entries: tuple
    channels: dict
    hole_weights: tuple
    particle_weights: tuple

    @property
    def singles(self):
        return self.channels['alpha']+self.channels['beta']

    @property
    def doubles(self):
        return self.channels['aa']+self.channels['ab']+self.channels['bb']

    @property
    def retained(self):
        return sum((entry.weight for entry in self.entries), 0.)

    @property
    def omitted(self):
        return max(0., self.singles+self.doubles-self.retained)


def _groups(adc, indices, restricted):
    e = adc.E
    report = getattr(adc, 'rank_check', None)
    if report is None:
        report = (radc_count if restricted else uadc_count).audit(adc)
    if not report['complete'] or not np.array_equal(report['order'], np.arange(len(e))):
        raise ValueError('a complete low-energy ADC window is required')
    groups = {}
    for (i, j), (low, high) in zip(report['observed'], report['bounds'], strict=True):
        if not low <= e[i] <= e[j-1] <= high:
            raise ValueError('energies changed after the spectral rank check')
        group = tuple(range(int(i), int(j)))
        groups.update(dict.fromkeys(group, group))
    try:
        selected = tuple(range(len(e))) if indices is None else tuple(indices)
    except TypeError as exc:
        raise ValueError('provide a sequence of root indices') from exc
    if not selected or any(isinstance(i, bool) or not isinstance(i, Integral)
                           or i not in groups for i in selected) or len(set(selected)) != len(selected):
        raise ValueError('select distinct computed zero-based root indices')
    return tuple(dict.fromkeys(groups[i] for i in selected))


def _orbitals(adc, restricted):
    occupations = adc._scf.mo_occ
    masks = adc.get_frozen_mask()
    original, current = adc._scf.mo_coeff, adc._adc_es.mo_coeff
    if restricted:
        occupations, masks = (occupations,)*2, (masks,)*2
        original, current = (original,)*2, (current,)*2
    occupied, virtual, nmo = [], [], []
    for occ, active, source, kept in zip(occupations, masks, original, current, strict=True):
        occ, active = host(occ), host(active)
        if not np.array_equal(host(source)[:, active], host(kept)):
            raise ValueError('active orbitals changed after the ADC solve')
        occupied.append(np.flatnonzero(active & (occ > 0)))
        virtual.append(np.flatnonzero(active & (occ == 0)))
        nmo.append(len(occ))
    return occupied, virtual, nmo


def _blocks(vectors, restricted, occupied, virtual):
    """Each block has two leading axes for hole lists and particle lists.

    Like-spin packed rows and columns both use the lower triangle. Reverse
    both pairs to report increasing indices without a sign change.
    """
    width = vectors.shape[1]
    cursor = 0

    def take(n, m):
        nonlocal cursor
        stop = cursor+n*m
        block = vectors[cursor:stop].reshape(n, m, width)
        cursor = stop
        return block

    def mixed(x):
        a, b = x
        return (0, np.repeat(a, len(b))), (1, np.tile(b, len(a)))

    def pairs(x, spin):
        i, j = np.tril_indices(len(x[spin]), -1)
        return ((spin, x[spin][j]), (spin, x[spin][i])), i, j

    def singles(x, spin):
        return ((spin, x[spin]),)

    h, p = mixed(occupied), mixed(virtual)
    no, nv = len(occupied[0]), len(virtual[0])
    if restricted:
        single = take(no, nv)/np.sqrt(2.)
        doubles = take(no*no, nv*nv)/np.sqrt(2.)
        tensor = doubles.reshape(no, no, nv, nv, width)
    for spin, name in enumerate(('alpha', 'beta')):
        if not restricted:
            single = take(len(occupied[spin]), len(virtual[spin]))
        yield name, singles(occupied, spin), singles(virtual, spin), single
    for name, spin in (('aa', 0), ('ab', None), ('bb', 1)):
        if spin is None:
            if not restricted:
                doubles = take(len(h[0][1]), len(p[0][1]))
            yield name, h, p, doubles
            continue
        holes, i, j = pairs(occupied, spin)
        particles, a, b = pairs(virtual, spin)
        if restricted:
            like = (tensor[i[:, None], j[:, None], a, b]
                    - tensor[i[:, None], j[:, None], b, a])
        else:
            like = take(len(i), len(a))
        yield name, holes, particles, like
    if cursor != len(vectors):
        raise ValueError('inconsistent active ADC dimensions')


def _collect(group, nmo, blocks, minimum, entry_type):
    """Projector diagonals and one-orbital marginals of ordered spin blocks."""
    holes, particles = ([np.zeros(n) for n in nmo] for _ in range(2))
    gram = np.zeros((len(group), len(group)))
    channels, entries = {}, []

    def labels(key, index):
        return tuple(Orbital(('alpha', 'beta')[s], int(x[index])) for s, x in key)

    for name, h, p, data in blocks:
        flat = data.reshape(-1, len(group))
        gram += flat.T @ flat
        weights = np.einsum('ijk,ijk->ij', data, data)
        channels[name] = float(weights.sum())
        for mapping, counts, values in ((h, holes, weights.sum(axis=1)),
                                        (p, particles, weights.sum(axis=0))):
            for spin, index in mapping:
                np.add.at(counts[spin], index, values)
        keep = (weights > 0.) & (weights >= minimum*minimum)
        for i, a in zip(*np.nonzero(keep)):
            amplitude = float(data[i, a, 0]) if len(group) == 1 else None
            entries.append(entry_type(labels(h, i), labels(p, a), amplitude, float(weights[i, a])))
    if not np.allclose(gram, np.eye(len(group)), atol=1.e-7, rtol=0.):
        raise ValueError('expected orthonormal physical configurations')
    entries.sort(key=lambda x: (-x.weight, x.holes, x.particles))
    return tuple(entries), channels, tuple(holes), tuple(particles)


def _character(adc, group, restricted, orbitals, minimum):
    occupied, virtual, nmo = orbitals
    blocks = _blocks(adc.U[:, list(group)], restricted, occupied, virtual)
    data = _collect(group, nmo, blocks, minimum, Configuration)
    return Group(group, tuple(map(float, adc.E[list(group)])), *data)


def _threshold(min_amplitude):
    if (isinstance(min_amplitude, bool) or not isinstance(min_amplitude, Real)
            or not np.isfinite(min_amplitude) or not 0 <= min_amplitude <= 1):
        raise ValueError('min_amplitude must be finite and between zero and one')
    return float(min_amplitude)


def _validated(adc, indices):
    """Share original labels, group selection and eigenvector checks."""
    es = adc._adc_es
    restricted = isinstance(adc, radc.RADC)
    if (adc.E.ndim != 1 or not len(adc.E) or adc.U.ndim != 2 or adc.U.shape[1] != len(adc.E)
            or adc.U.dtype.kind != 'f' or not np.isfinite(adc.U).all()
            or not np.isfinite(adc.E).all() or not np.array_equal(adc.E, host(es.E))):
        raise ValueError('inconsistent ADC spectrum')
    orbitals = _orbitals(adc, restricted)
    groups = _groups(adc, indices, restricted)
    selected = [i for group in groups for i in group]
    if not np.array_equal(adc.U[:, selected], host(es.U[:, selected])):
        raise ValueError('published and solver eigenvectors differ')
    if hasattr(adc, 'configuration_indices'):
        omitted = np.ones(len(adc.U), dtype=bool)
        omitted[adc.configuration_indices] = False
        if np.any(abs(adc.U[np.ix_(omitted, selected)]) > 1.e-10):
            raise ValueError('amplitudes outside the selected CVS space')
    if restricted:
        adc_population._check_roots(es, selected, recheck=True)
    else:
        uadc_population._check_roots(adc, array_module(es.U), es, selected)
    return restricted, orbitals, groups


def analyze(adc, indices=None, *, min_amplitude=.1):
    """Return complete neutral ADC(2) configuration groups in request order.

    indices addresses zero-based roots. Selecting one member returns the
    whole audited group once. For a single state the coefficient is signed
    in the stored MO and state phases. For a multiplet only the projector
    weight is well-defined. min_amplitude filters by its square root.
    Zero includes all nonzero configurations. Spin totals and orbital
    marginals always include the full group regardless of the threshold.
    """
    minimum = _threshold(min_amplitude)
    es = getattr(adc, '_adc_es', None)
    if (getattr(es, 'method_type', None) != 'ee' or getattr(adc, 'method', '') != 'adc(2)'
            or getattr(adc, 'U', None) is None or getattr(adc, 'E', None) is None):
        raise ValueError('provide a completed neutral adc_ee.solve result')
    restricted, orbitals, groups = _validated(adc, indices)
    return tuple(_character(adc, group, restricted, orbitals, minimum)
                 for group in groups)
