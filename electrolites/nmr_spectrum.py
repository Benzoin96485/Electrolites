"""High-resolution NMR spectra from shieldings and spin-spin couplings.

:func:`simulate` diagonalizes the nuclear spin Hamiltonian of every coupled group of
nuclei and returns lines with quantum mechanical intensities. Groups of equivalent
nuclei enter as composite spins. Equations and validation: docs/M3_NMR_SPECTRUM.md.
"""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from math import prod
from numbers import Integral, Real

import numpy as np
from pyscf.data.elements import charge
from pyscf.data.nucprop import ISOTOPE_GYRO

from ._population import host

__all__ = ['chemical_shift', 'simulate', 'Spectrum']


def chemical_shift(shielding, reference):
    """Shift in ppm of a shielding against the shielding of the reference (both in ppm)."""
    if not np.isfinite(reference) or reference == 1e6:
        raise ValueError('invalid reference shielding')
    return (reference-np.asarray(shielding, dtype=float))/(1-1e-6*reference)


@dataclass
class Spectrum:
    """Lines of one isotope, sorted by the shift.

    ``frequency`` is its resonance frequency in MHz. ``intensity`` sums to the expected number of
    observed nuclei before thresholding. ``weights[line, group]`` divides it over
    ``groups`` (tuples of atoms) with the shifts ``shifts``.
    """
    nucleus: str
    frequency: float
    shift: np.ndarray
    intensity: np.ndarray
    weights: np.ndarray
    groups: list
    shifts: np.ndarray

    def curve(self, ppm=None, width=1., shape='lorentzian'):
        """(ppm, signal) with lines of the full width at half maximum ``width`` in Hz.

        The area on the full ppm axis is the sum of retained line intensities.
        """
        if not np.isfinite(width) or width <= 0:
            raise ValueError('width must be positive')
        if shape not in ('lorentzian', 'gaussian'):
            raise ValueError("shape: 'lorentzian' or 'gaussian'")
        w = width/self.frequency
        if ppm is None:
            centers = self.shift if len(self.shift) else self.shifts
            lo, hi = centers.min(), centers.max()
            pad = max(.05*(hi-lo), 25*w)
            ppm = np.linspace(lo-pad, hi+pad, int(min(max((hi-lo+2*pad)/w*8, 2000), 400000)))
        ppm = np.asarray(ppm, dtype=float)
        y = np.zeros_like(ppm)
        for x, a in zip(self.shift, self.intensity):
            t = (ppm-x)/w
            if shape == 'lorentzian':
                y += a*2/(np.pi*w)/(1+4*t*t)
            else:
                y += a*2*np.sqrt(np.log(2)/np.pi)/w*np.exp(-4*np.log(2)*t*t)
        return ppm, y


def _isotope(symbol, isotopes):
    """(mass number, spin, g factor) of an element."""
    if isotopes and symbol in isotopes:
        a, spin, g = isotopes[symbol]
    else:
        a, spin, g = ISOTOPE_GYRO[charge(symbol)][0]
    if not np.isfinite([a, spin, g]).all() or spin <= 0 or 2*spin != int(2*spin) or not g:
        raise ValueError(f'{symbol}: no nuclear spin; give isotopes={{symbol: (A, I, g)}}')
    return int(a), float(spin), float(g)


def _coupling_matrix(couplings, n):
    if couplings is None:
        return np.zeros((n, n))
    if isinstance(couplings, Mapping):
        j = np.zeros((n, n))
        for (a, b), v in couplings.items():
            if (not isinstance(a, Integral) or not isinstance(b, Integral)
                    or a == b or not 0 <= min(a, b) <= max(a, b) < n):
                raise ValueError(f'invalid pair {(a, b)}')
            if (b, a) in couplings and not np.isclose(v, couplings[b, a], atol=1e-6, rtol=0):
                raise ValueError(f'conflicting couplings for pair {(a, b)}')
            j[a, b] = j[b, a] = v
    else:
        j = np.array(couplings, dtype=float)
    if j.shape != (n, n) or not np.isfinite(j).all() or abs(j-j.T).max(initial=0) > 1e-6:
        raise ValueError('couplings must be a symmetric matrix in Hz or a dict of pairs')
    return (j+j.T)/2


def _probabilities(symbols, active, abundance):
    """Independent probabilities of the magnetic isotope. Site keys take precedence."""
    if abundance is None:
        return np.ones(len(symbols))
    if not isinstance(abundance, Mapping):
        raise ValueError('abundance must map elements or atom indices to probabilities')
    for key, p in abundance.items():
        site = (isinstance(key, Integral) and not isinstance(key, bool)
                and 0 <= key < len(symbols) and symbols[key] in active)
        if not site and key not in active:
            raise ValueError(f'abundance key {key!r} must select an active element or atom')
        if not isinstance(p, Real) or not 0 <= p <= 1:
            raise ValueError('abundance must be a probability between zero and one')
    return np.array([abundance.get(i, abundance.get(s, 1.))
                     for i, s in enumerate(symbols)], dtype=float)


def _composite(spin, probabilities):
    """(F, weight per magnetic sublevel) including spin-zero substitutions.

    Add a spin I with probability p and a spin 0 otherwise. Each copy of
    F ⊗ I contains one copy of |F-I| ... F+I. Twice-spin keys are integral.
    """
    two_i = int(2*spin)
    levels = {0: 1.}
    for p in probabilities:
        if not p:
            continue
        new = defaultdict(float)
        for two_f, weight in levels.items():
            if p != 1:
                new[two_f] += weight*(1-p)
            w = weight*p/(two_i+1)
            for f in range(abs(two_f-two_i), two_f+two_i+1, 2):
                new[f] += w
        levels = new
    return [(f/2, weight) for f, weight in levels.items() if weight]


def _space(choices, kinds, max_block, max_states):
    """Check sizes before constructing any product basis or Hamiltonian."""
    # The largest single sector occurs at the largest available F for each
    # group. Its dimension is the product of central coefficients by isotope.
    states = prod(sum(int(2*f)+1 for f, _ in group) for group in choices)
    if states > max_states:
        raise ValueError(f'{states} spin functions exceed max_states in a cluster')
    largest = 1
    for kind in set(kinds):
        counts = np.array([1], dtype=np.int64)
        for x, group in zip(kinds, choices):
            if x == kind:
                dim = 1+int(2*max(f for f, _ in group))
                counts = np.convolve(counts, np.ones(dim, dtype=np.int64))
        largest *= int(counts[len(counts)//2])
    if largest > max_block:
        raise ValueError(f'a block of {largest} spin functions exceeds '
                         'max_block. Raise min_coupling or define equivalent nuclei')


def _lines(nu, j, kinds, spins, observed, xp):
    """Transition frequencies and coherent weights before statistical averaging.

    nu in Hz in the rotating frame of each isotope. Equal kinds couple with I.I,
    different ones with IzIz. Keep the basis indices on the host.
    """
    dims = [int(2*f)+1 for f in spins]
    stride = np.cumprod([1]+dims[:0:-1])[::-1]
    index = np.arange(prod(dims))
    m = np.array(spins)-(index[:, None]//stride % dims)
    names = sorted(set(kinds))
    total = np.stack([m[:, [i for i, k in enumerate(kinds) if k == x]].sum(axis=1)
                      for x in names], axis=1)
    keys = defaultdict(list)
    for i, t in enumerate(np.rint(2*total).astype(int)):
        keys[tuple(t)].append(i)

    def ladder(i, sign):
        """Matrix elements of I+ or I- of spin i for every basis function."""
        f, x = spins[i], m[:, i]
        return np.sqrt(np.maximum(f*(f+1)-x*(x+sign), 0.))

    up, down = zip(*[(ladder(i, 1), ladder(i, -1)) for i in range(len(spins))])
    diagonal = m @ nu+.5*np.einsum('pi,ij,pj->p', m, j, m)
    position = np.zeros(len(m), dtype=int)
    states = {}
    pairs = list(zip(*np.nonzero(j)))
    for key, block in keys.items():
        block = np.array(block)
        position[block] = np.arange(len(block))
        h = np.diag(diagonal[block])
        for a, b in pairs:
            if kinds[a] == kinds[b]:
                c = .5*j[a, b]*up[a][block]*down[b][block]
                k = np.flatnonzero(c)
                # Raising m by one lowers the index by one stride.
                h[position[block[k]-stride[a]+stride[b]], k] += c[k]
        states[key] = (block, *xp.linalg.eigh(xp.asarray(h)))
    column = names.index(kinds[observed[0]])
    for key, (block, e, c) in states.items():
        low = list(key)
        low[column] -= 2
        if tuple(low) not in states:
            continue
        block2, e2, c2 = states[tuple(low)]
        # I- is a weighted partial permutation. Tile over eigenvectors to
        # bound the workspace of the per-group amplitudes for a dense block.
        maps = []
        for g in observed:
            k = np.flatnonzero(down[g][block])
            dest = position[block[k]+stride[g]]
            maps.append((xp.asarray(k), xp.asarray(dest), xp.asarray(down[g][block[k]])))
        step = max(1, 2**21//(len(block2)*len(observed)))
        for first in range(0, len(e), step):
            sel = slice(first, first+step)
            t = xp.stack([c2[dest].T @ (v[:, None]*c[k, sel]) for k, dest, v in maps])
            amplitude = t.sum(axis=0)
            # Drop only numerically dark transitions, before isotope weighting.
            keep = abs(amplitude) > 32*np.finfo(float).eps*xp.maximum(1., abs(t).sum(axis=0))
            freq = (e[sel]-e2[:, None])[keep]
            weight = t[:, keep].T*amplitude[keep, None]
            yield host(freq), host(weight)


def _merge(freq, weight, width):
    """Sum lines within width of the first member. Preserve the first moment."""
    order = np.argsort(freq)
    freq, weight = freq[order], weight[order]
    if not np.isfinite(freq).all() or not np.isfinite(weight).all():
        raise ValueError('non-finite spectrum')
    if width:
        edges = []
        i = 0
        while i < len(freq):
            edges.append(i)
            i = np.searchsorted(freq, freq[i]+width, side='right')
    else:
        edges = np.flatnonzero(np.r_[True, np.diff(freq) != 0])
    areas = weight.sum(axis=1)
    total = np.add.reduceat(areas, edges)
    keep = total > 0
    center = np.add.reduceat(areas*freq, edges)[keep]/total[keep]
    return center, np.add.reduceat(weight, edges, axis=0)[keep]


def simulate(symbols, shieldings, couplings=None, nucleus='H', *, reference=0., frequency=400.,
             equivalent=(), coupled=None, isotopes=None, min_coupling=.05, merge=.01,
             threshold=1e-4, max_block=4000, abundance=None, max_states=1_000_000,
             backend='cpu'):
    """Spectrum of the isotope of the element ``nucleus``.

    symbols, shieldings : element and isotropic shielding (ppm) or 3x3 tensor of each atom.
    couplings : isotropic J in Hz, a matrix over the atoms or a dict {(i, j): J}.
    reference : shielding of the reference compound for ``nucleus`` in ppm.
    frequency : 1H frequency of the spectrometer in MHz.
    equivalent : lists of zero-based atoms that exchange rapidly or are magnetically
        equivalent. Shieldings and couplings to other nuclei are averaged; couplings
        inside a group have no effect and are dropped.
    coupled : elements whose couplings to ``nucleus`` are kept, by default none but
        itself, i.e. all other elements are decoupled or free of spin.
    isotopes : {element: (mass number, I, g_N)} to replace PySCF's first isotope.
    abundance : independent probability of the active isotope at an element or
        zero-based atom. Sites override elements. Unspecified probabilities are
        one. The complementary isotope must be spinless.
    min_coupling : couplings up to this size (Hz) are neglected.
    merge : lines within this distance (Hz) are added.
    threshold : only merged lines above this intensity in nuclei are retained.
    max_block : maximum number of states per magnetic quantum number block.
    max_states : limit on spin states across composite choices for a connected cluster.
    backend : 'cpu' or 'gpu' for the eigensystems and transition matrices.
    """
    symbols = [str(s) for s in symbols]
    n = len(symbols)
    sigma = np.asarray(shieldings, dtype=float)
    if sigma.shape == (n, 3, 3):
        sigma = np.trace(sigma, axis1=1, axis2=2)/3
    if sigma.shape != (n,) or not np.isfinite(sigma).all():
        raise ValueError('expected one shielding for each atom')
    if (not all(isinstance(x, Real) and np.isfinite(x)
                for x in (frequency, reference, merge, min_coupling, threshold))
            or frequency <= 0 or min(merge, min_coupling, threshold) < 0):
        raise ValueError('invalid frequency, reference, merge, min_coupling or threshold')
    if any(not isinstance(v, Integral) or v <= 0 for v in (max_block, max_states)):
        raise ValueError('max_block and max_states must be positive integers')
    if backend == 'gpu':
        import cupy as xp
    elif backend == 'cpu':
        xp = np
    else:
        raise ValueError("backend must be 'cpu' or 'gpu'")
    if nucleus not in symbols:
        raise ValueError(f'no {nucleus} atom')
    if isinstance(coupled, str):
        coupled = [coupled] if coupled in symbols else list(coupled)
    active = {nucleus, *(coupled if coupled is not None else ())}
    if not active <= set(symbols):
        raise ValueError(f'coupled elements not in the molecule: {active-set(symbols)}')
    probabilities = _probabilities(symbols, active, abundance)
    iso = {s: _isotope(s, isotopes) for s in active}
    if len({iso[s][0::2] for s in active}) != len(active):
        raise ValueError('two elements have the same isotope')

    groups = [tuple(g) for g in equivalent]
    if any(not isinstance(a, Integral) for g in groups for a in g):
        raise ValueError('equivalent groups require integer atom indices')
    used = [a for g in groups for a in g]
    if len(used) != len(set(used)) or any(not 0 <= a < n for a in used):
        raise ValueError('equivalent: every atom at most once, zero-based')
    if any(len({symbols[a] for a in g}) != 1 for g in groups):
        raise ValueError('equivalent nuclei must be of one element')
    groups = sorted(groups+[(a,) for a in range(n) if a not in used])
    groups = [g for g in groups if symbols[g[0]] in active]
    kinds = [symbols[g[0]] for g in groups]
    j = _coupling_matrix(couplings, n)
    j = np.array([[j[np.ix_(a, b)].mean() if a != b else 0. for b in groups] for a in groups])
    j[abs(j) <= min_coupling] = 0.
    if not np.isfinite(j).all():
        raise ValueError('non-finite effective couplings')
    probs = [probabilities[list(g)] for g in groups]
    absent = [not p.any() for p in probs]
    j[absent, :] = j[:, absent] = 0.
    mhz = {s: frequency*abs(iso[s][2]/ISOTOPE_GYRO[1][0][2]) for s in active}
    ref = {s: reference if s == nucleus else 0. for s in active}
    shift = np.array([chemical_shift(sigma[list(g)].mean(), ref[k])
                      for g, k in zip(groups, kinds)])
    # a common offset of each isotope is irrelevant for its flip-flop terms
    nu = np.array([x*mhz[k] for x, k in zip(shift, kinds)])

    seen = [i for i, k in enumerate(kinds) if k == nucleus]
    columns = {i: pos for pos, i in enumerate(seen)}
    freq, weight, left = [], [], set(seen)
    while left:
        cluster, stack = set(), [min(left)]
        while stack:
            i = stack.pop()
            if i not in cluster:
                cluster.add(i)
                stack.extend(np.flatnonzero(j[i]))
        left -= cluster
        c = sorted(cluster)
        if len(c) == 1:
            p = probs[c[0]].sum()
            if p:
                row = np.zeros((1, len(seen)))
                row[0, columns[c[0]]] = p
                freq.append(nu[c])
                weight.append(row)
            continue

        species = [kinds[i] for i in c]
        observed = [a for a, i in enumerate(c) if i in columns]
        out = [columns[c[a]] for a in observed]
        choices = [_composite(iso[kinds[i]][1], probs[i]) for i in c]
        _space(choices, species, max_block, max_states)
        spin = iso[nucleus][1]
        center = nu[c][observed].mean()
        local = nu[c]-np.where(np.array(species) == nucleus, center, 0.)
        jc = j[np.ix_(c, c)]
        for choice in product(*choices):
            spins = [x[0] for x in choice]
            if not any(spins[i] for i in observed):
                continue
            factor = prod(x[1] for x in choice)/(2/3*spin*(spin+1))
            for f, w in _lines(local, jc, species, spins, observed, xp):
                if len(f):
                    full = np.zeros((len(f), len(seen)))
                    full[:, out] = w*factor
                    freq.append(f+center)
                    weight.append(full)
    if freq:
        f, w = _merge(np.concatenate(freq), np.concatenate(weight), merge)
    else:
        f, w = np.empty(0), np.empty((0, len(seen)))
    intensity = w.sum(axis=1)
    keep = intensity > threshold
    return Spectrum(f'{iso[nucleus][0]}{nucleus}', mhz[nucleus], f[keep]/mhz[nucleus],
                    intensity[keep], w[keep], [groups[i] for i in seen], shift[seen])
