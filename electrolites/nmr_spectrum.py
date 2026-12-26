"""High-resolution NMR spectra from shieldings and spin-spin couplings.

:func:`simulate` diagonalizes the nuclear spin Hamiltonian of every coupled group of
nuclei and returns lines with quantum mechanical intensities. Groups of equivalent
nuclei enter as composite spins. Equations and validation: docs/M3_NMR_SPECTRUM.md.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
from pyscf.data.elements import charge
from pyscf.data.nucprop import ISOTOPE_GYRO

__all__ = ['chemical_shift', 'simulate', 'Spectrum']


def chemical_shift(shielding, reference):
    """Shift in ppm of a shielding against the shielding of the reference (both in ppm)."""
    return (reference-np.asarray(shielding, dtype=float))/(1-1e-6*reference)


@dataclass
class Spectrum:
    """Lines of one isotope, sorted by the shift.

    ``frequency`` is its resonance frequency in MHz. ``intensity`` sums to the number of
    observed nuclei; ``weights[line, group]`` divides it over ``groups`` (tuples of atoms)
    with the shifts ``shifts``.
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

        The area on the ppm axis is the number of nuclei.
        """
        if not np.isfinite(width) or width <= 0:
            raise ValueError('width must be positive')
        w = width/self.frequency
        if ppm is None:
            lo, hi = self.shift.min(), self.shift.max()
            pad = max(.05*(hi-lo), 25*w)
            ppm = np.linspace(lo-pad, hi+pad, int(min(max((hi-lo+2*pad)/w*8, 2000), 400000)))
        ppm = np.asarray(ppm, dtype=float)
        y = np.zeros_like(ppm)
        for x, a in zip(self.shift, self.intensity):
            t = (ppm-x)/w
            if shape == 'lorentzian':
                y += a*2/(np.pi*w)/(1+4*t*t)
            elif shape == 'gaussian':
                y += a*2*np.sqrt(np.log(2)/np.pi)/w*np.exp(-4*np.log(2)*t*t)
            else:
                raise ValueError("shape: 'lorentzian' or 'gaussian'")
        return ppm, y


def _isotope(symbol, isotopes):
    """(mass number, spin, g factor) of an element."""
    if isotopes and symbol in isotopes:
        a, spin, g = isotopes[symbol]
    else:
        a, spin, g = ISOTOPE_GYRO[charge(symbol)][0]
    if spin <= 0 or 2*spin != int(2*spin) or not g:
        raise ValueError(f'{symbol}: no nuclear spin; give isotopes={{symbol: (A, I, g)}}')
    return int(a), float(spin), float(g)


def _coupling_matrix(couplings, n):
    if couplings is None:
        return np.zeros((n, n))
    if isinstance(couplings, dict):
        j = np.zeros((n, n))
        for (a, b), v in couplings.items():
            if a == b or not 0 <= min(a, b) <= max(a, b) < n:
                raise ValueError(f'invalid pair {(a, b)}')
            j[a, b] = j[b, a] = v
    else:
        j = np.array(couplings, dtype=float)
    if j.shape != (n, n) or not np.isfinite(j).all() or abs(j-j.T).max(initial=0) > 1e-6:
        raise ValueError('couplings must be a symmetric matrix in Hz or a dict of pairs')
    return j


def _composite(spin, n):
    """(F, multiplicity) of n equivalent spins."""
    counts = np.array([1])
    for _ in range(n):
        counts = np.convolve(counts, np.ones(int(2*spin)+1, dtype=int))
    top = n*spin
    out = []
    for k in range(int(np.floor(top))+1):
        m = int(counts[k]-(counts[k-1] if k else 0))
        if m:
            out.append((top-k, m))
    return out


def _lines(nu, j, kinds, spins, observed, max_block):
    """Frequencies, intensities and group weights of composite spins, not normalized.

    nu in Hz in the rotating frame of each isotope; equal kinds couple with I.I,
    different ones with IzIz.
    """
    dims = [int(2*f)+1 for f in spins]
    m = np.array(list(product(*[f-np.arange(d) for f, d in zip(spins, dims)])))
    stride = np.cumprod([1]+dims[:0:-1])[::-1]
    names = sorted(set(kinds))
    total = np.array([[m[:, [i for i, k in enumerate(kinds) if k == x]].sum(axis=1)]
                      for x in names])[:, 0].T
    keys = {}
    for i, t in enumerate(np.rint(2*total).astype(int)):
        keys.setdefault(tuple(t), []).append(i)
    if max(map(len, keys.values())) > max_block:
        raise ValueError(f'a block of {max(map(len, keys.values()))} spin functions exceeds '
                         'max_block; raise min_coupling or define equivalent nuclei')

    def ladder(i, sign):
        """Matrix elements of I+ or I- of spin i for every basis function."""
        f, x = spins[i], m[:, i]
        return np.sqrt(np.maximum(f*(f+1)-x*(x+sign), 0.))

    up, down = zip(*[(ladder(i, 1), ladder(i, -1)) for i in range(len(spins))])
    diagonal = m @ nu+.5*np.einsum('pi,ij,pj->p', m, j, m)
    position = np.zeros(len(m), dtype=int)
    states = {}
    for key, block in keys.items():
        block = np.array(block)
        position[block] = np.arange(len(block))
        h = np.diag(diagonal[block])
        for a in range(len(spins)):
            for b in range(len(spins)):
                if a != b and kinds[a] == kinds[b] and j[a, b]:
                    c = .5*j[a, b]*up[a][block]*down[b][block]
                    k = np.flatnonzero(c)
                    # raising m by one lowers the index by one stride
                    h[position[block[k]-stride[a]+stride[b]], k] += c[k]
        states[key] = (block, *np.linalg.eigh(h))
    column = names.index(kinds[observed[0]])
    freq, weight = [], []
    for key, (block, e, c) in states.items():
        low = list(key)
        low[column] -= 2
        if tuple(low) not in states:
            continue
        block2, e2, c2 = states[tuple(low)]
        t = []
        for g in observed:
            op = np.zeros((len(block2), len(block)))
            k = np.flatnonzero(down[g][block])
            op[position[block[k]+stride[g]], k] = down[g][block[k]]
            t.append(c2.T @ op @ c)
        t = np.array(t)
        w = t*t.sum(axis=0)
        freq.append((e-e2[:, None]).ravel())
        weight.append(w.reshape(len(observed), -1).T)
    return np.concatenate(freq), np.concatenate(weight)


def _merge(freq, weight, width):
    order = np.argsort(freq)
    freq, weight = freq[order], weight[order]
    start, out = 0, []
    while start < len(freq):
        stop = np.searchsorted(freq, freq[start]+width, side='right')
        w = weight[start:stop]
        s = w.sum(axis=1)
        out.append((s @ freq[start:stop]/s.sum(), w.sum(axis=0)))
        start = stop
    return np.array([x[0] for x in out]), np.array([x[1] for x in out])


def simulate(symbols, shieldings, couplings=None, nucleus='H', *, reference=0., frequency=400.,
             equivalent=(), coupled=None, isotopes=None, min_coupling=.05, merge=.01,
             threshold=1e-4, max_block=4000):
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
    min_coupling : couplings up to this size (Hz) are neglected.
    merge : lines within this distance (Hz) are added.
    threshold : lines below this intensity (in nuclei) are dropped.
    """
    symbols = [str(s) for s in symbols]
    n = len(symbols)
    sigma = np.asarray(shieldings, dtype=float)
    if sigma.shape == (n, 3, 3):
        sigma = np.trace(sigma, axis1=1, axis2=2)/3
    if sigma.shape != (n,) or not np.isfinite(sigma).all():
        raise ValueError('expected one shielding for each atom')
    if (not np.isfinite([frequency, reference, merge, min_coupling]).all() or frequency <= 0
            or merge < 0 or min_coupling < 0):
        raise ValueError('invalid frequency, reference, merge or min_coupling')
    if nucleus not in symbols:
        raise ValueError(f'no {nucleus} atom')
    active = {nucleus, *(coupled or ())}
    if not active <= set(symbols):
        raise ValueError(f'coupled elements not in the molecule: {active-set(symbols)}')
    iso = {s: _isotope(s, isotopes) for s in active}
    if len({iso[s][0::2] for s in active}) != len(active):
        raise ValueError('two elements have the same isotope')

    groups = [tuple(int(a) for a in g) for g in equivalent]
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
    mhz = {s: frequency*abs(iso[s][2]/ISOTOPE_GYRO[1][0][2]) for s in active}
    ref = {s: reference if s == nucleus else 0. for s in active}
    shift = np.array([chemical_shift(sigma[list(g)].mean(), ref[k])
                      for g, k in zip(groups, kinds)])
    # a common offset of each isotope is irrelevant for its flip-flop terms
    nu = np.array([x*mhz[k] for x, k in zip(shift, kinds)])

    seen = [i for i, k in enumerate(kinds) if k == nucleus]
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
        observed = [i for i, x in enumerate(c) if x in seen]
        choices = [_composite(iso[kinds[i]][1], len(groups[i])) for i in c]
        size = np.prod([float(int(2*iso[kinds[i]][1])+1)**len(groups[i]) for i in c])
        spin = iso[nucleus][1]
        center = nu[c][observed].mean()
        offset = np.where([kinds[i] == nucleus for i in c], center, 0.)
        fs, ws = [], []
        for choice in product(*choices):
            spins, mult = [x[0] for x in choice], np.prod([float(x[1]) for x in choice])
            if not any(spins[i] for i in observed):
                continue
            f, w = _lines(nu[c]-offset, j[np.ix_(c, c)], [kinds[i] for i in c], spins,
                          observed, max_block)
            w = w*mult/(2/3*spin*(spin+1)*size)
            keep = abs(w).max(axis=1) > 1e-12
            fs.append(f[keep]+center)
            ws.append(w[keep])
        f, w = _merge(np.concatenate(fs), np.concatenate(ws), merge)
        full = np.zeros((len(f), len(seen)))
        full[:, [seen.index(c[i]) for i in observed]] = w
        freq.append(f)
        weight.append(full)
    f, w = _merge(np.concatenate(freq), np.concatenate(weight), merge)
    keep = w.sum(axis=1) > threshold
    return Spectrum(f'{iso[nucleus][0]}{nucleus}', mhz[nucleus], f[keep]/mhz[nucleus],
                    w[keep].sum(axis=1), w[keep], [groups[i] for i in seen], shift[seen])
