"""Mode rotations and resolved vibrational levels for ASA and resonance Raman."""
import heapq
from collections import Counter
from functools import cached_property
from math import fsum, sqrt

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import eval_genlaguerre

from . import _vibronic as vib
from .vibrations import _positive, _real


def rotations(duschinsky, angles, states, modes):
    """Apply ordered plane rotations on the excited-coordinate side of J."""
    if duschinsky is None and angles is None:
        return None, None

    def rows(value, shape, name):
        a = _real(value, name)
        if a.shape not in (shape, (states, *shape)):
            raise ValueError(f'expected {name} of shape {shape}, optionally one per state')
        return np.broadcast_to(a, (states, *shape)).copy()

    base = np.eye(modes) if duschinsky is None else duschinsky
    matrix = rows(base, (modes, modes), 'Duschinsky matrix')
    if angles is not None:
        if modes < 2:
            raise ValueError('mode rotations require at least two modes')
        i, j = np.triu_indices(modes, 1)
        angles = rows(angles, (len(i),), 'mode angles')
        for u, v, theta in zip(i, j, angles.T):
            c, s = np.cos(theta[:, None]), np.sin(theta[:, None])
            x, y = matrix[:, :, u], matrix[:, :, v]
            matrix[:, :, u], matrix[:, :, v] = c*x+s*y, -s*x+c*y
    return matrix, angles


def populations(freq, kt, tol, limit):
    """Enumerate product states in energy order, retaining complete energy shells."""
    tol = _positive(tol, 'thermal_tol')
    if tol >= 1. or isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or limit < 1:
        raise ValueError('require thermal_tol < 1 and max_states a positive integer')
    if not kt:
        return np.zeros((1, len(freq)), dtype=int), np.ones(1), 0.

    # A level is a sorted tuple of mode indices, one per quantum. Children
    # append the last index or raise it to the next mode. Each level has a
    # unique parent, so the heap needs no product grid or visited set.
    order = np.argsort(freq)
    f = freq[order]
    log_p0 = np.log(-np.expm1(-f/kt)).sum()
    queue = [(0., ())]
    levels, weights = [], []
    partial = 0.
    while queue:
        if len(levels) >= limit:
            raise ValueError(f'max_states={limit} insufficient for the thermal population '
                             f'(omitted {max(0., 1.-fsum(weights)):.3g}). Increase max_states '
                             'or relax thermal_tol')
        energy, state = heapq.heappop(queue)
        levels.append(np.bincount(order[list(state)], minlength=len(f)))
        weight = float(np.exp(log_p0-energy/kt))
        weights.append(weight)
        partial += weight
        i = state[-1] if state else 0
        heapq.heappush(queue, (energy+f[i], state+(i,)))
        if state and i+1 < len(f):
            heapq.heappush(queue, (energy+(f[i+1]-f[i]), state[:-1]+(i+1,)))
        if partial >= 1.-tol and queue[0][0] > energy*(1.+1e-13):
            omitted = max(0., 1.-fsum(weights))
            if omitted <= tol:
                return np.asarray(levels), np.asarray(weights), omitted


def bands(freq, order, branches):
    """Return mode pairs, photon shifts and signed changes in occupations."""
    n = len(freq)
    i, j = np.triu_indices(n if order == 2 else 0)
    band = np.column_stack((np.r_[np.arange(n), i], np.r_[np.full(n, -1), j]))
    shift = np.r_[freq, freq[i]+freq[j]]
    if branches == 'all':
        # One quantum moves from a lower to a higher frequency. The reverse
        # transition follows below. Degenerate exchanges are elastic.
        a, b = np.nonzero(freq[:, None] > freq[None, :]) if order == 2 else (i, j)
        band = np.vstack((band, np.column_stack((a, b))))
        shift = np.r_[shift, freq[a]-freq[b]]
        band = np.vstack((band, band))
        shift = np.r_[shift, -shift]
    return band, shift, (i, j)


def changes(band, pairs, n, branches):
    """Sparse (mode, increment) lists in the same order as the output columns."""
    stop = n+len(pairs[0])
    forward = band[:len(band)//2] if branches == 'all' else band
    paths = [((i, 1),) if j < 0 else ((i, 1), (j, 1 if k < stop else -1))
             for k, (i, j) in enumerate(forward)]
    if branches == 'all':
        paths += [tuple((i, -q) for i, q in path) for path in paths]
    return paths


def quanta_change(paths, n):
    """Signed changes per mode, including two equal increments for an overtone."""
    result = np.zeros((len(paths), n), dtype=np.int8)
    for line, path in enumerate(paths):
        for i, q in path:
            result[line, i] += q
    return result


def _recurrence(requests):
    """Compile normalized Hermite derivatives using sparse occupation numbers."""
    def lower(key, pos):
        mode, count = key[pos]
        remaining = ((mode, count-1),) if count > 1 else ()
        return key[:pos]+remaining+key[pos+1:]

    known = {()}
    pending = list(set(requests))
    while pending:
        key = pending.pop()
        if key in known:
            continue
        known.add(key)
        parent = lower(key, 0)
        pending.append(parent)
        pending.extend(lower(parent, p) for p in range(len(parent)))
    keys = sorted(known, key=lambda key: sum(count for _, count in key))
    index = {key: i for i, key in enumerate(keys)}
    steps = []
    for key in keys[1:]:
        i, degree = key[0]
        parent = lower(key, 0)
        terms = [(j, sqrt(count), index[lower(parent, p)]) for p, (j, count) in enumerate(parent)]
        steps.append((i, index[parent], 1./sqrt(degree), terms))
    return steps, np.array([index[key] for key in requests])


class Transitions:
    """One block of inelastic amplitudes. Distinct initial levels are incoherent."""

    components = 1

    def __init__(self, freq, paths, levels, populations, kt):
        self.modes = len(freq)
        self.levels = levels
        self.paths = []
        channels, shifts = [], []
        # Use n+d_minus -> n+d_plus. The same n contributes to both
        # directions even when the reverse line is extremely weak.
        for line, path in enumerate(paths):
            lower = tuple(i for i, q in path if q < 0)
            if lower and not kt:
                continue
            upper = tuple(i for i, q in path if q > 0)
            self.paths.append((lower, upper))
            channels.append(line)
            shifts.append(sum(freq[i] for i in lower))
        self.channels = np.tile(channels, len(levels))
        self.shift = np.asarray(shifts)
        self.energy = levels @ freq
        self.weight = np.sqrt(populations[:, None])
        if kt:
            self.weight = self.weight*np.exp(-.5*self.shift/kt)

    @cached_property
    def plan(self):
        # The propagator is symmetric. Reuse one Hermite coefficient for
        # either direction, with different initial phases and weights.
        keys = []
        for level in self.levels:
            base = Counter({i: level[i] for i in np.flatnonzero(level)})
            for lower, upper in self.paths:
                a, b = sorted((lower, upper))
                left = sorted((base+Counter(b)).items())
                right = sorted((i+self.modes, count) for i, count in (base+Counter(a)).items())
                keys.append(tuple(left+right))
        return _recurrence(keys)

    def _parallel(self, z, k):
        # For identical curvatures, associated Laguerre polynomials avoid
        # building high-order multivariate derivatives for soft modes.
        x = 1.-z
        vacuum = np.exp(x @ (-.5*k*k))
        linear = x*(k/np.sqrt(2.))
        arg = x.real*(k*k)
        values = np.empty((len(self.channels), len(z)), dtype=complex)
        factors = {}
        for row, level in enumerate(self.levels):
            occupied = set(np.flatnonzero(level))
            for j, (lower, upper) in enumerate(self.paths):
                delta = lower+upper
                v = values[row*len(self.paths)+j]
                v[:] = vacuum
                for i in occupied.union(delta):
                    a, m = level[i], delta.count(i)
                    key = (i, a, m)
                    if key not in factors:
                        factor = eval_genlaguerre(a, m, arg[:, i])
                        if m:
                            factor = factor*linear[:, i]/sqrt(a+1)
                        if m == 2:
                            factor *= linear[:, i]/sqrt(a+2)
                        factors[key] = factor
                    v *= factors[key]
        return values

    def correlation(self, t, excited, k, overlap):
        phase = self.weight[:, :, None]*np.exp(1j*np.outer(self.shift, t))
        z = np.exp(-1j*np.outer(t, excited))
        if overlap is None:
            values = self._parallel(z, k)
        else:
            phase *= np.exp(1j*np.outer(self.energy, t))[:, None, :]
            values = self._mixed(z, overlap)
        values = values.reshape(-1, self.components, len(t))
        values *= phase.reshape(-1, 1, len(t))
        return values.reshape(-1, len(t)).T

    def _mixed(self, z, overlap):
        # Both external legs are in ground coordinates. The intermediate
        # occupations are summed analytically by the Gaussian contraction.
        n = self.modes
        a2, cross, d2, a, b, log_c2 = overlap
        steps, columns = self.plan
        vacuum, mean, minus = vib.gaussian(z, d2, b, log_c2)
        linear = a+mean @ cross.T
        plus = np.linalg.inv(np.eye(n)+z[:, :, None]*d2)
        same = a2+cross @ (.5*(minus-plus)*z[:, None, :]) @ cross.T
        opposite = cross @ (.5*(minus+plus)*z[:, None, :]) @ cross.T
        coeff = np.empty((len(steps)+1, len(z)), dtype=complex)
        coeff[0] = vacuum
        for row, (i, parent, scale, terms) in enumerate(steps, 1):
            h = coeff[row]
            np.multiply(linear[:, i % n], coeff[parent], out=h)
            for j, factor, p in terms:
                matrix = same if i//n == j//n else opposite
                h += factor*matrix[:, i % n, j % n]*coeff[p]
            h *= scale
        return coeff[columns]


class DipoleTransitions(Transitions):
    """Apply the linear electric dipole at both ends of the oscillator propagator."""

    components = 9

    def __init__(self, freq, paths, levels, populations, kt, intercept, derivative):
        super().__init__(freq, paths, levels, populations, kt)
        active = np.flatnonzero(derivative.any(axis=1))

        def neighbours(state):
            # x_j |n> = (sqrt(n_j)|n-e_j> + sqrt(n_j+1)|n+e_j>)/sqrt(2).
            if intercept.any():
                yield tuple(sorted(state.items())), intercept
            for j in active:
                if state[j]:
                    yield tuple(sorted((state-Counter([j])).items())), sqrt(state[j]/2)*derivative[j]
                yield tuple(sorted((state+Counter([j])).items())), sqrt((state[j]+1)/2)*derivative[j]

        keys = {}
        rows, cols, data = [], [], []
        for i, level in enumerate(levels):
            base = Counter({j: level[j] for j in np.flatnonzero(level)})
            for line, (lower, upper) in enumerate(self.paths):
                start = 9*(i*len(self.paths)+line)
                incoming = list(neighbours(base+Counter(lower)))
                for left, outgoing in neighbours(base+Counter(upper)):
                    for right, incident in incoming:
                        # Only the *oscillator* propagator is symmetric. Keep
                        # outgoing and incident Cartesian indices in order.
                        a, b = sorted((left, right))
                        key = a+tuple((j+self.modes, q) for j, q in b)
                        col = keys.setdefault(key, len(keys))
                        weights = np.outer(outgoing, incident).ravel()
                        indices = np.flatnonzero(weights)
                        rows.extend(start+indices)
                        cols.extend([col]*len(indices))
                        data.extend(weights[indices])
        self.plan = _recurrence(keys)
        self.contract = csr_matrix((data, (rows, cols)), shape=(9*len(self.channels), len(keys)))

    def _mixed(self, z, overlap):
        # The initial phase and population belong to the physical initial
        # state, even when the incident dipole raises or lowers a quantum.
        return self.contract @ super()._mixed(z, overlap)


def blocks(ground, paths, ensemble, kt, states, moments, *, batch_scale=1):
    """Batch initial levels and final channels before expanding dipole products."""
    levels, population, _ = ensemble
    limit = 256
    if moments is not None:
        # Each vertex reaches up to two neighbours per active mode.
        active = max(np.count_nonzero(d.any(axis=1)) for _, d in moments)
        limit = max(1, min(limit//9, 4096//(1+2*active)**2))
    limit *= batch_scale
    batch = max(1, limit//len(paths))
    for start in range(0, len(levels), batch):
        sl = slice(start, start+batch)
        for offset in range(0, len(paths), limit):
            sub = paths[offset:offset+limit]
            args = ground, sub, levels[sl], population[sl], kt
            if moments is None:
                group = [Transitions(*args)]*states
            else:
                group = [DipoleTransitions(*args, *moment) for moment in moments]
            if len(group[0].channels):
                yield sl, offset+group[0].channels, group
