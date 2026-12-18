"""Finite oscillator basis for linear vibronic coupling inside two electronic groups."""
from math import prod
from numbers import Integral

import numpy as np
from pyscf.data import nist
from scipy.special import voigt_profile

from . import _vibronic as vib, vibronic
from ._population import host


def couplings(nac, modes):
    d = np.asarray(host(nac))
    if (d.ndim != 3 or not d.size or d.shape[-1] != modes
            or d.dtype.kind not in 'iufc' or not np.isfinite(d).all()):
        raise ValueError('expected finite derivative couplings in (final, initial, mode) order')
    return d


def hermitian(value, shape, name):
    a = np.asarray(host(value))
    if (a.shape != shape or a.dtype.kind not in 'iufc' or not np.isfinite(a).all()
            or not np.allclose(a, a.swapaxes(0, 1).conj(), atol=1e-10, rtol=0.)):
        raise ValueError(f'expected Hermitian {name} with shape {shape}')
    return a.astype(np.result_type(a, np.float64), copy=False)


def populations(e, temperature):
    """Statistical mixture, including all members of a numerical ground multiplet."""
    if temperature is None:
        return np.full(len(e), 1./len(e))
    temp = vib._nonnegative(temperature, 'electronic_temperature')
    if temp:
        p = np.exp(-(e-e.min())/(temp*vibronic._KT))
    else:
        p = ((e-e.min()) < 1.e-9*vib._WN).astype(float)
    return p/p.sum()


def _basis(levels, n, size, limit):
    if isinstance(levels, Integral):
        levels = (levels,)*n
    if (not isinstance(limit, Integral) or isinstance(limit, bool) or limit < 1
            or not isinstance(levels, (tuple, list, np.ndarray)) or np.ndim(levels) != 1
            or len(levels) != n or any(not isinstance(k, Integral) or k < 2 for k in levels)):
        raise ValueError('use at least two oscillator levels per mode and a positive max_dimension')
    levels = tuple(map(int, levels))
    if size*prod(levels) > limit:
        raise ValueError('vibronic block exceeds max_dimension, reduce the modes or basis size')
    return levels, np.indices(levels).reshape(n, -1)


def _operator(linear, levels, quanta, momentum=False):
    """Kronecker sum with x=(a+a†)/sqrt(2) or d/dx=(a-a†)/sqrt(2)."""
    n = quanta.shape[1]
    out = np.zeros((linear.shape[0]*n, linear.shape[1]*n), dtype=linear.dtype)
    for j, q in enumerate(quanta):
        high = np.flatnonzero(q)
        low = high-prod(levels[j+1:])
        a = np.zeros((n, n))
        a[low, high] = np.sqrt(q[high]/2)
        a[high, low] = -a[low, high] if momentum else a[low, high]
        out += np.kron(linear[:, :, j], a)
    return out


def ic_vibronic(frequency, nac, *, initial_hamiltonian, final_hamiltonian, initial_slopes,
                final_slopes, levels, temperature=298.15, gamma=50., sigma=0., max_dimension=2048):
    """Thermal IC with linear mixing inside each group on a shared harmonic basis.

    Give Hermitian electronic Hamiltonians in cm^-1 at one geometry with
    a common energy zero. Slopes are (state, state, mode) matrices in
    cm^-1 per dimensionless displacement. nac uses (final, initial, mode)
    order and atomic units as in ic_subspace. The intergroup momentum
    coupling is perturbative. Increase levels to check both oscillator
    cutoffs. See docs/M3_IC_SUBSPACE.md for the small-system limits.
    """
    freq = vib._frequencies(frequency, 'mode frequencies')
    d = couplings(nac, len(freq))
    nf, ni, m = d.shape
    gamma, sigma = vib._widths(gamma, sigma)
    temp = vib._nonnegative(temperature, 'temperature')
    levels, q = _basis(levels, m, max(nf, ni), max_dimension)
    n = q.shape[1]
    ladder = freq @ q  # the common zero-point contribution cancels

    def diagonalize(name, size, hamiltonian, slopes):
        h = hermitian(hamiltonian, (size, size), name+'_hamiltonian')
        g = hermitian(slopes, (size, size, m), name+'_slopes')
        block = np.kron(h, np.eye(n)).astype(np.result_type(h, g), copy=False)
        block[np.diag_indices(len(block))] += np.tile(ladder, size)
        block += _operator(g, levels, q)
        return np.linalg.eigh(block)

    ei, ui = diagonalize('initial', ni, initial_hamiltonian, initial_slopes)
    ef, uf = diagonalize('final', nf, final_hamiltonian, final_slopes)
    weights = populations(ei, temp)
    active = weights > 0.
    operator = _operator(d*np.sqrt(freq*vib._WN), levels, q, momentum=True)
    amplitude = uf.conj().T @ (operator @ ui[:, active])
    delta = voigt_profile(ei[None, active]-ef[:, None], sigma, gamma)
    factor = 2*np.pi*nist.HARTREE2J/(nist.HBAR*vib._WN)
    rate = factor*((abs(amplitude)**2*delta).sum(axis=0) @ weights[active])
    # Small population on the initial boundary alone cannot guarantee
    # convergence. Highly excited final levels may also carry intensity.
    occupation = (abs(ui[:, active])**2 @ weights[active]).reshape(ni, n).sum(axis=0)
    edge = (q == np.asarray(levels)[:, None]-1) @ occupation
    return dict(process='ic_vibronic', rate=float(rate), frequency=freq, levels=levels,
                initial_levels=ei, final_levels=ef, weights=weights, boundary_population=edge,
                temperature=temp, gamma=gamma, sigma=sigma)
