"""Leading centrifugal displacement from a free quantum rigid rotor (I13).

All angular momenta are dimensionless (hbar = 1). Energies, rotational
constants and their derivatives are in hartree. The body axes are the
equilibrium principal axes. See docs/M3_VIBRATIONAL_ROTOR.md.
"""
from numbers import Integral

import numpy as np
from pyscf.data import nist
from scipy.linalg import eigh_tridiagonal

from .anharmonic import _number
from ._rotor_spin import SpinStatistics, _field_spin, _spin_ensemble
from .vibrational_average import _KB, _array, _directions, _omega

__all__ = ['ensemble', 'response', 'SpinStatistics']


def _constants(rotational):
    b = _array(rotational, 'rotational')
    if b.shape not in ((2,), (3,)) or np.any(b <= 0):
        raise ValueError('use two transverse or three principal positive rotational constants')
    if len(b) == 2 and abs(b[0]-b[1]) > 1.e-6*b.max():
        raise ValueError('a linear rotor requires matching transverse rotational constants')
    return b


def _shell(b, j, axis=None):
    """Energies and expectations of J_axis² at fixed J and one M.

    Chang et al. (2014), Eqs. (2), (A.1), (C.1-2), setting hB -> B in
    energy units. The two K parities give independent tridiagonal blocks.
    """
    jj = j*(j+1)
    if len(b) == 2:
        return np.array([b.mean()*jj]), np.full((1, 2), .5*jj)
    # Choose K along the unique axis for an equal pair, including oblate rotors.
    # An exchange of equivalent nuclei fixes the projection axis. Block
    # indices still alternate in the parity of K = -J, -J+1, ..., J.
    i = int(np.argmin(abs(np.roll(b, 1)-np.roll(b, -1)))) if axis is None else axis
    k, other = (i+1) % 3, (i+2) % 3
    longitudinal, mean, split = b[i], .5*(b[k]+b[other]), b[k]-b[other]
    energy = np.empty(2*j+1)
    proj = np.empty((2*j+1, 3))
    for parity in (0, 1):
        z = np.arange(-j+parity, j+1, 2, dtype=float)
        if not len(z):
            continue
        block = slice(parity, None, 2)
        z2 = z*z
        diagonal = longitudinal*z2+mean*(jj-z2)
        if len(z) == 1 or split == 0.:
            e, along, cross = diagonal, z2, 0.
        else:
            ladder = np.sqrt((jj-z[:-1]*(z[:-1]+1))*(jj-z[1:]*(z[1:]-1)))
            e, c = eigh_tridiagonal(diagonal, .25*split*ladder)
            along = np.einsum('k,ka,ka->a', z2, c, c)
            # Project the operators directly. Dividing an energy difference
            # by B-C would be ill-conditioned close to a symmetric top.
            cross = .5*np.einsum('k,ka,ka->a', ladder, c[:-1], c[1:])
        energy[block] = e
        proj[block, i] = along
        proj[block, k] = .5*(jj-along)+cross
        proj[block, other] = .5*(jj-along)-cross
    return energy, proj


def _bounds(a, n, power, offset=0):
    """Upper bounds for omitted partition and J² numerators starting at J=n."""
    # E >= B_min J(J+1). The bounding terms and their products with
    # J(J+1) have decreasing consecutive ratios. Once below one, sum the
    # respective geometric majorants including their first omitted term.
    with np.errstate(over='ignore'):
        term = (2*n+1)**power*np.exp(-a*(n*(n+1)-offset))
        ratio = ((2*n+3)/(2*n+1))**power*np.exp(-2*a*(n+1))
    ratio2 = ratio*((n+2)/n)
    q = np.divide(term, 1.-ratio, out=np.full_like(a, np.inf), where=ratio < 1.)
    j2 = np.divide(term*n*(n+1), 1.-ratio2, out=np.full_like(a, np.inf), where=ratio2 < 1.)
    return q, j2


def ensemble(rotational, temperature=0., *, rtol=1e-10, max_j=512, spin=None, odd_frequency=None):
    """Thermal moments of an integer-J rigid rotor.

    Supply two equal transverse constants for a linear molecule or three
    principal constants otherwise, in hartree. The input axis order is
    preserved. A temperature vector in K prepends a temperature axis.
    Both the fractional partition tail and the angular momentum error,
    relative to max(1, <J²>), must pass rtol by max_j.
    With spin=None use all rotational states with equal statistical weight.
    A SpinStatistics object selects one pair of equivalent nuclei in an
    explicitly specified electronic and vibrational symmetry sector.
    Explicit nuclear_spin for a homonuclear diatomic returns symmetric
    and antisymmetric pair-spin sectors (the latter is None for I=0).
    The mechanical rotor angular momentum excludes electronic spin.
    For a nonlinear rotor specify the exchange axis in the input ordering.
    With vibrational_parity='thermal', also supply odd_frequency, the
    harmonic energy (hartree) of the single antisymmetric normal mode.
    """
    b = _constants(rotational)
    t = _array(temperature, 'temperature')
    if t.ndim > 1 or np.any(t < 0.):
        raise ValueError('expected a nonnegative temperature or vector of temperatures in K')
    if isinstance(max_j, bool) or not isinstance(max_j, Integral) or max_j < 0:
        raise ValueError('max_j must be a nonnegative integer')
    rtol = _number(rtol, 'rtol')
    if not 0. < rtol < 1.:
        raise ValueError('rtol must lie strictly between 0 and 1')
    if spin is not None:
        return _spin_ensemble(b, t, spin, rtol, max_j, odd_frequency)
    if odd_frequency is not None:
        raise ValueError('odd_frequency requires spin statistics')
    kt = t.reshape(-1)*_KB
    # The J=M=0 ground state has unit weight, energy zero and J_axis²=0.
    excited = np.zeros(t.size)
    numer = np.zeros((t.size, len(b)))
    tail = np.zeros(t.size)
    error = np.zeros(t.size)
    last = np.zeros(t.size, int)
    active = np.flatnonzero(kt > 0.)
    for j in range(int(max_j)+1):
        if not len(active):
            break
        if j:
            e, j2 = _shell(b, j)
            with np.errstate(over='ignore'):
                weight = (2*j+1)*np.exp(-e/kt[active, None])
            excited[active] += weight.sum(axis=1)
            numer[active] += weight @ j2
        with np.errstate(over='ignore'):
            a = b.min()/kt[active]
        z, m = _bounds(a, j+1, 1 if len(b) == 2 else 2)
        q = 1.+excited[active]
        tail[active], error[active], last[active] = z/q, m/q, j
        active = active[(z > rtol*q) | (m > rtol*np.maximum(q, numer[active].sum(axis=1)))]
    if len(active):
        bad = t.reshape(-1)[active].max()
        raise RuntimeError(f'rotor tail exceeds rtol at {bad:g} K, increase max_j above {max_j}')
    partition = 1.+excited
    mean = (numer/partition[:, None]).reshape(t.shape+(len(b),))
    return dict(temperature=t, rotational=b.copy(), partition=partition.reshape(t.shape),
                free_energy=(-kt*np.log1p(excited)).reshape(t.shape), energy=mean @ b,
                mean_j2=mean, last_j=last.reshape(t.shape), partition_tail=tail.reshape(t.shape),
                j2_error=error.reshape(t.shape))


def _parameters(ff, m):
    """Principal B and dB/dq from full or compact fields."""
    kind = ff.get('rotor')
    if kind not in ('linear', 'nonlinear'):
        raise ValueError("specify rotor='linear' or 'nonlinear'")
    dim = 2 if kind == 'linear' else 3
    if 'rotational' in ff or 'inverse_inertia1' in ff:
        b = _array(ff.get('rotational'), 'rotational', (dim,))
        db = _array(ff.get('inverse_inertia1'), 'inverse_inertia1', (dim, m))
        return b, db
    # Compact fields omit the full Coriolis and inertia tensors. Compute
    # only the diagonal derivatives of I in the equilibrium principal frame.
    x = _array(ff.get('coords'), 'coords')
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 2 or np.all(x == x[0]):
        raise ValueError('compact rotors need distinct equilibrium coordinates (atom, xyz)')
    mass = _array(ff.get('mass'), 'mass', (len(x),))*nist.AMU2AU
    d = _directions(ff, x)
    r = x-mass @ x/mass.sum()
    rr = (mass[:, None]*r).T @ r
    inertia, axes = np.linalg.eigh(np.trace(rr)*np.eye(3)-rr)
    if inertia[1] <= 0 or (inertia[0] < 1.e-6*inertia[1]) != (dim == 2):
        raise ValueError('rotor type inconsistent with the equilibrium geometry')
    norm = 2*np.einsum('a,ax,iax->xi', mass, r @ axes, d @ axes)
    di = (norm.sum(axis=0)-norm)[-dim:]
    b = .5/inertia[-dim:]
    return b, -2*b[:, None]**2*di


def response(ff, temperature=0., *, rtol=1.e-10, max_j=512, spin=None):
    """Return rotational moments and the leading centrifugal mean shift in q.

    Accept an anharmonic.force_field, a compact scf_surfaces field or a
    mapping with omega, rotor, rotational and inverse_inertia1 = dB/dq.
    A SpinStatistics object can use the isotope and exchange axis of
    a geometry-bearing field. See docs/M3_ROTOR_SPIN.md.
    """
    w = _omega(ff)
    b, db = _parameters(ff, len(w))
    frequency = None
    if spin is not None:
        spin = _field_spin(ff, b, spin)
        if len(b) == 2 and len(w) != 1:
            raise ValueError('a spin-weighted diatomic requires one vibrational mode')
        if spin.odd_mode is not None and spin.odd_mode >= len(w):
            raise ValueError('odd_mode index out of range')
        if (spin.odd_mode is not None
                and abs(db[:, spin.odd_mode]).max() > 1.e-12+1.e-4*abs(db).max()):
            raise ValueError('diagonal inertia derivative breaks odd-mode exchange symmetry')
        if spin.vibrational_parity == 'thermal':
            if spin.odd_mode is None:
                raise ValueError("vibrational_parity='thermal' requires one identified odd_mode")
            frequency = w[spin.odd_mode]
    result = ensemble(b, temperature, rtol=rtol, max_j=max_j, spin=spin, odd_frequency=frequency)
    if spin is not None and len(b) == 3:
        # A fixed population of the odd doublet can give a cusp in the
        # T=0 free energy if the two transverse constants cross.
        k, other = (spin.exchange_axis+1) % 3, (spin.exchange_axis+2) % 3
        eps = 16*np.finfo(float).eps*b.max()
        tie = (abs(b[k]-b[other]) <= eps
               and not np.allclose(db[k], db[other], atol=1.e-15, rtol=1.e-10))
        crossing = (frequency is not None
                    and abs(frequency-b[spin.exchange_axis]-min(b[k], b[other])) <= eps)
        if (tie or crossing) and np.any((result['temperature'] == 0.) & (result['energy'] > 0.)):
            raise ValueError('degenerate odd sector has no unique free-energy derivative at 0 K')
    gradient = result['mean_j2'] @ db
    result.update(inverse_inertia1=db.copy(), gradient=gradient, centrifugal=-gradient/w,
                  centrifugal_error=result['j2_error'][..., None]*abs(db).sum(axis=0)/w)
    return result
