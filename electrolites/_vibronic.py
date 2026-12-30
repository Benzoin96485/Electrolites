"""Shared harmonic surfaces and oscillator overlaps for Raman, absorption and emission."""
from copy import copy
from numbers import Real

import numpy as np
from pyscf.data import nist

from ._population import array_module, host
from .vibrations import _inputs, _modes, _positive, _real

_WN = nist.HARTREE2WAVENUMBER


def _nonnegative(x, name):
    if not isinstance(x, Real) or isinstance(x, bool) or not np.isfinite(x) or x < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return float(x)


def _frequencies(values, name):
    f = _real(values, name)
    if f.ndim != 1 or not len(f) or np.any(f <= 0):
        raise ValueError(f'expected a vector of positive {name}')
    return f


def _widths(gamma, sigma):
    gamma, sigma = _nonnegative(gamma, 'gamma'), _nonnegative(sigma, 'sigma')
    if not (gamma or sigma):
        raise ValueError('at least one linewidth must be positive')
    return gamma, sigma


def _overlap(ground, excited, rotation, k, ground_measure):
    # Dimensionless coordinates x_g = X x_e + k. Integrating the product
    # of the two Hermite generating functions gives the Gaussian overlap
    # c exp(u.A.u/2 + u.B.v + v.D.v/2 + a.u + b.v).
    n = len(ground)
    x = rotation * np.sqrt(ground[:, None]/excited)
    sign, logdet = np.linalg.slogdet(x)
    if not sign:
        raise ValueError('singular Duschinsky transformation')
    if ground_measure:
        # A direct integral in dQ_g uses the oscillator normalizations
        # on the original surfaces. The unitary change of coordinates
        # would also multiply each excited wavefunction by |det J|^-1/2.
        logdet += np.linalg.slogdet(rotation)[1]
    eye = np.eye(n)
    p_inv = eye + x.T @ x
    p = np.linalg.inv(p_inv)
    r = eye - x @ p @ x.T
    log_c2 = n*np.log(2.) + logdet - np.linalg.slogdet(p_inv)[1] - k @ r @ k
    return (eye-2*r, 2*x @ p, 2*p-eye, np.sqrt(2.)*r @ k,
            -np.sqrt(2.)*p @ x.T @ k, log_c2)


def gaussian(z, matrix, b, log_c2):
    """Contract paired Hermite generating functions with occupation weights z."""
    zd = z[:, :, None]*matrix
    minus = np.linalg.inv(np.eye(len(b)) - zd)
    q = (minus @ (z*b)[:, :, None])[:, :, 0]
    # Each eigenvalue is inside the unit disk. Taking the logarithm of
    # the determinant as a whole would introduce spurious sign flips.
    trace_log = np.log1p(-np.linalg.eigvals(zd)**2).sum(axis=1)
    vacuum = np.exp(log_c2 + q @ b - .5*trace_log)
    return vacuum, q, minus


def harmonic_modes(frequency, displacement, excited_frequency, duschinsky, *, ground_measure=False):
    ground = _frequencies(frequency, 'ground frequencies')
    n = len(ground)
    k = _real(displacement, 'displacement')
    if k.shape != (n,):
        raise ValueError('expected one displacement per mode')
    excited = ground
    overlap = None
    if excited_frequency is not None or duschinsky is not None:
        if excited_frequency is not None:
            excited = _frequencies(excited_frequency, 'excited frequencies')
        rot = np.eye(n) if duschinsky is None else _real(duschinsky, 'Duschinsky matrix')
        if excited.shape != (n,) or rot.shape != (n, n):
            raise ValueError('both surfaces and the Duschinsky matrix must span the same modes')
        overlap = _overlap(ground, excited, rot, k, ground_measure)

    return ground, excited, k, overlap


def surface(frequency, displacement, e00, transition_dipole, excited_frequency, duschinsky):
    ground, excited, k, overlap = harmonic_modes(frequency, displacement, excited_frequency, duschinsky)
    mu = _real(transition_dipole, 'transition dipole')
    if mu.shape != (3,):
        raise ValueError('expected a three-component dipole')
    return ground, excited, k, mu, _positive(e00, '0-0 energy'), overlap


def adiabatic_model(mol, hessian, excited_mol, excited_hessian, adiabatic_energy,
                    transition_dipole, mass, *, project_excited=False, signed=False):
    """Align both mass-weighted Cartesian surfaces in the ground-state frame."""
    if signed:
        energy = _real(adiabatic_energy, 'adiabatic energy')
        if energy.ndim:
            raise ValueError('expected a scalar adiabatic energy')
        energy = float(energy)*_WN
    else:
        energy = _positive(adiabatic_energy, 'adiabatic energy')*_WN
    if (mol.natm != excited_mol.natm or
            any(mol.atom_pure_symbol(i) != excited_mol.atom_pure_symbol(i) for i in range(mol.natm))):
        raise ValueError('expected the same atoms in the same order on both surfaces')
    h, mass, asymmetry = _inputs(mol, hessian, mass)
    he, _, asymmetry_e = _inputs(excited_mol, excited_hessian, mass)
    freq, modes = _modes(mol, h, mass)
    fe, modes_e = _modes(excited_mol, he, mass)
    if len(freq) != len(fe) or np.any(freq <= 0) or np.any(fe <= 0):
        raise ValueError('both minima must have the same number of stable vibrational modes')

    def centered(geometry):
        coords = geometry.atom_coords()
        return coords-np.average(coords, axis=0, weights=mass)

    x, y = centered(mol), centered(excited_mol)
    u, _, vt = np.linalg.svd((mass[:, None]*y).T @ x)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    rotation = u @ vt
    delta = y @ rotation-x
    # Mass normalization cancels amu in the overlap. Convert the displacement
    # to electron masses once before scaling it by the ground frequencies.
    weighted = modes*mass[None, :, None]
    j = np.einsum('iax,jax->ij', weighted, modes_e @ rotation)
    if project_excited:
        # In emission the initially populated surface is the excited one.
        # Project Q_e = J^T Q_g + K_e and invert once for the shared
        # x_g = X x_e + k kernel. A projected J need not be orthogonal.
        ke = -np.einsum('iax,ax->i', modes_e @ rotation, mass[:, None]*delta)
        if np.linalg.matrix_rank(j) != len(freq):
            raise ValueError('singular projected mode transformation')
        j = np.linalg.inv(j.T)
        k = -(j @ ke)*np.sqrt(nist.AMU2AU*freq/_WN)
    else:
        k = np.einsum('iax,ax->i', weighted, delta)*np.sqrt(nist.AMU2AU*freq/_WN)
    zpe = .5*(fe-freq).sum()
    model = dict(frequency=freq, displacement=k, e00=energy+zpe, transition_dipole=transition_dipole,
                 excited_frequency=fe, duschinsky=j)
    info = dict(duschinsky=j, rotation=rotation, modes=modes, adiabatic_energy=energy,
                zero_point_shift=float(zpe), hessian_asymmetry=asymmetry,
                excited_hessian_asymmetry=asymmetry_e)
    return model, info


def gradient_model(mol, hessian, excitation_energy, gradient, transition_dipole, mass, cutoff,
                   *, final_gradient=None, signed=False):
    """Relax in stable normal coordinates with parallel equal-curvature surfaces."""
    h, mass, asymmetry = _inputs(mol, hessian, mass)
    if final_gradient is None and not signed:
        energy = _positive(excitation_energy, 'excitation energy')*_WN
    else:
        gap = _real(excitation_energy, 'signed vertical gap')
        if gap.ndim:
            raise ValueError('expected a scalar vertical gap')
        energy = float(gap)*_WN
    grad = _real(gradient, 'excited-state gradient')
    if grad.shape != (mol.natm, 3):
        raise ValueError('expected an (atom, xyz) excited-state gradient')
    cutoff = _nonnegative(cutoff, 'cutoff')
    freq, modes = _modes(mol, h, mass)
    if not cutoff and np.any(freq <= 0):
        raise ValueError('unstable ground modes, check the minimum or set a positive cutoff')
    idx = np.flatnonzero(freq > cutoff)
    if not len(idx):
        raise ValueError('no modes above cutoff')
    omega = freq[idx]/_WN
    slope = np.einsum('max,ax->m', modes[idx], grad)/np.sqrt(nist.AMU2AU)
    k = -slope/omega**1.5
    pair = {}
    if final_gradient is not None:
        gf = _real(final_gradient, 'final-state gradient')
        if gf.shape != grad.shape:
            raise ValueError('expected an (atom, xyz) final-state gradient')
        sf = np.einsum('max,ax->m', modes[idx], gf)/np.sqrt(nist.AMU2AU)
        kf = -sf/omega**1.5
        pair = dict(initial_gradient=grad, final_gradient=gf,
                    initial_displacement=k, final_displacement=kf,
                    initial_relaxation=float(.5*k**2 @ freq[idx]),
                    final_relaxation=float(.5*kf**2 @ freq[idx]))
        grad, slope, k = grad-gf, slope-sf, k-kf
    hr = .5*k**2
    relaxation = float(hr @ freq[idx])
    # The gap uses the difference of the two individual energy lowerings.
    # The vibrational overlap uses the separation between the two minima.
    shift = pair['initial_relaxation']-pair['final_relaxation'] if pair else relaxation
    model = dict(frequency=freq[idx], displacement=k, e00=energy-shift,
                 transition_dipole=transition_dipole)
    info = dict(all_frequencies=freq, mode_index=idx, modes=modes[idx],
                hessian_asymmetry=asymmetry, gradient=grad, mode_gradient=slope,
                vertical_energy=energy, huang_rhys=hr, reorganization_energy=relaxation, **pair)
    return model, info


def td_model(td, state, hessian, mass, cutoff, *, excited_mol=None, excited_hessian=None,
             adiabatic_energy=None):
    """Evaluate a spin-conserving transition at the ground minimum on the SCF backend."""
    from ._raman import reference
    from .excited_population import _root

    surfaces = [x is not None for x in (excited_mol, excited_hessian, adiabatic_energy)]
    if any(surfaces):
        if not all(surfaces):
            raise ValueError('supply excited_mol, excited_hessian and adiabatic_energy together')
        _positive(adiabatic_energy, 'adiabatic energy')
        if _nonnegative(cutoff, 'cutoff'):
            raise ValueError('cutoff applies only to the vertical-gradient model')
    _root(td, state)
    if td.e is None or state > len(td.e):
        raise ValueError('missing excitation energy for the requested state')
    energies = _real(td.e, 'excitation energies')
    energy = _positive(energies[state-1], 'excitation energy')
    if np.any(abs(np.delete(energies, state-1)-energy) < 1e-9):
        raise NotImplementedError('degenerate TD states require a subspace treatment')
    if getattr(td._scf, 'with_solvent', None) is not None or getattr(td, 'with_solvent', None) is not None:
        raise NotImplementedError('the vibronic model requires a vacuum reference')
    mf = reference(td._scf)
    if host(mf.mo_occ).ndim == 1 and not td.singlet:
        raise NotImplementedError('spin-forbidden transitions require a spin-orbit treatment')
    obj = copy(td)
    obj._scf = mf
    mu = obj.transition_dipole()[state-1]
    if excited_mol is None:
        grad = obj.nuc_grad_method().kernel(state=int(state))
    if hessian is None:
        hessian = mf.Hessian().kernel()
    if excited_mol is None:
        model, info = gradient_model(mf.mol, hessian, energy, grad, mu, mass, cutoff)
    else:
        model, info = adiabatic_model(mf.mol, hessian, excited_mol, excited_hessian,
                                      adiabatic_energy, mu, mass)
        info['vertical_energy'] = energy*_WN
    info.update(state=int(state), backend='cpu' if array_module(mf.mo_coeff) is np else 'gpu')
    return model, info
