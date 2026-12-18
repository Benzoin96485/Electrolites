"""Zero-temperature resonant Raman scattering in the Condon approximation.

Energies and linewidths in the spectral API are wavenumbers (cm^-1).
Electronic structure inputs to vertical_gradient are in atomic units.
See docs/M3_RRAMAN.md for the normal-coordinate convention.
"""
from copy import copy
from numbers import Integral, Real

import numpy as np
from pyscf.data import nist

from ._population import array_module, host
from .vibrations import _inputs, _modes, _positive, _real

__all__ = ['spectrum', 'vertical_gradient', 'adiabatic_hessians', 'resonance_raman', 'profile']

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


def profile(result, grid, *, gamma=5., sigma=0., intensity=False):
    """Broaden sticks with unit-area Voigt lines, returning (laser, grid).

    The Lorentzian HWHM gamma and Gaussian standard deviation sigma (cm^-1)
    describe the resolved Raman lines independently of electronic damping.
    Set intensity=True for photon-energy-weighted sticks.
    """
    from scipy.special import voigt_profile

    gamma, sigma = _widths(gamma, sigma)
    grid = _real(grid, 'grid')
    if grid.ndim != 1 or not len(grid) or np.any(np.diff(grid) <= 0):
        raise ValueError('expected a strictly increasing grid')
    line = result['frequency']
    weights = result['intensity' if intensity else 'activity']
    out = np.zeros((len(weights), len(grid)))
    block = max(1, 1000000//len(grid))
    for start in range(0, len(line), block):
        sl = slice(start, start+block)
        v = voigt_profile(grid-line[sl, None], sigma, gamma)
        out += weights[:, sl] @ v
    return out


def _overlap(ground, excited, rotation, k):
    # Dimensionless coordinates x_g = X x_e + k. Integrating the product
    # of the two Hermite generating functions gives the Gaussian overlap
    # c exp(u.A.u/2 + u.B.v + v.D.v/2 + a.u + b.v).
    n = len(ground)
    x = rotation * np.sqrt(ground[:, None]/excited)
    sign, logdet = np.linalg.slogdet(x)
    if not sign:
        raise ValueError('singular Duschinsky transformation')
    eye = np.eye(n)
    p_inv = eye + x.T @ x
    p = np.linalg.inv(p_inv)
    r = eye - x @ p @ x.T
    log_c2 = n*np.log(2.) + logdet - np.linalg.slogdet(p_inv)[1] - k @ r @ k
    return (eye-2*r, 2*x @ p, 2*p-eye, np.sqrt(2.)*r @ k,
            -np.sqrt(2.)*p @ x.T @ k, log_c2)


def _mixed(z, overlap, second):
    # Contract all intermediate oscillator occupations at once. Only the
    # constant, linear and quadratic coefficients on the final leg are needed.
    a2, cross, d2, a, b, log_c2 = overlap
    zd = z[:, :, None]*d2
    eye = np.eye(len(b))
    minus = np.linalg.inv(eye - zd)
    q = (minus @ (z*b)[:, :, None])[:, :, 0]
    # Each eigenvalue is inside the unit disk. Taking the logarithm of
    # the determinant as a whole would introduce spurious sign flips.
    trace_log = np.log1p(-np.linalg.eigvals(zd)**2).sum(axis=1)
    vacuum = np.exp(log_c2 + q @ b - .5*trace_log)
    linear = a + q @ cross.T
    quadratic = None
    if second:
        response = .5*(minus - np.linalg.inv(eye + zd))*z[:, None, :]
        quadratic = a2 + cross @ response @ cross.T
    return vacuum, linear, quadratic


def _integrate(freq, k, detuning, gamma, sigma, pairs, overlap, stop, panels):
    """Integrate the retarded propagator in blocks, with time in inverse cm^-1."""
    n = len(freq)
    i, j = pairs
    second = bool(len(i))
    result = np.zeros((len(detuning), n+len(i)), dtype=complex)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    half = stop/(2*panels)
    d = k/np.sqrt(2.)
    # Limit time-dependent storage. The parallel-mode path needs only
    # O(block * modes), even for all overtones and combinations.
    block = max(1, min(256, 32768//(len(detuning) + (n if overlap is None else n*n))))
    for start in range(0, panels, block):
        panel = np.arange(start, min(start+block, panels))
        t = ((2*panel[:, None]+1+nodes)*half).ravel()
        z = np.exp(-1j*np.outer(t, freq))
        if overlap is None:
            vacuum = np.exp((z-1) @ (d*d))
            linear = (1-z)*d
            quadratic = None
        else:
            vacuum, linear, quadratic = _mixed(z, overlap, second)
        w = np.exp(1j*np.outer(detuning, t))
        w *= vacuum*np.exp(-gamma*t - .5*(sigma*t)**2)*np.tile(weights, len(panel))
        result[:, :n] += w @ linear
        if second:
            for row, weight in zip(result, w):
                moment = linear.T @ (weight[:, None]*linear)
                if quadratic is not None:
                    moment += np.einsum('t,tij->ij', weight, quadratic)
                row[n:] += moment[i, j]
    result[:, n:] /= np.sqrt(1. + (i == j))
    return result*(1j*half*_WN)


def _propagator(freq, k, detuning, gamma, sigma, pairs, overlap):
    # Stop at exp(-35) damping. Resolve both the optical detuning and the
    # populated vibrational progression, then check convergence on refinement.
    stop = 70/(gamma + np.hypot(gamma, np.sqrt(70.)*sigma))
    bandwidth = (max(abs(detuning)) + (1 + .5*k @ k)*freq.max() + gamma + sigma)
    panels = max(4, int(np.ceil(stop*bandwidth/16)))
    previous = None
    while panels <= 65536:
        current = _integrate(freq, k, detuning, gamma, sigma, pairs, overlap, stop, panels)
        if previous is not None and np.allclose(current, previous, rtol=1e-9, atol=1e-9):
            return current, panels*16
        previous = current
        panels *= 2
    raise RuntimeError('resonant Raman quadrature failed to converge within 1048576 points')


def spectrum(frequency, displacement, e00, transition_dipole, *, laser=None,
             gamma=50., sigma=250., order=2, excited_frequency=None, duschinsky=None):
    """Compute resonant Stokes sticks for a single electronic state at 0 K.

    Supply positive ground frequencies, dimensionless signed displacements
    k = sqrt(omega_g) * (Q_min,e - Q_min,g) in ground normal coordinates,
    the 0-0 energy and a real electric transition dipole (a.u.). Optional
    excited-state data specify Q_g = J Q_e + K in mass-weighted coordinates.
    laser defaults to e00 and can be a vector. gamma is the Lorentz HWHM
    and sigma the Gaussian standard deviation of the electronic transition.

    Output arrays start with (laser, line). polarizability is complex in
    atomic units, activity is the orientational scattering factor, intensity
    includes the fourth power of the scattered photon energy in a.u. The
    latter is zero for closed channels and has no absolute cross-section
    prefactor. band lists zero-based mode pairs with -1 for fundamentals.
    """
    ground = _frequencies(frequency, 'ground frequencies')
    n = len(ground)
    k = _real(displacement, 'displacement')
    mu = _real(transition_dipole, 'transition dipole')
    if k.shape != (n,) or mu.shape != (3,):
        raise ValueError('expected one displacement per mode and a three-component dipole')
    e00 = _positive(e00, '0-0 energy')
    laser = _frequencies(np.atleast_1d(_real(e00 if laser is None else laser, 'laser')), 'lasers')
    gamma, sigma = _widths(gamma, sigma)
    if not isinstance(order, Integral) or isinstance(order, bool) or order not in (1, 2):
        raise ValueError('Raman order must be 1 or 2')
    excited = ground
    overlap = None
    if excited_frequency is not None or duschinsky is not None:
        if excited_frequency is not None:
            excited = _frequencies(excited_frequency, 'excited frequencies')
        rot = np.eye(n) if duschinsky is None else _real(duschinsky, 'Duschinsky matrix')
        if excited.shape != (n,) or rot.shape != (n, n):
            raise ValueError('both surfaces and the Duschinsky matrix must span the same modes')
        overlap = _overlap(ground, excited, rot, k)

    i, j = np.triu_indices(n if order == 2 else 0)
    shift = np.concatenate((ground, ground[i]+ground[j]))
    band = np.column_stack((np.r_[np.arange(n), i], np.r_[np.full(n, -1), j]))
    coeff, points = _propagator(excited, k, laser-e00, gamma, sigma, (i, j), overlap)
    alpha = coeff[:, :, None, None]*np.outer(mu, mu)
    # For a single real Condon dipole alpha has rank one. The rotational
    # invariant 45|tr(alpha)/3|^2 + 7*anisotropy^2 reduces to this expression.
    activity = 12*(mu @ mu)**2*abs(coeff)**2
    intensity = activity*(np.maximum(laser[:, None]-shift, 0.)/_WN)**4
    return dict(laser=laser, frequency=shift, band=band, e00=e00, gamma=gamma, sigma=sigma,
                mode_frequency=ground, excited_frequency=excited, displacement=k,
                transition_dipole=mu, polarizability=alpha, activity=activity,
                intensity=intensity, quadrature_points=points)


def adiabatic_hessians(mol, hessian, excited_mol, excited_hessian, adiabatic_energy,
                       transition_dipole, *, mass=None, laser=None, gamma=50., sigma=250., order=2):
    """Build the Duschinsky transformation from two Cartesian minima and Hessians.

    Use the same atoms in the same order. The electronic energy difference
    between minima is in Hartree, before the zero-point correction. Supply
    one transition dipole in the ground geometry frame. The returned proper
    rotation maps centered excited-state row coordinates into that frame.
    """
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
    k = np.einsum('iax,ax->i', weighted, delta)*np.sqrt(nist.AMU2AU*freq/_WN)
    zpe = .5*(fe-freq).sum()
    result = spectrum(freq, k, energy+zpe, transition_dipole, laser=laser,
                      gamma=gamma, sigma=sigma, order=order, excited_frequency=fe, duschinsky=j)
    result.update(duschinsky=j, rotation=rotation, modes=modes, adiabatic_energy=energy,
                  zero_point_shift=float(zpe), hessian_asymmetry=asymmetry,
                  excited_hessian_asymmetry=asymmetry_e)
    return result


def vertical_gradient(mol, hessian, excitation_energy, gradient, transition_dipole, *,
                      mass=None, cutoff=0., laser=None, gamma=50., sigma=250., order=2):
    """Project a vertical excited-state gradient and compute the displaced-oscillator spectrum.

    Use an optimized ground geometry, its Cartesian Hessian, the vertical
    excitation energy (Eh), total excited-state gradient (Eh/bohr) and
    transition dipole (a.u.). mass is in amu. An explicit positive cutoff
    retains only modes above that wavenumber, including in the relaxation
    energy. band indexes the original all_frequencies array.
    """
    h, mass, asymmetry = _inputs(mol, hessian, mass)
    energy = _positive(excitation_energy, 'excitation energy')*_WN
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
    hr = .5*k**2
    relaxation = float(hr @ freq[idx])
    result = spectrum(freq[idx], k, energy-relaxation, transition_dipole,
                      laser=laser, gamma=gamma, sigma=sigma, order=order)
    band = result['band']
    band[band >= 0] = idx[band[band >= 0]]
    result.update(all_frequencies=freq, mode_index=idx, modes=modes[idx],
                  hessian_asymmetry=asymmetry, gradient=grad, mode_gradient=slope,
                  vertical_energy=energy, huang_rhys=hr, reorganization_energy=relaxation)
    return result


def resonance_raman(td, state=1, *, hessian=None, mass=None, cutoff=0.,
                    laser=None, gamma=50., sigma=250., order=2):
    """From a converged molecular TDA or TDHF/TDDFT solution, using a one-based root.

    Compute the excited-state gradient and, unless supplied, the ground
    Hessian on the reference backend. Normal-mode analysis, quadrature and
    returned arrays are on the host. See vertical_gradient and spectrum.
    """
    from ._raman import reference
    from .excited_population import _root

    _root(td, state)
    if td.e is None or state > len(td.e):
        raise ValueError('missing excitation energy for the requested state')
    energies = _real(td.e, 'excitation energies')
    energy = _positive(energies[state-1], 'excitation energy')
    if np.any(abs(np.delete(energies, state-1)-energy) < 1e-9):
        raise NotImplementedError('degenerate TD states require a subspace treatment')
    if getattr(td._scf, 'with_solvent', None) is not None or getattr(td, 'with_solvent', None) is not None:
        raise NotImplementedError('resonant Raman requires a vacuum reference')
    mf = reference(td._scf)
    if host(mf.mo_occ).ndim == 1 and not td.singlet:
        raise NotImplementedError('spin-forbidden transitions require a spin-orbit treatment')
    obj = copy(td)
    obj._scf = mf
    mu = obj.transition_dipole()[state-1]
    grad = obj.nuc_grad_method().kernel(state=int(state))
    if hessian is None:
        hessian = mf.Hessian().kernel()
    result = vertical_gradient(mf.mol, hessian, energy, grad, mu, mass=mass, cutoff=cutoff,
                               laser=laser, gamma=gamma, sigma=sigma, order=order)
    result.update(state=int(state), backend='cpu' if array_module(mf.mo_coeff) is np else 'gpu')
    return result
