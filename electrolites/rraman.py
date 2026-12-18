"""Zero-temperature resonant Raman scattering in the Condon approximation.

Energies and linewidths in the spectral API are wavenumbers (cm^-1).
Electronic structure inputs to vertical_gradient are in atomic units.
See docs/M3_RRAMAN.md for the normal-coordinate convention.
"""
from numbers import Integral

import numpy as np

from . import _vibronic as vib
from .vibrations import _real

__all__ = ['spectrum', 'vertical_gradient', 'adiabatic_hessians', 'resonance_raman', 'profile']


def profile(result, grid, *, gamma=5., sigma=0., intensity=False):
    """Broaden sticks with unit-area Voigt lines, returning (laser, grid).

    The Lorentzian HWHM gamma and Gaussian standard deviation sigma (cm^-1)
    describe the resolved Raman lines independently of electronic damping.
    Set intensity=True for photon-energy-weighted sticks.
    """
    from scipy.special import voigt_profile

    gamma, sigma = vib._widths(gamma, sigma)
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


def _mixed(z, overlap, second):
    # Contract all intermediate oscillator occupations at once. Only the
    # constant, linear and quadratic coefficients on the final leg are needed.
    a2, cross, d2, a, b, log_c2 = overlap
    vacuum, q, minus = vib.gaussian(z, d2, b, log_c2)
    linear = a + q @ cross.T
    quadratic = None
    if second:
        response = .5*(minus - np.linalg.inv(np.eye(len(b)) + z[:, :, None]*d2))*z[:, None, :]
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
    if (overlap is None and len(detuning) >= 64
            and max(len(detuning), panels)*len(nodes)*(n+len(i)) <= 1048576
            and np.allclose(np.diff(detuning), detuning[1]-detuning[0], rtol=1e-11, atol=1e-10)):
        # A uniform excitation scan needs the same Gauss panels as a single
        # laser. Transform all final states together, retaining both phases.
        from .vibronic import _fourier

        t = (2*np.arange(panels)[:, None]+1+nodes)*half
        z = np.exp(-1j*np.outer(t, freq))
        linear = (1-z)*d
        corr = np.exp((z-1) @ (d*d)-gamma*t.ravel()-.5*(sigma*t.ravel())**2)
        if second:
            quadratic = linear[:, i]*linear[:, j]/np.sqrt(1.+(i == j))
            linear = np.column_stack((linear, quadratic))
        corr *= np.tile(weights, panels)
        values = _fourier(t, corr[:, None]*linear, detuning, 2*half, complex_output=True)
        return values*(1j*half*vib._WN)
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
    return result*(1j*half*vib._WN)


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
    ground, excited, k, mu, e00, overlap = vib.surface(
        frequency, displacement, e00, transition_dipole, excited_frequency, duschinsky)
    n = len(ground)
    laser = vib._frequencies(np.atleast_1d(_real(e00 if laser is None else laser, 'laser')), 'lasers')
    gamma, sigma = vib._widths(gamma, sigma)
    if not isinstance(order, Integral) or isinstance(order, bool) or order not in (1, 2):
        raise ValueError('Raman order must be 1 or 2')
    i, j = np.triu_indices(n if order == 2 else 0)
    shift = np.concatenate((ground, ground[i]+ground[j]))
    band = np.column_stack((np.r_[np.arange(n), i], np.r_[np.full(n, -1), j]))
    coeff, points = _propagator(excited, k, laser-e00, gamma, sigma, (i, j), overlap)
    alpha = coeff[:, :, None, None]*np.outer(mu, mu)
    # For a single real Condon dipole alpha has rank one. The rotational
    # invariant 45|tr(alpha)/3|^2 + 7*anisotropy^2 reduces to this expression.
    activity = 12*(mu @ mu)**2*abs(coeff)**2
    intensity = activity*(np.maximum(laser[:, None]-shift, 0.)/vib._WN)**4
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
    model, info = vib.adiabatic_model(mol, hessian, excited_mol, excited_hessian, adiabatic_energy,
                                      transition_dipole, mass)
    result = spectrum(**model, laser=laser, gamma=gamma, sigma=sigma, order=order)
    result.update(info)
    return result


def _from_gradient(model, info, laser, gamma, sigma, order):
    result = spectrum(**model, laser=laser, gamma=gamma, sigma=sigma, order=order)
    band = result['band']
    band[band >= 0] = info['mode_index'][band[band >= 0]]
    result.update(info)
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
    model, info = vib.gradient_model(mol, hessian, excitation_energy, gradient,
                                    transition_dipole, mass, cutoff)
    return _from_gradient(model, info, laser, gamma, sigma, order)


def resonance_raman(td, state=1, *, hessian=None, mass=None, cutoff=0.,
                    laser=None, gamma=50., sigma=250., order=2):
    """From a converged molecular TDA or TDHF/TDDFT solution, using a one-based root.

    Compute the excited-state gradient and, unless supplied, the ground
    Hessian on the reference backend. Normal-mode analysis, quadrature and
    returned arrays are on the host. See vertical_gradient and spectrum.
    """
    model, info = vib.td_model(td, state, hessian, mass, cutoff)
    return _from_gradient(model, info, laser, gamma, sigma, order)
