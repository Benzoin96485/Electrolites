"""Resonance Raman scattering on one harmonic electronic surface.

Energies and linewidths in the spectral API are wavenumbers (cm^-1).
Electronic structure inputs to vertical_gradient are in atomic units.
See docs/M3_RRAMAN.md for the normal-coordinate convention.
"""
from numbers import Integral

import numpy as np

from . import _asa_modes as modes, _asa_profiles as profiles, _vibronic as vib, vibronic
from ._population import host
from .vibrations import _real

__all__ = ['spectrum', 'vertical_gradient', 'adiabatic_hessians', 'resonance_raman', 'profile']


def profile(result, grid, *, gamma=5., sigma=0., intensity=False, backend='cpu'):
    """Broaden sticks with unit-area Voigt lines, returning (laser, grid).

    The Lorentzian HWHM gamma and Gaussian standard deviation sigma (cm^-1)
    describe the resolved Raman lines independently of electronic damping.
    Set intensity=True for photon-energy-weighted sticks. Use backend='gpu'
    for a CUDA convolution. Negative shifts denote anti-Stokes lines.
    """
    vibronic._check_backend(backend)
    gamma, sigma = vib._widths(gamma, sigma)
    grid = _real(grid, 'grid')
    if grid.ndim != 1 or not len(grid) or np.any(np.diff(grid) <= 0):
        raise ValueError('expected a strictly increasing grid')
    if backend == 'gpu':
        import cupy as xp
        from ._golden_rule_gpu import voigt_profile
    else:
        xp = np
        from scipy.special import voigt_profile

    grid = xp.asarray(grid)
    line = xp.asarray(result['frequency'])
    weights = xp.asarray(result['intensity' if intensity else 'activity'])
    out = xp.zeros((len(weights), len(grid)))
    block = max(1, 1000000//len(grid))
    for start in range(0, len(line), block):
        sl = slice(start, start+block)
        v = voigt_profile(grid-line[sl, None], sigma, gamma)
        out += weights[:, sl] @ v
    return host(out)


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


def _channels(ground, excited, k, mu, overlap, detuning, gamma, sigma, pairs, paths,
              ensemble, kt, moment, tensor, resolve, xp):
    """Retain one amplitude per initial/final pair until after the tensor contraction."""
    dyad = xp.asarray(np.outer(mu, mu))
    factor = 12*(mu @ mu)**2
    if paths is None:
        # Cold Condon scan. Keep the memory-bounded CPU contraction of all
        # quadratic channels and the parallel-mode CUDA specialization.
        if xp is np:
            value, points = _propagator(excited, k, detuning, gamma, sigma, pairs, overlap)
        else:
            value, points = profiles._response(detuning, ground, excited, k, gamma, sigma, pairs,
                                                xp=xp, return_points=True)
            value = value[:, 1:]  # omit the elastic channel
        return factor*abs(value)**2, value[:, None, :, None, None]*dyad, points

    moments = None if moment is None else [moment]
    if moments is not None and overlap is None:
        # Applying the coordinate at each vertex couples neighbouring levels.
        overlap = vib._overlap(ground, excited, np.eye(len(ground)), k, False)
    activity = xp.zeros((len(detuning), len(paths)))
    weighted = None
    if resolve or not kt:
        weighted = xp.zeros((len(detuning), len(ensemble[0]), len(paths), 3, 3), dtype=complex)
    points = 0
    for sl, channels, (block,) in modes.blocks(ground, paths, ensemble, kt, 1, moments,
                                               batch_scale=1 if xp is np else 8):
        # Damping acts inside each complex amplitude. No static disorder average.
        value, count = profiles._response(detuning, ground, excited, k, gamma, sigma, block,
                                           overlap, xp=xp, return_points=True)
        points = max(points, count)
        shape = (len(detuning), len(block.levels), len(block.paths))
        lines = xp.asarray(channels[:shape[-1]])
        if moment is None:
            value = value.reshape(shape)
            power = factor*abs(value)**2
            if weighted is not None:
                weighted[:, sl, lines] = value[..., None, None]*dyad
        else:
            value = value.reshape(*shape, 3, 3)
            power = 12*profiles._tensor_power(value, tensor)
            if weighted is not None:
                weighted[:, sl, lines] = value
        # Distinct base levels are incoherent. Each level repeats the same
        # ordered line indices, so reduce levels before writing to the grid.
        activity[:, lines] += power.sum(axis=1)
    return activity, weighted, points


def spectrum(frequency, displacement, e00, transition_dipole, *, laser=None,
             gamma=50., sigma=250., order=2, excited_frequency=None, duschinsky=None,
             temperature=0., branches='stokes', thermal_tol=1e-8, max_states=512,
             dipole_derivative=None, dipole_origin='ground', tensor='isotropic',
             resolve=False, backend='cpu'):
    """Resonant Raman sticks for one electronic state with real transition moments.

    Supply positive ground frequencies, dimensionless signed displacements
    k = sqrt(omega_g) * (Q_min,e - Q_min,g) in ground normal coordinates,
    the 0-0 energy and a real electric transition dipole (a.u.). Optional
    excited-state data specify Q_g = J Q_e + K in mass-weighted coordinates.
    laser defaults to e00 and can be a vector. gamma is Lorentzian HWHM
    and sigma Gaussian standard deviation, both damping the amplitude.
    dipole_derivative rows are Cartesian dipole derivatives per dimensionless
    ground coordinate. dipole_origin specifies the minimum for the dipole.
    Tensor 'isotropic' uses the full polarized angular average, 'symmetric'
    removes the antisymmetric part, and 'norm' uses the Frobenius norm.

    Temperature is in K. branches='all' includes anti-Stokes lines and,
    at order two, difference bands. thermal_tol bounds the omitted base
    population within max_states. activity is the incoherent sum over
    initial levels. intensity includes the fourth power of the scattered
    photon energy in a.u., zero for closed channels. band contains zero-based
    mode pairs with -1 for fundamentals. polarizability is the complex
    (laser, line, outgoing, incoming) tensor at 0 K and None at positive
    temperature. resolve=True also returns weighted_polarizability with a
    base-level axis after laser and the square root of the actual initial
    probability included. backend='gpu' evaluates spectral kernels with CuPy.
    All returned arrays reside on the host. See docs/M3_RRAMAN_THERMAL.md.
    """
    vibronic._check_backend(backend)
    vibronic._check_origin(dipole_origin)
    if not isinstance(order, Integral) or isinstance(order, bool) or order not in (1, 2):
        raise ValueError('Raman order must be 1 or 2')
    if branches not in ('stokes', 'all'):
        raise ValueError("branches must be 'stokes' or 'all'")
    if tensor not in ('isotropic', 'symmetric', 'norm'):
        raise ValueError("tensor must be 'isotropic', 'symmetric' or 'norm'")
    if not isinstance(resolve, (bool, np.bool_)):
        raise ValueError('resolve must be boolean')
    if duschinsky is not None:
        duschinsky = _real(duschinsky, 'Duschinsky matrix')
    ground, excited, k, mu, e00, overlap = vib.surface(
        frequency, displacement, e00, transition_dipole, excited_frequency, duschinsky)
    laser = vib._frequencies(np.atleast_1d(_real(e00 if laser is None else laser, 'laser')), 'lasers')
    gamma, sigma = vib._widths(gamma, sigma)
    temperature = vib._nonnegative(temperature, 'temperature')
    kt = vibronic._KT*temperature
    moment = None
    if dipole_derivative is not None:
        deriv = _real(dipole_derivative, 'dipole derivative')
        if deriv.shape != (len(k), 3):
            raise ValueError('expected three dipole derivative components per mode')
        if deriv.any():
            moment = (mu if dipole_origin == 'ground' else mu-k @ deriv, deriv)
    ensemble = modes.populations(ground, kt, thermal_tol, max_states)
    band, shift, pairs = modes.bands(ground, order, branches)
    paths = None
    if kt or branches == 'all' or moment is not None or (backend == 'gpu' and overlap is not None):
        paths = modes.changes(band, pairs, len(ground), branches)
    xp = np
    if backend == 'gpu':
        import cupy as xp
    activity, weighted, points = _channels(ground, excited, k, mu, overlap, laser-e00, gamma, sigma,
                                           pairs, paths, ensemble, kt, moment, tensor, resolve, xp)
    scattered = xp.maximum(xp.asarray(laser)[:, None]-xp.asarray(shift), 0.)
    intensity = activity*(scattered/vib._WN)**4
    if weighted is not None:
        weighted = host(weighted)
    levels, population, omitted = ensemble
    result = dict(laser=laser, frequency=shift, band=band, e00=e00, gamma=gamma, sigma=sigma,
                  mode_frequency=ground, excited_frequency=excited, displacement=k,
                  transition_dipole=mu, dipole_origin=dipole_origin, tensor=tensor,
                  polarizability=None if kt else weighted[:, 0], activity=host(activity),
                  intensity=host(intensity), quadrature_points=points, temperature=temperature,
                  branches=branches, base_quanta=levels, population=population,
                  omitted_population=omitted, spectral_backend=backend)
    if resolve:
        result['weighted_polarizability'] = weighted
    if branches == 'all':
        result['quanta_change'] = modes.quanta_change(paths, len(ground))
    if dipole_derivative is not None:
        result['dipole_derivative'] = deriv
    if duschinsky is not None:
        result['duschinsky'] = duschinsky
    return result


def _evaluate(model, info, **options):
    result = spectrum(**model, **options)
    if 'mode_index' in info:
        band = result['band']
        band[band >= 0] = info['mode_index'][band[band >= 0]]
    result.update(info)
    return result


def adiabatic_hessians(mol, hessian, excited_mol, excited_hessian, adiabatic_energy,
                       transition_dipole, *, mass=None, laser=None, gamma=50., sigma=250., order=2,
                       temperature=0., branches='stokes', thermal_tol=1e-8, max_states=512,
                       dipole_derivative=None, dipole_origin='ground', tensor='isotropic',
                       resolve=False, backend='cpu'):
    """Build the Duschinsky transformation from two Cartesian minima and Hessians.

    Use the same atoms in the same order. The electronic energy difference
    between minima is in Hartree, before the zero-point correction. Supply
    one transition dipole in the ground geometry frame. The returned proper
    rotation maps centered excited-state row coordinates into that frame.
    See spectrum for thermal, linear dipole and CUDA options.
    """
    model, info = vib.adiabatic_model(mol, hessian, excited_mol, excited_hessian, adiabatic_energy,
                                      transition_dipole, mass)
    return _evaluate(model, info, laser=laser, gamma=gamma, sigma=sigma, order=order,
                     temperature=temperature, branches=branches, thermal_tol=thermal_tol,
                     max_states=max_states, dipole_derivative=dipole_derivative,
                     dipole_origin=dipole_origin, tensor=tensor, resolve=resolve, backend=backend)


def vertical_gradient(mol, hessian, excitation_energy, gradient, transition_dipole, *,
                      mass=None, cutoff=0., laser=None, gamma=50., sigma=250., order=2,
                      temperature=0., branches='stokes', thermal_tol=1e-8, max_states=512,
                      dipole_derivative=None, dipole_origin='ground', tensor='isotropic',
                      resolve=False, backend='cpu'):
    """Project a vertical excited-state gradient and compute the displaced-oscillator spectrum.

    Use an optimized ground geometry, its Cartesian Hessian, the vertical
    excitation energy (Eh), total excited-state gradient (Eh/bohr) and
    transition dipole (a.u.). mass is in amu. An explicit positive cutoff
    retains only modes above that wavenumber, including in the relaxation
    energy. band indexes the original all_frequencies array. Derivatives
    and quanta arrays follow the retained modes. See spectrum for options.
    """
    model, info = vib.gradient_model(mol, hessian, excitation_energy, gradient,
                                    transition_dipole, mass, cutoff)
    return _evaluate(model, info, laser=laser, gamma=gamma, sigma=sigma, order=order,
                     temperature=temperature, branches=branches, thermal_tol=thermal_tol,
                     max_states=max_states, dipole_derivative=dipole_derivative,
                     dipole_origin=dipole_origin, tensor=tensor, resolve=resolve, backend=backend)


def resonance_raman(td, state=1, *, hessian=None, mass=None, cutoff=0.,
                    laser=None, gamma=50., sigma=250., order=2, excited_mol=None,
                    excited_hessian=None, adiabatic_energy=None, temperature=0.,
                    branches='stokes', thermal_tol=1e-8, max_states=512,
                    dipole_derivative=None, ht_step=None, dipole_origin='ground',
                    tensor='isotropic', resolve=False, spectral_backend='cpu'):
    """From one converged molecular TDA or TDHF/TDDFT root, with one-based indexing.

    Compute the gradient and optional native ground Hessian on the SCF
    backend. Supply excited_mol, excited_hessian and adiabatic_energy (Eh)
    together for an aligned two-minimum model in place of the gradient.
    Set ht_step to a positive dimensionless central-difference displacement
    to track the transition dipole at the ground or model excited minimum,
    or supply dipole_derivative at the ground minimum. spectral_backend
    selects only the subsequent spectral integration. See spectrum.
    """
    vibronic._check_backend(spectral_backend)
    model, info, dipole_derivative = vibronic._electric_model(
        td, state, hessian, mass, cutoff, dipole_derivative, ht_step, dipole_origin,
        excited_mol=excited_mol, excited_hessian=excited_hessian, adiabatic_energy=adiabatic_energy)
    return _evaluate(model, info, laser=laser, gamma=gamma, sigma=sigma, order=order,
                     temperature=temperature, branches=branches, thermal_tol=thermal_tol,
                     max_states=max_states, dipole_derivative=dipole_derivative,
                     dipole_origin=dipole_origin, tensor=tensor, resolve=resolve, backend=spectral_backend)
