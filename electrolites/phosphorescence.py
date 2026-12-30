"""Harmonic phosphorescence from an isolated triplet to a singlet ground state.

Use spectrum for supplied complex moments or run for restricted SOC-TDA
and SOC-TDHF/TDDFT. See docs/M3_PHOSPHORESCENCE.md for the energy convention.
"""
import numpy as np
from pyscf.data import nist

from . import _vibronic as vib
from . import vibronic
from .vibrations import _real

__all__ = ['spectrum', 'adiabatic_hessians', 'from_td', 'run']


def _populations(energies, temperature, populations):
    if populations is None:
        delta = energies-energies.min()
        # Equal populations within a numerically degenerate lowest manifold.
        delta[delta < 1e-8] = 0.
        if temperature == 0.:
            weights = (delta == 0.).astype(float)
        else:
            weights = np.exp(-delta/(vibronic._KT*temperature))
    else:
        weights = _real(populations, 'populations')
        if weights.shape != (3,) or np.any(weights < 0.) or not np.any(weights > 0.):
            raise ValueError('expected three nonnegative populations with positive sum')
        weights = weights/weights.max()
    return weights/weights.sum()


def _moments(x, shape, name):
    a = vibronic._moment(x, shape, name).astype(complex, copy=False)
    return a, vibronic._pack(a)


def spectrum(frequency, displacement, e00, transition_dipole, *, grid,
             temperature=298.15, gamma=50., sigma=0., excited_frequency=None,
             duschinsky=None, dipole_derivative=None, populations=None, measure='normalized', backend='cpu'):
    """Return three sublevel spectra and their population-weighted sum.

    e00 is a common origin or three positive origins in cm^-1. Supply
    transition_dipole (3, 3) in a.u. and optional dipole_derivative
    (3, modes, 3) per dimensionless ground coordinate at the ground minimum.
    The first axis enumerates initial sublevels. Both arrays can be complex.

    Frequencies, linewidths and grid use cm^-1, temperature is in K. The
    coordinate convention and broadening match vibronic.spectrum. Optional
    populations replace thermal sublevel weights but preserve vibrational
    equilibrium. Rates in s^-1 cover only the user grid interval. Emitted
    power is in W per cm^-1 per excited molecule.

    The default includes the normalization Jacobian for projected modes.
    measure='ground' integrates the original oscillators in dQ_g directly
    for comparison with ESD. It can change the integrated strength when
    the mode transformation is nonorthogonal. backend='gpu' selects
    CuPy for the spectral integration. Returned arrays are NumPy arrays.
    """
    vibronic._check_backend(backend)
    if measure not in ('normalized', 'ground'):
        raise ValueError("measure must be 'normalized' or 'ground'")
    ground, excited, k, overlap = vib.harmonic_modes(
        frequency, displacement, excited_frequency, duschinsky, ground_measure=measure == 'ground')
    grid = vibronic._grid(grid)
    gamma, sigma = vib._widths(gamma, sigma)
    temperature = vib._nonnegative(temperature, 'temperature')
    energies = _real(e00, '0-0 energies')
    if energies.ndim == 0:
        energies = np.full(3, energies)
    if energies.shape != (3,) or np.any(energies <= 0.):
        raise ValueError('expected one or three positive 0-0 energies')
    weights = _populations(energies, temperature, populations)
    moments, mu = _moments(transition_dipole, (3, 3), 'transition dipoles')
    derivative = None
    if dipole_derivative is not None:
        derivative, d = _moments(dipole_derivative, (3, len(k), 3), 'dipole derivatives')

    density = np.zeros((3, len(grid)))
    rates = np.zeros(3)
    points = np.zeros(3, dtype=int)
    fc = np.zeros_like(density)
    cache = {}
    photons = vibronic._RATE*grid**3
    for i, energy in enumerate(energies):
        # Integrate normalized moments to preserve relative accuracy for
        # weak spin-forbidden lines. Reuse the Condon profile at equal gaps.
        norm2 = mu[i] @ mu[i]
        if derivative is None:
            if norm2 == 0.:
                continue
            if energy not in cache:
                cache[energy] = vibronic._integrate(
                    ground, excited, k, np.ones(1), overlap, None, energy, grid,
                    vibronic._KT*temperature, gamma, sigma, backend=backend)
            lines, integrals, points[i] = cache[energy]
            scale = norm2
        else:
            scale = norm2+np.sum(d[i]**2)
            if scale == 0.:
                continue
            lines, integrals, points[i] = vibronic._integrate(
                ground, excited, k, mu[i]/np.sqrt(scale), overlap, d[i]/np.sqrt(scale),
                energy, grid, vibronic._KT*temperature, gamma, sigma, backend=backend)
            fc[i] = photons*norm2*lines[:, 3]
        density[i] = photons*scale*lines[:, 1]
        rates[i] = scale*integrals[1]

    power = grid*(nist.HARTREE2J/vib._WN)
    total = weights @ density
    result = dict(grid=grid, e00=energies, mode_frequency=ground, excited_frequency=excited,
                  displacement=k, transition_dipole=moments, temperature=temperature,
                  gamma=gamma, sigma=sigma, populations=weights, quadrature_points=points, measure=measure,
                  sublevel_rate_density=density, sublevel_phosphorescence=density*power,
                  sublevel_rates=rates, rate_density=total, phosphorescence=total*power,
                  radiative_rate=float(weights @ rates), spectral_backend=backend)
    if derivative is not None:
        result.update(dipole_derivative=derivative, sublevel_phosphorescence_fc=fc*power,
                      sublevel_phosphorescence_ht=(density-fc)*power,
                      phosphorescence_fc=(weights @ fc)*power,
                      phosphorescence_ht=(weights @ (density-fc))*power)
    return result


def adiabatic_hessians(mol, hessian, triplet_mol, triplet_hessian, adiabatic_energy,
                       transition_dipole, *, grid, mass=None, backend='cpu', **options):
    """Use aligned minima and supplied sublevel moments in the ground frame.

    Supply one or three electronic gaps in Hartree, excluding zero-point
    energies. The three sublevels share a geometry and a force constant matrix.
    """
    vibronic._check_backend(backend)
    gaps = _real(adiabatic_energy, 'adiabatic energy')
    if gaps.shape not in ((), (3,)) or np.any(gaps <= 0.):
        raise ValueError('expected one or three positive adiabatic energies')
    model, info = vib.adiabatic_model(mol, hessian, triplet_mol, triplet_hessian,
                                      float(gaps.flat[0]), transition_dipole, mass, project_excited=True)
    info['adiabatic_energy'] = gaps*vib._WN
    model['e00'] = info['adiabatic_energy']+info['zero_point_shift']
    return dict(spectrum(**model, grid=grid, backend=backend, **options), **info)


def from_td(singlets, triplets, state=1, *, grid, hessian=None, mass=None, cutoff=0.,
            triplet_mol=None, triplet_hessian=None, adiabatic_energy=None,
            temperature=298.15, gamma=50., sigma=0., populations=None, resolve_splitting=True,
            dipole_derivative=None, ht_step=None, method='exact', somf_device='auto',
            dipole_model='response', measure='normalized', spectral_backend='cpu'):
    """Mix the spin-free states and emit from a one-based parent triplet root.

    The default surface uses the total spin-free triplet gradient. For two
    minima supply triplet_mol, triplet_hessian and the spin-free adiabatic
    gap in Hartree. Supply hessian to reuse ground force constants.
    Vertical SOC corrections shift the three origins unless resolve_splitting
    is false. Boltzmann weights always include the mixed level splittings.
    Set ht_step to a positive normal-coordinate increment to differentiate
    the mixed moments numerically at the ground minimum.
    spectral_backend selects the integrator independently of the SCF backend.
    """
    vibronic._check_backend(spectral_backend)
    model, info = _td_model(singlets, triplets, state, hessian=hessian, mass=mass, cutoff=cutoff,
                            triplet_mol=triplet_mol, triplet_hessian=triplet_hessian,
                            adiabatic_energy=adiabatic_energy, temperature=temperature,
                            populations=populations, resolve_splitting=resolve_splitting,
                            dipole_derivative=dipole_derivative, ht_step=ht_step, method=method,
                            somf_device=somf_device, dipole_model=dipole_model)
    return dict(spectrum(**model, grid=grid, gamma=gamma, sigma=sigma, measure=measure,
                         backend=spectral_backend), **info)


def _td_model(singlets, triplets, state, *, hessian=None, mass=None, cutoff=0.,
              triplet_mol=None, triplet_hessian=None, adiabatic_energy=None,
              temperature=298.15, populations=None, resolve_splitting=True,
              dipole_derivative=None, ht_step=None, method='exact', somf_device='auto',
              dipole_model='response', origin=None, magnetic=None):
    """Build a common SOC and vibrational model for ordinary and polarized emission."""
    from . import soc_td, triplet_grad
    from ._soc_dipole import derivative, manifold

    if not isinstance(resolve_splitting, (bool, np.bool_)):
        raise ValueError('resolve_splitting must be boolean')
    if ht_step is not None:
        ht_step = vib._positive(ht_step, 'ht_step')
        if dipole_derivative is not None:
            raise ValueError('choose either ht_step or dipole_derivative')
    ah = triplet_mol is not None
    if ah != (triplet_hessian is not None) or ah != (adiabatic_energy is not None):
        raise ValueError('supply the triplet geometry, Hessian and adiabatic energy together')
    if ah and cutoff != 0.:
        raise ValueError('cutoff applies only to vertical gradients')
    temperature = vib._nonnegative(temperature, 'temperature')
    mix_options = dict(method=method, somf_device=somf_device, dipole_model=dipole_model, origin=origin)
    soc = soc_td.mix(singlets, triplets, **mix_options)
    group = manifold(soc, state)
    mf = singlets._scf
    if hessian is None:
        hessian = mf.Hessian().kernel()
    if ah:
        model, info = vib.adiabatic_model(mf.mol, hessian, triplet_mol, triplet_hessian,
                                          adiabatic_energy, group.dipoles, mass, project_excited=True)
    else:
        gradient = triplet_grad.kernel(triplets, state)
        model, info = vib.gradient_model(mf.mol, hessian, group.parent_energy, gradient,
                                         group.dipoles, mass, cutoff)
    if magnetic is not None:
        model['magnetic_dipole'] = magnetic(singlets, triplets, soc, group.indices)
    if ht_step is not None:
        dipole_derivative, tracking = derivative(singlets, triplets, state, group, model['frequency'],
                                                 info['modes'], ht_step, mix_options, magnetic=magnetic)
        if magnetic is not None:
            dipole_derivative, model['magnetic_derivative'] = np.split(dipole_derivative, 2, axis=-1)
        info.update(tracking)
    levels = soc.levels_cm[group.indices]
    shift = levels-group.parent_energy*vib._WN
    info.update(state=int(state), backend=soc.metadata['backend'], soc=soc, soc_indices=group.indices,
                triplet_weights=group.weights, soc_levels=levels, soc_shifts=shift,
                spin_free_e00=model['e00'])
    if resolve_splitting:
        model['e00'] = model['e00']+shift
    weights = _populations(levels, temperature, populations)
    model.update(temperature=temperature, populations=weights, dipole_derivative=dipole_derivative)
    return model, info


def run(mf, nroots=4, *, grid, state=1, tda=True, solver='auto', conv_tol=1e-9,
        max_cycle=200, lindep=None, spectral_backend='cpu', **options):
    """Solve both restricted spin channels on a converged SCF reference.

    nroots is per channel. spectral_backend selects the profile integrator.
    Remaining options go to from_td.
    """
    from . import soc_td

    vibronic._check_backend(spectral_backend)
    channels, meta = soc_td._solve_channels(mf, nroots, tda, solver, conv_tol, max_cycle, lindep)
    result = from_td(*channels, state, grid=grid, spectral_backend=spectral_backend, **options)
    result['soc'].metadata.update(meta)
    return result
