"""Harmonic golden-rule rates and finite-mode internal conversion (IC) dynamics.

For rates, the initial surface is thermally populated. The final surface
defines the normal coordinates. Energies in the mode API are signed initial
minus final 0-0 gaps in cm^-1. See docs/M3_NONRADIATIVE.md for examples.
For ic_dynamics use electronic matrices on a common oscillator basis.
See docs/M3_IC_DYNAMICS.md for units, preparation and convergence.
"""
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import _golden_rule, _ic_vibronic, _vibronic as vib, vibronic
from ._ic_dynamics import ic_dynamics, ic_dynamics_from_td, ic_lvc_from_td
from ._ic_subspace import ic_blocks, ic_transport
from ._ic_vibronic import ic_vibronic
from ._population import array_module, host
from .vibrations import _real

__all__ = ['isc', 'ic', 'isc_from_td', 'ic_from_td', 'nacme', 'run', 'ic_blocks', 'ic_transport',
           'ic_subspace', 'ic_subspace_from_td', 'ic_vibronic', 'ic_dynamics',
           'ic_lvc_from_td', 'ic_dynamics_from_td']

# Couplings in cm^-1, broadened delta in (cm^-1)^-1 and rates in s^-1.
_FACTOR = 2*np.pi*nist.HARTREE2J/(nist.HBAR*vib._WN)


def _surface(frequency, displacement, e00, initial_frequency, duschinsky,
             temperature, gamma, sigma, measure):
    if measure not in ('normalized', 'ground'):
        raise ValueError("measure must be 'normalized' or 'ground'")
    gap = _real(e00, '0-0 energy')
    if gap.ndim or isinstance(e00, (bool, np.bool_)):
        raise ValueError('expected a scalar signed 0-0 energy')
    modes = vib.harmonic_modes(frequency, displacement, initial_frequency, duschinsky,
                               ground_measure=measure == 'ground')
    temp = vib._nonnegative(temperature, 'temperature')
    gamma, sigma = vib._widths(gamma, sigma)
    info = dict(frequency=modes[0], initial_frequency=modes[1], displacement=modes[2],
                e00=float(gap), temperature=temp, gamma=gamma, sigma=sigma, measure=measure)
    if duschinsky is not None:
        info['duschinsky'] = _real(duschinsky, 'Duschinsky matrix')
    return info, (modes, float(gap), temp*vibronic._KT, gamma, sigma)


def _weights(initial, populations):
    if initial == 'singlet':
        if populations is not None:
            raise ValueError('populations apply only to an initial triplet')
        return np.ones(3)
    if initial != 'triplet':
        raise ValueError("initial must be 'singlet' or 'triplet'")
    if populations is None:
        return np.full(3, 1./3)
    p = _real(populations, 'populations')
    if p.shape != (3,) or np.any(p < 0.) or not np.any(p > 0.):
        raise ValueError('expected three nonnegative populations with positive sum')
    p = p/p.max()
    return p/p.sum()


def isc(frequency, displacement, e00, soc, *, initial, initial_frequency=None,
        duschinsky=None, soc_derivative=None, populations=None, temperature=298.15,
        gamma=50., sigma=0., measure='normalized', backend='cpu'):
    """Return total and component rates for one singlet-triplet pair.

    Supply complex SOC matrix elements (3,) in cm^-1 in M=+1,0,-1 order.
    Optional derivatives (3, modes) are per dimensionless final coordinate,
    evaluated at the final minimum. Sum over a final triplet or weight an
    initial triplet by populations (equal by default). All components share
    a vibrational model and a signed energy gap. backend='gpu' selects
    CUDA integration and returns NumPy data.
    """
    vibronic._check_backend(backend)
    weights = _weights(initial, populations)
    result, args = _surface(frequency, displacement, e00, initial_frequency, duschinsky,
                            temperature, gamma, sigma, measure)
    coupling = np.asarray(host(soc), dtype=complex)
    if coupling.shape != (3,) or not np.isfinite(coupling).all():
        raise ValueError('expected three finite SOC components')
    if soc_derivative is None:
        integral, error, points = _golden_rule.integrate(*args, np.ones(1), backend=backend)
        rates = fc = _FACTOR*integral[0]*abs(coupling)**2
        errors = _FACTOR*error[0]*abs(coupling)**2
    else:
        d = np.asarray(host(soc_derivative), dtype=complex)
        n = len(result['frequency'])
        if d.shape != (3, n) or not np.isfinite(d).all():
            raise ValueError('expected a finite SOC derivative of shape (3, modes)')
        # Include the bare overlap in the last column to separate FC and HT.
        linear = np.column_stack((d.T, np.zeros(n)))
        integral, error, points = _golden_rule.integrate(
            *args, np.r_[coupling, 1.], linear, backend=backend)
        rates = _FACTOR*integral[:3]
        errors = _FACTOR*error[:3]
        fc = _FACTOR*integral[-1]*abs(coupling)**2
        result['soc_derivative'] = d
    result.update(process='isc', spectral_backend=backend, initial=initial, soc=coupling,
                  sublevel_rates=rates, weights=weights, rate=float(weights @ rates),
                  rate_fc=float(weights @ fc), rate_ht=float(weights @ (rates-fc)),
                  fcwd=float(integral[-1]), quadrature_points=points,
                  quadrature_error=float(weights @ errors))
    return result


def ic(frequency, displacement, e00, nac, *, initial_frequency=None, duschinsky=None,
       temperature=298.15, gamma=50., sigma=0., measure='normalized', backend='cpu'):
    """Return the IC rate from a constant derivative coupling.

    nac is <final|d/dQ_final|initial> per mass-weighted normal coordinate
    in atomic units (electron mass and bohr). The nuclear kinetic operator
    differentiates the vibrational wavefunction. Mode amplitudes interfere.
    backend='gpu' selects CUDA integration and returns NumPy data.
    """
    vibronic._check_backend(backend)
    result, args = _surface(frequency, displacement, e00, initial_frequency, duschinsky,
                            temperature, gamma, sigma, measure)
    coupling = np.asarray(host(nac))
    if coupling.shape != result['frequency'].shape or not np.isfinite(coupling).all():
        raise ValueError('expected one finite derivative coupling per final mode')
    linear = coupling*np.sqrt(result['frequency']*vib._WN)
    integral, error, points = _golden_rule.integrate(
        *args, np.zeros(1), linear[:, None], momentum=True, backend=backend)
    result.update(process='ic', spectral_backend=backend, nac=coupling, rate=float(_FACTOR*integral[0]),
                  quadrature_points=points, quadrature_error=float(_FACTOR*error[0]))
    return result


def _levels(offsets, n, name):
    if offsets is None:
        return np.zeros(n), np.eye(n)
    return np.linalg.eigh(_ic_vibronic.hermitian(offsets, (n, n), name))


def ic_subspace(frequency, displacement, e00, nac, *, initial_offsets=None, final_offsets=None,
                electronic_temperature=None, initial_frequency=None, duschinsky=None,
                temperature=298.15, gamma=50., sigma=0., measure='normalized', backend='cpu'):
    """Golden-rule IC between two electronic groups with one oscillator model per group.

    Supply nac in (final, initial, mode) order, in the units of ic().
    Hermitian electronic offsets in cm^-1 add to the two reference origins.
    Rates are summed over final channels and averaged over initial levels,
    uniformly unless an electronic temperature in K is supplied. Pair
    arrays use ascending energies within each group. Only the weighted
    total is invariant to changes of basis within degenerate eigenspaces.
    backend='gpu' batches compatible quadratures on CUDA.
    """
    vibronic._check_backend(backend)
    result, args = _surface(frequency, displacement, e00, initial_frequency, duschinsky,
                            temperature, gamma, sigma, measure)
    d = _ic_vibronic.couplings(nac, len(result['frequency']))
    nf, ni, _ = d.shape
    ei, ui = _levels(initial_offsets, ni, 'initial_offsets')
    ef, uf = _levels(final_offsets, nf, 'final_offsets')
    weights = _ic_vibronic.populations(ei, electronic_temperature)
    gaps = result['e00']+ei[None, :]-ef[:, None]
    # Keep all mode interference inside each energy-resolved matrix element.
    linear = uf.conj().T @ np.moveaxis(d, -1, 0) @ ui
    linear = linear.reshape(len(linear), -1)*np.sqrt(result['frequency'][:, None]*vib._WN)
    if backend == 'gpu':
        # Batch independent gaps on compatible grids, sharing propagation
        # while retaining separate complex shifts for pure Gaussian tails.
        integrals, error, points = _golden_rule.integrate(
            args[0], gaps.ravel(), *args[2:], np.zeros(gaps.size), linear, momentum=True, backend=backend)
        rates, errors = _FACTOR*integrals, _FACTOR*error
    else:
        rates = np.empty(gaps.size)
        errors = np.empty_like(rates)
        points = 0
        for gap in np.unique(gaps):
            columns = gaps.ravel() == gap
            integrals, error, count = _golden_rule.integrate(
                args[0], gap, *args[2:], np.zeros(columns.sum()), linear[:, columns], momentum=True)
            rates[columns] = _FACTOR*integrals
            errors[columns] = _FACTOR*error
            points += count
    rates = rates.reshape(gaps.shape)
    result.update(process='ic_subspace', spectral_backend=backend, nac=d, initial_levels=ei, final_levels=ef,
                  initial_vectors=ui, final_vectors=uf, weights=weights,
                  electronic_temperature=electronic_temperature, pair_gaps=gaps, pair_rates=rates,
                  rate=float(rates.sum(axis=0) @ weights), quadrature_points=points,
                  quadrature_error=float(errors.reshape(gaps.shape).sum(axis=0) @ weights))
    return result


def _excited(final):
    if not isinstance(final, Integral) or isinstance(final, bool) or final < 0:
        raise ValueError('final must be zero or a one-based excited root')
    return final > 0


def nacme(td, state=1, *, final=0, etf=True):
    """Cartesian <final|d/dR|state> in inverse bohr.

    final=0 selects S0. Otherwise both roots belong to the same spin
    block of td. Full TD uses the X,Y response metric without quadratic
    response. Set etf=False to retain the antisymmetric AO connection.
    """
    from ._td_nac import excited_response, response

    if _excited(final):
        return excited_response(td, state, final, etf)[0]
    return response(td, state, etf, False)[0]


def _model(mol, hessian, mass, initial_mol, initial_hessian, adiabatic_energy,
           cutoff, e00, vertical):
    supplied = [x is not None for x in (initial_mol, initial_hessian, adiabatic_energy)]
    if any(supplied):
        if not all(supplied):
            raise ValueError('supply the initial geometry, Hessian and adiabatic energy together')
        if cutoff != 0.:
            raise ValueError('cutoff is only available for vertical gradients')
        model, info = vib.adiabatic_model(mol, hessian, initial_mol, initial_hessian,
                                          adiabatic_energy, None, mass, project_excited=True, signed=True)
        model['initial_frequency'] = model.pop('excited_frequency')
    else:
        energy, grad, gf = vertical()
        model, info = vib.gradient_model(mol, hessian, energy, grad, None, mass, cutoff,
                                         final_gradient=gf)
    del model['transition_dipole']
    info['predicted_e00'] = model['e00']
    if e00 is not None:
        model['e00'] = e00
    return model, info


def ic_from_td(td, state=1, *, final=0, hessian=None, mass=None, etf=True, cutoff=0.,
               initial_mol=None, initial_hessian=None, adiabatic_energy=None,
               e00=None, spectral_backend='cpu', **options):
    """Compute same-spin IC from a restricted TDA or full TD response.

    final=0 uses the ground minimum. With two excited roots, the default
    relaxes both gradients using one Hessian (ground curvature if omitted).
    For distinct curvatures, use td at the final minimum and supply its
    Hessian, the initial minimum and Hessian, and the signed electronic
    difference in Hartree. e00 in cm^-1 only overrides the vibrational gap.
    spectral_backend selects the quadrature independently of td.
    """
    from ._td_nac import excited_response, response
    from ._raman import reference

    vibronic._check_backend(spectral_backend)
    mf = td._scf
    pair = _excited(final)
    native_curvature = hessian is None
    adiabatic = any(x is not None for x in (initial_mol, initial_hessian, adiabatic_energy))
    if pair:
        if adiabatic and hessian is None:
            raise ValueError('supply the final excited-state Hessian for two minima')
        cart, residual, gap, native = excited_response(td, state, final, etf, native_curvature)
    else:
        cart, residual, native = response(td, state, etf, native_curvature)
    if native_curvature:
        hessian = native

    def vertical():
        if pair:
            from . import _td_response, triplet_grad

            def gradient(root):
                return triplet_grad._contract(td, _td_response.solve(td, root))[0]

            return gap, gradient(state), gradient(final)
        from copy import copy
        obj = copy(td)
        obj._scf = reference(mf)
        return host(td.e)[state-1], obj.nuc_grad_method().kernel(state=int(state)), None

    model, info = _model(mf.mol, hessian, mass, initial_mol, initial_hessian,
                         adiabatic_energy, cutoff, e00, vertical)
    nac = np.einsum('mia,ia->m', info['modes'], cart)/np.sqrt(nist.AMU2AU)
    result = ic(**model, nac=nac, backend=spectral_backend, **options)
    result.update(info, state=int(state), final=int(final), etf=bool(etf), cartesian_nac=cart,
                  response_residual=residual, backend='cpu' if array_module(mf.mo_coeff) is np else 'gpu')
    if pair:
        result.update(spin='singlet' if td.singlet else 'triplet', coupling_gap=gap*vib._WN,
                      curvature_source='ground' if native_curvature else 'supplied',
                      surface_model='adiabatic' if adiabatic else 'shared_curvature',
                      coupling_model='tda' if np.isscalar(td.xy[state-1][1]) else 'td_metric')
    return result


def ic_subspace_from_td(td, initial, final, *, hessian=None, mass=None, etf=True, min_gap=0.,
                        cutoff=0., e00=None, electronic_temperature=None, temperature=298.15,
                        gamma=50., sigma=0., spectral_backend='cpu'):
    """Approximate IC between isolated groups using the two trace-average gradients.

    A common Hessian relaxes the two centroids. Individual electronic
    splittings survive in the vibrational gaps. The traceless gradient
    matrices are reported but omitted from the dynamics. See
    docs/M3_IC_SUBSPACE.md for degeneracy and validity checks.
    spectral_backend selects the quadrature independently of td.
    """
    from ._td_nac import excited_curvature

    vibronic._check_backend(spectral_backend)
    blocks = ic_blocks(td, initial, final, etf=etf, min_gap=min_gap)
    native = hessian is None
    if native:
        hessian, err = excited_curvature(td)
        blocks['response_residual'] = max(blocks['response_residual'], err)
    ei, ef = blocks['initial_energies'], blocks['final_energies']
    gi, gf = blocks['initial_gradient_matrix'], blocks['final_gradient_matrix']
    gap = (ei.mean()-ef.mean())/vib._WN
    model, info = vib.gradient_model(td._scf.mol, hessian, gap, gi.trace()/len(ei),
                                     None, mass, cutoff, final_gradient=gf.trace()/len(ef))
    del model['transition_dipole']
    info['predicted_e00'] = model['e00']
    if e00 is not None:
        model['e00'] = e00
    modes = info['modes']/np.sqrt(nist.AMU2AU)
    for label, matrix in (('initial', gi), ('final', gf)):
        # RMS traceless slope in cm^-1 per unit dimensionless displacement.
        scale = vib._WN*np.sqrt(vib._WN/model['frequency'])
        slope = np.einsum('max,ijax->ijm', modes, matrix)*scale
        info[label+'_slopes'] = slope
        traceless = slope-np.eye(len(matrix))[:, :, None]*slope.trace()/len(matrix)
        info[label+'_slope_rms'] = np.linalg.norm(traceless, axis=(0, 1))/np.sqrt(len(matrix))
    nac = np.einsum('max,fiax->fim', modes, blocks['cartesian_nac'])
    result = ic_subspace(**model, nac=nac, initial_offsets=np.diag(ei-ei.mean()),
                         final_offsets=np.diag(ef-ef.mean()), electronic_temperature=electronic_temperature,
                         temperature=temperature, gamma=gamma, sigma=sigma, backend=spectral_backend)
    result.update(blocks, **info, curvature_source='ground' if native else 'supplied',
                  surface_model='centroid_gradients')
    return result


def _soc_elements(spectrum, singlet, triplet, initial):
    first = sum(s == 0 for _, s, _ in spectrum.labels) + 3*(triplet-1)
    coupling = spectrum.soc[first:first+3, singlet]*vib._WN
    return coupling if initial == 'singlet' else coupling.conj()


def _soc_gradient(channels, roots, initial, frequency, modes, step, mix_options):
    from . import _vibronic_ht as ht, soc_td
    from ._soc_dipole import displaced_pairs

    mol = channels[0]._scf.mol
    s = mol.intor_symmetric('int1e_ovlp')
    refs = [ht._normalized(td, state, s) if state else None for td, state in zip(channels, roots)]
    values = np.empty((len(frequency), 2, 3), dtype=complex)
    indices = np.empty((len(frequency), 2, 2), dtype=int)
    scores = np.empty(indices.shape)
    for i, j, trial in displaced_pairs(*channels, frequency, modes, step):
        for k, (ref, td) in enumerate(zip(refs, trial)):
            match = (0, 1.) if ref is None else ht.match_root(ref, mol, td)
            indices[i, j, k], scores[i, j, k] = match
        pair = soc_td.mix(*trial, **mix_options)
        # Spin components share the scalar ket phase. The relative sign
        # of the two independently followed roots fixes the SOC phase.
        sign = np.sign(scores[i, j].prod())
        values[i, j] = sign*_soc_elements(pair, *indices[i, j], initial)
    return (values[:, 1]-values[:, 0]).T/(2*step), dict(ht_roots=indices, ht_overlaps=scores)


def isc_from_td(singlets, triplets, *, singlet=0, triplet=1, initial='triplet',
                hessian=None, mass=None, cutoff=0., initial_mol=None,
                initial_hessian=None, adiabatic_energy=None, e00=None, ht_step=None,
                method='exact', somf_device='auto', spectral_backend='cpu', **options):
    """Use spin-free SOC matrix elements evaluated at the final minimum.

    Root numbers are one-based, except singlet=0 for the reference. The
    gradient model applies to Tn -> S0. Other pairs need both minima with
    Hessians and a signed electronic gap (Hartree, excluding ZPE). Supply
    ht_step for central differences in dimensionless final coordinates.
    spectral_backend selects the quadrature independently of SOC and TD.
    """
    from . import soc_td, triplet_grad

    vibronic._check_backend(spectral_backend)
    if initial not in ('singlet', 'triplet'):
        raise ValueError("initial must be 'singlet' or 'triplet'")
    if (initial != 'triplet' or singlet != 0) and (initial_mol is None or hessian is None):
        raise ValueError('transitions other than Tn to S0 require both minima and both Hessians')
    if ht_step is not None:
        ht_step = vib._positive(ht_step, 'ht_step')
        if options.get('soc_derivative') is not None:
            raise ValueError('choose either ht_step or soc_derivative')
    mix_options = dict(method=method, somf_device=somf_device)
    mixed = soc_td.mix(singlets, triplets, **mix_options)
    for td, state, start in ((singlets, singlet, 0), (triplets, triplet, 1)):
        if not isinstance(state, Integral) or isinstance(state, bool) or not start <= state <= len(td.e):
            raise ValueError('select computed singlet and triplet roots')
        energies = host(td.e)
        if state and np.any(abs(np.delete(energies, state-1)-energies[state-1]) < 1e-9):
            raise ValueError('degenerate roots require a subspace treatment')
    mf = singlets._scf
    if hessian is None:
        hessian = mf.Hessian().kernel()

    def vertical():
        return host(triplets.e)[triplet-1], triplet_grad.kernel(triplets, triplet), None

    model, info = _model(mf.mol, hessian, mass, initial_mol, initial_hessian, adiabatic_energy,
                         cutoff, e00, vertical)
    if ht_step is not None:
        options['soc_derivative'], tracking = _soc_gradient(
            (singlets, triplets), (singlet, triplet), initial, model['frequency'], info['modes'],
            ht_step, mix_options)
        info.update(tracking)
    soc = _soc_elements(mixed, singlet, triplet, initial)
    result = isc(**model, soc=soc, initial=initial, backend=spectral_backend, **options)
    result.update(info, singlet=int(singlet), triplet=int(triplet), backend=mixed.metadata['backend'],
                  somf_device=mixed.metadata['somf_device'])
    return result


def run(mf, process, nroots=4, *, tda=True, solver='auto', conv_tol=1e-9, max_cycle=200,
        lindep=None, spin=None, spectral_backend='cpu', **options):
    """Solve both spin blocks for ISC, or the selected block for IC (default singlet).

    For process='ic_subspace', give initial and final root lists and
    request at least one higher root in a truncated TD calculation.
    For 'ic_dynamics', give one roots list, time_fs, levels and an initial
    preparation. Crossing states belong together in the selected list.
    spectral_backend selects the integrator independently of the
    electronic backend. Both choices are recorded in the result.
    """
    from . import soc_td

    vibronic._check_backend(spectral_backend)
    drivers = {'isc': isc_from_td, 'ic': ic_from_td, 'ic_subspace': ic_subspace_from_td,
               'ic_dynamics': ic_dynamics_from_td}
    if process not in drivers:
        raise ValueError("process must be 'isc', 'ic', 'ic_subspace' or 'ic_dynamics'")
    if process != 'isc':
        spin = 'singlet' if spin is None else spin
        if spin not in ('singlet', 'triplet'):
            raise ValueError("IC spin must be 'singlet' or 'triplet'")
        if process == 'ic' and not _excited(options.get('final', 0)) and spin == 'triplet':
            raise ValueError('IC to S0 requires a singlet')
    elif spin is not None:
        raise ValueError('spin selection applies only to IC')
    channels, meta = soc_td._solve_channels(mf, nroots, tda, solver, conv_tol, max_cycle, lindep,
                                            singlet_only=spin == 'singlet', triplet_only=spin == 'triplet')
    result = drivers[process](*channels, spectral_backend=spectral_backend, **options)
    result['response'] = meta
    return result
