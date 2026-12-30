"""Vibronic circular dichroism and circularly polarized luminescence.

Use ground-bra matrix elements of the electric and magnetic dipoles, in
atomic units. The conventional sign is R = Im(d . m*). Frequencies, gaps,
widths and photon grids are in cm^-1. See docs/M3_CHIROPTICAL.md.
"""
import numpy as np
from pyscf.data import nist

from . import _vibronic as vib, phosphorescence as ph, vibronic as vs
from ._population import host
from .ecd import gauge_origin
from .vibrations import _real

__all__ = ['spectrum', 'from_td', 'from_soc', 'run']


def _pack(d, m):
    # Vibrational functions are real. [Re d, Im d] . [-Im m, Re m]
    # contracts Im(d . m*) without conjugating the Fourier phase.
    return np.concatenate((d.real, d.imag, -m.imag, m.real), axis=-1)


def _profile(args, energy, grid, broadening, moments, slopes, center, cache, backend):
    ground, excited, k, overlap = args
    d, m = moments
    strengths = np.array([np.vdot(d, d).real, np.vdot(m, m).real, np.vdot(m, d).imag])
    if slopes is None:
        if energy not in cache:
            cache[energy] = vs._integrate(ground, excited, k, np.ones(1), overlap, None,
                                          energy, grid, *broadening, backend=backend)
        lines, integrals, points = cache[energy]
        return (strengths[:, None, None]*lines.T, strengths[:, None]*integrals,
                strengths[2]*lines.T, points)

    # Scale each operator separately to resolve weak spin-forbidden bands.
    norms = np.sqrt(strengths[:2]+np.sum(abs(slopes)**2, axis=(1, 2)))
    norms[norms == 0.] = 1.
    slope = _pack(*(slopes/norms[:, None, None]))
    mu = _pack(*(moments/norms[:, None]))
    if center == 'excited':
        mu -= k @ slope
    lines, integrals, points = vs._integrate(ground, excited, k, mu, overlap, slope,
                                             energy, grid, *broadening, paired=True, backend=backend)
    scale = np.array([norms[0]**2, norms[1]**2, norms.prod()])
    profile = lines[:, :6].T.reshape(2, 3, -1).transpose(1, 0, 2)
    # The third channel is a signed interference, even for a single mode.
    profile[:2] = np.maximum(profile[:2], 0.)
    integrals[:2] = np.maximum(integrals[:2], 0.)
    return (scale[:, None, None]*profile, scale[:, None]*integrals,
            strengths[2]*lines[:, 6:].T, points)


def _ratio(difference, total):
    # Relative noise in a vanishing band has no meaningful handedness.
    return np.divide(difference, total, out=np.full_like(total, np.nan),
                     where=total > 1e-12*total.max())


def spectrum(frequency, displacement, e00, transition_dipole, magnetic_dipole, *, grid,
             temperature=298.15, gamma=50., sigma=0., excited_frequency=None,
             duschinsky=None, dipole_derivative=None, magnetic_derivative=None,
             dipole_origin='ground', populations=None, measure='normalized', backend='cpu'):
    """Thermal CD and CPL from one state or three spin-orbit sublevels.

    Supply d=<g|-r|e> and m=<g|-(L+g_e S)/2|e>, both of shape (3,) or
    both (3, 3) with one row per sublevel. Do not include alpha in m.
    Derivatives insert a mode axis before xyz and are per dimensionless
    ground coordinate. The same phase and expansion point apply to both
    operators. Frequencies and displacements follow vibronic.spectrum.

    cd is differential molar absorptivity, cpl differential emitted power
    (W per cm^-1) and differential_rate the signed photon rate in the grid
    interval (s^-1). Absorption sums final sublevels. Emission weights
    initial sublevels thermally or by populations. g_abs and g_lum include
    magnetic intensity in the denominator and are NaN off the bands.
    backend='gpu' integrates both channels on CUDA and returns NumPy arrays.
    """
    vs._check_backend(backend)
    if measure not in ('normalized', 'ground'):
        raise ValueError("measure must be 'normalized' or 'ground'")
    vs._check_origin(dipole_origin)
    args = vib.harmonic_modes(frequency, displacement, excited_frequency, duschinsky,
                              ground_measure=measure == 'ground')
    ground, excited, k, _ = args
    grid = vs._grid(grid)
    gamma, sigma = vib._widths(gamma, sigma)
    temperature = vib._nonnegative(temperature, 'temperature')
    multi = np.ndim(transition_dipole) == 2
    shape = (3, 3) if multi else (3,)
    d = ph._moments(transition_dipole, shape, 'electric dipole')[0]
    m = ph._moments(magnetic_dipole, shape, 'magnetic dipole')[0]
    energies = _real(e00, '0-0 energies')
    if multi and energies.ndim == 0:
        energies = np.full(3, energies)
    if energies.shape != shape[:-1] or np.any(energies <= 0):
        raise ValueError('expected a positive 0-0 energy for each state')
    if multi:
        weights = ph._populations(energies, temperature, populations)
    elif populations is not None:
        raise ValueError('populations apply only to three spin-orbit sublevels')
    else:
        weights = np.ones(1)
    result = dict(grid=grid, e00=energies if multi else float(energies), mode_frequency=ground,
                  excited_frequency=excited, displacement=k, transition_dipole=d, magnetic_dipole=m,
                  rotatory_strength=np.sum(d*m.conj(), axis=-1).imag, gamma=gamma, sigma=sigma,
                  temperature=temperature, dipole_origin=dipole_origin, measure=measure,
                  spectral_backend=backend)
    slopes = None
    if dipole_derivative is not None or magnetic_derivative is not None:
        dims = (*shape[:-1], len(k), 3)
        def derivative(value, name):
            return np.zeros(dims) if value is None else ph._moments(value, dims, name)[0]

        dd = derivative(dipole_derivative, 'electric dipole derivatives')
        dm = derivative(magnetic_derivative, 'magnetic dipole derivatives')
        slopes = np.stack((dd, dm), axis=-3).reshape(-1, 2, len(k), 3)
        result.update(dipole_derivative=dd, magnetic_derivative=dm)
    moments = np.stack((d, m), axis=-2).reshape(-1, 2, 3)
    cache = {}
    profiles, integrals, fc, points = map(np.array, zip(*(
        _profile(args, energy, grid, (vs._KT*temperature, gamma, sigma),
                 moments[i], None if slopes is None else slopes[i], dipole_origin, cache, backend)
        for i, energy in enumerate(np.atleast_1d(energies)))))
    electric, magnetic, rotatory = profiles.transpose(1, 0, 2, 3)
    alpha = nist.ALPHA
    total = electric+alpha**2*magnetic
    absorption = vs._EPS*vs._OSC*grid
    photons = vs._RATE*grid**3
    power = photons*grid*(nist.HARTREE2J/vib._WN)
    cd = 4*alpha*absorption*rotatory[:, 0]
    cpl = 4*alpha*power*rotatory[:, 1]
    rates = 4*alpha*integrals[:, 2, 1]
    result.update(absorption=absorption*electric[:, 0].sum(axis=0),
                  luminescence=power*(weights @ electric[:, 1]),
                  total_absorption=absorption*total[:, 0].sum(axis=0),
                  total_luminescence=power*(weights @ total[:, 1]),
                  cd=cd.sum(axis=0), cpl=weights @ cpl,
                  differential_rate_density=4*alpha*photons*(weights @ rotatory[:, 1]),
                  differential_rate=float(weights @ rates),
                  radiative_rate=float(weights @ integrals[:, 0, 1]),
                  differential_oscillator_strength=float(4*alpha*integrals[:, 2, 0].sum()),
                  quadrature_points=points if multi else int(points[0]))
    result.update(g_abs=_ratio(result['cd'], result['total_absorption']),
                  g_lum=_ratio(result['cpl'], result['total_luminescence']))
    if multi:
        result.update(sublevel_cd=cd, sublevel_cpl=cpl, sublevel_differential_rates=rates,
                      populations=weights)
    if slopes is not None:
        result.update(cd_fc=4*alpha*absorption*fc[:, 0].sum(axis=0),
                      cpl_fc=4*alpha*power*(weights @ fc[:, 1]))
        for key in ('cd', 'cpl'):
            result[key+'_ht'] = result[key]-result[key+'_fc']
    return result


def _origin(mol, origin):
    point = gauge_origin(mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('expected a finite gauge origin in bohr')
    return point


def _moments(td, state, point, gauge):
    """Physical dipoles in one phase. The magnetic operator uses X-Y."""
    mol = td.mol
    xy = [td.xy[state-1]]

    def contract(ints):
        return host(td._contract_multipole(ints, hermi=False, xy=xy))[0]

    with mol.with_common_orig(point):
        m = .5j*contract(mol.intor('int1e_cg_irxp', comp=3, hermi=2))
    if gauge == 'length':
        d = -host(td.transition_dipole())[state-1]
    else:
        d = contract(mol.intor('int1e_ipovlp', comp=3))/float(host(td.e)[state-1])
    return np.r_[d, m]


def from_td(td, state=1, *, grid, hessian=None, mass=None, cutoff=0., origin='mass',
            gauge='length', ht_step=None, dipole_origin='ground', spectral_backend='cpu', **options):
    """CD and circular fluorescence for one spin-conserving TD root.

    Use a one-based state index. The vertical-gradient model uses the
    ground Hessian, computed if omitted. The velocity gauge divides the
    transition gradient by the electronic energy at each geometry.
    ht_step requests central differences in dimensionless ground modes.
    """
    from . import _vibronic_ht as ht

    vs._check_backend(spectral_backend)
    if gauge not in ('length', 'velocity'):
        raise ValueError("gauge must be 'length' or 'velocity'")
    vs._check_origin(dipole_origin)
    if ht_step is not None:
        ht_step = vib._positive(ht_step, 'ht_step')
        if any(options.get(key) is not None for key in ('dipole_derivative', 'magnetic_derivative')):
            raise ValueError('choose ht_step or supplied moment derivatives')
    point = _origin(td.mol, origin)
    model, info = vib.td_model(td, state, hessian, mass, cutoff)

    def moment(trial, root):
        return _moments(trial, root, point, gauge)

    center = model['displacement'] if dipole_origin == 'excited' else None
    if ht_step is not None:
        slopes, tracking = ht.normal_derivative(td, state, model['frequency'], info['modes'],
                                                ht_step, center, moment=moment)
        options['dipole_derivative'], options['magnetic_derivative'] = np.hsplit(slopes, 2)
        info.update(tracking)
    if center is None:
        pair = moment(td, state)
    elif ht_step is not None:
        pair = info.pop('ht_center_dipole')
    else:
        delta = ht.normal_displacements(model['frequency'], info['modes'])
        coords = td.mol.atom_coords()+np.einsum('m,max->ax', center, delta)
        moved = td.mol.set_geom_(coords, unit='Bohr', inplace=False)
        ref = ht._normalized(td, state, td.mol.intor_symmetric('int1e_ovlp'))
        trial = ht._displaced(td, moved, td._scf.make_rdm1())
        pair, root, score = ht._match(ref, td.mol, trial, moment)
        info.update(ht_center_root=root, ht_center_overlap=score)
    model.update(transition_dipole=pair[:3], magnetic_dipole=pair[3:])
    result = spectrum(**model, grid=grid, dipole_origin=dipole_origin, backend=spectral_backend, **options)
    result.update(info, origin=point, gauge=gauge)
    return result


def from_soc(singlets, triplets, state=1, *, grid, origin='mass', include_spin=True,
             gamma=50., sigma=0., measure='normalized', spectral_backend='cpu', **options):
    """CD and circular phosphorescence from one isolated scalar triplet.

    Arguments for surfaces, SOC, sublevel weights and ht_step are those of
    phosphorescence.from_td. A fixed common origin in bohr applies to both
    operators at all displacements. Set include_spin=False for orbital
    magnetic moments alone.
    """
    from .mcd import _td_operators

    vs._check_backend(spectral_backend)
    if not isinstance(include_spin, (bool, np.bool_)):
        raise ValueError('include_spin must be boolean')
    point = _origin(singlets.mol, origin)

    def magnetic(s, t, mixed, indices):
        operator = _td_operators(s, t, mixed, point, mixed.metadata['dipole_model'],
                                 magnetic_only=True, include_spin=include_spin)
        return operator[:, 0, indices].T

    dm = options.pop('magnetic_derivative', None)
    if dm is not None and options.get('ht_step') is not None:
        raise ValueError('choose ht_step or supplied magnetic derivatives')
    model, info = ph._td_model(singlets, triplets, state, origin=point, magnetic=magnetic, **options)
    if dm is not None:
        model['magnetic_derivative'] = dm
    result = spectrum(**model, grid=grid, gamma=gamma, sigma=sigma, measure=measure,
                      backend=spectral_backend)
    result.update(info, origin=point, gauge='length', include_spin=bool(include_spin))
    return result


def run(mf, nroots=4, *, grid, state=1, triplet=False, tda=True, solver='auto', conv_tol=1e-9,
        max_cycle=200, lindep=None, spectral_backend='cpu', **options):
    """Solve restricted TD roots for a singlet or a spin-orbit mixed triplet.

    spectral_backend selects the integrator independently of the SCF backend.
    """
    from . import soc_td

    vs._check_backend(spectral_backend)
    if not isinstance(triplet, (bool, np.bool_)):
        raise ValueError('triplet must be boolean')
    channels, meta = soc_td._solve_channels(mf, nroots, tda, solver, conv_tol, max_cycle, lindep,
                                            singlet_only=not triplet)
    func = from_soc if triplet else from_td
    result = func(*channels, state=state, grid=grid, spectral_backend=spectral_backend, **options)
    result['response'] = meta
    return result
