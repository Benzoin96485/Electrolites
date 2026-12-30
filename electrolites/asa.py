"""Absorption band fits and joint displaced-oscillator/Raman profile fits.

All spectral coordinates are in cm^-1. Dipoles are magnitudes in atomic
units and absorption is molar absorptivity in L mol^-1 cm^-1.
See docs/M3_ASA.md for the fitting objective and experimental limits.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import voigt_profile

from . import _asa_modes, _asa_profiles, _vibronic as vib, vibronic
from .vibrations import _positive, _real

__all__ = ['bands', 'fit_bands', 'profiles', 'fit_profiles']


def _vector(x, name, shape):
    return np.broadcast_to(_real(x, name), shape).copy()


def bands(grid, energy, dipole, *, gamma=0., sigma=0.):
    """Sum independent Voigt bands. Widths are HWHM and standard deviation.

    Pass one energy and dipole magnitude per state. Scalars broadcast to
    all states. Components are columns. The photon prefactor uses the
    observation wavenumber and fosc uses each band's electronic energy.
    """
    grid = vibronic._grid(grid)
    e = vib._frequencies(np.atleast_1d(_real(energy, 'energy')), 'energies')
    mu, g, s = (_vector(v, name, e.shape) for v, name in
                ((dipole, 'dipole'), (gamma, 'gamma'), (sigma, 'sigma')))
    if np.any(mu < 0) or np.any(g < 0) or np.any(s < 0) or np.any(g+s <= 0):
        raise ValueError('expected nonnegative dipoles and widths with at least one width per state')
    line = voigt_profile(grid[:, None]-e, s, g)
    components = vibronic._EPS*vibronic._OSC*grid[:, None]*line*mu**2
    return dict(grid=grid, energy=e, dipole=mu, gamma=g, sigma=s, components=components,
                absorption=components.sum(axis=1), fosc=vibronic._OSC*e*mu**2)


def profiles(frequency, displacement, e00, dipole, *, grid, laser=None, gamma=50., sigma=0.,
             order=1, car=None, excited_frequency=None, direction=None, tensor='norm',
             disorder='independent', temperature=0., duschinsky=None, mode_angles=None,
             branches='stokes', thermal_tol=1e-8, max_states=512,
             dipole_derivative=None, dipole_origin='ground', backend='cpu'):
    """Thermal absorption and resonance Raman excitation profiles.

    Use scalar e00 and one mode vector for a single state. For multiple
    states pass a vector of 0-0 energies, a (state, mode) displacement
    matrix and optionally excited frequencies of the same shape. Dipoles
    are magnitudes. Direction rows are normalized, defaulting to parallel.
    Tensor 'norm' uses the squared Frobenius norm. 'isotropic' averages
    90 degree scattering with perpendicular incidence and 'symmetric'
    removes the antisymmetric part before this angular average.
    Gaussian gap shifts are independent or shared.
    Use order=0 for absorption only, 1 for fundamentals, 2 to include
    overtones and combinations. Optional car sets the largest Raman
    intensity relative to peak absorption. Temperature is in K. Supply
    Q_g = J Q_e + K via duschinsky, optionally followed by plane rotations
    in radians (mode_angles). Use branches='all' for anti-Stokes and
    difference bands. thermal_tol controls omitted Raman population.
    Optional real dipole_derivative rows are Cartesian vectors in a.u.
    per dimensionless ground coordinate, shape (modes, 3) or (states,
    modes, 3). The dipole is specified at the ground or excited minimum.
    Both Raman vertices use the same linear dipole function. See
    docs/M3_ASA_MODES.md and docs/M3_ASA_HT.md for conventions and limits.
    backend='gpu' runs correlations, transforms and intensity averages
    on CUDA via CuPy. Inputs are validated on the host. Returns NumPy arrays.
    """
    if backend not in ('cpu', 'gpu'):
        raise ValueError("backend must be 'cpu' or 'gpu'")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order not in (0, 1, 2):
        raise ValueError('order must be 0, 1 or 2')
    if not order and (car is not None or laser is not None):
        raise ValueError('laser and car require a Raman profile')
    if tensor not in ('norm', 'isotropic', 'symmetric') or disorder not in ('independent', 'shared'):
        raise ValueError('unknown Raman tensor or disorder model')
    if branches not in ('stokes', 'all') or (not order and branches != 'stokes'):
        raise ValueError("use branches='stokes' or 'all' with a Raman scan")
    temperature = vib._nonnegative(temperature, 'temperature')
    kt = vibronic._KT*temperature
    grid = vibronic._grid(grid)
    freq = vib._frequencies(frequency, 'ground frequencies')
    if any(isinstance(x, (bool, np.bool_)) for x in (e00, dipole, gamma, sigma)):
        raise ValueError('expected numeric energies, dipoles and widths')
    energy = _real(e00, 'e00')
    scalar = energy.ndim == 0
    e = vib._frequencies(np.atleast_1d(energy), '0-0 energies')
    mu, g, s = (_vector(v, name, e.shape) for v, name in
                ((dipole, 'dipole'), (gamma, 'gamma'), (sigma, 'sigma')))
    if np.any(mu < 0.) or np.any(g < 0.) or np.any(s < 0.) or np.any(g+s <= 0.):
        raise ValueError('expected nonnegative dipoles and widths with positive total width')
    if order and np.any(g == 0.):
        raise ValueError('inhomogeneously averaged Raman profiles require positive gamma')
    if disorder == 'shared' and np.any(s != s[0]):
        raise ValueError('a shared gap shift requires equal sigma for every state')
    shape = (len(e), len(freq))
    k = _real(displacement, 'displacement')
    if k.shape != (freq.shape if scalar else shape):
        raise ValueError('expected one signed displacement per state and mode')
    k = k.reshape(shape)
    if excited_frequency is not None and np.shape(excited_frequency) not in (freq.shape, shape):
        raise ValueError('expected a mode vector or a state-by-mode array of excited frequencies')
    fe = _vector(freq if excited_frequency is None else excited_frequency, 'excited frequencies', shape)
    if np.any(fe <= 0.):
        raise ValueError('excited frequencies must be positive')
    if direction is not None and np.shape(direction) not in ((3,), (len(e), 3)):
        raise ValueError('expected three dipole direction components per state')
    unit = _vector([1., 0., 0.] if direction is None else direction, 'direction', (len(e), 3))
    norms = np.linalg.norm(unit, axis=1)
    if np.any(norms == 0.) or not np.isfinite(norms).all():
        raise ValueError('expected a nonzero dipole direction for each state')
    unit /= norms[:, None]
    vibronic._check_origin(dipole_origin)
    moments = None
    dark = mu == 0.
    if dipole_derivative is not None:
        if np.shape(dipole_derivative) not in ((len(freq), 3), (*shape, 3)):
            raise ValueError('expected three dipole derivative components per mode, optionally per state')
        deriv = _vector(dipole_derivative, 'dipole derivative', (*shape, 3))
        dark &= ~deriv.any(axis=(1, 2))
        intercept = mu[:, None]*unit
        if dipole_origin == 'excited':
            intercept -= np.einsum('sm,smj->sj', k, deriv)
        if deriv.any():
            moments = list(zip(intercept, deriv))
    if dark.any():
        raise ValueError('each state needs a nonzero dipole or dipole derivative')
    rotation, angles = _asa_modes.rotations(duschinsky, mode_angles, *shape)
    pairs = paths = ensemble = None
    if order:
        laser = vib._frequencies(grid if laser is None else np.atleast_1d(laser), 'lasers')
        if np.any(np.diff(laser) <= 0):
            raise ValueError('expected strictly increasing laser wavenumbers')
        band, shift, pairs = _asa_modes.bands(freq, order, branches)
        ensemble = _asa_modes.populations(freq, kt, thermal_tol, max_states)
        if kt or rotation is not None or branches == 'all' or moments is not None:
            paths = _asa_modes.changes(band, pairs, len(freq), branches)
    components, strength, diagonal = _asa_profiles.calculate(
        grid, laser, freq, fe, k, e, mu, unit, g, s, pairs, tensor, disorder,
        rotation, kt, paths, ensemble, moments, backend)
    out = dict(grid=grid, absorption=components.sum(axis=1), components=components,
               frequency=freq, order=order, tensor=tensor, disorder=disorder, temperature=temperature,
               backend=backend)
    if rotation is not None:
        out['duschinsky'] = rotation[0] if scalar else rotation
    if angles is not None:
        out['mode_angles'] = angles[0] if scalar else angles
    if dipole_derivative is not None:
        out.update(dipole_derivative=deriv[0] if scalar else deriv, dipole_origin=dipole_origin)
    for key, value in dict(e00=e, dipole=mu, gamma=g, sigma=s, direction=unit,
                           excited_frequency=fe, displacement=k).items():
        out[key] = value if not scalar else (value[0] if value.ndim > 1 else float(value[0]))
    if not order:
        return out
    levels, weights, omitted = ensemble
    out.update(base_quanta=levels, population=weights, omitted_population=omitted, branches=branches)
    if branches == 'all':
        change = np.zeros((len(paths), len(freq)), dtype=np.int8)
        for line, path in enumerate(paths):
            for i, q in path:
                change[line, i] += q
        out['quanta_change'] = change
    scattered = np.maximum(laser[:, None]-shift, 0.)
    photons = (laser[:, None]/vib._WN)*(scattered/vib._WN)**3
    raman = strength*photons
    scale = 1.
    if car is not None:
        if raman.max() == 0. or out['absorption'].max() == 0.:
            raise ValueError('car requires nonzero absorption and Raman peaks')
        scale = _positive(car, 'car')*out['absorption'].max()/raman.max()
    out.update(laser=laser, band=band, shift=shift, activity=strength,
               raman=raman, raman_diagonal=diagonal*photons)
    _scale_raman(out, scale)
    return out


def _scale_raman(result, scale):
    result['raman_scale'] = scale
    result['raman'] *= scale
    result['raman_diagonal'] *= scale
    result['raman_interference'] = result['raman']-result['raman_diagonal']


def _observations(y, weights, shape, name):
    values = _real(y, name)
    if values.shape != shape:
        raise ValueError(f'expected {name} with shape {shape}')
    w = np.ones(shape) if weights is None else _vector(weights, name+' weights', shape)
    active = w > 0
    if np.any(w < 0.) or not active.any():
        raise ValueError(f'expected nonnegative {name} weights with at least one positive entry')
    peak = np.max(abs(values[active]))
    if not peak:
        raise ValueError(f'expected at least one nonzero {name} measurement with positive weight')
    return values, np.sqrt(w/active.sum())/peak


def _fit(evaluate, initial, names, observations, vary, bounds, max_nfev):
    """Bounded least squares. Eliminate a common Raman calibration analytically."""
    if not isinstance(max_nfev, (int, np.integer)) or isinstance(max_nfev, bool) or max_nfev < 1:
        raise ValueError('max_nfev must be a positive integer')
    if bounds is None:
        bounds = {}
    if set(bounds).difference(names) or (vary is not None and set(vary).difference(names)):
        raise ValueError('unknown fitting parameter')
    # Rotation or an affine dipole couples signs even on one absorption surface.
    signed = {'mode_angles', 'dipole_derivative'}
    if ('duschinsky' in initial or 'dipole_derivative' in initial
            or ('raman' in observations and initial['components'].shape[1] > 1)):
        signed.add('displacement')
    start, lower, upper, labels = [], [], [], []
    masks = {}
    for name in names:
        p = np.asarray(initial[name])
        mask = (p != 0.) if vary is None else np.asarray(vary.get(name, False))
        if mask.dtype.kind != 'b':
            raise ValueError('vary must contain boolean masks')
        mask = np.broadcast_to(mask, p.shape)
        if name == 'dipole' and 'absorption' not in observations and vary is None:
            mask = np.zeros_like(mask)
        masks[name] = mask
        if not mask.any():
            continue
        lo, hi = bounds.get(name, (None if name in signed else 0., None))
        if lo is None and name in signed:
            lo = np.full(p[mask].shape, -np.inf)
        else:
            lo = _vector(lo, 'lower bound', p.shape)[mask]
        hi = np.full(lo.shape, np.inf) if hi is None else _vector(hi, 'upper bound', p.shape)[mask]
        val = p[mask] if name in signed else abs(p[mask])
        if (name not in signed and np.any(lo < 0.)) or np.any(lo >= hi) or np.any(val < lo) or np.any(val > hi):
            raise ValueError(f'invalid bounds or starting values for {name}')
        if name not in signed and np.any(val == 0.):
            raise ValueError(f'start variable {name} entries at nonzero values')
        start.extend(val)
        lower.extend(lo)
        upper.extend(hi)
        for index in np.argwhere(mask):
            labels.append(name+'['+','.join(map(str, index))+']' if p.ndim else name)
    if 'absorption' not in observations and not any(
            np.any((np.asarray(initial[key]) != 0.) & ~masks[key])
            for key in ('dipole', 'dipole_derivative') if key in masks):
        raise ValueError('relative Raman intensities cannot determine the absolute dipole scale')
    ndata = sum(np.count_nonzero(w) for _, w in observations.values())
    if not start or ndata < len(start)+int('raman' in observations):
        raise ValueError('need free parameters and at least as many active data as fitted parameters')

    def model(vector):
        offset = 0
        kw = {}
        for name, mask in masks.items():
            v = np.array(initial[name], dtype=float)
            size = np.count_nonzero(mask)
            sign = 1. if name in signed else np.sign(v[mask])
            v[mask] = sign*vector[offset:offset+size]
            kw[name] = v if v.ndim else float(v)
            offset += size
        r = evaluate(**kw)
        residual = []
        for key, (y, w) in observations.items():
            if key == 'raman':
                a = r[key]*w
                norm = np.sum(a*a)
                if norm == 0.:
                    raise ValueError('no active Raman intensity for the requested observations')
                _scale_raman(r, max(0., float(np.sum(a*y*w)/norm)))
            r[key+'_residual'] = r[key]-y
            residual.append((w*r[key+'_residual']).ravel())
        return r, np.concatenate(residual)

    fit = least_squares(lambda x: model(x)[1], start, bounds=(lower, upper), x_scale='jac',
                        ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=max_nfev)
    result, _ = model(fit.x)
    result.update(converged=bool(fit.success), message=fit.message, nfev=fit.nfev,
                  cost=float(fit.cost), variables=labels, rank=int(np.linalg.matrix_rank(fit.jac)))
    return result


def fit_bands(grid, absorption, energy, dipole, *, gamma=0., sigma=0., weights=None,
              vary=None, bounds=None, max_nfev=100):
    """Fit absolute absorption to independent bands. See bands for units.

    vary is a dict of bools or per-band masks, with unlisted parameters
    held fixed. By default vary all nonzero parameters. bounds maps names
    to (lower, upper), each scalar or per-band. Weights multiply squared
    residuals. A zero weight excludes the point from the objective.
    """
    def evaluate(**kw):
        return bands(grid, **kw)

    initial = bands(grid, energy, dipole, gamma=gamma, sigma=sigma)
    obs = _observations(absorption, weights, initial['absorption'].shape, 'absorption')
    return _fit(evaluate, initial, ('energy', 'dipole', 'gamma', 'sigma'), {'absorption': obs},
                vary, bounds, max_nfev)


def fit_profiles(frequency, displacement, e00, dipole, *, grid, absorption=None, laser=None,
                 raman=None, gamma=50., sigma=0., order=1, weights=None, raman_weights=None,
                 vary=None, bounds=None, max_nfev=100, excited_frequency=None, direction=None,
                 tensor='norm', disorder='independent', temperature=0., duschinsky=None,
                 mode_angles=None, branches='stokes', thermal_tol=1e-8, max_states=512,
                 dipole_derivative=None, dipole_origin='ground', backend='cpu'):
    """Fit absorption and/or Raman profiles of one or more electronic surfaces.

    Supply Raman data as (lasers, bands). One nonnegative scale is fitted
    across all Raman samples. With Raman data alone leave at least one
    nonzero dipole magnitude or derivative fixed to anchor the scale.
    The default fixes all magnitudes in this case. Supplied nonzero
    dipole derivatives vary by default, with signed bounds as for angles.
    The two data blocks use separate peak and sample-count normalization.
    Rotated modes, dipole derivatives or multiple states with Raman data allow signed
    displacements. Excited frequencies and mode_angles can vary. Ground
    frequencies, temperature, base Duschinsky matrices and dipole directions
    stay fixed. A shared gap shift fits one common sigma. Specify vary to
    release angles starting at zero. Bounds otherwise follow fit_bands.
    backend='gpu' accelerates profile evaluations. SciPy least squares,
    residuals, calibration and rank estimation remain on the host.
    """
    if absorption is None and raman is None:
        raise ValueError('supply absorption or Raman measurements')
    if (absorption is None and weights is not None) or (raman is None and raman_weights is not None):
        raise ValueError('weights require corresponding observations')
    if raman is not None and order == 0:
        raise ValueError('Raman observations require order 1 or 2')

    def evaluate(**kw):
        return profiles(frequency, grid=grid, laser=laser, order=order if raman is not None else 0,
                        direction=direction, tensor=tensor, disorder=disorder, temperature=temperature,
                        duschinsky=duschinsky, branches=branches, thermal_tol=thermal_tol,
                        max_states=max_states, dipole_origin=dipole_origin, backend=backend, **kw)

    initial = evaluate(displacement=displacement, e00=e00, dipole=dipole, gamma=gamma,
                       sigma=sigma, excited_frequency=excited_frequency, mode_angles=mode_angles,
                       dipole_derivative=dipole_derivative)
    if disorder == 'shared':
        initial['sigma'] = float(np.atleast_1d(initial['sigma'])[0])
    names = ('e00', 'dipole', 'gamma', 'sigma', 'displacement')
    if excited_frequency is not None:
        names += ('excited_frequency',)
    if mode_angles is not None:
        names += ('mode_angles',)
    if dipole_derivative is not None:
        names += ('dipole_derivative',)
    obs = {}
    if absorption is not None:
        obs['absorption'] = _observations(absorption, weights, initial['absorption'].shape, 'absorption')
    if raman is not None:
        obs['raman'] = _observations(raman, raman_weights, initial['raman'].shape, 'raman')
    return _fit(evaluate, initial, names, obs, vary, bounds, max_nfev)
