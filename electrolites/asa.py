"""Absorption band fits and joint displaced-oscillator/Raman profile fits.

All spectral coordinates are in cm^-1. Dipoles are magnitudes in atomic
units and absorption is molar absorptivity in L mol^-1 cm^-1.
See docs/M3_ASA.md for the fitting objective and experimental limits.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import voigt_profile

from . import _vibronic as vib, rraman, vibronic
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


def _average(laser, activity, gamma, sigma):
    """Average homogeneous intensities over a static Gaussian gap shift."""
    if sigma == 0.:
        return activity(laser)
    if sigma < .1*gamma:
        # A narrow Gaussian is cheaper to integrate directly at each laser.
        nodes, weights = np.polynomial.hermite.hermgauss(12)
        return sum(w*activity(laser+np.sqrt(2.)*sigma*z)
                   for z, w in zip(nodes, weights))/np.sqrt(np.pi)
    lo, hi = laser[0]-8*sigma, laser[-1]+8*sigma
    count = int(np.ceil((hi-lo)/min(gamma/5, sigma/2)))+1
    if count > 1048576:
        raise ValueError('narrow widths require a smaller laser range or fewer separated windows')
    x = np.linspace(lo, hi, count)
    values = activity(x)
    out = np.empty((len(laser), values.shape[1]))
    block = max(1, 1048576//count)
    for start in range(0, len(laser), block):
        sl = slice(start, start+block)
        kernel = np.exp(-.5*((laser[sl, None]-x)/sigma)**2)
        out[sl] = (kernel @ values)/kernel.sum(axis=1, keepdims=True)
    return out


def profiles(frequency, displacement, e00, dipole, *, grid, laser=None, gamma=50., sigma=0.,
             order=1, car=None):
    """Zero-temperature absorption and resonance Raman excitation profiles.

    One Condon state with equal frequencies and parallel modes (IMDHO).
    Use order=0 for absorption only, 1 for fundamentals, 2 to include
    overtones and combinations. The default laser grid is the absorption
    grid. 'raman' has one column per final state, in relative units with
    the incident times cubed scattered wavenumber prefactor. Optional
    car sets the largest Raman intensity relative to peak absorption.
    """
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order not in (0, 1, 2):
        raise ValueError('order must be 0, 1 or 2')
    mu = _positive(dipole, 'dipole')
    g, s = vib._widths(gamma, sigma)
    if order and g == 0:
        raise ValueError('inhomogeneously averaged Raman profiles require positive gamma')
    if not order and (car is not None or laser is not None):
        raise ValueError('laser and car require a Raman profile')
    a = vibronic.spectrum(frequency, displacement, e00, [mu, 0., 0.], grid=grid,
                          temperature=0., gamma=g, sigma=s)
    freq, k = a['mode_frequency'], a['displacement']
    out = dict(grid=a['grid'], absorption=a['absorption'], e00=a['e00'], dipole=mu,
               frequency=freq, displacement=k, gamma=g, sigma=s, order=order)
    if not order:
        return out
    laser = vib._frequencies(a['grid'] if laser is None else np.atleast_1d(laser), 'lasers')
    if np.any(np.diff(laser) <= 0):
        raise ValueError('expected strictly increasing laser wavenumbers')
    i, j = np.triu_indices(len(freq) if order == 2 else 0)
    shift = np.r_[freq, freq[i]+freq[j]]
    band = np.column_stack((np.r_[np.arange(len(freq)), i], np.r_[np.full(len(freq), -1), j]))

    def activity(x):
        coeff, _ = rraman._propagator(freq, k, x-e00, g, 0., (i, j), None)
        return 12*mu**4*abs(coeff)**2

    strength = _average(laser, activity, g, s)
    scattered = np.maximum(laser[:, None]-shift, 0.)
    raman = strength*(laser[:, None]/vib._WN)*(scattered/vib._WN)**3
    scale = 1.
    if car is not None:
        if raman.max() == 0. or a['absorption'].max() == 0.:
            raise ValueError('car requires nonzero absorption and Raman peaks')
        scale = _positive(car, 'car')*a['absorption'].max()/raman.max()
    out.update(laser=laser, band=band, shift=shift, activity=strength,
               raman=scale*raman, raman_scale=scale)
    return out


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
    start, lower, upper, labels = [], [], [], []
    masks = {}
    for name in names:
        p = np.asarray(initial[name])
        mask = (p != 0.) if vary is None else np.asarray(vary.get(name, False))
        if mask.dtype.kind != 'b':
            raise ValueError('vary must contain boolean masks')
        mask = np.broadcast_to(mask, p.shape)
        if name == 'dipole' and 'absorption' not in observations:
            if vary is not None and mask.any():
                raise ValueError('relative Raman intensities cannot determine a dipole magnitude')
            mask = np.zeros_like(mask)
        masks[name] = mask
        if not mask.any():
            continue
        lo, hi = bounds.get(name, (0., None))
        lo = _vector(lo, 'lower bound', p.shape)[mask]
        hi = np.full(lo.shape, np.inf) if hi is None else _vector(hi, 'upper bound', p.shape)[mask]
        val = abs(p[mask])
        if np.any(lo < 0.) or np.any(lo >= hi) or np.any(val < lo) or np.any(val > hi):
            raise ValueError(f'invalid bounds or starting values for {name}')
        if np.any(val == 0.):
            raise ValueError(f'start variable {name} entries at nonzero values')
        start.extend(val)
        lower.extend(lo)
        upper.extend(hi)
        labels.extend([f'{name}[{i}]' for i in np.flatnonzero(mask)] if p.ndim else [name])
    ndata = sum(np.count_nonzero(w) for _, w in observations.values())
    if not start or ndata < len(start)+int('raman' in observations):
        raise ValueError('need free parameters and at least as many active data as fitted parameters')

    def model(vector):
        offset = 0
        kw = {}
        for name, mask in masks.items():
            v = np.array(initial[name], dtype=float)
            size = np.count_nonzero(mask)
            # Intensities cannot determine the sign of an isolated normal mode.
            v[mask] = np.sign(v[mask])*vector[offset:offset+size]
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
                r['raman_scale'] = max(0., float(np.sum(a*y*w)/norm))
                r[key] *= r['raman_scale']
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
                 vary=None, bounds=None, max_nfev=100):
    """Fit absolute absorption and/or relative Raman profiles with one gap.

    Supply Raman data as (lasers, bands). One nonnegative scale is fitted
    across all Raman samples. With Raman data alone the dipole is fixed.
    The two data blocks use separate peak and sample-count normalization.
    Signed starting displacements retain their signs, with bounds on
    magnitudes. Vary and bounds follow fit_bands. Frequencies stay fixed.
    """
    if absorption is None and raman is None:
        raise ValueError('supply absorption or Raman measurements')
    if (absorption is None and weights is not None) or (raman is None and raman_weights is not None):
        raise ValueError('weights require corresponding observations')
    if raman is not None and order == 0:
        raise ValueError('Raman observations require order 1 or 2')

    def evaluate(**kw):
        return profiles(frequency, grid=grid, laser=laser, order=order if raman is not None else 0, **kw)

    initial = evaluate(displacement=displacement, e00=e00, dipole=dipole, gamma=gamma, sigma=sigma)
    obs = {}
    if absorption is not None:
        obs['absorption'] = _observations(absorption, weights, initial['absorption'].shape, 'absorption')
    if raman is not None:
        obs['raman'] = _observations(raman, raman_weights, initial['raman'].shape, 'raman')
    return _fit(evaluate, initial, ('e00', 'dipole', 'gamma', 'sigma', 'displacement'), obs,
                vary, bounds, max_nfev)
