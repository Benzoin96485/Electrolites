"""IR absorption of independent thermal lines in a uniform gas (I13).

Input wavenumbers and widths in cm^-1, integrated strengths in cm per
molecule, total mass in u, temperature in K. The optional column is in
molecules/m^2. See M3_ROTOR_PROFILE.md for profile and area conventions.
"""
from collections.abc import Mapping
from numbers import Integral

import numpy as np
from scipy.constants import Boltzmann, atmosphere, atomic_mass, c

from . import rotor_lte
from ._population import host, real_array
from ._rotor_profile_bins import _rule, probabilities
from .anharmonic import _number
from .vibronic import _check_backend

__all__ = ['spectrum', 'broaden', 'air_self', 'bin_transmission']


def _values(value, name):
    a = host(value)
    if a.dtype.kind not in 'fiu':
        raise ValueError(f'{name} must be real')
    return real_array(np, a, name)


def _temperature(t):
    t = _values(t, 'temperature')
    if not t.size or t.ndim > 1 or np.any(t < 0.):
        raise ValueError('temperature must be a nonnegative scalar or vector in K')
    return t


def _condition(value, name, t):
    a = _values(value, name)
    if a.ndim and a.shape != t.shape:
        raise ValueError(f'{name} must be scalar or have the shape of temperature')
    return np.broadcast_to(a, t.shape)


def air_self(temperature, pressure_pa, *, gamma_air, n_air, self_pa=0.,
             gamma_self=None, delta_air=0., reference=296.):
    """HITRAN air/self law. Return gamma and shift for broaden or spectrum.

    Total and self partial pressures in Pa are scalars or have the shape
    of temperature. Supply widths and signed shifts in cm^-1/atm at the
    reference temperature in K. Each coefficient is scalar or per line.
    A common air temperature exponent applies to both widths. The air
    shift multiplies the total pressure. No temperature shift is assumed.
    """
    t = _temperature(temperature)
    p = _condition(pressure_pa, 'pressure_pa', t)
    s = _condition(self_pa, 'self_pa', t)
    tref = _number(reference, 'reference')
    if not tref or np.any(t == 0.):
        raise ValueError('positive temperatures required for pressure broadening')
    if np.any(s < 0.) or np.any(p < s):
        raise ValueError('require 0 <= self_pa <= pressure_pa')
    if gamma_self is None:
        if np.any(s):
            raise ValueError('supply gamma_self for a nonzero partial pressure')
        gamma_self = 0.
    a, b, n, d = np.broadcast_arrays(_values(gamma_air, 'gamma_air'),
                                       _values(gamma_self, 'gamma_self'),
                                       _values(n_air, 'n_air'),
                                       _values(delta_air, 'delta_air'))
    if a.ndim > 1 or np.any(a < 0.) or np.any(b < 0.):
        raise ValueError('use scalar or per-line coefficients and nonnegative widths')
    if t.ndim:
        t, p, s = t[:, None], p[:, None], s[:, None]
    gamma = (tref/t)**n*(a*(p-s)+b*s)/atmosphere
    shift = d*p/atmosphere
    if not np.isfinite(gamma).all() or not np.isfinite(shift).all():
        raise ValueError('non-finite collisional width or shift')
    return dict(gamma=gamma, shift=shift)


def _grid(grid, edges):
    if (grid is None) == (edges is None):
        raise ValueError('give either a point grid or bin edges')
    x = _values(grid if edges is None else edges, 'spectral coordinates')
    if x.ndim != 1 or x.size < (1 if edges is None else 2) or np.any(np.diff(x) <= 0.):
        raise ValueError('use a strictly increasing vector of points or bin edges')
    return x


def _lines(nu, intensity, t, mass, gamma, shift):
    nu = _values(nu, 'wavenumber')
    strength = _values(intensity, 'intensity')
    if nu.ndim != 1 or np.any(nu <= 0.):
        raise ValueError('use a vector of positive vacuum wavenumbers')
    shape = t.shape+nu.shape
    if strength.shape != shape or np.any(strength < 0.):
        raise ValueError('use nonnegative integrated intensities per temperature and line')
    g = np.broadcast_to(_values(gamma, 'gamma'), shape)
    centre = nu+np.broadcast_to(_values(shift, 'shift'), shape)
    if np.any(g < 0.) or np.any(centre <= 0.) or not np.isfinite(centre).all():
        raise ValueError('nonnegative gamma and positive shifted centres required')
    mass = _number(mass, 'mass_u')
    if not mass:
        raise ValueError('mass_u must be strictly positive')
    # Maxwell distribution of one velocity component. Use the unshifted
    # wavenumber for the Doppler factor, also with a pressure shift.
    sigma = (np.sqrt(Boltzmann/atomic_mass)*np.sqrt(t/mass)/c)[..., None]*nu
    if not np.isfinite(sigma).all():
        raise ValueError('non-finite Doppler standard deviation')
    return nu, strength, centre, sigma, g


def _evaluate(x, binned, strength, centre, sigma, gamma, backend, components):
    """Accumulate line by line with bounded transient profile storage."""
    if backend == 'gpu':
        import cupy as xp
        from ._golden_rule_gpu import voigt_profile
    else:
        xp = np
        from scipy.special import voigt_profile
    x = xp.asarray(x)
    nt, nl = centre.shape
    size = len(x)-int(binned)
    out = xp.zeros((nt, size))
    individual = xp.empty((nt, nl, size)) if components else None
    if binned:
        delta = xp.diff(x)
        rule = _rule(xp)
        fraction = xp.zeros((nt, nl))
    for k, (row, s, g) in enumerate(zip(centre, sigma, gamma)):
        for i, (nu, sd, hwhm) in enumerate(zip(row, s, g)):
            if binned:
                # A 4096-bin tile holds at most 4096 x 129 convolution nodes.
                # Pure profiles have elementary integrals and need no nodes.
                block = 4096 if sd and hwhm else size
                for start in range(0, size, block):
                    end = min(start+block, size)
                    sl = slice(start, end)
                    diff = x[start:end+1]-nu
                    p = probabilities(xp, diff[:-1], diff[1:], delta[sl], sd, hwhm, rule)
                    fraction[k, i] += p.sum()
                    area = strength[k, i]*p
                    out[k, sl] += area
                    if components:
                        individual[k, i, sl] = area/delta[sl]
            else:
                v = voigt_profile(x-nu, sd, hwhm)
                y = strength[k, i]*v
                out[k] += y
                if components:
                    individual[k, i] = y
    d = {}
    if binned:
        d.update(bin_area=out, line_fraction=fraction)
        out = out/delta
    d['cross_section'] = out
    if components:
        d['components'] = individual
    return {key: host(a) for key, a in d.items()}


def broaden(wavenumber, intensity, temperature, *, mass_u, grid=None, edges=None,
            gamma=0., shift=0., column_m2=None, components=False, backend='cpu'):
    """Unit-area Doppler, Lorentz or Voigt profiles on points or arbitrary bins.

    Supply wavenumber (cm^-1) per line, temperature in K, and integrated
    intensity (cm/molecule) of shape temperature.shape + (number of lines,).
    gamma is the collisional HWHM, shift the signed position correction,
    both in cm^-1 and broadcastable to the intensity shape. For accuracy
    the isotopologue mass in u is required explicitly.

    The output contains cross_section in cm^2/molecule and cross_section_m2
    in m^2/molecule. Set components=True to retain per-line contributions
    in cm^2/molecule, line axis next to last. All results are host arrays.

    grid returns point samples, including transmission when a column in
    molecules/m^2 is given. edges returns bin averages, bin_area integrals
    in cm/molecule and line_fraction inside the supplied interval. A column
    then gives mean_optical_depth. Use bin_transmission on this result
    for the mean transmitted fraction in each bin.
    """
    _check_backend(backend)
    if not isinstance(components, bool):
        raise ValueError('components must be a boolean')
    t = _temperature(temperature)
    x = _grid(grid, edges)
    nu, values, centres, sigma, g = _lines(wavenumber, intensity, t, mass_u, gamma, shift)
    if edges is None and np.any((sigma == 0.) & (g == 0.)):
        raise ValueError('a zero-width line needs bin edges')
    if column_m2 is not None:
        column = _condition(column_m2, 'column_m2', t)
        if np.any(column < 0.):
            raise ValueError('column_m2 must be nonnegative')
    shape = (t.size, nu.size)
    arrays = [a.reshape(shape) for a in (values, centres, sigma, g)]
    raw = _evaluate(x, edges is not None, *arrays, backend, components)
    result = {key: value.reshape(t.shape+value.shape[1:]) for key, value in raw.items()}
    cross = result['cross_section']
    if not np.isfinite(cross).all() or np.any(cross < 0.):
        raise ArithmeticError('nonphysical spectral cross section')
    result.update(temperature=t, wavenumber=nu, intensity=values, centre=centres,
                  sigma=sigma, gamma=g, cross_section_m2=cross*1.e-4)
    result['edges' if edges is not None else 'grid'] = x
    if column_m2 is not None:
        depth = column[..., None]*result['cross_section_m2']
        result['column_m2'] = column
        if edges is not None:
            result['mean_optical_depth'] = depth
        else:
            result.update(optical_depth=depth, transmission=np.exp(-depth),
                          absorptance=-np.expm1(-depth))
    return result


def spectrum(lines, temperature, *, partition, mass_u, grid=None, edges=None,
             gamma=0., shift=0., column_m2=None, components=False, backend='cpu',
             **lte_options):
    """Broaden a rotor_lines spectrum or band using its LTE absorption.

    The additional keywords go to rotor_lte.absorption, including spin,
    upper_vibrational_parity, spin_weight, abundance and energy_offset.
    The original integrated LTE result is in the 'lte' field.
    """
    lte = rotor_lte.absorption(lines, temperature, partition=partition, **lte_options)
    d = broaden(lines['wavenumber'], lte['intensity'], temperature, mass_u=mass_u,
                grid=grid, edges=edges, gamma=gamma, shift=shift, column_m2=column_m2,
                components=components, backend=backend)
    d['lte'] = lte
    return d


def bin_transmission(bins, *, rtol=1.e-9, atol=1.e-14, max_refine=12, max_panels=200000,
                     backend='cpu'):
    """Integrate Beer-Lambert transmission under a flat incident spectrum.

    Supply the result of broaden or spectrum with edges and column_m2.
    Illuminated, absorbing transitions must have positive total width.
    Return complementary mean_transmission and mean_absorptance, plus
    their estimated absolute quadrature errors. The equivalent_width is
    the total integrated absorptance in cm^-1 over the supplied window.

    Adapt pairs of Gauss-Legendre rules to the optical depth and both
    nonlinear observables. max_panels limits the final panel count per
    temperature. max_refine bounds the number of bisections per panel.
    The independent analytic mean optical depth provides a final check.
    """
    from ._rotor_transmission import integrate

    _check_backend(backend)
    fields = {'edges', 'temperature', 'centre', 'sigma', 'gamma', 'intensity',
              'column_m2', 'mean_optical_depth'}
    if not isinstance(bins, Mapping) or not fields.issubset(bins):
        raise ValueError('use a result with edges and column_m2')
    rtol, atol = _number(rtol, 'rtol'), _number(atol, 'atol')
    if not 0. < rtol < 1. or not 0. <= atol < 1.:
        raise ValueError('require 0 < rtol < 1 and 0 <= atol < 1')
    for name, value, low in (('max_refine', max_refine, 0), ('max_panels', max_panels, 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < low:
            raise ValueError(f'{name} must be an integer of at least {low}')
    edges = _grid(None, bins['edges'])
    t = _temperature(bins['temperature'])
    column = _condition(bins['column_m2'], 'column_m2', t)
    optical = _values(bins['mean_optical_depth'], 'mean_optical_depth')
    shape = t.shape+(len(edges)-1,)
    if optical.shape != shape or np.any(optical < 0.) or np.any(column < 0.):
        raise ValueError('invalid optical depth or column')
    values = [_values(bins[k], k) for k in ('centre', 'sigma', 'gamma', 'intensity')]
    centre = values[0]
    if (centre.ndim != t.ndim+1 or centre.shape[:-1] != t.shape or np.any(centre <= 0.)
            or any(a.shape != centre.shape or np.any(a < 0.) for a in values[1:])):
        raise ValueError('invalid binned line data')
    arrays = [a.reshape(t.size, -1) for a in values]
    arrays[-1] = arrays[-1]*(column.reshape(-1, 1)*1.e-4)
    means, errors, panels = integrate(edges, *arrays, optical.reshape(t.size, -1), backend,
                                       rtol=rtol, atol=atol, max_refine=max_refine,
                                       max_panels=max_panels)
    transmission = means[..., 0].reshape(shape)
    absorbed = means[..., 1].reshape(shape)
    return dict(edges=edges, temperature=t, mean_transmission=transmission,
                mean_absorptance=absorbed, equivalent_width=absorbed @ np.diff(edges),
                transmission_error=errors[..., 0].reshape(shape),
                absorptance_error=errors[..., 1].reshape(shape), panels=panels.reshape(t.shape))
