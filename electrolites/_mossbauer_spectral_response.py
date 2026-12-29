"""Fréchet derivatives of a broadened 57Fe spectrum, including degenerate levels."""

import numpy as np
from pyscf.data import nist
from scipy.special import voigt_profile, wofz

from ._mossbauer_nuclear import (
    _array, _hamiltonians, _levels, _m1, _orientations, _populations,
    _profile_grid, _projector, _site,
)
from ._population import host


def _profile(x, sigma, gamma):
    """Voigt profile and its derivative with respect to the line center."""
    value = voigt_profile(x, sigma, gamma)
    if sigma == 0.:
        return value, 2*x*value/(x*x+gamma*gamma)
    if gamma == 0.:
        return value, x*value/(sigma*sigma)
    z = x + 1j*gamma
    near = abs(z) < 18*sigma
    slope = np.empty_like(x)
    # w'(t) = -2t w(t) + 2i/sqrt(pi), t = z/(sqrt(2) sigma).
    t = z[near]/(np.sqrt(2.)*sigma)
    slope[near] = (t*wofz(t)).real/(np.sqrt(np.pi)*sigma**2)
    # In the wings use the differentiated asymptotic series, which
    # remains accurate as the Gaussian component tends to zero.
    inv = 1/z[~near]
    ratio = (sigma*inv)**2
    series = 1.
    for k in range(11, 0, -1):
        series = 1.+(2*k+1)*ratio*series
    slope[~near] = -(inv**2*series).imag/np.pi
    return value, slope


def _thermal_response(eg, pop, temperature, dh):
    """Derivative of a normalized two-state Gibbs operator in the original eigenbasis."""
    result = np.zeros_like(dh)
    if temperature is None:
        return result
    gap = eg[:, 1]-eg[:, 0]
    if temperature == 0.:
        if np.any(dh[:, gap == 0.]):
            raise ValueError('zero-temperature field response at a ground degeneracy is undefined')
        fac = np.divide(-1., gap, out=np.zeros_like(gap), where=gap > 0.)
    else:
        beta = (1.e6*nist.PLANCK/nist.BOLTZMANN)/temperature
        slope = beta*pop[:, 0]*pop[:, 1]*(dh[:, :, 1, 1]-dh[:, :, 0, 0]).real
        result[:, :, 0, 0], result[:, :, 1, 1] = slope, -slope
        fac = np.divide(-np.tanh(.5*beta*gap), gap,
                        out=np.full_like(gap, -.5*beta), where=gap > 0.)
    result[:, :, 0, 1] = fac*dh[:, :, 0, 1]
    result[:, :, 1, 0] = fac*dh[:, :, 1, 0]
    return result


# In the transition space (excited f, ground g), dL = dHe X - X dHg.
# Only pairs with a common f or g have a nonzero derivative.
_F, _G = np.divmod(np.arange(8), 2)
_I, _J = np.where(np.triu((_F[:, None] == _F) | (_G[:, None] == _G)))


def _weights(p, fields, projectors, weights, temperature, dhg, dhe, shift):
    """Calculate orientation-weighted coefficients for the spectral divided differences."""
    (eg, ug), (ee, ue) = _levels(p, fields)
    pop = _populations(eg, temperature)
    t = ue.conj().transpose(0, 2, 1)[:, None] @ _m1() @ ug[:, None]
    t = t.reshape(-1, 3, 8)
    q = (t.conj().transpose(0, 2, 1) @ projectors @ t)*weights[:, None, None]
    dground = ug.conj().transpose(0, 2, 1) @ dhg[:, None] @ ug
    dexcited = ue.conj().transpose(0, 2, 1) @ dhe[:, None] @ ue
    density = _thermal_response(eg, pop, temperature, dground)
    strength = q.diagonal(axis1=1, axis2=2).real*pop[:, _G]
    # q[(f,g),(f,h)] times d rho[h,g] for each transition (f,g).
    sub = q.reshape(-1, 4, 2, 4, 2)
    ds = np.einsum('ofgfh,pohg->pofg', sub, density).real.reshape(len(shift), -1, 8)
    fi, fj, gi, gj = _F[_I], _F[_J], _G[_I], _G[_J]
    scale = p['isotope'].mhz_per_mm_s
    nu = (ee[:, _F]-eg[:, _G])/scale
    d = (dexcited[:, :, fi, fj]*(gi == gj)-dground[:, :, gj, gi]*(fi == fj))/scale
    d += shift[:, None, None]*(_I == _J)
    # Combine ij and ji by Hermiticity. Diagonal entries occur just once.
    occ = pop[:, gi]+pop[:, gj]*(_I != _J)
    coeff = (q[:, _I, _J]*d).real*occ
    return nu, strength, ds, coeff


def _response(p, fields, projectors, weights, temperature, dhg, dhe, shift, x, sigma, gamma):
    n = len(shift)
    raw, draw = np.zeros_like(x), np.zeros((n, len(x)))
    area, darea = 0., np.zeros(n)
    # Limit working storage for both the orientation and velocity axes.
    for start in range(0, len(fields), 32):
        j = slice(start, start+32)
        nu, w, dw, coeff = _weights(p, fields[j], projectors[j], weights[j], temperature,
                                    dhg, dhe, shift)
        area += w.sum()
        darea += dw.sum(axis=(1, 2))
        gap = nu[:, _I]-nu[:, _J]
        close = abs(gap) <= 1.e-5*max(gamma, sigma)
        for k in range(0, len(x), 256):
            i = slice(k, k+256)
            line, slope = _profile(x[i]-nu[..., None], sigma, gamma)
            div = .5*(slope[:, _I]+slope[:, _J])
            np.divide(line[:, _I]-line[:, _J], gap[..., None], out=div,
                      where=~close[..., None])
            raw[i] += np.einsum('oi,oix->x', w, line)
            draw[:, i] += np.einsum('poi,oix->px', dw, line)
            draw[:, i] += np.einsum('poi,oix->px', coeff, div)
    profile = raw/area
    return profile, (draw-darea[:, None]*profile)/area, area, darea


def spectrum_gradient(site, grid_mm_s, *, shift_mm_s=None, field_t=None,
                      applied_field_t=None, direction=None, polarization=None,
                      temperature=None, order=16, fwhm_mm_s=.194, gaussian_fwhm_mm_s=0.):
    """Differentiate the normalized single-site static 57Fe absorption spectrum.

    Pass one gradients() row or a dictionary with V and dV. The leading
    perturbation axes of dV are shared by optional d_isomer_shift_mm_s and
    d_field_t. A missing derivative denotes a fixed quantity. Explicit
    shift_mm_s or field_t overrides its value and holds it fixed. Specify
    shift_mm_s=0. for an uncalibrated relative spectrum.

    By default follow lines() for an oriented sample or a co-rotating
    powder. Supplying applied_field_t selects powder() with that fixed
    laboratory field and a default propagation direction of (0,0,1).
    The isotope, linewidths and incident beam are fixed. Differentiates
    the full Voigt profile and thermal populations before grouping lines.
    Returns intensity, derivative, area and d_area in host arrays.
    """
    if not isinstance(site, dict) or 'V' not in site or 'dV' not in site:
        raise ValueError('supply a single site with V and dV')
    p, internal, center = _site(site, field_t, shift_mm_s, None)
    x, gamma, sigma = _profile_grid(grid_mm_s, fwhm_mm_s, gaussian_fwhm_mm_s)
    if applied_field_t is None:
        fields, weights = internal[None], np.ones(1)
        projectors = _projector(direction, polarization)[None]
    else:
        axis = (0., 0., 1.) if direction is None else direction
        fields, weights, projectors, _ = _orientations(internal, applied_field_t, axis,
                                                       polarization, order)
    dv = host(site['dV'])
    if dv.shape[-2:] != (3, 3) or not dv.size:
        raise ValueError('dV must end in (3, 3) with at least one perturbation')
    shape = dv.shape[:-2]
    dv = _array(dv, dv.shape, 'dV').reshape(-1, 3, 3)
    dv = .5*(dv+dv.transpose(0, 2, 1))-np.eye(3)*dv.trace(axis1=1, axis2=2)[:, None, None]/3
    ds, df = np.zeros(len(dv)), np.zeros((len(dv), 3))
    if shift_mm_s is None and site.get('d_isomer_shift_mm_s') is not None:
        ds = _array(site['d_isomer_shift_mm_s'], shape, 'd_isomer_shift_mm_s').ravel()
    if field_t is None and site.get('d_field_t') is not None:
        df = _array(site['d_field_t'], (*shape, 3), 'd_field_t').reshape(-1, 3)
    dhg, dhe = _hamiltonians(p['isotope'], dv, df)
    y, dy, a, da = _response(p, fields, projectors, weights, temperature,
                              dhg, dhe, ds, x-center, sigma, gamma)
    return dict(intensity=y, derivative=dy.reshape(*shape, len(x)), area=a,
                d_area=da.reshape(shape))
