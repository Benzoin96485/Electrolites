"""Dimensionless radial stockholder profiles from one-electron probes.

See benchmarks/hirshfeld_profiles.py for the independent calibration.
Ratios share a single reference across all elements. Only relative
densities enter the normalized weights.
"""
from functools import lru_cache
from importlib.resources import files
import json

import numpy as np

# Zero weight at every probed radius is not a usable reference.
ELEMENTS = frozenset(range(1, 106)) | frozenset(range(109, 113))


@lru_cache(maxsize=1)
def _table():
    from scipy.interpolate import CubicHermiteSpline, CubicSpline

    path = files('electrolites').joinpath('data', 'hirshfeld_orca7.json')
    table = json.loads(path.read_text())
    offset, rmin = table['offset'], table['r_min']
    radii = np.geomspace(rmin+offset, table['r_max']+offset, table['count']) - offset
    step = np.log((table['r_max']+offset)/(rmin+offset)) / (len(radii)-1)
    # Uniform coordinate u = log((r+offset)/(rmin+offset))/step.
    ratios = table['ratios']
    if set(ratios) != {str(i) for i in ELEMENTS}:
        raise ValueError('incomplete Hirshfeld profile table')
    coeff = np.zeros((max(ELEMENTS), len(radii)-1, 4))
    ends = np.zeros((max(ELEMENTS), 4))
    for z in ELEMENTS:
        i = z-1
        values = np.asarray(ratios[str(z)])
        k = len(values)-1
        u = np.arange(k+1)
        if z <= 36:
            spline = CubicSpline(u, np.log(values))
            log_slope = spline([0, k], 1)
        else:
            # Many heavy profiles approach a zero of the fitted density.
            # The log has a singular derivative there. Interpolate the
            # ratio directly. Bound the two inner Bernstein coefficients
            # y[i]+d[i]/3, y[i+1]-d[i+1]/3 to be nonnegative.
            grad = CubicSpline(u, values)(u, 1)
            sec = np.diff(values)
            if grad[-1] >= 0:
                grad[-1] = sec[-1]
            grad = np.clip(grad, -3*values, 3*values)
            # Preserve monotone input by bounding each derivative to
            # 0..3 times both adjacent secants. Leave resolved extrema
            # between the knots free in nonmonotone data (notably Tc).
            if np.all(sec < 0):
                for sl in (slice(1, None), slice(None, -1)):
                    grad[sl] = np.clip(grad[sl], 3*sec, 0.)
            spline = CubicHermiteSpline(u, values, grad)
            log_slope = grad[[0, k]]/values[[0, k]]
        coeff[i, :k] = spline.c.T
        # Continue linearly in r² outside the sampled range, matching the
        # endpoint value and slope. Do not extrapolate the cubic tail.
        r = radii[[0, k]]
        slope = log_slope / (2*r*(r+offset)*step)
        if np.any(slope >= 0):
            raise ValueError('invalid Hirshfeld endpoint slopes')
        ends[i] = k, r[1], slope[0], slope[1]
    return coeff, ends, rmin, offset, step


def radial_weights(charges, xp, *, tail_bounds=False):
    """Build a block evaluator once per molecule on the density backend."""
    coeff, ends, rmin, offset, step = _table()
    elements = np.asarray(charges)
    if (elements.ndim != 1 or not len(elements) or elements.dtype.kind not in 'iu'
            or not ELEMENTS.issuperset(elements)):
        raise ValueError('expected atomic numbers in the calibrated range')
    index = elements-1
    c = xp.asarray(coeff[index])
    last, rmax, inner, outer = xp.asarray(ends[index]).T[:, :, None]
    row = xp.arange(len(index))[:, None]
    direct = xp.asarray(elements > 36)[:, None] if np.any(elements > 36) else None

    def weights(r):
        u = xp.log((r+offset)/(rmin+offset)) / step
        u = xp.minimum(xp.maximum(u, 0.), last)
        j = xp.minimum(u, last-1).astype(xp.int32)
        t = u-j
        y = c[row, j, 0]
        for i in range(1, 4):
            y = y*t + c[row, j, i]
        if direct is not None:
            y = xp.where(direct, xp.log(xp.where(direct, y, 1.)), y)
        y += inner*xp.minimum(r*r-rmin*rmin, 0.)
        if tail_bounds:
            # u is clamped at the last measured log density. Outside
            # the table let that value and zero bound each continuation.
            # The fraction is increasing in its own density and decreasing
            # in every other atom's density. Scale by a common pointwise
            # factor before summation. Avoid subtracting close numbers.
            unknown = r > rmax
            high = xp.exp(y-y.max(axis=0))
            low = xp.where(unknown, 0., high)
            wmin = low/high.sum(axis=0)
            wmax = high/(low.sum(axis=0)+xp.where(unknown, high, 0.))
            if len(index) == 1:
                wmin.fill(1.)
        y += outer*xp.maximum(r*r-rmax*rmax, 0.)
        # An entire block can lie in the tail on a diffuse orbital grid.
        y = xp.exp(y-y.max(axis=0))
        w = y / y.sum(axis=0)
        return (w, wmin, wmax) if tail_bounds else w

    return weights
