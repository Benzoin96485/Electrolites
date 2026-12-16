"""Dimensionless radial stockholder profiles from one-electron probes.

See benchmarks/hirshfeld_profiles.py for the independent calibration.
Ratios share a single reference across all elements. Only relative
densities enter the normalized weights.
"""
from functools import lru_cache
from importlib.resources import files
import json

import numpy as np


@lru_cache(maxsize=1)
def _table():
    from scipy.interpolate import CubicSpline

    path = files('electrolites').joinpath('data', 'hirshfeld_orca7.json')
    table = json.loads(path.read_text())
    offset, rmin = table['offset'], table['r_min']
    radii = np.geomspace(rmin+offset, table['r_max']+offset, table['count']) - offset
    step = np.log((table['r_max']+offset)/(rmin+offset)) / (len(radii)-1)
    # Uniform coordinate u = log((r+offset)/(rmin+offset))/step. The
    # spline is in log density, so interpolated weights remain positive.
    ratios = table['ratios']
    coeff = np.zeros((len(ratios), len(radii)-1, 4))
    ends = np.empty((len(ratios), 4))
    for i in range(len(ratios)):
        values = ratios[str(i+1)]
        k = len(values)-1
        spline = CubicSpline(np.arange(k+1), np.log(values))
        coeff[i, :k] = spline.c.T
        # Continue linearly in r² outside the sampled range, matching the
        # endpoint value and slope. Do not extrapolate the cubic tail.
        r = radii[[0, k]]
        slope = spline([0, k], 1) / (2*r*(r+offset)*step)
        if np.any(slope >= 0):
            raise ValueError('invalid Hirshfeld endpoint slopes')
        ends[i] = k, r[1], slope[0], slope[1]
    return coeff, ends, rmin, offset, step


def radial_weights(charges, xp):
    """Build a block evaluator once per molecule on the density backend."""
    coeff, ends, rmin, offset, step = _table()
    index = np.asarray(charges)-1
    c = xp.asarray(coeff[index])
    last, rmax, inner, outer = xp.asarray(ends[index]).T[:, :, None]
    row = xp.arange(len(index))[:, None]

    def weights(r):
        u = xp.log((r+offset)/(rmin+offset)) / step
        u = xp.minimum(xp.maximum(u, 0.), last)
        j = xp.minimum(u, last-1).astype(xp.int32)
        t = u-j
        y = c[row, j, 0]
        for i in range(1, 4):
            y = y*t + c[row, j, i]
        y += inner*xp.minimum(r*r-rmin*rmin, 0.)
        y += outer*xp.maximum(r*r-rmax*rmax, 0.)
        # An entire block can lie in the tail on a diffuse orbital grid.
        y = xp.exp(y-y.max(axis=0))
        return y / y.sum(axis=0)

    return weights
