"""Experimental interpolation of nested, canonicalized T0 spaces."""
import numpy as np


def window(occupations, cutoff, minimum, width):
    """Lowest rank and inclusion weights for successive increments.

    Branch indices are discrete. Only use primal values to locate the
    transition. Retain the occupation on the tape for each interior weight.
    """
    values = np.asarray(getattr(occupations, 'v', occupations))
    nmin = min(len(values), max(1, minimum))
    low = max(nmin, int(np.count_nonzero(values >= cutoff*(1+width))))
    high = max(nmin, int(np.count_nonzero(values > cutoff*(1-width))))
    weights = []
    tol = 32*len(values)*np.finfo(float).eps*max(abs(values))
    for j in range(low, high):
        if abs(values[j-1]-values[j]) <= tol:
            raise ValueError('T0 interpolation splits a degenerate TNO block')
        x = .5 + (occupations[j]/cutoff-1.)/(2.*width)
        weights.append(x*x*x*(10.+x*(6.*x-15.)))
    if high < len(values) and abs(values[high-1]-values[high]) <= tol:
        raise ValueError('T0 interpolation splits a degenerate TNO block')
    return low, weights


def interpolate(first, branches, energy):
    """E(low) + sum_j w(j) [E(j+1) - E(j)] for this one triplet."""
    total = last = first
    for weight, x, e in branches:
        current = energy(x, e)
        total = total + weight*(current-last)
        last = current
    return total
