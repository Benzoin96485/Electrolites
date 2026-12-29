"""Occupied-orbital stationarity for a canonical CVS projector."""

import numpy as np


def relax(d, x2, eps, split, *, offset=0, fock=None):
    """Include the multiplier of the selected/unselected F_ij = 0 in d.

    x2 is the two-electron dE/dU for dC = C U. On a canonical HF
    reference, (x - x.T)_ij = (x2 - x2.T)_ij + 2 (e_i - e_j) d_ij.
    The HF response potential is symmetric within occupied orbitals.
    Thus stationarity *replaces* d_ij by -(x2 - x2.T)_ij / (2 gap).
    For semicanonical ROHF keep the full spin Fock in x, including ov
    and frozen-active couplings. All later frozen-core, vo and overlap
    responses must see this corrected density.
    """
    i, j = split
    if not len(i) or not len(j):
        return
    i, j = i - offset, j - offset
    gap = eps[i][:, None] - eps[j][None, :]
    if float(abs(gap).min()) < 1e-7:
        raise ValueError('the CVS projector splits nearly degenerate occupied orbitals')
    ij, ji = np.ix_(i, j), np.ix_(j, i)
    if fock is None:
        y = (x2[ji].T - x2[ij]) / (2 * gap)
    else:
        x = x2 + 2 * (fock @ d)
        y = d[ij] + (x[ji].T - x[ij]) / (2 * gap)
    d[ij], d[ji] = y, y.T
