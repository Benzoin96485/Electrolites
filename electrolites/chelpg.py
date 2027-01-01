"""CHELPG atomic charges from a molecular SCF or sampled electrostatic potential."""
import numpy as np

from ._esp_fit import from_density, from_samples
from ._esp_grid import ESP, lattice, xyz
from ._population import host

__all__ = ['grid', 'potential', 'fit', 'kernel']


def grid(mol, *, spacing=.3, rmax=2.8, radii='cosmo', block_size=8192):
    """Regular lattice outside the atomic radii. Input lengths in Å, output in bohr."""
    parts = list(lattice(mol, spacing, rmax, radii, block_size))
    if not parts:
        raise ValueError('no potential points left for fitting')
    return np.vstack(parts)


def potential(mf, points, *, dm=None, block_size=8192):
    """Evaluate the total nuclear and electronic potential at points in bohr."""
    esp = ESP(mf, dm, block_size)
    p = xyz(esp.xp, points, 'points')
    return np.concatenate([host(esp(p[i:i+esp.size])[1]) for i in range(0, len(p), esp.size)])


def fit(centers, points, values, total_charge, *, dipole=None, equivalent=None, fixed=None,
        block_size=8192):
    """Fit external samples in atomic units with exact linear constraints.

    dipole is a three-vector relative to the Cartesian origin. equivalent
    is an iterable of index groups, fixed maps indices to atomic charges.
    Indices are zero based. Pass device potentials to use GPU block QR.
    """
    return from_samples(centers, points, values, total_charge, dipole,
                        equivalent, fixed, block_size).least_squares()


def kernel(mf, *, dm=None, spacing=.3, rmax=2.8, radii='cosmo', dipole=False,
           equivalent=None, fixed=None, block_size=8192, return_grid=False):
    """Stream the SCF potential into a charge-conserving CHELPG fit.

    spacing, rmax and explicit atomic radii use angstrom. dipole=True
    enforces the exact molecular dipole. See fit for site constraints.
    return_grid includes Cartesian points in bohr and potential in au.
    All observables are returned on the host.
    """
    return from_density(mf, dm, spacing, rmax, radii, dipole, equivalent, fixed,
                        block_size, return_grid).least_squares()
