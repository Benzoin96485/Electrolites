"""K-edge sticks from a restricted TD orbital window.

Use a fresh singlet TDA, TDHF or full X,Y TDDFT object and an explicit
zero-based, inclusive OrbWin. See docs/M3_XAS.md for conventions.
"""
from numbers import Integral

import numpy as np

from ._frozen_td import _solve_active
from .ops import _check, _sticks, spectrum

__all__ = ['analyze', 'spectrum']


def _window(orbwin, no, nmo):
    if (not isinstance(orbwin, (tuple, list, np.ndarray)) or np.shape(orbwin) != (4,)
            or any(isinstance(k, bool) or not isinstance(k, Integral) for k in orbwin)):
        raise ValueError('orbwin requires four integer MO indices')
    i, j, a, b = map(int, orbwin)
    j = no-1 if j == -1 else j
    a = no if a == -1 else a
    b = nmo-1 if b == -1 else b
    if not 0 <= i <= j < no <= a <= b < nmo:
        raise ValueError('expected inclusive occupied and virtual ranges within the MO space')
    return i, j, a, b


def analyze(td, orbwin, *, root_tol=1e-6, origin='charge', multipoles=False,
            semiclassical=False, angular_points=110):
    """Solve core-restricted singlet roots and compute dipole sticks.

    orbwin = (first occupied, last occupied, first virtual, last virtual)
    uses zero-based inclusive MO indices. -1 in the last three entries
    selects HOMO, LUMO and the last virtual, respectively. For a single
    1s donor k and all virtuals pass (k, k, -1, -1). No automatic energy
    alignment, localization or core identification is performed. The
    projected matrix is diagonalized densely on the SCF device. Keep
    windows small enough for quadratic storage in the active pair count.

    Optional multipoles and semiclassical absorption use the same
    projected roots. See ops.analyze and docs/M3_OPS.md for conventions.

    The returned NumPy arrays include energies (hartree and eV), moments
    (atomic units), dimensionless strengths and normalized squared X+Y
    weights by donor. The input response and SCF objects are unchanged.
    """
    no, nmo, point = _check(td, origin, root_tol, multipoles, semiclassical, angular_points)
    i, j, a, b = _window(orbwin, no, nmo)
    occupied, virtual = slice(i, j+1), slice(a, b+1)
    frozen = [k for k in range(nmo) if not (i <= k <= j or a <= k <= b)]
    # A small residual from a gap-seeded iterative solve does not rule
    # out missing lower roots, particularly in a core-only subspace.
    roots = _solve_active(td, no, nmo-no, occupied, slice(a-no, b+1-no), frozen, 'dense')
    result = _sticks(roots, occupied, virtual, point, root_tol, multipoles,
                     semiclassical, angular_points)
    result.update(orbwin=(i, j, a, b), solver=roots.solver_used)
    return result
