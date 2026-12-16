"""K-edge sticks from a restricted TD orbital window.

Use a fresh singlet TDA, TDHF or full X,Y TDDFT object and an explicit
zero-based, inclusive OrbWin. See docs/M3_XAS.md for conventions.
"""
from numbers import Integral

import numpy as np

from ._frozen_td import _solve_active
from ._localize import _joint_diagonalize
from ._population import array_module, host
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


def _localized(mf, no, bounds, i, j, core_fock):
    """Pipek–Mezey rotation of a specified shell, ordered by atomic index."""
    from pyscf.lo.pipek import atomic_pops

    if (not isinstance(bounds, (tuple, list, np.ndarray)) or np.shape(bounds) != (2,)
            or any(isinstance(k, bool) or not isinstance(k, Integral) for k in bounds)):
        raise ValueError('xasloc requires two inclusive occupied MO indices')
    lo, hi = map(int, bounds)
    if not (0 <= lo < hi < no and lo <= i <= j <= hi):
        raise ValueError('xasloc must span at least two occupied MOs and contain the donors')
    block = slice(lo, hi+1)
    p = atomic_pops(mf.mol, host(mf.mo_coeff[:, block]), method='mulliken')
    u = _joint_diagonalize(p, 1e-14, 128, 'Pipek-Mezey')
    pop = np.einsum('ai,kai->ki', u, p @ u)
    atom = np.argmax(pop, axis=0)
    weights = pop[atom, np.arange(len(atom))]
    if (not np.isfinite(weights).all() or weights.min() < .95
            or len(np.unique(atom)) != len(atom)):
        raise ValueError('xasloc requires a distinct strongly localized core on each site')
    order = np.argsort(atom)
    u = u[:, order]
    eps = host(mf.mo_energy[block])
    fock = u.T @ (eps[:, None]*u)
    cols = slice(i-lo, j-lo+1)
    xp = array_module(mf.mo_coeff)
    donors = xp.zeros((no, j-i+1))
    donors[block] = xp.asarray(u[:, cols])
    correction = None
    if core_fock == 'orbital':
        # Replace U^T diag(eps) U by the canonical energies at the
        # same indices, as observed in the ORCA 7.0.0 XASLoc controls.
        correction = xp.asarray(fock[cols, cols]-np.diag(eps[cols]))
    info = dict(xasloc=(lo, hi), core_atoms=atom[order], core_population=weights[order],
                core_rotation=u, core_fock=core_fock, projected_fock=fock,
                canonical_energy=eps)
    return donors, correction, info


def analyze(td, orbwin, *, root_tol=1e-6, origin='charge', multipoles=False,
            semiclassical=False, angular_points=110, xasloc=None, core_fock='projected',
            transient=None):
    """Solve core-restricted singlet roots and compute dipole sticks.

    orbwin = (first occupied, last occupied, first virtual, last virtual)
    uses zero-based inclusive MO indices. -1 in the last three entries
    selects HOMO, LUMO and the last virtual, respectively. For a single
    1s donor k and all virtuals pass (k, k, -1, -1). No automatic energy
    alignment or core identification is performed. The
    projected matrix is diagonalized densely on the SCF device. Keep
    windows small enough for quadratic storage in the active pair count.

    Optional multipoles and semiclassical absorption use the same
    projected roots. See ops.analyze and docs/M3_OPS.md for conventions.

    xasloc=(first, last) localizes a shell before selecting donors.
    Localized indices run in atom order starting at first. The default
    projects the occupied Fock matrix. core_fock='orbital' uses the
    energies at the original MO indices for ORCA 7.0.0 comparisons.
    For TDA set transient to a one-based initial root or 'all' to include
    upward transitions among the computed states in result['transient'].

    The returned NumPy arrays include energies (hartree and eV), moments
    (atomic units), dimensionless strengths and normalized squared X+Y
    weights by donor. The input response and SCF objects are unchanged.
    """
    no, nmo, point = _check(td, origin, root_tol, multipoles, semiclassical, angular_points)
    i, j, a, b = _window(orbwin, no, nmo)
    if core_fock not in ('projected', 'orbital') or (xasloc is None and core_fock != 'projected'):
        raise ValueError("core_fock must be 'projected' or, with xasloc, 'orbital'")
    donors = correction = None
    info = {}
    if xasloc is not None:
        donors, correction, info = _localized(td._scf, no, xasloc, i, j, core_fock)
    occupied, virtual = slice(i, j+1), slice(a, b+1)
    frozen = [k for k in range(nmo) if not (i <= k <= j or a <= k <= b)]
    # A small residual from a gap-seeded iterative solve does not rule
    # out missing lower roots, particularly in a core-only subspace.
    roots = _solve_active(td, no, nmo-no, occupied, slice(a-no, b+1-no), frozen, 'dense',
                          donors=donors, correction=correction)
    result = _sticks(roots, occupied, virtual, point, root_tol, multipoles,
                     semiclassical, angular_points, transient=transient)
    result.update(orbwin=(i, j, a, b), solver=roots.solver_used, **info)
    return result
