"""K-edge sticks from restricted or unrestricted TD orbital windows.

Use a fresh TDA, TDHF or full X,Y TDDFT object and an explicit
zero-based, inclusive OrbWin. See docs/M3_XAS.md for conventions.
"""
from numbers import Integral

import numpy as np

from . import _utd
from ._frozen_td import _Window, _solve_active
from ._localize import _joint_diagonalize
from ._population import array_module, host
from .ops import _check, _read_roots, _sticks, spectrum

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


def _localized(mf, no, bounds, i, j, core_fock, spin=None):
    """Pipek–Mezey rotation of a specified shell, ordered by atomic index."""
    from pyscf.lo.pipek import atomic_pops

    if (not isinstance(bounds, (tuple, list, np.ndarray)) or np.shape(bounds) != (2,)
            or any(isinstance(k, bool) or not isinstance(k, Integral) for k in bounds)):
        raise ValueError('xasloc requires two inclusive occupied MO indices')
    lo, hi = map(int, bounds)
    if not (0 <= lo < hi < no and lo <= i <= j <= hi):
        raise ValueError('xasloc must span at least two occupied MOs and contain the donors')
    block = slice(lo, hi+1)
    c = mf.mo_coeff if spin is None else mf.mo_coeff[spin]
    energy = mf.mo_energy if spin is None else mf.mo_energy[spin]
    p = atomic_pops(mf.mol, host(c[:, block]), method='mulliken')
    u = _joint_diagonalize(p, 1e-14, 128, 'Pipek-Mezey')
    pop = np.einsum('ai,kai->ki', u, p @ u)
    atom = np.argmax(pop, axis=0)
    weights = pop[atom, np.arange(len(atom))]
    if (not np.isfinite(weights).all() or weights.min() < .95
            or len(np.unique(atom)) != len(atom)):
        raise ValueError('xasloc requires a distinct strongly localized core on each site')
    order = np.argsort(atom)
    u = u[:, order]
    eps = host(energy[block])
    fock = u.T @ (eps[:, None]*u)
    cols = slice(i-lo, j-lo+1)
    xp = array_module(c)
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


def _spin_windows(mf, no, nmo, orbwin, xasloc, core_fock):
    """Independently resolve the two spin windows and localize their donors."""
    for key, value, width in (('orbwin', orbwin, 4), ('xasloc', xasloc, 2)):
        if key == 'xasloc' and value is None:
            continue
        if not isinstance(value, (tuple, list, np.ndarray)) or np.shape(value) != (2, width):
            raise ValueError(f'provide separate alpha and beta {key} ranges')
    spaces, resolved, details = [], [], []
    for spin, count in enumerate(no):
        i, j, a, b = _window(orbwin[spin], count, nmo)
        resolved.append((i, j, a, b))
        donors = correction = None
        if xasloc is not None:
            donors, correction, info = _localized(mf, count, xasloc[spin], i, j, core_fock, spin)
            details.append(info)
        spaces.append(_Window(count, nmo-count, slice(i, j+1), slice(a-count, b+1-count),
                              donors, correction))
    result = dict(orbwin=tuple(resolved), solver='dense')
    if details:
        result.update({k: (details[0][k], details[1][k]) for k in details[0]})
        result['core_fock'] = core_fock
    return spaces, result


def analyze(td, orbwin, *, root_tol=1e-6, origin='charge', multipoles=False,
            semiclassical=False, angular_points=110, xasloc=None, core_fock='projected',
            transient=None, ecp_path=None, ecp_grid=None):
    """Solve core-restricted singlet or spin-conserving unrestricted roots.

    orbwin = (first occupied, last occupied, first virtual, last virtual)
    uses zero-based inclusive MO indices. -1 in the last three entries
    selects HOMO, LUMO and the last virtual, respectively. For a single
    1s donor k and all virtuals pass (k, k, -1, -1). No automatic energy
    alignment or core identification is performed. The
    projected matrix is diagonalized densely on the SCF device. Keep
    windows small enough for quadratic storage in the active pair count.

    For UHF/UKS specify (alpha_window, beta_window) and, if localizing,
    (alpha_range, beta_range) for xasloc. Each spin has its own HOMO
    and LUMO. Donor weights are normalized over both channels together.
    See docs/M3_UXAS.md for the spin diagnostics and restrictions.

    Optional multipoles and semiclassical absorption use the same
    projected roots. Plane waves include the circular difference for
    initial and transient lines. See ops.analyze and docs/M3_OPS_ECD.md.
    For scalar ECPs set ecp_path as in ops.analyze. Donors must belong
    to explicitly retained shells. No core reconstruction is performed.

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
    no, nmo, point, utda = _check(td, origin, root_tol, multipoles, semiclassical, angular_points,
                                  ecp_path=ecp_path, ecp_grid=ecp_grid)
    if core_fock not in ('projected', 'orbital') or (xasloc is None and core_fock != 'projected'):
        raise ValueError("core_fock must be 'projected' or, with xasloc, 'orbital'")
    if utda is not None:
        spaces, info = _spin_windows(td._scf, no, nmo, orbwin, xasloc, core_fock)
        states = _utd.read(td, utda, root_tol, spaces)
        result = _sticks(td, states, point, multipoles, semiclassical, angular_points,
                         transient=transient, circular=semiclassical,
                         ecp_path=ecp_path, ecp_grid=ecp_grid)
        result.update(info)
        return result
    i, j, a, b = _window(orbwin, no, nmo)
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
    states = _read_roots(roots, occupied, virtual, root_tol)
    result = _sticks(roots, states, point, multipoles, semiclassical, angular_points,
                     transient=transient, circular=semiclassical,
                     ecp_path=ecp_path, ecp_grid=ecp_grid)
    result.update(orbwin=(i, j, a, b), solver=roots.solver_used, **info)
    return result
