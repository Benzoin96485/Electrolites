"""Spin-conserving unrestricted TDA and full TD gradients in canonical windows."""
from numbers import Real

import numpy as np

from . import _utd_population_window, utd_cpcm
from ._population import host

__all__ = ['solve_window', 'analyze', 'kernel']


def solve_window(td, *, occupied=None, virtual=None, pair_mask=None, orbwin=None,
                 solver='auto'):
    """Select alpha and beta pairs in a fresh UHF/UKS TDA or full X,Y driver.

    Give (alpha, beta) lists of absolute zero-based orbital numbers in
    arbitrary order, or one four-bound inclusive OrbWin per spin. None
    spans the corresponding sector. An optional pair of boolean masks in
    list order retains only the True pairs. Both spins remain coupled.
    """
    if host(td._scf.mo_occ).ndim != 2:
        raise NotImplementedError('use an unrestricted molecular reference')
    return _utd_population_window.solve(td, occupied, virtual, pair_mask, orbwin,
                                         solver, scalar_ecp=False)


def analyze(td, state=1, *, grid_response=True, block_size=512, tol=1.e-10,
            max_cycle=80, root_tol=1.e-6, gap_tol=1.e-7, canonical_tol=1.e-6,
            max_memory=None):
    """Differentiate SCF plus the selected parent excitation in Eh/bohr.

    Use an isolated, one-based projected root, or an unrestricted native
    root with an optional frozen mask. Membership stays fixed, while all
    canonical orbitals, KS grid (unless disabled) and LR-C-PCM surfaces
    move. gap_tol in Eh excludes singular rotations that change the pair
    selection. canonical_tol checks both complete MO Fock matrices.
    The relaxed AO density on the input device has separate spin blocks.
    See docs/M3_UTD_WINDOW_GRAD.md for diagnostics and limitations.
    """
    return _analyze(td, state, grid_response=grid_response, block_size=block_size, tol=tol,
                    max_cycle=max_cycle, root_tol=root_tol, gap_tol=gap_tol,
                    canonical_tol=canonical_tol, max_memory=max_memory, scalar_ecp=False)


def _analyze(td, state, *, grid_response, block_size, tol, max_cycle, root_tol, gap_tol,
             canonical_tol, max_memory, scalar_ecp):
    limits = [gap_tol, canonical_tol]
    if max_memory is not None:
        limits.append(max_memory)
    if any(not isinstance(x, Real) or isinstance(x, bool) or not np.isfinite(x)
           or x <= 0 for x in limits):
        raise ValueError('use positive finite tolerances and memory limit')
    full, active, info = _utd_population_window.lift(td, state, scalar_ecp=scalar_ecp)
    return utd_cpcm._analyze(full, state, grid_response=grid_response, block_size=block_size,
                             tol=tol, max_cycle=max_cycle, root_tol=root_tol,
                             max_memory=max_memory, selection=(active, info, gap_tol, canonical_tol),
                             scalar_ecp=scalar_ecp)


def kernel(td, state=1, **kwargs):
    """Return the total parent-state gradient (natm, 3) as a NumPy array."""
    return analyze(td, state, **kwargs)['gradient']
