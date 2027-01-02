"""Spin-specific canonical pairs for the unrestricted TD population adjoint."""
from copy import copy

import numpy as np

from . import _doubles_window, _td_response, _utd, td_window_grad
from ._population import array_module, host


def solve(td, occupied, virtual, pair_mask, orbwin, solver, *, scalar_ecp):
    """Select pairs in each spin sector of the same coupled eigenproblem."""
    if orbwin is not None:
        from .xas import _window
        if occupied is not None or virtual is not None:
            raise ValueError('choose orbwin or explicit orbital lists')
        occupied, virtual = [], []
        bounds = _doubles_window._spins(orbwin, 'orbwin')
        for row, no, occ in zip(bounds, td.mol.nelec, td._scf.mo_occ):
            if row is None:
                row = (0, -1, -1, -1)
            i, j, a, b = _window(row, no, len(occ))
            occupied.append(range(i, j+1))
            virtual.append(range(a, b+1))
    solvent = getattr(td._scf, 'with_solvent', None) is not None
    if not solvent:
        _td_response._check_environment(td)
    roots = _doubles_window._solve_window(td, occupied, virtual, pair_mask, solver,
                                          solvent=solvent, scalar_ecp=scalar_ecp)
    if hasattr(td, '_field_id'):
        roots._window_field = td._field_id()
    return roots


def _selection(td, occ):
    if isinstance(td, _doubles_window._SelectedResponse):
        if not np.array_equal(td._occ, occ):
            raise ValueError('reference occupations changed after selection')
        return td._windows, td.pair_mask
    # GPU frozen-core solver exposes slices relative to occupied and
    # virtual sectors. Restore absolute MO numbers independently per spin.
    windows = []
    for w, row in zip(td._windows, occ):
        if (w.no != np.count_nonzero(row) or w.no+w.nv != len(row)
                or w.donors is not None or w.correction is not None):
            raise ValueError('check the unrestricted frozen-core selection')
        windows.append(_doubles_window._Selection(tuple(range(w.no)[w.occupied]),
                                                  tuple(range(w.no, len(row))[w.virtual])))
    return windows, None


def lift(td, state, *, scalar_ecp):
    """Embed X,Y and both masks on a private copy of the full driver."""
    driver, mf = td._td, td._scf
    if driver._scf is not mf or driver.mol is not mf.mol:
        raise ValueError('use the original SCF reference for the projected roots')
    parent = driver
    if getattr(mf, 'with_solvent', None) is not None:
        from . import _tda_cpcm
        if hasattr(driver, '_field_id') and getattr(td, '_window_field', None) != driver._field_id():
            raise ValueError('recompute window roots on the current point-potential field')
        parent, _ = _tda_cpcm.prepare(driver, unrestricted=True)
    _, _, tda = _utd.reference(parent, scalar_ecp=scalar_ecp)
    _td_response._energy(td, state)
    xp = array_module(mf.mo_coeff[0])
    occ = host(mf.mo_occ)
    windows, mask = _selection(td, occ)
    x, y = td.xy[state-1]
    if (not isinstance(x, (tuple, list)) or len(x) != 2 or
            not isinstance(y, (tuple, list)) or len(y) != 2 or td._tda != tda or
            any((np.isscalar(v) and v == 0) != tda for v in y)):
        raise ValueError('expected both spin amplitudes consistent with the response driver')
    active, xy = [], []
    for s, w in enumerate(windows):
        keep = None if mask is None else mask[s]
        pair, included = td_window_grad._expand(w, keep, occ[s], x[s], y[s], tda, xp)
        active.append(included)
        xy.append(pair)
    full = copy(driver)
    full.frozen = None
    full.e, full.converged, full.xy = td.e, td.converged, list(td.xy)
    full.xy[state-1] = tuple(zip(*xy))
    counts = tuple(int(a.sum()) for a in active)
    info = dict(occupied=tuple(w.occupied for w in windows),
                virtual=tuple(w.virtual for w in windows), pair_mask=mask,
                pair_count=sum(counts), pairs_by_spin=counts)
    return full, active, info
