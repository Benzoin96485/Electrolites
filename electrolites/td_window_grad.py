"""Restricted TDA and full TD gradients with a fixed canonical pair selection.

The energy is SCF plus the *parent* excitation. The reference and its
orbital response include every occupied and virtual orbital. See
docs/M3_TD_WINDOW_GRAD.md for the selection derivative and limitations.
"""
from copy import copy
from numbers import Integral, Real

import numpy as np

from . import _doubles_window, _td_reference, _td_response, triplet_grad
from ._frozen_td import _WindowResponse, core_count
from ._population import array_module, real_array
from .soc_td import _reference

__all__ = ['solve_window', 'analyze', 'kernel']


def solve_window(td, *, occupied=None, virtual=None, pair_mask=None, orbwin=None,
                 solver='auto'):
    """Solve a projected singlet or triplet using a fresh restricted TD driver.

    The two lists contain absolute zero-based MO indices in any order.
    Unspecified lists span the whole respective space. True entries of a
    boolean pair_mask retain pairs in list order. Alternatively, orbwin
    supplies four inclusive bounds as in xas.analyze. A pair_mask can
    further restrict this rectangle. The SCF density is unchanged.
    Use full X,Y drivers for TD, including for pure KS functionals.
    """
    return _solve_window(td, occupied, virtual, pair_mask, orbwin, solver)


def _solve_window(td, occupied, virtual, pair_mask, orbwin, solver, *, scalar_ecp=False):
    """Share the parent projection with fixed-geometry population analyses."""
    mf = td._scf
    _, occ, no = _reference(mf, solvent=not scalar_ecp, scalar_ecp=scalar_ecp)
    solvated = getattr(mf, 'with_solvent', None) is not None
    if solvated:
        from . import _tda_cpcm
        bare, _ = _tda_cpcm.prepare(td)
    else:
        bare = td
    _td_response._check_environment(bare)
    if orbwin is not None:
        from .xas import _window
        if occupied is not None or virtual is not None:
            raise ValueError('choose orbwin or explicit orbital lists')
        if not np.all(occ[:no] == 2):
            raise ValueError('orbwin requires occupied orbitals first')
        i, j, a, b = _window(orbwin, no, len(occ))
        occupied, virtual = range(i, j+1), range(a, b+1)
    result = _doubles_window._solve_window(td, occupied, virtual, pair_mask,
                                            solver, solvent=solvated, scalar_ecp=scalar_ecp)
    if hasattr(td, '_field_id'):
        result._window_field = td._field_id()
    return result


def _selection(td, occ, no):
    """Read the active rectangle and its optional mask without inferring zeros."""
    if isinstance(td, _doubles_window._SelectedResponse):
        if not np.array_equal(td._occ, occ[None]):
            raise ValueError('reference occupations changed after selection')
        return td._td, td._windows[0], td.pair_mask
    driver = td
    if isinstance(td, _WindowResponse):
        driver = td._td
        if td._window.donors is not None or td._window.correction is not None:
            raise NotImplementedError('localized donors require a localization derivative')
        if not np.all(occ[:no] == 2):
            raise ValueError('the frozen window requires occupied orbitals first')
    frozen = getattr(td, 'frozen', None)
    active = np.ones(len(occ), dtype=bool)
    if frozen is None or isinstance(frozen, Integral):
        active[:core_count(frozen, occ, no)] = False
    elif np.ndim(frozen) != 1:
        raise ValueError('frozen must be an occupied count or a list of orbital indices')
    elif len(frozen):
        indices = _doubles_window._indices(frozen, np.arange(len(occ)), 'frozen')
        active[list(indices)] = False
    window = _doubles_window._Selection(tuple(np.flatnonzero(active & (occ > 0))),
                                         tuple(np.flatnonzero(active & (occ == 0))))
    if not window.size:
        raise ValueError('no active occupied-virtual pairs')
    return driver, window, None


def _lift(td, state, *, scalar_ecp=False):
    """Expand the selected root to full X,Y on a private driver."""
    mf = td._scf
    _, occ, no = _reference(mf, solvent=not scalar_ecp, scalar_ecp=scalar_ecp)
    _td_response._energy(td, state)
    driver, w, mask = _selection(td, occ, no)
    if driver._scf is not mf or driver.mol is not mf.mol:
        raise ValueError('use the original SCF reference for the projected roots')
    if hasattr(driver, '_check_point_reference'):
        driver._check_point_reference()
        if getattr(td, '_window_field', driver._field_id()) != driver._field_id():
            raise ValueError('recompute the window roots on the current point-potential field')
    xp = array_module(mf.mo_coeff)
    if xp is np:
        from pyscf.tdscf import rhf
    else:
        from gpu4pyscf.tdscf import rhf
        if isinstance(getattr(mf, 'xc', None), str):
            from .xc_omega import check_device
            # Both the ground state and the polarized third XC derivative.
            check_device(mf._numint, mf.xc, 0)
            check_device(mf._numint, mf.xc, 1)
    if not isinstance(driver, (rhf.TDA, rhf.TDHF)):
        raise NotImplementedError('use a restricted TDA or TDHF/TDDFT driver')
    x, y = td.xy[state-1]
    tda = np.isscalar(y) and y == 0
    if tda != (isinstance(driver, rhf.TDA) and not isinstance(driver, rhf.TDHF)):
        raise ValueError('TDA or full X,Y amplitudes do not match the response driver')
    full = copy(driver)
    full.singlet, full.frozen = td.singlet, None
    full.e, full.converged = td.e, td.converged
    full.xy = list(td.xy)
    full.xy[state-1], active = _expand(w, mask, occ, x, y, tda, xp)
    return full, active, w, mask


def _expand(w, mask, occ, x, y, tda, xp):
    """Embed one spin channel in full pair order and retain its explicit mask."""
    no = np.count_nonzero(occ)
    shape = no, len(occ)-no
    pairs = w.pairs(occ)
    active = np.zeros(no*(len(occ)-no), dtype=bool)
    active[pairs] = True if mask is None else mask.ravel()
    idx = xp.asarray(pairs)

    def expand(a, label):
        a = real_array(xp, a, label)
        if a.shape != w.shape:
            raise ValueError(f'expected {label} in window order with shape {w.shape}')
        if mask is not None and bool(xp.any(a[xp.asarray(~mask)] != 0)):
            raise ValueError(f'nonzero {label} outside pair_mask')
        full = xp.zeros(active.size)
        full[idx] = a.ravel()
        return full.reshape(shape)

    return (expand(x, 'X'), 0 if tda else expand(y, 'Y')), active.reshape(shape)


def _canonical(mf, solvent, threshold):
    """Check the complete ground-state Fock, including inactive orbitals."""
    c = mf.mo_coeff
    xp = array_module(c)
    eps = real_array(xp, mf.mo_energy, 'orbital energies')
    if eps.shape != c.shape[:-2]+c.shape[-1:]:
        raise ValueError('expected one energy per canonical orbital')
    f = mf.get_fock()
    if solvent is not None:
        dm = mf.make_rdm1()
        if c.ndim == 3:
            dm = dm[0]+dm[1]
        v = solvent.pcm.v_grids_n + xp.einsum('ijg,ij->g', solvent.b, dm)
        f = f - solvent.static*xp.einsum('ijg,g->ij', solvent.b, solvent.solve(v))
    diagonal = xp.eye(c.shape[-1])*eps[..., None, :]
    error = float(abs(c.swapaxes(-2, -1) @ f @ c - diagonal).max())
    if not error <= threshold:
        raise ValueError(f'canonical Fock residual {error:.3g} exceeds {threshold:.3g}')
    return error


class _Rotations:
    """Adjoint of canonicalization within the occupied and virtual sectors."""

    def __init__(self, active, gap_tol):
        self.active = active
        self.gap_tol = gap_tol
        self.info = {}

    def _block(self, label, masks, eps, b):
        # Equal rows generate exactly invariant orbital rotations, even
        # when they represent nonrectangular or entirely excluded sets.
        xp = array_module(eps)
        _, groups = np.unique(np.packbits(masks, axis=1), axis=0, return_inverse=True)
        groups = xp.asarray(groups.ravel())
        different = groups[:, None] != groups
        if not bool(xp.any(different)):
            self.info[label+'_min_gap'] = None
            self.info[label+'_response_norm'] = 0.
            return xp.zeros_like(b)
        delta = eps[None, :] - eps[:, None]
        gap = float(xp.where(different, abs(delta), xp.inf).min())
        if gap <= self.gap_tol:
            raise NotImplementedError(f'degenerate {label} orbitals have different pair '
                                      f'selections (gap {gap:.3g} Eh)')
        d = (b-b.T)/xp.where(different, delta, 1.)
        d = xp.where(different, d, 0.)
        self.info[label+'_min_gap'] = gap
        self.info[label+'_response_norm'] = float(xp.linalg.norm(d))
        return d

    def project(self, plus, minus, rp, rm, tda, eo, ev):
        """Return the active residual and the OO and VV density corrections."""
        xp = array_module(plus)
        keep = xp.asarray(self.active.T)
        if tda:
            # Only the sum of the two channels is stationary for X = P = M.
            rp = rm = .5*(rp+rm)
        mag = xp.maximum(abs(rp), abs(rm))
        err = xp.where(keep, mag, 0.).max()
        self.info['complement_residual'] = float(xp.where(keep, 0., mag).max())
        if not np.isfinite(self.info['complement_residual']):
            raise RuntimeError('nonfinite TD residual outside the pair selection')
        rp, rm = xp.where(keep, 0., rp), xp.where(keep, 0., rm)
        # For C' = C K, K skew, the infinitesimal transition is
        # K_v @ A - A @ K_o. Its energy coefficient is twice the
        # corresponding full-space residual for A = P or M.
        do = self._block('occupied', self.active, eo, rp.T @ plus + rm.T @ minus)
        dv = self._block('virtual', self.active.T, ev, rp @ plus.T + rm @ minus.T)
        return err, do, dv


def analyze(td, state=1, *, grid_response=True, block_size=512, tol=1.e-10,
            max_cycle=80, root_tol=1.e-6, gap_tol=1.e-7, canonical_tol=1.e-6,
            max_memory=None):
    """Return total gradient in Eh/bohr and relaxed spin-summed AO densities.

    Use an isolated, one-based root from solve_window, cis_d.solve_window,
    dh_td.solve_window, solve_frozen or a native restricted response.
    The reference must be conventional and canonical. gap_tol in Eh
    rejects close orbital pairs with inequivalent selection masks.
    canonical_tol bounds the full MO Fock residual. The projected root
    residual is checked separately against root_tol. No doubles energy,
    empirical shift, localization or change of discrete selection enters.
    """
    return _analyze(td, state, grid_response=grid_response, block_size=block_size, tol=tol,
                    max_cycle=max_cycle, root_tol=root_tol, gap_tol=gap_tol,
                    canonical_tol=canonical_tol, max_memory=max_memory, scalar_ecp=False)


def _analyze(td, state, *, grid_response, block_size, tol, max_cycle, root_tol, gap_tol,
             canonical_tol, max_memory, scalar_ecp):
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    if any(not isinstance(t, Real) or isinstance(t, bool) or not np.isfinite(t) or t <= 0
           for t in (gap_tol, canonical_tol, tol)):
        raise ValueError('use finite positive tolerances')
    full, active, w, mask = _lift(td, state, scalar_ecp=scalar_ecp)
    bare, amps, solvent, work = _td_reference.prepare(
        full, state, block_size, root_tol, max_memory, tda_only=False, max_cycle=max_cycle,
        scalar_ecp=scalar_ecp)
    error = _canonical(bare._scf, solvent, canonical_tol)
    rotations = _Rotations(active, gap_tol)
    r = _td_response.quadratic(bare, amps, block_size=block_size, tol=tol,
                               max_cycle=max_cycle, root_tol=root_tol, solvent=solvent,
                               window=rotations)
    out = triplet_grad._result(full, state, bare, r, solvent, work, block_size,
                               grid_response, split=True)
    out.update(spin='singlet' if full.singlet else 'triplet', occupied=w.occupied,
               virtual=w.virtual, pair_mask=mask, pair_count=int(active.sum()),
               canonical_residual=error, workspace_mb=work, **rotations.info)
    return out


def kernel(td, state=1, **kwargs):
    """Return the total parent-state gradient (natm, 3) as a NumPy array."""
    return analyze(td, state, **kwargs)['gradient']
