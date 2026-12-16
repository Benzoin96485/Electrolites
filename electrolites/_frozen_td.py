"""Closed-shell TD response in occupied and virtual orbital windows."""
from copy import copy
from numbers import Integral

import numpy as np

from ._population import array_module, host
from .soc_td import _dense, _reference


def core_count(frozen, occ, no):
    if frozen is None or (isinstance(frozen, (list, tuple, np.ndarray)) and np.size(frozen) == 0):
        return 0
    if isinstance(frozen, bool) or not isinstance(frozen, Integral):
        raise NotImplementedError('use an integer frozen occupied core count')
    if not 0 <= frozen < no or not np.all(occ[:frozen] == 2):
        raise ValueError('frozen core must remove only leading occupied orbitals and leave one active')
    return int(frozen)


class _WindowResponse:
    """A restricted response in the active basis, with the full SCF density."""

    def __init__(self, td, frozen, no, nv, tda, occupied, virtual, donors, correction):
        self._td = td
        self._scf, self.mol = td._scf, td.mol
        self.singlet, self.nstates = td.singlet, td.nstates
        self.frozen = frozen
        self._occupied, self._virtual = occupied, virtual
        self._no, self._nv, self._tda = no, nv, tda
        self.donors, self._correction = donors, correction

    def gen_vind(self):
        xp = array_module(self._scf.mo_coeff)
        # The canonical action retains the full reference density. Project
        # both X and Y, including the occupied Fock block for rotated donors.
        td = copy(self._td)
        td.singlet = self.singlet
        action, diag = td.gen_vind()
        blocks = 1 if self._tda else 2
        no, nv = self._no, self._nv
        i, a = self._occupied, self._virtual
        u = self.donors
        diag = diag.reshape(blocks, no, nv)[:, :, a]
        if u is None:
            diag = diag[:, i, :]
        else:
            diag = (u*u).T @ diag
            if self._correction is not None:
                diag[0] += self._correction.diagonal()[:, None]
                if blocks == 2:
                    diag[1] -= self._correction.diagonal()[:, None]

        def vind(z):
            full = xp.zeros((len(z), blocks, no, nv), dtype=z.dtype)
            active = z.reshape((len(z),)+diag.shape)
            if u is None:
                full[:, :, i, a] = active
            else:
                full[:, :, :, a] = u @ active
            out = action(full.reshape(len(z), -1)).reshape(full.shape)
            if u is None:
                projected = out[:, :, i, a]
            else:
                projected = u.T @ out[:, :, :, a]
                if self._correction is not None:
                    delta = self._correction @ active
                    projected[:, 0] += delta[:, 0]
                    if blocks == 2:
                        projected[:, 1] -= delta[:, 1]
            return xp.ascontiguousarray(projected.reshape(len(z), -1))

        return vind, diag.ravel()

    def solve(self):
        import cupy as cp
        from gpu4pyscf.tdscf import rhf
        td = self._td
        vind, diag = self.gen_vind()
        no = self._occupied.stop-self._occupied.start
        nv = self._virtual.stop-self._virtual.start
        gap = diag[:no*nv]
        cutoff = cp.partition(gap, self.nstates-1)[self.nstates-1] + td.deg_eia_thresh
        indices = cp.where(gap <= cutoff)[0]
        guess = cp.zeros((len(indices), len(diag)))
        guess[cp.arange(len(indices)), indices] = 1.

        def positive(w, v, nroots, envs):
            idx = cp.where(w > td.positive_eig_threshold)[0]
            return w[idx], v[:, idx], idx

        solver = rhf.lr_eigh if self._tda else rhf.real_eig
        self.converged, self.e, vectors = solver(
            vind, guess, td.get_precond(diag), nroots=self.nstates,
            pick=positive if self._tda else None, tol_residual=td.conv_tol,
            lindep=td.lindep, max_cycle=td.max_cycle, max_memory=td.max_memory,
            verbose=td.verbose)
        self.xy = []
        for vector in vectors:
            x = vector[:no*nv].reshape(no, nv)
            y = 0 if self._tda else vector[no*nv:].reshape(no, nv)
            metric = float(cp.sum(x*x-y*y))
            if not np.isfinite(metric) or metric <= 0:
                raise ValueError('nonpositive frozen response metric')
            norm = np.sqrt(.5/metric)
            self.xy.append((x*norm, 0 if self._tda else y*norm))


def solve_frozen(td, ncore, *, solver='auto'):
    """Solve a fresh TDA or full TD response with the first ncore MOs frozen.

    Pass an unrun restricted TDA or TDDFT object with singlet, nstates and
    solver tolerances set. Returns a response for cis_d.analyze or
    dh_td.analyze. The SCF and input response are unchanged. Auto uses
    dense matrices for up to 512 active pairs on CPU, iteration otherwise.
    On CPU, PySCF's own integer td.frozen is also supported by analyze.
    """
    mf = td._scf
    mol, occ, no = _reference(mf)
    nc = core_count(ncore, occ, no)
    nv = len(occ)-no
    if not nc:
        raise ValueError('choose a positive core count and a valid active root count')
    return _solve_active(td, no, nv, slice(nc, no), slice(0, nv), nc, solver)


def _solve_active(td, no, nv, occupied, virtual, frozen, solver, *, donors=None, correction=None):
    """Solve in checked slices relative to the occupied and virtual spaces."""
    mf, mol = td._scf, td.mol
    ni, na = occupied.stop-occupied.start, virtual.stop-virtual.start
    if solver not in ('auto', 'iterative', 'dense'):
        raise ValueError("solver must be 'auto', 'dense' or 'iterative'")
    if (not isinstance(td.nstates, Integral) or isinstance(td.nstates, bool)
            or not 1 <= td.nstates <= ni*na):
        raise ValueError('choose a valid active root count')
    if (not np.isfinite(td.conv_tol) or td.conv_tol <= 0 or td.max_cycle < 1
            or not np.isfinite(td.lindep) or td.lindep <= 0):
        raise ValueError('invalid response solver settings')
    if core_count(getattr(td, 'frozen', None), host(mf.mo_occ), no) or td.xy is not None:
        raise ValueError('pass a fresh response without a pre-existing frozen space')
    if (getattr(td, 'wfnsym', None) is not None or getattr(td, 'with_solvent', None) is not None
            or not isinstance(td.singlet, (bool, np.bool_)) or hasattr(mol, 'lattice_vectors')):
        raise NotImplementedError('requires molecular singlet or triplet response without symmetry selection')
    xp = array_module(mf.mo_coeff)
    if solver == 'auto':
        solver = 'dense' if xp is np and ni*na <= 512 else 'iterative'
    if xp is np:
        from pyscf.tdscf import rhf, rks
    else:
        from gpu4pyscf.tdscf import rhf, rks
    if isinstance(td, rks.CasidaTDDFT) or not isinstance(td, (rhf.TDA, rhf.TDHF)):
        raise NotImplementedError('use TDA or the full X,Y response operator')
    tda = isinstance(td, rhf.TDA)
    if donors is not None and solver != 'dense':
        raise NotImplementedError('rotated donor windows require the dense solver')
    if donors is None and (xp is np or not frozen):
        out = copy(td)
        out.chkfile = None
        if xp is np:
            out.frozen = frozen
    else:
        out = _WindowResponse(copy(td), frozen, no, nv, tda, occupied, virtual, donors, correction)
    if solver == 'dense':
        _dense(out, ni, na, tda, td.nstates, xp, td.conv_tol, use_action=donors is not None)
    elif xp is np or not frozen:
        out.kernel()
    else:
        out.solve()
    if out.xy is None or len(out.xy) != td.nstates or not host(out.converged).all():
        raise RuntimeError('frozen response failed to converge all requested roots')
    out.solver_used = solver
    return out
