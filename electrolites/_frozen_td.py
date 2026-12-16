"""Closed-shell TD response with a contiguous frozen occupied core."""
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


class _GPUResponse:
    """A restricted response in the active basis, with the full SCF density."""

    def __init__(self, td, ncore, no, nv, tda):
        self._td = td
        self._scf, self.mol = td._scf, td.mol
        self.singlet, self.nstates = td.singlet, td.nstates
        self.frozen = ncore
        self._no, self._nv, self._tda = no, nv, tda

    def gen_vind(self):
        import cupy as cp
        # GPU4PySCF 1.8 builds the action in the full occupied space.
        # Project both X and Y, and restrict the preconditioner as well.
        td = copy(self._td)
        td.singlet = self.singlet
        action, diag = td.gen_vind()
        blocks = 1 if self._tda else 2
        no, nv, nc = self._no, self._nv, self.frozen

        def vind(z):
            full = cp.zeros((len(z), blocks, no, nv), dtype=z.dtype)
            full[:, :, nc:] = z.reshape(len(z), blocks, no-nc, nv)
            out = action(full.reshape(len(z), -1)).reshape(full.shape)
            return cp.ascontiguousarray(out[:, :, nc:].reshape(len(z), -1))

        return vind, diag.reshape(blocks, no, nv)[:, nc:].ravel()

    def solve(self):
        import cupy as cp
        from gpu4pyscf.tdscf import rhf
        td = self._td
        vind, diag = self.gen_vind()
        no, nv = self._no-self.frozen, self._nv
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
    if solver not in ('auto', 'iterative', 'dense'):
        raise ValueError("solver must be 'auto', 'dense' or 'iterative'")
    if (not nc or not isinstance(td.nstates, Integral) or isinstance(td.nstates, bool)
            or not 1 <= td.nstates <= (no-nc)*nv):
        raise ValueError('choose a positive core count and a valid active root count')
    if (not np.isfinite(td.conv_tol) or td.conv_tol <= 0 or td.max_cycle < 1
            or not np.isfinite(td.lindep) or td.lindep <= 0):
        raise ValueError('invalid response solver settings')
    if core_count(getattr(td, 'frozen', None), occ, no) or td.xy is not None:
        raise ValueError('pass a fresh response without a pre-existing frozen space')
    if (getattr(td, 'wfnsym', None) is not None or getattr(td, 'with_solvent', None) is not None
            or not isinstance(td.singlet, (bool, np.bool_)) or hasattr(mol, 'lattice_vectors')):
        raise NotImplementedError('requires molecular singlet or triplet response without symmetry selection')
    xp = array_module(mf.mo_coeff)
    if solver == 'auto':
        solver = 'dense' if xp is np and (no-nc)*nv <= 512 else 'iterative'
    if xp is np:
        from pyscf.tdscf import rhf, rks
    else:
        from gpu4pyscf.tdscf import rhf, rks
    if isinstance(td, rks.CasidaTDDFT) or not isinstance(td, (rhf.TDA, rhf.TDHF)):
        raise NotImplementedError('use TDA or the full X,Y response operator')
    tda = isinstance(td, rhf.TDA)
    if xp is np:
        out = copy(td)
        out.frozen, out.chkfile = nc, None
    else:
        out = _GPUResponse(copy(td), nc, no, nv, tda)
    if solver == 'dense':
        _dense(out, no-nc, nv, tda, td.nstates, xp, td.conv_tol)
    elif xp is np:
        out.kernel()
    else:
        out.solve()
    if out.xy is None or len(out.xy) != td.nstates or not host(out.converged).all():
        raise RuntimeError('frozen response failed to converge all requested roots')
    out.solver_used = solver
    return out
