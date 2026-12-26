"""Restricted and spin-conserving unrestricted adiabatic Skala TDA."""
from numbers import Integral, Real

import numpy as np
from pyscf import lib
from pyscf.tdscf import rks, uks

from .skala_response import _reference


def _eigh(td, apply, diagonal, x0, tol):
    """Keep the lowest algebraic roots. Never drop a nonpositive mode."""
    n = td.nstates
    if len(diagonal) <= 24:
        # Project tiny spaces in full. Restarting at only n directions can
        # miss a weakly coupled root, even with a small Ritz residual.
        matrix = apply(np.eye(len(diagonal)))
        w, x = np.linalg.eigh(.5*(matrix+matrix.T))
        return w[:n], x[:, :n].T
    # The dependence threshold is applied to a squared norm. A larger
    # cutoff can suppress corrections still needed at tight tolerances.
    conv, w, x = lib.davidson1(
        lambda xs: apply(np.asarray(xs)), x0, td.get_precond(diagonal), nroots=n,
        tol=tol*.1, tol_residual=tol*.75, lindep=min(td.lindep, (.01*tol)**2),
        max_space=max(40, len(x0)+n), max_cycle=td.max_cycle,
        max_memory=td.max_memory, verbose=td.verbose)
    if len(w) != n or not np.all(conv):
        raise RuntimeError(f'Skala did not converge the requested excitation roots: {conv}')
    return np.asarray(w), np.asarray(x)


def _amplitudes(occ, x):
    if len(occ) == 1:
        no = np.count_nonzero(occ)
        return x.reshape(no, -1)*np.sqrt(.5)
    no = np.count_nonzero(occ, axis=1)
    nv = occ.shape[1]-no
    a, b = np.split(x, [no[0]*nv[0]])
    return a.reshape(no[0], nv[0]), b.reshape(no[1], nv[1])


class _TDA:
    positive_eig_threshold = -np.inf
    conv_tol = 3.e-6
    residuals = None
    _keys = {'residuals'}

    def kernel(self, x0=None, nstates=None):
        mf = self._scf
        dm = _reference(mf)
        restricted = dm.ndim == 2
        if (self.frozen is not None or self.wfnsym is not None or self.positive_eig_threshold != -np.inf
                or (restricted and not isinstance(self.singlet, (bool, np.bool_)))
                or (not restricted and self.singlet is not None)):
            raise NotImplementedError('Skala TDA requires the full spin-conserving excitation space')
        n = self.nstates if nstates is None else nstates
        occ = np.atleast_2d(mf.mo_occ)
        eps = np.atleast_2d(mf.mo_energy)
        gaps = np.concatenate([(e[o == 0]-e[o > 0, None]).ravel() for o, e in zip(occ, eps)])
        if (not isinstance(n, Integral) or isinstance(n, bool) or not 1 <= n <= len(gaps)
                or not isinstance(self.conv_tol, Real) or isinstance(self.conv_tol, bool)
                or not 0 < self.conv_tol < np.inf or not np.all(np.isfinite(gaps) & (gaps > 0))
                or not isinstance(self.max_cycle, Integral) or self.max_cycle < 1):
            raise ValueError('check the Skala TDA root count, convergence tolerance and occupied-virtual gaps')
        if x0 is None:
            # Include neighbours just above a possibly clustered root.
            x0 = self.get_init_guess(mf, nstates=min(len(gaps), max(n+3, 2*n)))
        else:
            x0 = np.asarray(x0)
            if (x0.ndim != 2 or x0.shape[1] != len(gaps) or len(x0) < n
                    or x0.dtype.kind != 'f' or not np.isfinite(x0).all()):
                raise ValueError('expected real finite Skala TDA initial guesses')
        self.nstates = n
        self.e = self.xy = self.residuals = self.converged = None
        apply, diagonal = self.gen_vind(mf)
        energies, x = _eigh(self, apply, diagonal, x0, self.conv_tol)
        if not np.all(np.isfinite(energies) & (energies > 0)):
            raise RuntimeError('nonpositive Skala TDA excitation, check the reference stability')
        self.residuals = np.linalg.norm(apply(x)-energies[:, None]*x, axis=1)
        self.converged = self.residuals <= self.conv_tol
        if not self.converged.all() or not np.allclose(x @ x.T, np.eye(n), rtol=0, atol=1.e-7):
            raise RuntimeError(f'inaccurate Skala TDA eigenpairs, residuals {self.residuals}')
        self.e = energies
        self.xy = [(_amplitudes(occ, a), 0 if restricted else (0, 0)) for a in x]
        if self.chkfile:
            lib.chkfile.save(self.chkfile, 'tddft/e', self.e)
            lib.chkfile.save(self.chkfile, 'tddft/xy', self.xy)
        self._finalize()
        return self.e, self.xy

    def Gradients(self, *args, **kwargs):
        raise NotImplementedError('no Skala excited-state gradients')

    def get_ab(self, *args, **kwargs):
        raise NotImplementedError('use the matrix-free Skala TDA gen_vind operation')

    def to_gpu(self, *args, **kwargs):
        raise NotImplementedError('choose a CUDA checkpoint when constructing the mean field')


class RTDA(_TDA, rks.TDA):
    pass


class UTDA(_TDA, uks.TDA):
    pass
