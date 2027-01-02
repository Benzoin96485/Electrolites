"""Restricted and spin-conserving unrestricted adiabatic Skala TDA and TDDFT."""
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
        # Recover A+B from either A or sqrt(gaps) (A+B) sqrt(gaps).
        if td._casida:
            roots = diagonal**.25
            static = .5*(matrix+matrix.T)/np.outer(roots, roots)
        else:
            static = matrix+matrix.T-np.diag(diagonal)
        td._min_static = float(np.linalg.eigvalsh(static)[0])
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


class _Excitations:
    _casida = False
    positive_eig_threshold = -np.inf
    conv_tol = 3.e-6
    residuals = None
    _keys = {'residuals'}

    def _actions(self, mf):
        unrestricted = isinstance(self, uks.TDA)
        if (self.frozen is not None or self.wfnsym is not None or self.positive_eig_threshold != -np.inf
                or (not unrestricted and not isinstance(self.singlet, (bool, np.bool_)))
                or (unrestricted and self.singlet is not None)):
            raise NotImplementedError('Skala excitations require the full spin-conserving excitation space')
        build = uks.TDA.gen_vind if unrestricted else rks.TDA.gen_vind
        tda, gaps = build(self, mf)
        if not self._casida:
            return tda, gaps, tda
        if not np.all(np.isfinite(gaps) & (gaps > 0)):
            raise ValueError('Skala Casida requires positive finite orbital gaps')
        root = np.sqrt(gaps)

        def apply(vectors):
            # The real density kernel vanishes on antisymmetric AO
            # perturbations. A-B = gaps and A+B = 2 A - gaps.
            z = np.asarray(vectors).reshape(-1, len(gaps))*root
            return (2*tda(z)-gaps*z)*root

        return apply, gaps**2, tda

    def gen_vind(self, mf=None):
        """Apply A for TDA or the symmetric squared-frequency Casida operator."""
        if mf is not None and mf is not self._scf:
            raise ValueError('excitation operator requires its original Skala reference')
        return self._actions(self._scf)[:2]

    def kernel(self, x0=None, nstates=None):
        self._excited_states = self._min_static = None
        mf = self._scf
        dm = _reference(mf)
        restricted = dm.ndim == 2
        n = self.nstates if nstates is None else nstates
        occ = np.atleast_2d(mf.mo_occ)
        eps = np.atleast_2d(mf.mo_energy)
        gaps = np.concatenate([(e[o == 0]-e[o > 0, None]).ravel() for o, e in zip(occ, eps)])
        if (not isinstance(n, Integral) or isinstance(n, bool) or not 1 <= n <= len(gaps)
                or not isinstance(self.conv_tol, Real) or isinstance(self.conv_tol, bool)
                or not 0 < self.conv_tol < np.inf or not np.all(np.isfinite(gaps) & (gaps > 0))
                or not isinstance(self.max_cycle, Integral) or self.max_cycle < 1):
            raise ValueError('check the Skala excitation root count, convergence tolerance and occupied-virtual gaps')
        apply, diagonal, tda = self._actions(mf)
        if x0 is None:
            # Include neighbours just above a possibly clustered root.
            x0 = self.get_init_guess(mf, nstates=min(len(gaps), max(n+3, 2*n)))
        else:
            x0 = np.asarray(x0)
            if (x0.ndim != 2 or x0.shape[1] != len(gaps) or len(x0) < n
                    or x0.dtype.kind != 'f' or not np.isfinite(x0).all()):
                raise ValueError('expected real finite Skala excitation initial guesses')
        self.nstates = n
        self.e = self.xy = self.residuals = self.converged = None
        # Casida diagonalizes a squared frequency. Convergence is checked
        # in Eh on the original doubled problem after reconstructing X,Y.
        tol = self.conv_tol*min(1., gaps.min()) if self._casida else self.conv_tol
        values, z = _eigh(self, apply, diagonal, x0, tol)
        if not np.all(np.isfinite(values) & (values > 0)):
            raise RuntimeError('nonpositive Skala excitation, check the reference stability')
        if self._casida:
            energies = np.sqrt(values)
            scale = np.sqrt(gaps/energies[:, None])
            plus, minus = z*scale, z/scale
            x, y = .5*(plus+minus), .5*(plus-minus)
            r1 = 2*tda(plus)-gaps*plus-energies[:, None]*minus
            r2 = gaps*minus-energies[:, None]*plus
            self.residuals = np.sqrt(.5*((r1*r1+r2*r2).sum(axis=1)))
        else:
            energies, x, y = values, z, np.zeros_like(z)
            self.residuals = np.linalg.norm(tda(x)-energies[:, None]*x, axis=1)
        self.converged = self.residuals <= self.conv_tol
        metric = x @ x.T-y @ y.T
        if not self.converged.all() or not np.allclose(metric, np.eye(n), rtol=0, atol=1.e-7):
            raise RuntimeError(f'inaccurate Skala eigenpairs, residuals {self.residuals}')
        self.e = energies
        zero = 0 if restricted else (0, 0)
        self.xy = [(_amplitudes(occ, a), _amplitudes(occ, b) if self._casida else zero)
                   for a, b in zip(x, y)]
        if self.chkfile:
            lib.chkfile.save(self.chkfile, 'tddft/e', self.e)
            lib.chkfile.save(self.chkfile, 'tddft/xy', self.xy)
        from .skala_tda_grad import _States
        self._excited_states = _States(self)
        self._finalize()
        return self.e, self.xy

    def Gradients(self, *, tol=1.e-7, max_cycle=80, min_gap=1.e-5):
        """TDA or Casida derivatives at the solved electronic state."""
        from .skala_tda_grad import Gradients
        return Gradients(self, tol=tol, max_cycle=max_cycle, min_gap=min_gap)

    def relaxed_dipole(self, state=1, *, return_info=False, **kwargs):
        """Permanent dipole in a.u., including ground-state orbital response."""
        return self.Gradients(**kwargs).relaxed_dipole(state, return_info=return_info)

    def state_density(self, state=1, **kwargs):
        """Spin-resolved relaxed AO density and its components for a one-based root."""
        return self.Gradients(**kwargs).state_density(state)

    def state_overlap(self, other):
        """Signed overlaps of stored TDA states, with arbitrary orbital phases."""
        from .skala_tda_grad import state_overlap
        return state_overlap(self, other)

    def state_similarity(self, other, *, return_metric=False):
        """Signed normalized (X,Y) similarity and optional raw X-X minus Y-Y metric."""
        from .skala_tda_grad import state_similarity
        return state_similarity(self, other, return_metric=return_metric)

    def follow_state(self, other, state=1, *, min_overlap=.8, min_margin=.1, min_gap=1.e-5,
                     return_info=False):
        """Match by absolute TDA overlap or bounded Casida similarity."""
        from .skala_tda_grad import follow_state
        return follow_state(self, other, state, min_overlap, min_margin, min_gap, return_info)

    def get_ab(self, *args, **kwargs):
        raise NotImplementedError('use the matrix-free Skala gen_vind operation')

    def to_gpu(self, *args, **kwargs):
        raise NotImplementedError('choose a CUDA checkpoint when constructing the mean field')


class RTDA(_Excitations, rks.TDA):
    pass


class UTDA(_Excitations, uks.TDA):
    pass


class RCasida(_Excitations, rks.CasidaTDDFT):
    _casida = True


class UCasida(_Excitations, uks.CasidaTDDFT):
    _casida = True
