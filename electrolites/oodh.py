"""Variational double hybrids on real molecular RKS and UKS orbitals.

The supplied Kohn-Sham functional includes the semilocal and exact-exchange
weights. Add the explicit same- and opposite-spin PT2 fractions exactly
once. The occupied, frozen and virtual GKS blocks are rediagonalized at
every step. See docs/M3_OODH.md.
"""

from numbers import Integral

import numpy as np
from pyscf import dft, lib

from . import _td_grid
from . import oomp2 as oo
from ._population import host

__all__ = ['OODH', 'PBE_QIDH_XC', 'pbe_qidh']

_AX = 3.**(-1./3.)
PBE_QIDH_XC = f'{_AX:.16f}*HF + {1.-_AX:.16f}*PBE, {2./3.:.16f}*PBE'


def _occupations(model, c):
    xp = model.xp
    keys = xp.arange(c[0].shape[1])
    values = xp.stack([model.weight*(keys < n) for n in model.nocc])
    return values if model.uhf else values[0]


class OODH(oo.OOMP2):
    """Stationary GKS + scaled DF-PT2 with optional denominator damping.

    Supply a converged molecular RKS or UKS object. The SCF solution gives
    the starting orbitals only. The PT2 amplitudes, orbital energies,
    exchange-correlation potential and kernel change with the orbitals.
    Use grid_response=True for a moving atom-centered quadrature.
    The active and frozen occupied spaces may rotate into one another
    during minimization. Select one of kappa, sigma or sigma2 to damp
    the scaled PT2 terms. kernel() returns the scaled PT2 contribution.
    Check converged before using e_tot or computing derivatives.
    """

    _uses_ks = True
    _label = 'OO-DH'

    def __init__(self, mf, auxbasis=None, frozen=0, *, c_os, c_ss, kappa=None,
                 sigma=None, sigma2=None, grid_response=True, block_size=4096):
        self.grid_response = grid_response
        self.block_size = block_size
        super().__init__(mf, auxbasis=auxbasis, frozen=frozen, c_os=c_os, c_ss=c_ss,
                         kappa=kappa, sigma=sigma, sigma2=sigma2)

    @classmethod
    def from_double_hybrid(cls, calculation, *, kappa=None, sigma=None, sigma2=None,
                           grid_response=True, block_size=4096):
        """Reuse the KS and DF settings of a completed dhdft.DoubleHybrid.

        The new solver optimizes a different energy with respect to the
        orbitals. It leaves the original KS orbitals and PT2 result intact.
        """
        from .dhdft import DoubleHybrid
        from .mp2_polar import _unpack
        if not isinstance(calculation, DoubleHybrid):
            raise TypeError('expected a completed DoubleHybrid')
        mf, params = _unpack(calculation, {})
        if not mf.converged:
            raise ValueError('converge the KS reference first')
        indices = params['frozen']
        blocks = indices if calculation.unrestricted else [indices]
        n = len(blocks[0])
        if any(not np.array_equal(i, np.arange(n)) for i in blocks):
            raise NotImplementedError('only equal leading frozen cores are supported')
        params['frozen'] = n
        return cls(mf, **params, kappa=kappa, sigma=sigma, sigma2=sigma2,
                   grid_response=grid_response, block_size=block_size)

    def _check(self):
        mf = self._scf
        if not hasattr(mf, 'xc') or mf.istype('ROHF') or not (
                mf.istype('RKS') or mf.istype('UKS')):
            raise TypeError('OO-DH requires a molecular RKS or UKS reference')
        if not isinstance(self.grid_response, bool):
            raise ValueError('grid_response must be boolean')
        if isinstance(self.block_size, bool) or not isinstance(
                self.block_size, Integral) or self.block_size < 1:
            raise ValueError('block_size must be a positive integer')
        super()._check()
        ni = mf._numint
        self._kind = ni._xc_type(mf.xc)
        if self._kind not in ('LDA', 'GGA', 'MGGA') or mf.do_nlc() or (
                self._kind == 'MGGA' and dft.libxc.needs_laplacian(mf.xc)):
            raise NotImplementedError('OO-DH supports LDA, GGA and tau meta-GGA without NLC')
        if getattr(mf, 'disp', None):
            raise NotImplementedError('add dispersion separately')
        if any(getattr(mf, name, None) is not None for name in ('with_x2c', 'with_dftd3')):
            raise NotImplementedError('scalar relativistic and dispersion wrappers')
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
        if omega < 0:
            raise NotImplementedError('negative range parameter')
        if getattr(mf, 'omega', None) is not None and not np.isclose(
                float(mf.omega), dft.libxc.rsh_coeff(mf.xc)[0], atol=1e-14, rtol=0):
            raise NotImplementedError('specify omega in the XC expression')
        if omega and self.xp is not np:
            from .xc_omega import check_device
            check_device(ni, mf.xc, int(self.uhf))
        self._exchange = [(float(hyb), 0.)] if hyb else []
        if omega and alpha != hyb:
            self._exchange.append((float(alpha-hyb), float(omega)))
        self._exchange = tuple(self._exchange)

    def _state(self):
        mf, grids = self._scf, self._scf.grids
        return (super()._state(), mf.xc, getattr(mf, 'omega', None), id(mf._numint),
                getattr(mf, 'nlc', None), getattr(mf, 'disp', None),
                repr(getattr(getattr(mf, 'with_df', None), 'auxbasis', None)),
                id(grids), id(grids.coords), id(grids.weights), grids.level,
                repr(grids.atom_grid), id(grids.prune), self.grid_response, self.block_size)

    def _mean_field(self, occ):
        xp, mf = self.xp, self._scf
        d = xp.stack([x @ x.T for x in occ]) if self.uhf else 2.*occ[0] @ occ[0].T
        v = mf.get_veff(mf.mol, d)
        # The Hartree and exchange terms are quadratic. The remaining
        # semilocal energy is generally different from half Tr(V_xc D).
        correction = float(v.ecoul)+float(v.exc)-.5*float(xp.sum(d*v))
        return xp.asarray(v) if self.uhf else xp.asarray(v)[None], correction

    def _potential_response(self, c, p):
        """Kernel of the *current* determinant contracted with the PT2 density."""
        xp, mf = self.xp, self._scf
        mo = xp.stack(c) if self.uhf else c[0]
        occ = _occupations(self, c)
        apply = mf.gen_response(mo, occ, hermi=1)
        left = [self.weight*x @ y for x, y in zip(c, p)]
        if xp is not np and getattr(mf, 'with_df', None):
            # A full-rank PT2 density may contain eigenvalues below the
            # default device exchange screening cutoff.
            if self.uhf:
                from .dfmp2_grad import _factored_dm
                return apply(_factored_dm(left, c, 0))[:, 0]
            from gpu4pyscf.df.df_jk import _make_factorized_dm
            return apply(_make_factorized_dm(left[0], c[0], symmetrize=0))[None]
        dp = xp.stack([x @ y.T for x, y in zip(left, c)])
        return apply(dp) if self.uhf else apply(dp[0])[None]

    def _jk_grad(self, g, dm):
        """Per-AO nuclear derivative of J/K, with the fitted metric response."""
        vj, vk = g.get_jk(self.mol, dm)
        with_aux = getattr(vj, 'aux', None) is not None
        if with_aux:
            aux = vj.aux.sum(axis=(0, 1))
        val = np.broadcast_to(vj.sum(axis=0), vk.shape).copy() if self.uhf else np.array(vj)
        for factor, omega in self._exchange:
            k = g.get_k(self.mol, dm, omega=omega) if omega else vk
            val -= (factor/self.weight)*np.asarray(k)
            if with_aux:
                aux -= factor*(np.trace(k.aux, axis1=0, axis2=1) if self.uhf
                               else .5*k.aux.sum(axis=(0, 1)))
        return lib.tag_array(val, aux=aux) if with_aux else val

    def _reference_gradient(self, g, d, p, lag):
        if self.xp is np:
            base = oo._reference_gradient_cpu(self, g, d, p, lag, potential=self._jk_grad)
        else:
            base = oo._reference_gradient_gpu(self, g, d, p, lag, exchange=self._exchange)
        ground, diff = (d, p) if self.uhf else (2*d[0], 2*p[0])
        atom, grid = _td_grid.gradient(self._scf, self._kind, ground, diff, None,
                                      self.xp, self.block_size, self.grid_response, True)
        result = base+host(atom+grid)
        if not np.isfinite(result).all():
            raise RuntimeError('nonfinite OO-DH gradient')
        return result


def pbe_qidh(mol, *, gpu=False, auxbasis=None, jkfit=None, frozen=0, dm0=None,
             grid_level=3, unrestricted=None):
    """Prepare the exact QIDH fractions and return an unoptimized OODH solver.

    The initial KS determinant is converged here. Call kernel() to optimize
    the full energy. For a closed shell set unrestricted=True to start from
    an unrestricted density.
    """
    if unrestricted is None:
        unrestricted = bool(mol.spin)
    if not isinstance(unrestricted, bool):
        raise ValueError('unrestricted must be boolean')
    if mol.spin and not unrestricted:
        raise ValueError('an open shell requires unrestricted=True')
    mf = (dft.UKS if unrestricted else dft.RKS)(mol, xc=PBE_QIDH_XC)
    if jkfit is not None:
        mf = mf.density_fit(auxbasis=jkfit)
    if gpu:
        mf = mf.to_gpu()
    mf.grids.level = grid_level
    mf.small_rho_cutoff = 0.
    mf.run(dm0, conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('initial KS orbitals did not converge')
    return OODH(mf, auxbasis=auxbasis, frozen=frozen, c_os=1./3, c_ss=1./3)
