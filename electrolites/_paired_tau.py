"""Boundary check for response on paired two-electron meta-GGA orbitals."""
import numpy as np

from . import _td_grid
from ._population import array_module


def virtual_jump(mf):
    """Estimate the one-sided difference of the XC potential across tau_W.

    A common real occupied orbital enforces tau = |grad n|^2 / (8 n).
    The occupied orbital can be stationary on this constraint even if
    the virtual Fock block used by the pair equation jumps.
    """
    if (not hasattr(mf, 'xc') or tuple(mf.mol.nelec) != (1, 1)
            or mf._numint._xc_type(mf.xc) != 'MGGA'):
        return 0.
    xp = array_module(mf.mo_coeff)
    dm = xp.asarray(mf.make_rdm1())
    spin = int(dm.ndim == 3)
    if spin:
        # Broken symmetry can give a different occupied orbital on each side.
        s = mf.get_ovlp()
        if float(xp.trace(dm[0] @ s @ dm[1] @ s)) < 1.-1.e-10:
            return 0.
    else:
        dm = dm[None]
    delta = xp.zeros_like(dm)
    for coords, w, _, _ in _td_grid._blocks(mf, xp, 2048, False):
        a = _td_grid._ao(mf, coords, 1, xp)
        rho = xp.stack([_td_grid._density(a, d, 'MGGA', xp) for d in dm])
        n = rho[:, 0]
        tau = (rho[:, 1:4]**2).sum(axis=1)/(8*xp.where(n > 1.e-14, n, 1.))
        tau = xp.where(n > 1.e-14, tau, rho[:, 4])
        # Extrapolate the potential separately on each side. The constant
        # and linear terms of a smooth potential cancel in this difference.
        u = xp.zeros_like(rho)
        for t, scale in ((1, 2), (-1, -2), (2, -1), (-2, 1)):
            rho[:, 4] = tau*(1+t*1.e-7)
            raw = rho if spin else rho[0]
            v = mf._numint.eval_xc_eff(mf.xc, raw, deriv=1, xctype='MGGA', spin=spin)[1]
            u += scale*v.reshape(rho.shape)
        for j in range(len(dm)):
            delta[j] += _td_grid._matrix(a, w*u[j], xp)
    return float(xp.max(abs(delta)))


def check(mf):
    jump = virtual_jump(mf)
    if not np.isfinite(jump) or jump > 1.e-8:
        raise NotImplementedError('paired meta-GGA MP2 response needs a continuous virtual '
                                  f'potential at tau_W (AO jump {jump:.2e} Eh)')


def check_uks(mf):
    """Flag a paired UKS state whose XC partial derivative is not unique."""
    if mf.mo_occ.ndim == 2 and tuple(mf.mol.nelec) == (1, 1):
        jump = virtual_jump(mf)
        if not np.isfinite(jump) or jump > 1.e-8:
            raise NotImplementedError('use RKS for paired two-electron meta-GGA response '
                                      f'with a discontinuous potential at tau_W ({jump:.2e} Eh)')
