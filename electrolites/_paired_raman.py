"""Charge response on the real doubly occupied orbital manifold."""
from copy import copy

import numpy as np

from ._paired_mgga import _chain


def _pullback(rho, derivatives, order, xp):
    """Differentiate E(n, g, tau_W(n,g)) with the last argument constrained.

    Here g is grad n and tau_W = g.g/(8 n). Leave the fifth input slot
    in the returned arrays for the host and device meta-GGA integrators.
    """
    energy, v = derivatives[:2]
    first, second, inv = _chain(rho, xp)
    potential = xp.zeros_like(v)
    potential[:4] = v[:4]+first*v[4]
    out = [energy, potential, None, None]
    if order < 2:
        return out

    # J_ai = d y_a / d x_i for y = (n, g, tau_W) and x = (n, g, tau).
    # T_ij = d² tau_W / dx_i dx_j. Other y components are linear.
    j = xp.broadcast_to(xp.eye(5)[:, :, None], (5, 5, len(inv))).copy()
    j[4, :4] = first
    j[4, 4] = 0.
    t = xp.zeros_like(j)
    t[:4, :4] = second
    fj = xp.einsum('abg,bjg->ajg', derivatives[2], j)
    out[2] = xp.einsum('ajg,aig->ijg', fj, j)+v[4]*t
    if order == 3:
        k = derivatives[3]
        k = xp.where(xp.isfinite(k) | (rho[0] > 1.e-12), k, 0.)
        k = xp.einsum('abcg,ckg->abkg', k, j)
        k = xp.einsum('abkg,bjg->ajkg', k, j)
        k = xp.einsum('ajkg,aig->ijkg', k, j)
        u = xp.einsum('ijg,kg->ijkg', t, fj[4])
        k += u+u.transpose(2, 0, 1, 3)+u.transpose(1, 2, 0, 3)
        # d³ tau_W = -(dn ⊗ T + two permutations)/n.
        u = -t*inv*v[4]
        k[0] += u
        k[:, 0] += u
        k[:, :, 0] += u
        out[3] = k
    return out


def _charge_kernel(ni, xp):
    """Bind a private integrator for static, real, spin-symmetric fields."""
    base = ni.eval_xc_eff

    def evaluate(xc_code, rho, deriv=1, *, spin=None, xctype=None, **kwargs):
        d = xp.asarray(rho)
        paired = d.ndim == 3
        if paired:
            # The singlet spatial routines pass identical half densities.
            d = d.sum(axis=0)
        if d.ndim != 2 or d.shape[0] not in (5, 6) or deriv not in (1, 2, 3):
            raise NotImplementedError('expected meta-GGA charge derivatives through third order')
        d = d[[0, 1, 2, 3, -1]]
        # Keep inverse powers finite at vacuum and padding points,
        # far below the XC density threshold.
        d[0] = xp.where(d[0] > np.finfo(float).tiny**.25, d[0], 0.)
        inv = 1./xp.where(d[0] > 0., d[0], xp.inf)
        d[4] = .125*(d[1:4]**2).sum(axis=0)*inv
        raw = base(xc_code, d, deriv=deriv, spin=0, xctype=xctype, **kwargs)
        result = _pullback(d, raw, deriv, xp)
        if paired:
            # Lift the charge derivative to both spin labels. No triplet
            # or time-odd perturbation may use this private integrator.
            for order in range(1, deriv+1):
                val = result[order].reshape((1, 5)*order+(len(inv),))
                result[order] = xp.broadcast_to(val, (2, 5)*order+(len(inv),))
        return result

    private = copy(ni)
    private.eval_xc_eff = evaluate
    return private


def prepare(obj, xp):
    """Match both field orders to the reduced energy on a private Raman driver."""
    from . import _equilibrium_hessian as eq
    from ._vcd import _pair_virtuals
    from ._paired_tau import check_uks

    if obj.mo_occ.ndim != 1:
        check_uks(obj)
        return
    obj._numint = _charge_kernel(obj._numint, xp)
    bare = eq.bare(obj)
    pcm = (obj, None) if getattr(obj, 'with_solvent', None) is not None else None
    _pair_virtuals(bare, 'MGGA', xp, pcm, align_occupied=True)
    obj.mo_coeff, obj.mo_energy = bare.mo_coeff, bare.mo_energy
