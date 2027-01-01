"""Equilibrium response to material parameters in nonlocal electrostatics.

See docs/M3_MOIST_NLE.md for the source convention and unit conversions.
"""
from numbers import Real

import numpy as np

__all__ = ['parameter_derivatives']


def _settings(method, eps, eps_inf, refractive_index, correlation_length):
    if method != 'NLE':
        if any(x is not None for x in (eps_inf, refractive_index, correlation_length)):
            raise ValueError('eps_inf, refractive_index and correlation_length apply only to NLE')
        return None, None, None
    for name, value in (('eps_inf', eps_inf), ('refractive_index', refractive_index),
                        ('correlation_length', correlation_length)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f'{name} must be a finite real number')
    if correlation_length is None or correlation_length <= 0.:
        raise ValueError('NLE needs a positive correlation_length in bohr')
    if refractive_index is not None and refractive_index < 1.:
        raise ValueError('NLE needs refractive_index >= 1')
    if eps_inf is None:
        if refractive_index is None:
            raise ValueError('NLE needs eps_inf or refractive_index')
        refractive_index = float(refractive_index)
        eps_inf = refractive_index*refractive_index
    else:
        refractive_index = None
    if not 1. <= eps_inf <= eps:
        raise ValueError('NLE needs 1 <= eps_inf <= eps')
    return float(eps_inf), refractive_index, float(correlation_length)


def _derivatives(solvent, v, vn):
    from .moist import _screening_derivative, TWO_PI
    model = solvent.model
    q, y = model.charges(v, vn), model.solve(.5*v, 1)
    u = model.s @ q
    if model.normal:
        # The mixed source uses the solute derivative only in Y-S.
        h = model.area*vn
        b = model.w @ u+TWO_PI*u
        psi = v+model.solve_w(b)
        trace = h+model.solve_s(b)
        layer = model.y @ trace+model.w @ v-TWO_PI*v-model.s @ h
    else:
        trace = model._z(v)+TWO_PI*q+model.w.T @ q
        psi = model.solve_w(model.s @ trace)
        layer = model.y @ trace
    # R = O (v + u - c psi) + (d - c) layer, c=1/eps and d=1/eps_inf.
    chi = v+u-model.c*psi
    dk = _screening_derivative(solvent._xp, solvent.surface, (-model.g*y, trace),
                               (y, chi), model.kappa, matrix_free=solvent.storage == 'matrix_free')
    optical = float(y @ layer)
    static = float(y @ (model.outer @ psi))+optical
    product = model.kappa*dk
    out = dict(eps=(-static/solvent.eps+.5*product)/solvent.eps,
               eps_inf=(optical/solvent.eps_inf-.5*product)/solvent.eps_inf,
               correlation_length=-product/solvent.correlation_length)
    if solvent.refractive_index is not None:
        out['refractive_index'] = 2.*solvent.refractive_index*out['eps_inf']
    return out


def parameter_derivatives(mf):
    """Return derivatives of the converged NLE SCF energy at fixed nuclei.

    eps, eps_inf and correlation_length refer to the static and optical
    permittivity and to the correlation length in bohr. If refractive_index
    set the optical permittivity, its derivative includes eps_inf = n**2.
    The solute permittivity stays at one for quantum densities. Energies
    are in hartree and the settings of the original calculation are retained.
    """
    solvent = getattr(mf, 'with_solvent', None)
    if (getattr(solvent, 'method', None) != 'NLE' or not hasattr(solvent, 'settings')
            or not getattr(mf, 'converged', False) or getattr(solvent, 'frozen', False)
            or not solvent.equilibrium_solvation):
        raise ValueError('parameter derivatives require a converged equilibrium NLE reference')
    medium = type(solvent)(mf.mol, **solvent.settings())
    dm = mf.make_rdm1()
    medium._follow(dm)
    return _derivatives(medium, *medium._solute(dm))
