"""SLIC nonlinear solve and analytic material-parameter derivatives.

See docs/M3_MOIST_SLIC.md for the charge and field conventions.
"""
from numbers import Integral, Real

import numpy as np

__all__ = ['parameter_derivatives']


def _settings(method, tolerance, maximum):
    if method != 'SLIC':
        if tolerance is not None or maximum is not None:
            raise ValueError('newton_tol and newton_maxiter apply only to SLIC')
        return None, None
    tolerance = 1.e-10 if tolerance is None else tolerance
    maximum = 50 if maximum is None else maximum
    if not isinstance(tolerance, Real) or not 0. < tolerance < 1.:
        raise ValueError('newton_tol must be strictly between zero and one')
    if isinstance(maximum, bool) or not isinstance(maximum, Integral) or maximum < 1:
        raise ValueError('newton_maxiter must be a positive integer')
    return float(tolerance), int(maximum)


def _solve(model, vn):
    """Newton in integrated charges with the native charge-density residual."""
    xp, area, info = model.xp, model.area, model.newton_info
    norm = xp.linalg.norm
    q = xp.zeros_like(vn) if model.q is None else model.q
    info['solves'] += 1
    info.update(converged=False, last_iterations=0, backtracks=0, relative_residual=np.inf)
    # The residual at zero divided by each element's area is -f vn.
    scale = model.f*float(norm(vn))
    if not np.isfinite(scale):
        raise FloatingPointError('SLIC residual at zero is not finite')
    if scale == 0.:
        model.q = xp.zeros_like(vn)
        info.update(converged=True, relative_residual=0.)
        return model.q

    state = model._state(q, vn)
    size = float(norm(state[-1]/area))
    while True:
        ratio = size/scale
        info['relative_residual'] = ratio
        if not np.isfinite(ratio):
            raise FloatingPointError('SLIC relative residual is not finite')
        if ratio <= model.newton_tol:
            info['converged'] = True
            model.q = q
            return q
        if info['last_iterations'] >= model.newton_maxiter:
            raise RuntimeError(f'SLIC Newton did not converge in {model.newton_maxiter} steps, '
                               f'relative residual {ratio:.6g}')
        *_, jac, residual = model._linear(q, vn, state)
        step = model._factor(jac)(-residual)
        info['iterations'] += 1
        info['last_iterations'] += 1
        # Armijo sufficient decrease in the squared norm of the residual.
        length = 1.
        while length >= 2.**-20:
            trial = q+length*step
            trial_state = model._state(trial, vn)
            trial_size = float(norm(trial_state[-1]/area))
            if trial_size <= np.sqrt(1.-2.e-4*length)*size:
                q, size, state = trial, trial_size, trial_state
                break
            length *= .5
            info['backtracks'] += 1
        else:
            raise RuntimeError(f'SLIC Newton stalled at relative residual {ratio:.6g}, '
                               'check the cavity and the local solution branch')


def parameter_derivatives(mf):
    """Return SLIC derivatives of the converged SCF energy at fixed geometry.

    The dictionary contains eps, alpha, beta, gamma and phi_static. It
    also contains mu when supplied explicitly. Otherwise the alpha and
    gamma derivatives include the variation of mu = alpha*tanh(gamma).
    All quantities use atomic units. The same derivatives apply to the
    electronic solution-minus-vacuum difference with a fixed vacuum model.
    A fresh cavity and adjoint leave the input SCF state unchanged.
    """
    solvent = getattr(mf, 'with_solvent', None)
    if (getattr(solvent, 'method', None) != 'SLIC' or not hasattr(solvent, 'settings')
            or not getattr(mf, 'converged', False) or getattr(solvent, 'frozen', False)
            or not solvent.equilibrium_solvation):
        raise ValueError('parameter derivatives require a converged equilibrium SLIC reference')
    medium = type(solvent)(mf.mol, **solvent.settings())
    dm = mf.make_rdm1()
    medium._follow(dm)
    v, vn = medium._solute(dm)
    model = medium.model
    q = model.charges(v, vn)
    field, _, _, _, jac, _ = model._linear(q, vn)
    # dG = -y^T dR at fixed q, with J^T y = v/2.
    y = model._factor(jac)(.5*v, 1)
    a, b, g, mu = model.shape
    t = model.xp.tanh(b*field-g)
    w = 4.*np.pi*model.f*y*q
    slope = a*w*(1.-t*t)
    dmu = float(w.sum())
    d = dict(eps=float(y @ (4.*np.pi*q*(a*t+mu)-model.area*field))/medium.eps**2,
             alpha=float(w @ t), beta=float(slope @ field), gamma=-float(slope.sum()),
             phi_static=float(mf.mol.charge))
    if medium._slic_mu_given:
        d['mu'] = dmu
    else:
        z = np.tanh(g)
        d['alpha'] += dmu*float(z)
        d['gamma'] += dmu*a*float(1.-z*z)
    return d
