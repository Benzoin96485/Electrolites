"""LPB screening inputs and equilibrium material derivatives in atomic units.

See docs/M3_MOIST_LPB.md for the operator convention and zero salt limit.
"""
from numbers import Real

import numpy as np

__all__ = ['parameter_derivatives']


def _settings(method, eps, kappa, ionic_strength, temperature):
    if method != 'LPB':
        if any(x is not None for x in (kappa, ionic_strength, temperature)):
            raise ValueError('kappa, ionic_strength and temperature apply only to LPB')
        return None, None, None
    for key, x in (('kappa', kappa), ('ionic_strength', ionic_strength),
                   ('temperature', temperature)):
        if x is None:
            continue
        if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x):
            raise ValueError(f'{key} must be a finite real number')
        if key == 'temperature' and x <= 0.:
            raise ValueError('temperature must be positive')
        if x < 0.:
            raise ValueError(f'{key} must be non-negative')
    if kappa is not None:
        # The native explicit inverse length overrides all salt settings.
        return float(kappa), None, None
    if ionic_strength is None:
        raise ValueError('LPB needs kappa (1/bohr) or ionic_strength (mol/L)')
    from .moist import debye_kappa
    strength = float(ionic_strength)
    temperature = 298.15 if temperature is None else float(temperature)
    return debye_kappa(eps, strength, temperature), strength, temperature


def parameter_derivatives(mf):
    """Differentiate a converged LPB SCF energy at fixed geometry.

    kappa is the response to the inverse Debye length in bohr^-1. eps
    holds the other supplied variables fixed. With salt input it includes
    the change in kappa, and eps_fixed_kappa gives the partial derivative.
    Salt input also returns ionic_strength (mol/L), temperature (K) and
    sqrt_ionic_strength. At zero salt the concentration derivative is None.
    The kappa and square-root derivatives are right derivatives there.

    Energies are in hartree. These are electronic derivatives with fixed
    radii and other model parameters. No temperature dependence of the
    dielectric constant or thermochemical corrections is implied.
    """
    solvent = getattr(mf, 'with_solvent', None)
    if (getattr(solvent, 'method', None) != 'LPB' or not hasattr(solvent, 'settings')
            or not getattr(mf, 'converged', False) or getattr(solvent, 'frozen', False)
            or not solvent.equilibrium_solvation or hasattr(solvent, '_ri_state')):
        raise ValueError('parameter derivatives require a converged equilibrium LPB reference')
    from .moist import _screening_derivative, debye_kappa
    medium = type(solvent)(mf.mol, **solvent.settings())
    dm = mf.make_rdm1()
    medium._follow(dm)
    v, _ = medium._solute(dm)
    model = medium.model
    weights = model.adjoint(v)
    single, = weights['Y']
    double, = weights['Wk']
    dk = _screening_derivative(medium._xp, medium.surface, single, double, medium.kappa,
                               matrix_free=medium.storage == 'matrix_free')
    # The prefactor of the Yukawa single layer is 1/eps.
    left, trace = single
    de = -float(left @ (model.y @ trace))/medium.eps
    out = dict(kappa=dk, eps=de)
    strength = medium.ionic_strength
    if strength is not None:
        product = medium.kappa*dk
        out.update(eps_fixed_kappa=de, eps=de-.5*product/medium.eps,
                   temperature=-.5*product/medium.temperature,
                   ionic_strength=.5*product/strength if strength else None,
                   sqrt_ionic_strength=dk*debye_kappa(medium.eps, 1., medium.temperature))
    return out
