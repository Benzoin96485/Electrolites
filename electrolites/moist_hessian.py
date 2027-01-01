"""Equilibrium Hessians on fixed-radius SvdW-DROP, CFC-DROP, iSwiG or SwiG surfaces."""
import numpy as np

from . import isodensity_hessian as iso
from ._equilibrium_hessian import EquilibriumHessian
from ._isodensity_models import fixed
from ._static_medium_surface import compatible_static

__all__ = ['Hessian', 'analyze', 'fixed_derivatives', 'kernel', 'vibrational']


def fixed_derivatives(dm, *, solvent, load=None, max_memory=4000., dense=False):
    """Joint derivatives of the medium with respect to nuclei and AO density.

    Supply a fixed-radius moist.Continuum and optionally pressure.Pressure
    on the same cavity. Pass the total AO density or its two spin blocks.
    The private models are rebuilt. Returns energy, gradient, fock, hessian,
    fock1 and an action response(dm1) on total AO density perturbations.
    By default the response acts through the surface operators. dense=True
    also constructs the explicit density_kernel in packed AO pairs.
    """
    if not isinstance(dense, (bool, np.bool_)):
        raise ValueError('dense must be boolean')
    return fixed(dm, solvent, load, max_memory, static=True, compact=not dense)


def _require(mf):
    compatible_static(*iso._models(mf))
    iso._electronic_require(mf)


def analyze(mf, *, method='response', step=.001, order=2, strict_surface=True,
            response_tol=1.e-9, max_cycle=80, level_shift=0.):
    """Total nuclear Hessian (Eh/bohr²) and solute dipole derivatives (e).

    The default is analytic. method='gradient' uses reoptimized second-
    or fourth-order central differences with step in bohr. strict_surface
    checks the active points and projection branches on that stencil.
    The arrays have axes (atom,atom,xyz,xyz) and (atom,displacement,dipole).
    """
    return iso._analyze(mf, _require, fixed_derivatives, 'MOIST', method, step, order,
                        strict_surface, response_tol, max_cycle, level_shift)


def kernel(mf, **kwargs):
    """Return only the symmetric nuclear Hessian, in Eh/bohr²."""
    return analyze(mf, **kwargs)['hessian']


def vibrational(mf, *, mass=None, cutoff=0., **kwargs):
    """Project harmonic frequencies and relaxed solute IR intensities."""
    from .vibrations import ir_modes
    result = analyze(mf, **kwargs)
    result['modes'] = ir_modes(mf.mol, result['hessian'], result['dipole_derivative'],
                               mass=mass, cutoff=cutoff)
    return result


class Hessian(EquilibriumHessian):
    """Analytic equilibrium Hessian. Both backends return NumPy arrays."""
    require = staticmethod(_require)
    analyze = staticmethod(analyze)
