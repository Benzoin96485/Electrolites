"""Analytic equilibrium response of mixed-source NLE. See docs/M3_NLE_SOURCE.md."""
from . import isodensity_hessian as iso
from ._equilibrium_hessian import EquilibriumHessian
from ._isodensity_models import fixed
from ._static_medium_surface import compatible_static

__all__ = ['Hessian', 'analyze', 'fixed_derivatives', 'kernel', 'vibrational']


def _check_source(solvent):
    if getattr(solvent, 'nle_source', None) != 'mixed' or solvent.method != 'NLE':
        raise NotImplementedError("this driver requires NLE with nle_source='mixed'")


def fixed_derivatives(dm, *, solvent, load=None, max_memory=4000.):
    """Model-only derivatives in nuclear and AO coordinates as in isodensity_hessian."""
    _check_source(solvent)
    return fixed(dm, solvent, load, max_memory, static=not solvent.follows_density)


def _require(mf):
    solvent, load = iso._models(mf)
    _check_source(solvent)
    if solvent.follows_density:
        iso._require(mf)
    else:
        compatible_static(solvent, load)
        iso._electronic_require(mf)


def analyze(mf, *, method='response', step=.001, order=2, strict_surface=True,
            response_tol=1.e-9, max_cycle=80, level_shift=0.):
    """Relaxed total Hessian and solute dipole derivatives, both on the host.

    The default is analytic. For independent checks method='gradient'
    uses reoptimized central gradient differences of order 2 or 4.
    Units, axes and options are the same as isodensity_hessian.analyze.
    """
    return iso._analyze(mf, _require, fixed_derivatives, 'NLE', method, step, order,
                        strict_surface, response_tol, max_cycle, level_shift)


def kernel(mf, **kwargs):
    """Relaxed nuclear Hessian in (atom,atom,xyz,xyz) order, Eh/bohr²."""
    return analyze(mf, **kwargs)['hessian']


def vibrational(mf, *, mass=None, cutoff=0., **kwargs):
    """Projected harmonic frequencies and relaxed solute IR intensities."""
    from .vibrations import ir_modes
    result = analyze(mf, **kwargs)
    result['modes'] = ir_modes(mf.mol, result['hessian'], result['dipole_derivative'],
                               mass=mass, cutoff=cutoff)
    return result


class Hessian(EquilibriumHessian):
    """Equilibrium NLE Hessian, with a NumPy result on both backends."""
    require = staticmethod(_require)
    analyze = staticmethod(analyze)
