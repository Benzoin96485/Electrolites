"""Joint nuclear and density response of a projected electron density contour."""

from . import _isodensity_surface as contour


def surface_derivatives(surface, *, max_memory=4000., **weights):
    """Differentiate a linear functional of surface quantities twice.

    Give a surface from isodensity.build and fixed energy derivatives
    as in drop.Surface.pullback. Coordinates in bohr and the total AO
    density matrix are independent. For a nonlinear functional, also
    differentiate its weights using the returned surface Jacobian.

    The gradient and Hessian are indexed by (atom,xyz) and (atom,atom,
    xyz,xyz), fock1 by (atom,xyz,AO,AO). response(dm1) applies the density
    kernel to a total AO density perturbation, optionally batched. The
    Jacobian's last index is nuclear coordinates followed by the lower
    triangle of the density, with off-diagonal entries counted twice.
    """
    coefficients = contour.weights(surface, weights)
    s = contour.SurfaceResponse(surface, coefficients, max_memory)
    out = s.z.results(s.hessian, s.gradient)
    return dict(out, **s.info(), jacobian=s.jacobian)


def volume_derivatives(surface, *, max_memory=4000.):
    """Volume (bohr³) and derivatives, including the moving nuclear centroid."""
    coefficients = contour.weights(surface, surface.volume_terms())
    s = contour.SurfaceResponse(surface, coefficients, max_memory)
    first, second = s.volume()
    out = s.z.results(s.hessian+second, s.gradient+first)
    return dict(out, **s.info(), volume=surface.volume())


def fixed_derivatives(dm, *, solvent=None, load=None, max_memory=4000.):
    """Analytic derivatives of isodensity model energies at fixed AO density.

    Supply an isodensity moist.Continuum or pressure.Pressure or both,
    and a total AO density or two spin blocks. Private models are rebuilt.
    The result includes energy, gradient, fock, hessian, fock1 and the
    response to a total density perturbation as in surface_derivatives.
    """
    from . import _isodensity_models
    return _isodensity_models.fixed(dm, solvent, load, max_memory)
