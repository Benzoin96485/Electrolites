"""Joint nuclear and density response of a projected electron density contour."""

from contextlib import contextmanager
from copy import copy
import warnings

import numpy as np
from pyscf import lib
from scipy.optimize import linear_sum_assignment

from . import _equilibrium_hessian as scf
from . import _isodensity_surface as contour
from ._population import array_module, host

__all__ = ['Hessian', 'analyze', 'kernel', 'vibrational', 'surface_derivatives',
           'volume_derivatives', 'fixed_derivatives']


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


def _models(mf):
    return getattr(mf, 'with_solvent', None), getattr(mf, 'with_pressure', None)


def _require(mf):
    from ._isodensity_models import compatible
    if all(x is None for x in _models(mf)):
        raise NotImplementedError('attach an isodensity continuum or pressure model')
    compatible(*_models(mf))
    _electronic_require(mf)


def _electronic_require(mf):
    if any(cls.__name__ in ('ROHF', 'ROKS') for cls in type(mf).__mro__):
        raise NotImplementedError('continuum response requires RHF, RKS, UHF or UKS')
    if (mf.do_disp() or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'mm_mol', None) is not None
            or 'get_hcore' in vars(mf) or hasattr(mf, 'field_components')):
        raise NotImplementedError('use an unperturbed core without dispersion, X2C or MM')
    if hasattr(mf, 'xc') and (mf.do_nlc() or mf.small_rho_cutoff > 1.e-20):
        raise NotImplementedError('continuum response excludes NLC and requires small_rho_cutoff=0')


def _surface(mf):
    solvent, load = _models(mf)
    return solvent._host if solvent is not None else load.surface


def _reference(source, require):
    """Private models at this exact density. Check that energy and Fock agree."""
    require(source)
    s, p = _models(source)
    if (not source.converged or any(x.mol is not source.mol for x in (s, p) if x is not None)
            or (s is not None and s.model is None) or (p is not None and p.surface is None)):
        raise ValueError('converge the continuum SCF before computing its response')
    c, eps = scf.orbitals(source)
    mf = source.copy()
    mf.scf_summary = dict(source.scf_summary)
    if s is not None:
        mf.with_solvent = type(s)(mf.mol, **s.settings())
    if p is not None:
        mf.with_pressure = copy(p).reset()
    energy = float(mf.energy_tot())
    if (not np.isfinite([energy, float(source.e_tot)]).all()
            or abs(energy-float(source.e_tot)) > max(1.e-10, min(1.e-7, 10.*mf.conv_tol))
            or not np.array_equal(_surface(source)['atom_coords'], mf.mol.atom_coords())):
        raise ValueError('stale continuum geometry or settings, reconverge the SCF')
    scf.canonical(mf, c, eps)
    return mf


def _change(left, right, *, region=None):
    """Check all projections, including competitors outside the area cutoff."""
    if not hasattr(left, '_state'):
        if (not np.array_equal(left['gslice_by_atom'], right['gslice_by_atom'])
                or not np.allclose(left['norm_vec'], right['norm_vec'], rtol=0., atol=1.e-12)):
            return 'active sphere points'
        return None
    a, b = left._state, right._state
    x, y = a['branches'], b['branches']
    if not np.array_equal(a['closed_anchors'], b['closed_anchors']):
        return 'closed MOIST2 gate'
    if not np.array_equal(x['anchor'], y['anchor']):
        return 'anchor or stationary branch count'
    # Match by position relative to the moving anchor. Exchange of two
    # roots in the ordering by distance need not imply a change of surface.
    r, s = x['r']-x['a'], y['r']-y['a']
    order = np.arange(len(r))
    for ids, _, _ in a['shares']:
        if ids.shape[1] > 1:
            for group in ids:
                dist = np.linalg.norm(r[group, None]-s[None, group], axis=2)
                order[group] = group[linear_sum_assignment(dist)[1]]
    if not np.array_equal(a['kept'], b['kept'][order]):
        return 'active surface points'
    if np.max(np.linalg.norm(r-s[order], axis=1)) > .1:
        return 'stationary point moved over 0.1 bohr'
    if region is not None:
        # Optional piecewise functions on active points, e.g. pressure
        # windows. Compare their regions after matching all projections.
        i = (np.cumsum(b['kept'])-1)[order[a['kept']]]
        if not np.array_equal(region[0], region[1][i]):
            return 'GOSTSHYP pressure switch'


def _stencil(mf, step, order, strict_surface, result):
    n = mf.mol.natm
    center = _surface(mf)
    changes = []
    result['minimum_overlap'] = 1.

    def value(mol, index, multiplier):
        other = scf.displace(mf, mol)
        result['minimum_overlap'] = min(result['minimum_overlap'], scf._overlap(mf, other))
        grad = scf._gradient(other)
        change = _change(center, _surface(other))
        if change:
            changes.append((index, multiplier, change))
            if strict_surface:
                raise ValueError(f'surface changed at coordinate {index}, step {multiplier:+d}'
                                 f' ({change}), reduce the step or inspect the projection')
        return np.r_[grad.ravel(), scf._dipole(other)]

    data = scf._differentiate(mf.mol, value, step, order)
    if changes:
        warnings.warn('continuum surface changed on the stencil, derivatives may be nonlocal',
                      RuntimeWarning, stacklevel=3)
    result.update(surface_changes=tuple(changes), stencil_evaluations=order*3*n)
    return data[:, :3*n], data[:, 3*n:].reshape(n, 3, 3)


@contextmanager
def _response_model(mf, fixed):
    """Keep the central orbitals and add one medium kernel per Krylov step."""
    bare, reaction = scf.bare(mf), fixed['response']
    xp = array_module(bare.mo_coeff)
    if xp is not np and 'density_kernel' in fixed:
        # Transfer the dense kernel once, then release the device copy at
        # the end of this solve. The returned public action stays portable.
        z = contour.Coordinates(mf.mol)
        reaction = z.action(xp.asarray(fixed['density_kernel']))
    vacuum = bare.gen_response
    spin = getattr(bare.mo_occ, 'ndim', 2) == 2

    def gen_response(*args, **kwargs):
        vind = vacuum(*args, **kwargs)

        def apply(dm1):
            total = dm1[0]+dm1[1] if spin else dm1
            return vind(dm1)+reaction(total)
        return apply

    with lib.temporary_env(bare, gen_response=gen_response):
        yield bare, reaction


def _analytic(mf, response_tol, max_cycle, level_shift, result, derivatives, label):
    from ._draco_response import coupled
    solvent, load = _models(mf)
    dm = mf.make_rdm1()
    fixed = derivatives(dm, solvent=solvent, load=load, max_memory=mf.max_memory)
    check = sum(host(x.grad(dm)) for x in (solvent, load) if x is not None)
    delta = abs(check-fixed['gradient']).max()
    if not np.isfinite(delta) or delta > 1.e-7:
        raise RuntimeError(f'inconsistent {label} gradient ({delta:g} Eh/bohr)')
    with _response_model(mf, fixed) as (bare, reaction):
        h, apt, residual = coupled(bare, fixed, response_tol, max_cycle, level_shift,
                                   reaction=reaction, label=label)
    n = 3*mf.mol.natm
    h += fixed['hessian']
    result.update(fixed=fixed, gradient_check=float(delta), response_residual=residual,
                  stencil_evaluations=0)
    return h.transpose(0, 2, 1, 3).reshape(n, n), apt


def analyze(mf, *, method='response', step=.001, order=2, strict_surface=True,
            response_tol=1.e-9, max_cycle=80, level_shift=0.):
    """Relaxed equilibrium Hessian (Eh/bohr²) and solute dipole derivatives (e).

    method='response' is analytic. method='gradient' uses reoptimized
    gradient and dipole stencils of order 2 or 4, with step in bohr.
    strict_surface rejects detected branch changes on these stencils.

    Hessian axes are (atom, atom, xyz, xyz). Dipole derivative axes are
    (atom, displacement, dipole component). Geometry, orbital response
    diagnostics and both derivatives are returned on the host.
    """
    return _analyze(mf, _require, fixed_derivatives, 'isodensity', method, step, order,
                    strict_surface, response_tol, max_cycle, level_shift)


def _analyze(mf, require, derivatives, label, method, step, order, strict_surface,
             response_tol, max_cycle, level_shift):
    scf.validate(method, step, order, strict_surface, response_tol, max_cycle, level_shift)
    mf = _reference(mf, require)
    result = dict(method=method, gradient=scf._gradient(mf), dipole=scf._dipole(mf))
    surface = _surface(mf)
    ids = (surface._state['branches']['anchor'] if hasattr(surface, '_state')
           else np.arange(len(surface['area'])))
    count = len(np.unique(ids))
    result.update(points=len(surface['area']), anchors=count, branches=len(ids),
                  multiple=len(ids)-count)
    if method == 'gradient':
        h, apt = _stencil(mf, step, order, strict_surface, result)
    else:
        h, apt = _analytic(mf, response_tol, max_cycle, level_shift, result, derivatives, label)
    return scf.finish(mf, result, h, apt, label)


def kernel(mf, **kwargs):
    """Return only the symmetric Hessian in (atom, atom, xyz, xyz) order."""
    return analyze(mf, **kwargs)['hessian']


def vibrational(mf, *, mass=None, cutoff=0., **kwargs):
    """Project the harmonic modes and relaxed solute IR intensities."""
    from .vibrations import ir_modes
    result = analyze(mf, **kwargs)
    result['modes'] = ir_modes(mf.mol, result['hessian'], result['dipole_derivative'],
                               mass=mass, cutoff=cutoff)
    return result


class Hessian(scf.EquilibriumHessian):
    """Analytic equilibrium Hessian. Both backends return NumPy arrays."""
    require = staticmethod(_require)
    analyze = staticmethod(analyze)
