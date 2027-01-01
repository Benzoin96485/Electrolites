"""Equilibrium DRACO Hessians and relaxed-solute IR modes; see docs/M6_DRACO_HESSIAN.md."""
import warnings

import numpy as np

from . import _draco_integrals, _draco_response, _draco_surface, draco, moist
from ._equilibrium_hessian import (EquilibriumHessian, _differentiate, _dipole, _gradient,
                                   _overlap, canonical, displace, finish, orbitals, validate)

__all__ = ['Hessian', 'analyze', 'kernel', 'vibrational']


def _reference(source, method):
    """Check the SCF and rebuild a private solvent at precisely this geometry."""
    s = getattr(source, 'with_solvent', None)
    if not isinstance(s, moist._Continuum) or type(s.radii) not in (draco.Draco, draco.ExternalDraco):
        raise NotImplementedError('use DRACO radii with moist.attach or draco.attach')
    if (s.frozen or s.method not in ('C-PCM', 'COSMO')
            or s.surface_discretization_method not in ('ISWIG', 'DROP')
            or s.nonelectrostatic is not None and type(s.nonelectrostatic) is not draco._CDS):
        raise NotImplementedError('equilibrium C-PCM or COSMO, optionally with SMD CDS, required')
    if method == 'response':
        if s.surface_discretization_method != 'ISWIG':
            raise NotImplementedError("analytic DRACO requires iSwiG spheres, use method='gradient'")
        if type(s.radii) is not draco.Draco or not s.radii._analytic_response:
            raise NotImplementedError("analytic radii require native EEQ or CEH, use method='gradient'")
    if any(cls.__name__ in ('ROHF', 'ROKS') for cls in type(source).__mro__):
        raise NotImplementedError('use RHF, UHF, RKS or UKS for a DRACO Hessian')
    if (source.do_disp() or getattr(source, 'with_x2c', None) is not None
            or getattr(source, 'with_pressure', None) is not None
            or getattr(source, 'mm_mol', None) is not None):
        raise NotImplementedError('no dispersion correction, X2C, pressure or MM in a DRACO Hessian')
    if 'get_hcore' in vars(source) or hasattr(source, 'field_components'):
        raise NotImplementedError('unperturbed molecular core Hamiltonian required')
    if hasattr(source, 'xc') and (source.do_nlc() or source.small_rho_cutoff > 1.e-20):
        raise NotImplementedError('DRACO Hessians exclude NLC and require small_rho_cutoff=0')
    if not source.converged or s.mol is not source.mol or s.model is None:
        raise ValueError('converge the DRACO SCF before computing its Hessian')
    c, e = orbitals(source)
    mf = source.copy()
    mf.scf_summary = dict(source.scf_summary)
    new = mf.with_solvent = type(s)(mf.mol, **s.settings())
    energy = new.kernel(mf.make_rdm1())[0]
    previous = mf.scf_summary.get('e_solvent', s.e)
    if (previous is None or not np.isfinite([float(previous), float(energy)]).all()
            or abs(float(previous)-float(energy)) > max(1.e-10, min(1.e-7, 10.*mf.conv_tol))
            or any(not np.array_equal(s._host[k], new._host[k]) for k in
                   ('atom_coords', 'R_J', 'grid_coords', 'charge_exp', 'switch_fun'))
            or s.model.f != new.model.f or not np.array_equal(s._exponent, new._exponent)):
        raise ValueError('stale DRACO settings or geometry, reset and converge the SCF again')
    canonical(mf, c, e)
    return mf


def _stencil(mf, labels, step, order, strict_surface, result):
    n = mf.mol.natm
    changes = []
    result['minimum_overlap'] = 1.

    def value(mol, index, multiplier):
        other = displace(mf, mol)
        result['minimum_overlap'] = min(result['minimum_overlap'], _overlap(mf, other))
        active, margin = _draco_surface.topology(other.with_solvent)
        result['minimum_margin'] = min(result['minimum_margin'], margin)
        if not np.array_equal(active, labels):
            changes.append((index, multiplier))
            if strict_surface:
                raise ValueError(f'surface changed at coordinate {index}, step {multiplier:+d}; '
                                 'reduce the displacement or inspect the cutoff')
        return np.r_[_gradient(other).ravel(), _dipole(other)]

    data = _differentiate(mf.mol, value, step, order)
    if changes:
        warnings.warn('changed DRACO surface on the gradient stencil', RuntimeWarning, stacklevel=3)
    result.update(surface_changes=tuple(changes), stencil_evaluations=order*3*n)
    return data[:, :3*n], data[:, 3*n:].reshape(n, 3, 3)


def _analytic(mf, step, order, response_tol, max_cycle, level_shift, result):
    s, mol = mf.with_solvent, mf.mol
    n = mol.natm
    dm = mf.make_rdm1()
    fixed = _draco_integrals.fixed(s, dm, mf.max_memory)
    check = s.grad(dm)-s._terms(True)['gradient']
    error = abs(check-fixed['gradient']).max()
    if not np.isfinite(error) or error > 1.e-7:
        raise RuntimeError(f'inconsistent electrostatic gradient ({error:g} Eh/bohr)')
    h, apt, residual = _draco_response.coupled(mf, fixed, response_tol, max_cycle, level_shift)
    h = h.transpose(0, 2, 1, 3).reshape(3*n, 3*n)+fixed['hessian']
    del fixed['fock1']
    result.update(electrostatic=fixed, electrostatic_check=float(error),
                  response_residual=residual, stencil_evaluations=0)
    if s.nonelectrostatic is not None:
        def cds(mol, index, multiplier):
            return s.nonelectrostatic(mol, gradient=True)['gradient'].ravel()
        extra = _differentiate(mol, cds, step, order)
        h += extra
        result.update(cds_hessian=extra, stencil_evaluations=order*3*n)
    return h, apt


def analyze(mf, *, method='response', step=.001, order=2, strict_surface=True,
            response_tol=1.e-9, max_cycle=80, level_shift=0.):
    """Equilibrium Hessian (Eh/bohr²) and solute dipole derivative (e).

    method='response' differentiates native EEQ or CEH iSwiG electrostatics and
    solves CPHF/CPKS. If SMD CDS is present only its geometry gradient
    is differenced. method='gradient' instead reoptimizes all displaced
    densities, including for DROP and external charge/radius providers.
    step (bohr) and order (2 or 4) refer to these centered differences.
    strict_surface rejects changes to active surface labels on the stencil.

    Hessian axes are (atom, atom, xyz, xyz). The dipole derivative has
    (atom, displacement, dipole component) order. Hessians in the optional
    fixed-density electrostatic breakdown and CDS block have (3N,3N)
    order. Their first derivatives use the same flattened Cartesian axis.
    """
    validate(method, step, order, strict_surface, response_tol, max_cycle, level_shift)
    mf = _reference(mf, method)
    labels, margin = _draco_surface.topology(mf.with_solvent)
    result = dict(method=method, points=len(labels), minimum_margin=margin,
                  gradient=_gradient(mf), dipole=_dipole(mf))
    if method == 'gradient':
        h, apt = _stencil(mf, labels, step, order, strict_surface, result)
    else:
        h, apt = _analytic(mf, step, order, response_tol, max_cycle, level_shift, result)
    return finish(mf, result, h, apt, 'DRACO')


def kernel(mf, **kwargs):
    """Return only the symmetric Hessian in (atom, atom, xyz, xyz) order."""
    return analyze(mf, **kwargs)['hessian']


def vibrational(mf, *, mass=None, cutoff=0., **kwargs):
    """Return the analysis and projected harmonic modes and solute IR intensities."""
    from .vibrations import ir_modes
    result = analyze(mf, **kwargs)
    result['modes'] = ir_modes(mf.mol, result['hessian'], result['dipole_derivative'],
                               mass=mass, cutoff=cutoff)
    return result


def _require_analytic(mf):
    s = getattr(mf, 'with_solvent', None)
    if (not isinstance(s, moist._Continuum) or s.frozen
            or type(s.radii) is not draco.Draco or not s.radii._analytic_response
            or s.method not in ('C-PCM', 'COSMO') or s.surface_discretization_method != 'ISWIG'
            or s.nonelectrostatic is not None):
        raise NotImplementedError('the analytic MOIST Hessian requires native EEQ DRACO or CEH DRACO iSwiG '
                                  'C-PCM or COSMO without nonelectrostatic corrections')


class Hessian(EquilibriumHessian):
    """Analytic EEQ and CEH DRACO interface. Both backends return NumPy arrays."""
    require = staticmethod(_require_analytic)
    analyze = staticmethod(analyze)
