"""Moving-grid 3c force constants and IR spectra. See docs/M6_KS_3C_HESSIAN.md."""
import numpy as np
from pyscf.dft import gen_grid, radi

from . import _draco_response
from . import _equilibrium_hessian as eq
from ._population import array_module
from .composite_3c import _Composite, _CompositeHess, _spec

__all__ = ['Hessian', 'analyze', 'kernel', 'vibrational']


def _require(mf):
    if not isinstance(mf, _Composite) or mf.method_3c == 'HF-3c':
        raise TypeError('use a PBEh-3c, B3LYP-3c or HSE-3c mean field')
    mf._check_hse()
    if mf.xc != _spec(mf.method_3c)['xc'] or mf.do_nlc():
        raise NotImplementedError('moving 3c Hessians require the original hybrid functional')
    if (any(getattr(mf, attr, None) is not None for attr in
            ('with_solvent', 'with_pressure', 'with_x2c', 'mm_mol'))
            or 'get_hcore' in vars(mf) or hasattr(mf, 'field_components')):
        raise NotImplementedError('moving 3c Hessians require an unperturbed vacuum reference')
    if getattr(mf, 'only_dfj', False):
        raise NotImplementedError('use direct J/K or fit both J and K for moving 3c Hessians')
    if (not mf.converged or not np.isfinite(float(mf.e_tot))
            or mf.grids.coords is None or mf.grids.weights is None):
        raise ValueError('converge the 3c SCF on the current grid first')
    # Nuclear gradients reconstruct atomic grids. A density-dependent
    # point mask would make the gradient and SCF quadratures inconsistent.
    if mf.small_rho_cutoff > 1.e-20:
        raise NotImplementedError('use small_rho_cutoff=0 before the 3c SCF')
    if (array_module(mf.mo_coeff) is np and mf.grids.radii_adjust not in
            (None, radi.treutler_atomic_radii_adjust, radi.becke_atomic_radii_adjust)):
        raise NotImplementedError('moving 3c gradients need a supported radius adjustment')


def _stencil(mf, step, order, result):
    """Differentiate both gradient and dipole from each independently relaxed density."""
    n = mf.mol.natm
    result.update(minimum_overlap=1., stencil_evaluations=order*3*n, response_residual=None)

    def value(mol, index, multiplier):
        # A vacuum object has no solvent wrapper to detach before reset.
        seed = mf.copy()
        # A zero-cycle SCF may leave the inherited flag untouched.
        seed.converged = False
        other = eq.displace(seed, mol)
        result['minimum_overlap'] = min(result['minimum_overlap'], eq._overlap(mf, other))
        eq.canonical(other, *eq.orbitals(other))
        return np.r_[eq._gradient(other).ravel(), eq._dipole(other)]

    rows = eq._differentiate(mf.mol, value, step, order)
    return rows[:, :3*n], rows[:, 3*n:].reshape(n, 3, 3)


def analyze(mf, *, method='response', step=.002, order=4, response_tol=1.e-9, max_cycle=80,
            level_shift=0.):
    """Total moving-grid Hessian in Eh/bohr² and dipole derivative in e.

    'response' solves CPKS and differentiates the molecular quadrature
    analytically. Only the geometry corrections use a four-point gradient
    difference at 0.002 bohr. 'gradient' differentiates the total gradient
    and the dipole using order 2 or 4 with step in bohr. Every displaced
    SCF starts from the same density and must retain its occupied spaces.
    The result includes the raw asymmetry and rigid-motion residuals.
    """
    eq.validate(method, step, order, True, response_tol, max_cycle, level_shift)
    _require(mf)
    mf = mf.copy()
    mf.scf_summary = dict(mf.scf_summary)
    eq.canonical(mf, *eq.orbitals(mf))
    if (method == 'response' and array_module(mf.mo_coeff) is np
            and mf.grids.becke_scheme is not gen_grid.original_becke):
        raise NotImplementedError("analytic CPU weights need original Becke, use method='gradient'")
    result = dict(method=method, gradient=eq._gradient(mf), dipole=eq._dipole(mf))
    if method == 'gradient':
        h, apt = _stencil(mf, step, order, result)
    else:
        # Use the raw backend so the device's own grid_response=True
        # does not recurse through our public 3c Hessian wrapper.
        inner = mf._derivative('Hessian', _CompositeHess)
        h, apt, residual = _draco_response.coupled(mf, None, response_tol, max_cycle, level_shift,
                                                  label=mf.method_3c, inner=inner)
        h = h.transpose(0, 2, 1, 3).reshape((3*mf.mol.natm,)*2)
        result.update(response_residual=residual, stencil_evaluations=0)
    return eq.finish(mf, result, h, apt, mf.method_3c)


def kernel(mf, **kwargs):
    """Return the symmetric Hessian in (atom, atom, xyz, xyz) order."""
    return analyze(mf, **kwargs)['hessian']


def vibrational(mf, *, mass=None, cutoff=0., **kwargs):
    """Include mass-weighted harmonic modes and IR intensities in the analysis."""
    from .vibrations import ir_modes
    result = analyze(mf, **kwargs)
    result['modes'] = ir_modes(mf.mol, result['hessian'], result['dipole_derivative'],
                               mass=mass, cutoff=cutoff)
    return result


class Hessian(eq.EquilibriumHessian):
    """SCF-style interface to the moving 3c response, including the 3c corrections."""
    require = staticmethod(_require)
    analyze = staticmethod(analyze)
