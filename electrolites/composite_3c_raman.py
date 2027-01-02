"""Static Raman response and harmonic activities of vacuum 3c methods."""
import numpy as np
from pyscf.dft import gen_grid

from . import _equilibrium_hessian as eq
from . import _moist_raman, composite_3c_hessian as ks, multipole
from ._polar_response import static_response
from ._population import host
from .composite_3c import _Composite

__all__ = ['polarizability', 'raman_response', 'raman']


def _field(mf, tol, max_cycle):
    if not isinstance(mf, _Composite):
        raise TypeError('use a molecular 3c reference')
    if (getattr(mf, 'with_pressure', None) is not None or hasattr(mf, 'field_components')
            or 'get_hcore' in vars(mf) or getattr(mf, 'only_dfj', False)):
        raise NotImplementedError('use an unperturbed 3c reference in vacuum with direct or fitted J/K')
    if mf.mol.nelectron < 2:
        raise NotImplementedError('3c Raman response requires at least two electrons')
    xp = multipole._reference(mf, tol, max_cycle, allow_ecp=True)
    if not np.isfinite(float(mf.e_tot)):
        raise ValueError('finite converged SCF energy required')
    obj = mf.copy()
    obj.chkfile = obj.diis_file = None
    obj.scf_summary = dict(mf.scf_summary)
    if obj.method_3c != 'HF-3c':
        ks._require(obj)
        if xp is not np:
            # Both response orders must differentiate the same discrete SCF.
            obj.cphf_grids = obj.grids
    eq.canonical(obj, *eq.orbitals(obj))
    with obj.mol.with_common_orig((0., 0., 0.)):
        r = xp.asarray(obj.mol.intor_symmetric('int1e_r', comp=3))
    field = static_response(obj, r, xp, tol, max_cycle)
    alpha = -host(xp.einsum('xij,yij->xy', r, sum(field['dms'])))
    if not np.isfinite(alpha).all():
        raise FloatingPointError('nonfinite 3c polarizability')
    return obj, xp, field, .5*(alpha+alpha.T)


def polarizability(mf, *, tol=1.e-10, max_cycle=80):
    """Static dipole polarizability in bohr³ on the SCF quadrature."""
    return _field(mf, tol, max_cycle)[3]


def raman_response(mf, *, tol=1.e-10, max_cycle=80, block_size=2048):
    """Analytic d alpha / d R in bohr², polarizability and static beta in au.

    Cartesian derivative order is (atom, displacement, field, field).
    Two orders of field response include orbital relaxation and motion
    of the AO basis, quadrature and optional density-fitting basis.
    """
    obj, xp, field, alpha = _field(mf, tol, max_cycle)
    multipole._cubic_kind(obj, block_size)
    if (obj.method_3c != 'HF-3c' and xp is np
            and obj.grids.becke_scheme is not gen_grid.original_becke):
        raise NotImplementedError('analytic 3c Raman requires the original Becke partition on CPU')
    exchange = None
    if obj.method_3c == 'HSE-3c' and xp is np and getattr(obj, 'with_df', None) is not None:
        # PySCF fits the short-range operator directly. GPU4PySCF uses
        # separate full and long-range fits, represented by the default.
        omega, lr, hyb = obj._numint.rsh_and_hybrid_coeff(obj.xc, spin=obj.mol.spin)
        if omega <= 0 or lr != 0.:
            raise ValueError('expected the original HSE-3c short-range exchange')
        exchange = ((hyb, -omega),)
    result = _moist_raman.calculate(obj, field, None, tol, max_cycle, block_size,
                                   exchange=exchange)
    beta = result['hyperpolarizability']
    if not np.isfinite(beta).all():
        raise FloatingPointError('nonfinite 3c hyperpolarizability')
    result.update(polarizability=alpha, field_residual=field['residual'],
                  backend='cpu' if xp is np else 'gpu', stencil_evaluations=0,
                  translation=float(abs(result['derivative'].sum(axis=0)).max()),
                  beta_symmetry=float(abs(beta-beta.transpose(2, 0, 1)).max()))
    return result


def raman(mf, hessian=None, *, mass=None, laser_nm=None, temperature=298.15, **kwargs):
    """Harmonic 3c Raman activities (Å⁴/amu) with optional Stokes weights.

    A supplied total Hessian is reused. Otherwise use the moving-grid
    response for KS, including the geometry-only correction Hessian.
    """
    from .vibrations import raman_modes
    result = raman_response(mf, **kwargs)
    result['correction_stencil_evaluations'] = 0
    if hessian is None:
        if mf.method_3c == 'HF-3c':
            driver = mf.Hessian()
            if hasattr(driver, 'auxbasis_response'):
                driver.auxbasis_response = 2
            hessian = driver.kernel()
        else:
            hessian = ks.kernel(mf)
        result['correction_stencil_evaluations'] = 12*mf.mol.natm
    result.update(raman_modes(mf.mol, host(hessian), result['derivative'], mass=mass,
                              laser_nm=laser_nm, temperature=temperature))
    return result
