"""Analytic static Raman response of molecular Hartree–Fock and Kohn–Sham references."""
import numpy as np
from pyscf.dft import gen_grid

from . import _equilibrium_hessian as eq
from . import _moist_raman, _raman, _vcd, multipole
from ._polar_response import static_response
from ._population import host

__all__ = ['raman_response', 'raman']


def _reference(mf, tol, max_cycle, block_size):
    """Isolate SCF state and match both field solves to the stationary Fock."""
    if (getattr(mf, 'with_pressure', None) is not None or hasattr(mf, '_point_model')
            or 'get_hcore' in vars(mf) or hasattr(mf, 'method_3c')):
        raise NotImplementedError('use an unperturbed molecular SCF in vacuum or Gaussian PCM')
    if mf.mol.nelectron < 2:
        raise NotImplementedError('analytic SCF Raman requires at least two electrons')
    obj = _raman.reference(mf, ground_state=True)
    obj.scf_summary = dict(mf.scf_summary)
    obj.diis_file = None
    if not np.isfinite(float(mf.e_tot)):
        raise ValueError('finite SCF energy required')
    bare = eq.bare(obj)
    xp = multipole._reference(bare, tol, max_cycle, allow_ecp=True)
    kind = multipole._cubic_kind(bare, block_size)
    if kind == 'MGGA' and min(mf.mol.nelec) < 2:
        raise NotImplementedError('meta-GGA Raman requires two occupied orbitals per spin')
    if kind != 'HF':
        if xp is np and obj.grids.becke_scheme is not gen_grid.original_becke:
            raise NotImplementedError('analytic Raman requires the original Becke partition on CPU')
        if xp is not np:
            obj.cphf_grids = obj.grids
    if getattr(obj, 'with_solvent', None) is not None and not len(obj.mol._ecpbas):
        # _raman.reference already replays the surface for scalar ECPs
        # and non-conductor models. Also reject stale Gaussian C-PCM.
        if obj.with_solvent.method.upper() in ('C-PCM', 'CPCM'):
            from . import _magnetic_pcm
            _, state = _magnetic_pcm.prepare(obj)
            _magnetic_pcm.response(obj, state, order=0)
    eq.canonical(obj, *eq.orbitals(obj))
    return obj, xp


def _exchange(mf, xp):
    """PySCF fits screened exchange directly for short-range-only hybrids."""
    if (xp is np and hasattr(mf, 'xc') and getattr(mf, 'with_df', None) is not None
            and not getattr(mf, 'only_dfj', False)):
        omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
        if omega > 0 and alpha == 0. and hyb:
            return ((hyb, -omega),)
    return None


def raman_response(mf, *, tol=1.e-10, max_cycle=80, block_size=2048):
    """Return analytic d alpha / d R (bohr²), alpha and static beta (au).

    Cartesian derivative axes are (atom, displacement, field, field).
    The equilibrium reaction field follows the solute. Electric fields act
    directly on the solute only. All arrays returned are on the host.
    """
    obj, xp = _reference(mf, tol, max_cycle, block_size)
    with obj.mol.with_common_orig((0., 0., 0.)):
        r = xp.asarray(obj.mol.intor_symmetric('int1e_r', comp=3))
    field = static_response(obj, r, xp, tol, max_cycle)
    alpha = -host(xp.einsum('xij,yij->xy', r, sum(field['dms'])))
    result = _moist_raman.calculate(obj, field, None, tol, max_cycle, block_size,
                                   exchange=_exchange(obj, xp))
    beta = result['hyperpolarizability']
    if not np.isfinite(alpha).all() or not np.isfinite(beta).all():
        raise FloatingPointError('nonfinite polarizability or hyperpolarizability')
    result.update(polarizability=.5*(alpha+alpha.T), field_residual=field['residual'],
                  backend='cpu' if xp is np else 'gpu', stencil_evaluations=0,
                  translation=float(abs(result['derivative'].sum(axis=0)).max()),
                  beta_symmetry=float(abs(beta-beta.transpose(2, 0, 1)).max()))
    return result


def raman(mf, hessian=None, *, mass=None, laser_nm=None, temperature=298.15, **kwargs):
    """Harmonic Raman activities (Å⁴/amu) and optional Stokes weights.

    Use the analytic moving-grid Hessian unless an external total Cartesian
    Hessian is supplied. Both routes use the same analytic Raman tensor.
    """
    from .vibrations import raman_modes
    result = raman_response(mf, **kwargs)
    if hessian is None:
        hessian = _vcd.nuclear_hessian(mf)
    result.update(raman_modes(mf.mol, host(hessian), result['derivative'], mass=mass,
                              laser_nm=laser_nm, temperature=temperature))
    return result
