"""Closed-shell MP2 harmonic force constants, dipole derivatives and VCD (D04, I13)."""
import numpy as np

from ._mp2_vcd import _Response
from ._nuclear_response import _origin
from ._population import host, real_array

__all__ = ['tensors', 'kernel']


def _analyze(mf, frozen, origin, hessian, gauge, auxbasis, ecp_path):
    if gauge not in ('common', 'london'):
        raise ValueError("gauge must be 'common' or 'london'")
    if ecp_path is None and len(mf.mol._ecpbas):
        raise NotImplementedError("scalar ECPs require ecp_path='center' or 'straight'")
    point = real_array(np, host(origin), 'origin')
    if point.shape != (3,):
        raise ValueError('use three Cartesian coordinates for the magnetic origin')
    with _origin(mf.mol):
        fit = None
        if auxbasis is not None:
            from ._mp2_ri_response import Interactions
            fit = Interactions(mf, auxbasis, True, magnetic=gauge == 'london')
        ref = _Response(mf, frozen, hessian, interactions=fit, ecp_path=ecp_path)
        if not hessian:
            return ref.tensors(point, gauge=gauge)
        from ._mp2_vcd_hessian import Curvature
        curvature = Curvature(ref)
        result = ref.tensors(point, curvature, gauge=gauge)
        force_constants, asymmetry = curvature.kernel()
        return dict(**result, hessian=force_constants, hessian_asymmetry=asymmetry)


def tensors(mf, *, frozen=0, origin=(0., 0., 0.), gauge='common',
            auxbasis=None, ecp_path=None):
    """MP2 polar and axial tensors in atomic units, including nuclei.

    Supply a canonical RHF reference, a count of frozen occupied orbitals,
    and a fixed magnetic origin in bohr. For RI-MP2 set auxbasis to a
    correlation fit or 'auto', independently of the optional RI-J or
    RI-JK reference fit. Arrays use (atom, displacement,
    field) order. The magnetic and momentum overlaps use a normalized sum
    of the reference and its first-order doubles. The length-gauge APT is
    an energy derivative. `apt_expectation` uses the normalized state.
    With `gauge='london'`, the AO phase follows each center and the
    origin-shift law uses `apt_expectation`. With `gauge='common'` it
    uses `apt_velocity`. No Hessian is constructed.

    For scalar ECPs choose ecp_path='center' or 'straight'. The nuclear
    terms use effective charges and the velocity includes the nonlocal
    current. No core magnetic response or spin-orbit terms are added.
    """
    return _analyze(mf, frozen, origin, False, gauge, auxbasis, ecp_path)


def _invariant(length, velocity):
    """Rank-one LG(OI) projection. A dark velocity mode defines no direction."""
    a, b = (np.linalg.norm(d['polar'], axis=1) for d in (length, velocity))
    defined = b > 1.e-12
    ratio = np.divide(a, b, out=np.zeros_like(b), where=defined)
    value = velocity['rotatory_strength']*ratio
    value[~defined & (a > 1.e-12)] = np.nan
    return value, defined


def kernel(mf, hessian=None, *, frozen=0, origin=(0., 0., 0.), gauge='common',
           mass=None, cutoff=0., auxbasis=None, ecp_path=None):
    """Compute IR and VCD spectra with an analytic MP2 or supplied Hessian.

    Supply masses in amu and a nonnegative cutoff in cm^-1. Each of
    `length`, `velocity` and `expectation` follows vibrations.vcd_modes.
    With `gauge='london'` the `expectation` strengths are origin
    invariant and the common-origin LG(OI) fields are omitted. With
    `gauge='common'` the velocity and `rotatory_strength_lgoi` results
    are invariant to a shift of the magnetic origin. `lgoi_defined` flags
    modes with a resolved velocity direction. The strength is NaN when
    that direction vanishes but the length transition is bright.

    Specify ecp_path as in tensors for a scalar ECP. The frozen count
    excludes the removed core. Use auxbasis as in tensors for RI-MP2
    with independent reference and correlation fits. Both gauges use
    unscaled MP2 amplitudes.
    Results are on the host. The calculation uses host AO integrals and
    dense contractions on the RHF backend. See docs/M3_MP2_VCD.md.
    """
    from .vibrations import vcd_modes
    result = _analyze(mf, frozen, origin, hessian is None, gauge, auxbasis, ecp_path)
    if hessian is None:
        hessian = result['hessian']
    for name, key in [('length', 'apt'), ('velocity', 'apt_velocity'),
                      ('expectation', 'apt_expectation')]:
        result[name] = vcd_modes(mf.mol, hessian, result[key], result['aat'],
                                 mass=mass, cutoff=cutoff)
    if gauge == 'common':
        value, defined = _invariant(result['length'], result['velocity'])
        result.update(rotatory_strength_lgoi=value, lgoi_defined=defined)
    return result
