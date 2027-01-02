"""Conventional and RI-MP2 static hyperpolarizability and Raman activity (D04, I12, I13)."""
from ._mp2_raman import Static, _fit
from ._nuclear_response import _origin

__all__ = ['electric', 'tensors', 'kernel']


def _run(mf, frozen, hessian, nuclear, auxbasis, c_os, c_ss):
    with _origin(mf.mol):
        fit = _fit(mf, auxbasis, nuclear)
        return Static(mf, frozen, hessian, nuclear, interactions=fit,
                      c_os=c_os, c_ss=c_ss, allow_ecp=True).kernel()


def electric(mf, *, frozen=0, auxbasis=None, c_os=1., c_ss=1.):
    """Relaxed dipole, static polarizability and first hyperpolarizability in au."""
    return _run(mf, frozen, False, False, auxbasis, c_os, c_ss)


def tensors(mf, *, frozen=0, auxbasis=None, c_os=1., c_ss=1.):
    """Include analytic d(alpha)/dR in (atom, xyz, field, field) order, in au."""
    return _run(mf, frozen, False, True, auxbasis, c_os, c_ss)


def kernel(mf, hessian=None, *, frozen=0, auxbasis=None, c_os=1., c_ss=1., mass=None,
           laser_nm=None, temperature=298.15):
    """Calculate MP2 static Raman activities and optional relative Stokes weights.

    Use a canonical closed-shell RHF reference. Set auxbasis to a correlation
    fit for RI-MP2, independent of the reference J/K fit. The two weights
    c_os and c_ss scale the opposite- and same-spin correlation energies.
    Scalar ECPs describe only explicit electrons with effective ionic
    charges. The frozen count excludes the replaced electrons.
    Supply a Cartesian Hessian in Eh/bohr² or calculate the matching
    analytic MP2 Hessian by default, including RI and spin scaling.
    Masses are in amu, frequencies in cm^-1 and activities in Å^4/amu.
    """
    from .vibrations import raman_modes
    data = _run(mf, frozen, hessian is None, True, auxbasis, c_os, c_ss)
    if hessian is None:
        hessian = data['hessian']
    modes = raman_modes(mf.mol, hessian, data['derivative'], mass=mass,
                        laser_nm=laser_nm, temperature=temperature)
    return {**modes, **data}
