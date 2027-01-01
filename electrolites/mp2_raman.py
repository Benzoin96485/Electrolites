"""Conventional RHF-MP2 static hyperpolarizability and Raman activity (D04, I12, I13)."""
from ._mp2_raman import Static
from ._nuclear_response import _origin

__all__ = ['electric', 'tensors', 'kernel']


def _run(mf, frozen, hessian, nuclear):
    with _origin(mf.mol):
        return Static(mf, frozen, hessian, nuclear).kernel()


def electric(mf, *, frozen=0):
    """Relaxed dipole, static polarizability and first hyperpolarizability in au."""
    return _run(mf, frozen, False, False)


def tensors(mf, *, frozen=0):
    """Include analytic d(alpha)/dR in (atom, xyz, field, field) order, in au."""
    return _run(mf, frozen, False, True)


def kernel(mf, hessian=None, *, frozen=0, mass=None, laser_nm=None, temperature=298.15):
    """Calculate MP2 static Raman activities and optional relative Stokes weights.

    Use a converged canonical closed-shell RHF reference and optionally a
    Cartesian Hessian in Eh/bohr². The default uses analytic force constants.
    Masses are in amu, frequencies in cm^-1 and activities in Å^4/amu.
    """
    from .vibrations import raman_modes
    data = _run(mf, frozen, hessian is None, True)
    if hessian is None:
        hessian = data['hessian']
    modes = raman_modes(mf.mol, hessian, data['derivative'], mass=mass,
                        laser_nm=laser_nm, temperature=temperature)
    return {**modes, **data}
