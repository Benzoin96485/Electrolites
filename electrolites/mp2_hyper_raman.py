"""Conventional and RI-MP2 static fourth derivatives and hyper-Raman response."""
import numpy as np

from ._mp2_cubic import Cubic
from ._mp2_raman import _fit
from ._nuclear_response import _origin

__all__ = ['electric', 'tensors', 'modes', 'kernel']


def _run(mf, frozen, hessian, nuclear, auxbasis, c_os, c_ss):
    with _origin(mf.mol):
        fit = _fit(mf, auxbasis, nuclear)
        return Cubic(mf, frozen, hessian, nuclear, work_arrays=28, interactions=fit,
                      c_os=c_os, c_ss=c_ss, allow_ecp=True).kernel()


def electric(mf, *, frozen=0, auxbasis=None, c_os=1., c_ss=1.):
    """Relaxed dipole and static alpha, beta and gamma in atomic units."""
    return _run(mf, frozen, False, False, auxbasis, c_os, c_ss)


def tensors(mf, *, frozen=0, auxbasis=None, c_os=1., c_ss=1.):
    """Include analytic d(beta)/dR in (atom, xyz, field, field, field) order."""
    return _run(mf, frozen, False, True, auxbasis, c_os, c_ss)


def modes(mol, hessian, derivative, *, mass=None, laser_nm=None, temperature=298.15,
          frequency_scale=1.):
    """Static hyper-Raman activity for a linearly polarized beam at 90 degrees.

    The input is the Cartesian derivative of the first hyperpolarizability
    in atomic units, with full static field permutation symmetry. Use a
    Cartesian Hessian in Eh/bohr² and optional masses in amu. The projected
    tensor has units of atomic beta per bohr per square root of amu.
    vv and hv are mean squared projections along parallel and perpendicular
    analyzers. Relative Stokes weights use the *incident* wavelength in nm.
    """
    from pyscf.data import nist

    from .vibrations import _inputs, _modes, _positive, _real

    h, mass, asym = _inputs(mol, hessian, mass)
    t = _real(derivative, 'beta derivative')
    if (t.shape != (mol.natm, 3, 3, 3, 3)
            or any(not np.allclose(t, t.swapaxes(-1, k), atol=1.e-9, rtol=1.e-12)
                   for k in (-2, -3))):
        raise ValueError('expected static symmetric (atom, xyz, field, field, field) derivatives')
    freq, normal = _modes(mol, h, mass)
    scale = _positive(frequency_scale, 'frequency_scale')
    freq = freq*scale
    b = np.einsum('adijk,mad->mijk', t, normal)
    # For fully symmetric B the sixth spherical moment has six pairings
    # joining all three indices and nine containing an internal trace.
    trace = np.einsum('miij->mj', b)
    t2 = np.einsum('mi,mi->m', trace, trace)
    norm2 = np.einsum('mijk,mijk->m', b, b)
    vv = (6*norm2+9*t2)/105
    hv = (4*norm2-t2)/105
    depol = np.divide(hv, vv, out=np.zeros_like(vv), where=vv > 0)
    out = dict(frequency=freq, frequency_scale=scale, modes=normal, tensor=b,
               vv=vv, hv=hv, activity=vv+hv, depolarization=depol,
               hessian_asymmetry=asym)
    if laser_nm is not None:
        harmonic = 2.e7/_positive(laser_nm, 'laser_nm')
        kt = nist.BOLTZMANN*_positive(temperature, 'temperature')/(nist.PLANCK*nist.LIGHT_SPEED_SI*100)
        active = (freq > 0.) & (freq < harmonic)
        w = freq[active]
        gain = np.zeros_like(freq)
        gain[active] = (1-w/harmonic)**4/(w*(-np.expm1(-w/kt)))
        out.update(stokes_vv=gain*vv, stokes_hv=gain*hv, stokes=gain*(vv+hv))
    return out


def kernel(mf, hessian=None, *, frozen=0, auxbasis=None, c_os=1., c_ss=1., mass=None,
           laser_nm=None, temperature=298.15, frequency_scale=1.):
    """Analytic harmonic hyper-Raman spectra and static electric response.

    Use a canonical closed-shell RHF reference. Set auxbasis to a correlation
    fit for RI-MP2, independent of the reference J/K fit. The two weights
    c_os and c_ss scale the opposite- and same-spin correlation energies.
    Scalar ECPs describe only explicit electrons with effective ionic
    charges. The frozen count excludes the replaced electrons.
    Supply a Cartesian Hessian in Eh/bohr² or calculate the matching
    analytic MP2 Hessian by default, including RI and spin scaling.
    See modes for units and polarization conventions.
    """
    data = _run(mf, frozen, hessian is None, True, auxbasis, c_os, c_ss)
    if hessian is None:
        hessian = data['hessian']
    spectrum = modes(mf.mol, hessian, data['derivative'], mass=mass, laser_nm=laser_nm,
                     temperature=temperature, frequency_scale=frequency_scale)
    return {**data, **spectrum}
