"""Closed-shell MP2 and RI-MP2 energy dipole derivatives and harmonic IR spectra."""
import numpy as np

from ._mp2_raman import _fit
from ._mp2_vcd import _Response
from ._mp2_vcd_hessian import Curvature
from ._nuclear_response import _origin
from ._population import host
from .vibrations import _IR_INTENSITY_FACTOR, ir_modes

__all__ = ['tensors', 'modes', 'kernel']


def _run(mf, frozen, auxbasis, c_os, c_ss, hessian):
    m = mf.mol
    with _origin(m):
        ref = _Response(mf, frozen, hessian, interactions=_fit(mf, auxbasis, True),
                        c_os=c_os, c_ss=c_ss, allow_ecp=True)
        curvature = Curvature(ref) if hessian else None
        data = ref.tensors(np.zeros(3), curvature, electric_only=True)
        if curvature is not None:
            data['hessian'], data['hessian_asymmetry'] = curvature.kernel()
    apt = data['apt']
    eye = np.eye(3)
    # For a rigid displacement, a charged molecule transports its total
    # charge. Under a rotation the dipole rotates about the same origin.
    displacement = np.cross(eye[:, None], m.atom_coords())
    rotation = np.einsum('iax,axy->iy', displacement, apt)
    translation_error = float(abs(apt.sum(axis=0)-m.charge*eye).max())
    rotation_error = float(abs(rotation-np.cross(eye, data['dipole'])).max())
    if not np.isfinite((translation_error, rotation_error)).all():
        raise RuntimeError('nonfinite MP2 atomic polar tensor')
    data.update(translation_error=translation_error, rotation_error=rotation_error,
                apt_charge=np.trace(apt, axis1=1, axis2=2)/3)
    return data


def tensors(mf, *, frozen=0, auxbasis=None, c_os=1., c_ss=1.):
    """Return the energy dipole and atomic polar tensor without a Hessian.

    For scalar molecular ECPs the ionic charges are effective charges.
    The frozen count excludes the replaced electrons.

    The total apt has axes (atom, displacement, field) and includes the
    nuclei. apt_hf and apt_corr are the reference and correlation parts.
    The isotropic derivative apt_charge is the trace per atom divided by
    three. The dipole origin is the laboratory origin, in atomic units.
    """
    return _run(mf, frozen, auxbasis, c_os, c_ss, False)


def modes(mol, hessian, apt, *, mass=None, cutoff=0.):
    """Project energy dipole derivatives and resolve the IR intensity by atom.

    Supply a Cartesian Hessian in Eh/bohr², an (N,3,3) atomic polar tensor
    in atomic units and optional masses in amu. The cutoff is in cm^-1.
    polar_by_atom sums over atoms to polar. Each entry of ir_intensity_pair
    is proportional to the dot product of two atomic mode dipoles. Summing
    both ordered atom indices gives ir_intensity in km/mol. Row sums give
    the signed contributions ir_intensity_by_atom.
    """
    result = ir_modes(mol, hessian, apt, mass=mass, cutoff=cutoff)
    terms = np.einsum('max,axy->may', result['modes'], host(apt))
    # The atomic terms remain defined even when the total dipole vanishes.
    pair = _IR_INTENSITY_FACTOR*(terms @ terms.swapaxes(1, 2))
    result.update(polar_by_atom=terms, ir_intensity_pair=pair,
                  ir_intensity_by_atom=pair.sum(axis=2))
    return result


def kernel(mf, hessian=None, *, frozen=0, auxbasis=None, c_os=1., c_ss=1.,
           mass=None, cutoff=0.):
    """Return analytic MP2 atomic polar tensors and harmonic IR intensities.

    For a real closed-shell RHF reference, specify an MP2 auxiliary fit
    for RI-MP2 with independent exact, RI-J or RI-JK SCF. The opposite-
    and same-spin energy coefficients default to one. Supply an external
    Cartesian Hessian or obtain analytic force constants on the same
    orbital response pass. See modes for units and atomic contributions.
    """
    data = _run(mf, frozen, auxbasis, c_os, c_ss, hessian is None)
    if hessian is None:
        hessian = data['hessian']
    lines = modes(mf.mol, hessian, data['apt'], mass=mass, cutoff=cutoff)
    # Use the same modes for both components. Even though the dipole
    # derivatives add, their squared norm contains an interference term.
    hf = np.einsum('max,axy->my', lines['modes'], data['apt_hf'])
    corr = np.einsum('max,axy->my', lines['modes'], data['apt_corr'])
    lines.update(polar_hf=hf, polar_corr=corr,
                 ir_intensity_hf=_IR_INTENSITY_FACTOR*(hf*hf).sum(axis=1),
                 ir_intensity_corr=_IR_INTENSITY_FACTOR*(corr*corr).sum(axis=1),
                 ir_interference=2*_IR_INTENSITY_FACTOR*(hf*corr).sum(axis=1))
    return {**lines, **data}
