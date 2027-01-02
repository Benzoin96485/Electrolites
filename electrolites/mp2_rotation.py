"""Nuclear spin-rotation and rotational g tensors for closed-shell MP2 (D04, I06)."""
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import magnetizability as hf
from . import mp2_magnetizability as mag
from .mp2_shielding import _response
from ._mp2_nuclear_probe import exponents
from ._nuclear_response import _origin
from ._population import host

__all__ = ['spin_rotation', 'rotational_g']


def spin_rotation(mf, *, atoms=None, mass=None, g_factors=None, frozen=0, auxbasis=None,
                  c_os=1., c_ss=1., gauge='london', magnetization='point'):
    """Return C in kHz for H = sum I_K C_K J, plus shieldings in ppm.

    Each tensor places the nuclear spin or moment first. The second
    index is rotation for C, field for shielding. The London gauge is
    the default. With gauge='common' each site uses the field-independent
    basis with the gauge origin fixed at that nucleus. Both routes
    subtract the diamagnetic shielding about the nucleus. The electronic
    magnetization probes follow mp2_shielding.kernel. The nuclear part
    uses point charges and moments.

    Use real canonical RHF orbitals. A correlation auxiliary basis
    selects RI-MP2 with optional RI-J or RI-JK SCF. Leading core orbitals
    and fixed spin weights follow mp2_magnetizability.kernel. Zero-based
    atoms, mass in amu and g_factors follow magnetizability.spin_rotation.
    """
    if gauge not in ('london', 'common'):
        raise ValueError("gauge must be 'common' or 'london'")
    m = mf.mol
    atoms = list(range(m.natm) if atoms is None else atoms)
    if not atoms or any(isinstance(i, bool) or not isinstance(i, Integral)
                        or not 0 <= i < m.natm for i in atoms):
        raise ValueError('atoms must be zero-based indices of this molecule')
    atoms = list(map(int, atoms))
    isotope, g = hf._g_factors(m, atoms, g_factors)
    zeta = exponents(m, magnetization, 'magnetization')[atoms]
    mass, center, inverse, constants = hf._inertia(m, mass)
    with _origin(m):
        coords = m.atom_coords()[atoms]
        origin = None if gauge == 'london' else coords
        r, values = _response(mf, coords, origin, frozen, auxbasis, c_os, c_ss,
                              local=True, zeta=zeta)
    total, scf, dia, dia_scf = values.swapaxes(2, 3)*nist.ALPHA**2
    result = hf._spin_rotation(m, atoms, isotope, g, mass, center, inverse, constants,
                               total, dia, r.residual, 'cpu' if r.xp is np else 'gpu')
    scale = g[:, None, None]*hf.AU2KHZ/hf.PROTON_MASS
    el = -scale*((scf-dia_scf) @ inverse)
    result.update(gauge=gauge, magnetization_exponents=zeta,
                  shielding_dia=dia*1.e6, shielding_scf=scf*1.e6,
                  shielding_corr=(total-scf)*1.e6, electronic_scf=el,
                  electronic_corr=result['electronic']-el, e_corr=r.emp2, frozen=r.frozen,
                  c_os=r.c_os, c_ss=r.c_ss, canonical_residual=r.canonical)
    return result


def rotational_g(mf, *, mass=None, frozen=0, auxbasis=None, c_os=1., c_ss=1., gauge='london'):
    """Rotational g tensor for H = -mu_N B g J, in (field, rotation) order.

    The default London gauge uses the paramagnetic response relative
    to the center of mass. The common gauge uses that center for the
    applied field as well. mass is in amu. The options for MP2 follow
    mp2_magnetizability.kernel. The inverse inertia excludes a linear
    molecule's axis.
    """
    m = mf.mol
    mass, center, inverse, constants = hf._inertia(m, mass)
    x = mag.kernel(mf, origin=center, gauge=gauge, frozen=frozen, auxbasis=auxbasis,
                   c_os=c_os, c_ss=c_ss)
    x['magnetic_residual'] = x['response_residual']
    result = hf._rotational_g(m, mass, center, inverse, constants, x)
    dia = hf._langevin(m, host(mf.make_rdm1()), center)
    el = -4*hf.PROTON_MASS*((x['scf']-dia) @ inverse)
    result.update(electronic_scf=el, electronic_corr=result['electronic']-el)
    for key in ('gauge', 'e_corr', 'frozen', 'c_os', 'c_ss', 'canonical_residual'):
        result[key] = x[key]
    return result
