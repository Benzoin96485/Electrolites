"""Nuclear spin-rotation and rotational g tensors for closed-shell MP2 (D04, I06)."""
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import magnetizability as hf
from . import mp2_magnetizability as mag
from ._mp2_vcd import _Response
from ._mp2_vcd_hessian import Curvature, pair_matrix
from ._nuclear_response import _origin
from ._population import host
from .nmr import _shielding_operators

__all__ = ['spin_rotation', 'rotational_g']


def _fields(r, curv):
    """Retain one London response for all nuclear magnetic moments."""
    from ._mp2_london import first

    _, u, t, _, w, _, _ = first(r, curv)
    density = u @ r.d0-r.d0 @ u.swapaxes(1, 2)
    return u, density, t, w


def _site(r, curv, point, fields):
    """Mixed field-moment curvature and its local diamagnetic part."""
    m, xp, c = r.mol, r.xp, r.c
    with m.with_rinv_origin(point), m.with_common_orig(point):
        a = m.intor('int1e_cg_a11part', comp=9).reshape(3, 3, m.nao, m.nao)
        a = a-np.eye(3)[:, :, None, None]*np.einsum('xxij->ij', a)
        if fields is None:
            h = m.intor_asymmetric('int1e_prinvxp', 3)
    if fields is None:
        _, u, density, t, w = mag._common_first(r, curv, point)
        direct = a
    else:
        u, density, t, w = fields
        direct, h = _shielding_operators(m, point)
    # The electronic moment has the opposite sign to the nuclear field.
    # In both cases dh/dm is imaginary and enters divided by i.
    op = -c.T @ xp.asarray(h) @ c
    y, _, ty = (xp.stack(z) for z in zip(*(r.field(k, True) for k in op), strict=True))
    # Only the field changes the AO overlap. Its metric contributions
    # cancel using U_B^T-U_B = S_B and U_m^T = U_m.
    mixed = pair_matrix(u, 2*op @ curv.d)+pair_matrix(w, y)
    mixed += 2*pair_matrix(r.weight(t), ty*r.den)
    ao = c @ xp.stack((curv.d, r.d0)) @ c.T
    direct = xp.einsum('xyij,kij->kxy', xp.asarray(direct), ao)
    dia = xp.einsum('xyij,kij->kxy', xp.asarray(a), ao)
    return xp.stack((direct[0]+mixed, direct[1]+pair_matrix(density, op), *dia))


def spin_rotation(mf, *, atoms=None, mass=None, g_factors=None, frozen=0, auxbasis=None,
                  c_os=1., c_ss=1., gauge='london'):
    """Return C in kHz for H = sum I_K C_K J, plus shieldings in ppm.

    Each tensor places the nuclear spin or moment first. The second
    index is rotation for C, field for shielding. The London gauge is
    the default. With gauge='common' each site uses the field-independent
    basis with the gauge origin fixed at that nucleus. Both routes
    subtract the diamagnetic shielding about the nucleus.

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
    mass, center, inverse, constants = hf._inertia(m, mass)
    with _origin(m):
        london = gauge == 'london'
        fit = None
        if auxbasis is not None:
            from ._mp2_ri_response import Interactions
            fit = Interactions(mf, auxbasis, False, magnetic=london)
        r = _Response(mf, frozen, interactions=fit, c_os=c_os, c_ss=c_ss)
        curv = Curvature(r, complex_pairs=True)
        fields = _fields(r, curv) if london else None
        values = r.xp.stack([_site(r, curv, m.atom_coord(k), fields) for k in atoms], axis=1)
    total, scf, dia, dia_scf = host(values).swapaxes(2, 3)*nist.ALPHA**2
    if not np.isfinite((total, scf, dia, dia_scf)).all():
        raise RuntimeError('nonfinite MP2 shielding')
    result = hf._spin_rotation(m, atoms, isotope, g, mass, center, inverse, constants,
                               total, dia, r.residual, 'cpu' if r.xp is np else 'gpu')
    scale = g[:, None, None]*hf.AU2KHZ/hf.PROTON_MASS
    el = -scale*((scf-dia_scf) @ inverse)
    result.update(gauge=gauge, shielding_dia=dia*1.e6, shielding_scf=scf*1.e6,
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
