"""Closed-shell MP2 chemical shielding and off-nucleus probes (D04, I05)."""
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import mp2_magnetizability as mag
from . import nmr
from ._mp2_nuclear_probe import exponents
from ._mp2_vcd import _Response
from ._mp2_vcd_hessian import Curvature, pair_matrix
from ._nuclear_response import _origin
from ._population import host

__all__ = ['kernel', 'nics']


def _fields(r, curv, origin):
    """Retain one magnetic response for all moments sharing an origin."""
    if origin is not None:
        return mag._common_first(r, curv, origin)[1:]
    from ._mp2_london import first

    _, u, t, _, w, _, _ = first(r, curv)
    density = u @ r.d0-r.d0 @ u.swapaxes(1, 2)
    return u, density, t, w


def _common_dia(m, point, origin):
    with m.with_rinv_origin(point), m.with_common_orig(origin):
        a = m.intor('int1e_cg_a11part', comp=9).reshape(3, 3, m.nao, m.nao)
    return a-np.eye(3)[:, :, None, None]*np.einsum('xxij->ij', a)


def _site(r, curv, point, origin, fields, ao, local):
    """Mixed field-moment curvature. Spin-rotation uses a local subtraction."""
    m, xp, c = r.mol, r.xp, r.c
    if origin is None:
        direct, h = nmr._shielding_operators(m, point)
    else:
        direct = _common_dia(m, point, origin)
        with m.with_rinv_origin(point):
            h = m.intor_asymmetric('int1e_prinvxp', 3)
    u, density, t, w = fields
    # The electronic moment has the opposite sign to the nuclear field.
    # In both cases dh/dm is imaginary and enters divided by i.
    op = -c.T @ xp.asarray(h) @ c
    y, _, ty = (xp.stack(z) for z in zip(*(r.field(k, True) for k in op), strict=True))
    # Only the field changes the AO overlap. Its metric contributions
    # cancel using U_B^T-U_B = S_B and U_m^T = U_m.
    mixed = pair_matrix(u, 2*op @ curv.d)+pair_matrix(w, y)
    mixed += 2*pair_matrix(r.weight(t), ty*r.den)
    dia = xp.einsum('xyij,kij->kxy', xp.asarray(direct), ao)
    total = dia[0]+mixed
    scf = dia[1]+pair_matrix(density, op)
    if local and origin is None:
        dia = xp.einsum('xyij,kij->kxy', xp.asarray(_common_dia(m, point, point)), ao)
    return xp.stack((total, scf, *dia))


def _response(mf, coords, origin, frozen, auxbasis, c_os, c_ss, *, zeta, local=False):
    """For a site gauge use one origin per target. None selects London orbitals."""
    london = origin is None
    fit = None
    if auxbasis is not None:
        from ._mp2_ri_response import Interactions
        fit = Interactions(mf, auxbasis, False, magnetic=london)
    r = _Response(mf, frozen, interactions=fit, c_os=c_os, c_ss=c_ss)
    curv = Curvature(r, complex_pairs=True)
    ao = r.c @ r.xp.stack((curv.d, r.d0)) @ r.c.T
    shared = london or origin.ndim == 1
    fields = _fields(r, curv, origin) if shared else None
    values = []
    for point, width in zip(coords, zeta, strict=True):
        if not shared:
            fields = _fields(r, curv, point)
        # Apply the same distribution to PSO, explicit field-moment
        # terms, London phase derivatives and the local subtraction.
        with r.mol.with_rinv_zeta(width):
            values.append(_site(r, curv, point, origin if shared else point, fields, ao, local))
    tensors = host(r.xp.stack(values, axis=1))
    if not np.isfinite(tensors).all():
        raise RuntimeError('nonfinite MP2 shielding')
    return r, tensors


def _atoms(values):
    atoms = list(values)
    if any(not isinstance(i, Integral) or isinstance(i, bool) for i in atoms):
        raise ValueError('use zero-based atom indices')
    return atoms


def kernel(mf, atoms=None, *, points=None, origin='giao', frozen=0, auxbasis=None,
           c_os=1., c_ss=1., magnetization='point'):
    """Orbital shielding in ppm, indexed by site, field and magnetic moment.

    Provide zero-based atoms (default all), or points in bohr. The default
    origin selects London orbitals. A common origin can be a Cartesian vector
    in bohr, 'charge' for the electronic centroid, 'nuclear' for the nuclear
    charge centroid, or 'site' for a separate origin at each probe.

    magnetization specifies a point (default), 'charge' for the nuclear
    charge model, or a positive Gaussian exponent in bohr**-2. Override
    selected atoms with a mapping by atom index. For free points use a
    point or Gaussian, with mapping keys indexing the supplied points.

    Use canonical closed-shell RHF orbitals. A correlation auxiliary basis
    selects RI-MP2, with optional RI-J or RI-JK SCF. frozen counts leading
    occupied orbitals. c_os and c_ss are fixed spin-component weights.
    """
    from .epr_response import _origin as common

    m = mf.mol
    atoms, coords = nmr._points(m, None if atoms is None else _atoms(atoms), points)
    if atoms is None:
        zeta = exponents(m, magnetization, 'magnetization', points=coords)
    else:
        zeta = exponents(m, magnetization, 'magnetization')[atoms]
    with _origin(m):
        if isinstance(origin, str) and origin == 'giao':
            point = None
        elif isinstance(origin, str) and origin == 'site':
            point = coords
        else:
            if isinstance(origin, str) and origin not in ('charge', 'nuclear'):
                raise ValueError('invalid shielding origin')
            dm = host(mf.make_rdm1()) if isinstance(origin, str) and origin == 'charge' else None
            point = common(m, dm, None, origin)
        r, tensors = _response(mf, coords, point, frozen, auxbasis, c_os, c_ss, zeta=zeta)
    total, scf, dia, scf_dia = tensors*nmr.PPM
    return dict(atoms=atoms, coords=coords, origin=point, magnetization_exponents=zeta,
                total=total, isotropic=np.trace(total, axis1=1, axis2=2)/3,
                dia=dia, para=total-dia, scf=scf, corr=total-scf,
                scf_dia=scf_dia, scf_para=scf-scf_dia,
                corr_dia=dia-scf_dia, corr_para=(total-scf)-(dia-scf_dia),
                e_corr=r.emp2, e_tot=float(mf.e_tot)+r.emp2, frozen=r.frozen,
                c_os=r.c_os, c_ss=r.c_ss, canonical_residual=r.canonical, residual=r.residual,
                backend='cpu' if r.xp is np else 'gpu')


def nics(mf, ring, heights=(0., 1.), **kwargs):
    """Nucleus-independent chemical shifts in ppm, with separate SCF and MP2 terms.

    Use zero-based ring atoms. Heights are signed distances in angstrom
    along the normal of the least-squares plane. Other options follow kernel.
    """
    ring = _atoms(ring)
    if len(set(ring)) != len(ring) or min(ring, default=-1) < 0 or max(ring) >= mf.mol.natm:
        raise ValueError('expected distinct zero-based ring atoms')
    center, normal = nmr.ring_plane(mf.mol.atom_coords()[ring])
    h = np.atleast_1d(np.asarray(heights, dtype=float))
    if h.ndim != 1 or not len(h) or not np.isfinite(h).all():
        raise ValueError('expected finite heights in angstrom')
    x = kernel(mf, points=center+h[:, None]/nist.BOHR*normal, **kwargs)

    def shifts(t):
        iso = -np.trace(t, axis1=1, axis2=2)/3
        zz = -normal @ t @ normal
        return dict(tensor=-t, iso=iso, zz=zz, in_plane=(3*iso-zz)/2)

    return dict(heights=h, center=center, normal=normal, coords=x['coords'],
                **shifts(x['total']), scf=shifts(x['scf']), corr=shifts(x['corr']),
                magnetization_exponents=x['magnetization_exponents'],
                residual=x['residual'], backend=x['backend'], origin=x['origin'])
