"""Analytic orbital magnetizability of closed-shell MP2 and RI-MP2 (D04, I04)."""
import numpy as np

from ._mp2_vcd import _Response, _rotate
from ._mp2_vcd_hessian import Curvature, pair_matrix as _pair
from ._nuclear_response import _origin
from ._population import host, real_array
from .magnetizability import AU2SI, _masses

__all__ = ['kernel']


def _langevin(r, d, rr):
    xp = r.xp
    ao = r.c @ d @ r.c.T
    y = xp.einsum('xpq,qp->x', rr, ao).reshape(3, 3)
    return .25*(y-xp.eye(3)*y.trace())


def _common_first(r, curv, point):
    xp, c, m = r.xp, r.c, r.mol
    with m.with_common_orig(point):
        bare = -.5*xp.asarray(m.intor('int1e_cg_irxp', 3, hermi=2))
    return _odd_fields(r, curv, c.T @ bare @ c)


def _odd_fields(r, curv, dh):
    """Responses to imaginary operators on a field-independent orbital basis."""
    xp = r.xp
    u, density, t = (xp.stack(items) for items in
                     zip(*(r.field(op, True) for op in dh), strict=True))
    # dC/dB = i C U with U symmetric. Acting twice on the same
    # coefficient index cancels the second normalization derivative.
    # In dG/i the bra and ket contributions have opposite signs.
    w = []
    for x, op in zip(u, dh, strict=True):
        h1 = op + r.h @ x-x.T @ r.h
        g1 = -_rotate(r.g, x, sign=-1)
        w.append(curv.w(h1, g1))
        del g1
    return dh, u, density, t, xp.stack(w)


def _common(r, curv, point):
    dh, u, density, t, w = _common_first(r, curv, point)
    with r.mol.with_common_orig(point):
        rr = r.xp.asarray(r.mol.intor('int1e_rr', comp=9))
    mixed = _pair(u, 2*dh @ curv.d) + _pair(w, u)
    mixed += 2*_pair(r.weight(t), t*r.den)
    dia = _langevin(r, curv.d, rr)
    scf = _langevin(r, r.d0, rr)-_pair(density, dh)
    return dia, -mixed, scf


def kernel(mf, *, frozen=0, auxbasis=None, origin=None, c_os=1., c_ss=1.,
           gauge='common', ecp_path=None):
    """Return the orbital magnetizability -d²E/dB² in atomic units.

    Specify canonical, closed-shell RHF orbitals and optionally freeze
    leading occupied orbitals. For RI-MP2 give a correlation auxiliary
    basis or 'auto' separately from any RI-J or RI-JK reference fit.
    c_os and c_ss are fixed weights on the two MP2 energy components.
    Scalar molecular ECPs require gauge='london' and ecp_path='center'
    or 'straight' for the nonlocal potential. The result includes only
    the explicit electrons. Frozen orbitals are counted in that space.

    The magnetic origin is a point in bohr, the center of mass by default.
    The default common gauge retains an origin dependence in a finite
    basis. For gauge='london' this point only defines the diamagnetic
    term and its complement. The total tensor is origin independent.
    The signed explicit and response terms separate bare integral and
    metric derivatives from first-order orbital and amplitude changes.
    The result includes SCF and correlation terms, the diamagnetic
    and paramagnetic parts, ascending principal values and isotropic_si
    in 10^-30 J/T². AO integrals are on the host. MO contractions and
    response solves use the SCF array backend. Results are on the host.
    """
    m = mf.mol
    if gauge not in ('common', 'london'):
        raise ValueError("gauge must be 'common' or 'london'")
    if ecp_path is not None and gauge != 'london':
        raise ValueError("ecp_path requires gauge='london'")
    if ecp_path is None and len(m._ecpbas):
        raise NotImplementedError("scalar ECPs require gauge='london' and ecp_path")
    if origin is None:
        mass = _masses(m, None)
        xyz = m.atom_coords()
        origin = mass @ xyz/mass.sum() if mass.sum() > 0 else xyz.mean(axis=0)
    point = real_array(np, host(origin), 'origin')
    if point.shape != (3,):
        raise ValueError('origin must be three Cartesian coordinates in bohr')
    with _origin(m):
        london = gauge == 'london'
        fit = None
        if auxbasis is not None:
            from ._mp2_ri_response import Interactions
            fit = Interactions(mf, auxbasis, False, magnetic=london)
        r = _Response(mf, frozen, interactions=fit, c_os=c_os, c_ss=c_ss,
                      work_arrays=24 if london else 13, ecp_path=ecp_path)
        curv = Curvature(r, complex_pairs=True)
        if london:
            from ._mp2_london import curvature
            explicit, response, scf = map(host, curvature(r, curv))
            with m.with_common_orig(point):
                rr = r.xp.asarray(m.intor('int1e_rr', comp=9))
            dia = host(_langevin(r, curv.d, rr))
        else:
            explicit, response, scf = map(host, _common(r, curv, point))
            dia = explicit
    total = explicit+response
    asymmetry = float(np.max([abs(t-t.T).max() for t in (total, scf, dia)]))
    if not np.isfinite(asymmetry) or asymmetry > 1.e-7:
        raise RuntimeError(f'asymmetric MP2 magnetic curvature ({asymmetry:.3g})')
    total, scf, dia = [.5*(x+x.T) for x in (total, scf, dia)]
    iso = float(total.trace()/3)
    out = dict(total=total, diamagnetic=dia, paramagnetic=total-dia,
               explicit=explicit, response=response, scf=scf, corr=total-scf,
               origin=point.copy(), gauge=gauge,
               principal=np.linalg.eigvalsh(total), isotropic=iso, isotropic_si=iso*AU2SI,
               asymmetry=asymmetry, e_corr=r.emp2, frozen=r.frozen, c_os=r.c_os, c_ss=r.c_ss,
               response_residual=r.residual, canonical_residual=r.canonical,
               backend='cpu' if r.xp is np else 'gpu')
    if ecp_path is not None:
        out['ecp_path'] = ecp_path
    return out
