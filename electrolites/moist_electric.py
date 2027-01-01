"""Static electric response of a solute on fixed-radius and native DRACO cavities."""
from numbers import Integral, Real

import numpy as np
from pyscf import lib

from . import isodensity_hessian as iso
from . import moist, moist_hessian, multipole, pressure
from ._polar_response import static_response
from ._population import array_module, host
from ._static_medium_response import _interface_tangents, _normal_action

__all__ = ['analyze', 'polarizability', 'hyperpolarizability', 'raman_response', 'raman']


def _reference(mf):
    if mf.mol.nelectron <= 1 or mf.mol.has_ecp() or getattr(mf.mol, 'pseudo', None):
        raise NotImplementedError('use at least two electrons and an all-electron basis')
    solvent = getattr(mf, 'with_solvent', None)
    if isinstance(solvent, moist._Continuum) and solvent.radii is not None:
        from . import draco_hessian
        if not solvent.equilibrium_solvation:
            raise NotImplementedError('equilibrium DRACO response required')
        obj = draco_hessian._reference(mf, 'response')
    else:
        obj = iso._reference(mf, moist_hessian._require)
    obj.chkfile = obj.diis_file = None
    return obj


def _interface(solvent):
    """Keep the SLIC factorization fixed at the reference density."""
    model = solvent.model
    if not isinstance(model, moist._Interface):
        return None
    v, vn = solvent._fields
    q = model.charges(v, vn)
    _, h1, h2, c, jac, _ = model._linear(q, vn)
    solve = moist._lu(model.xp, jac)
    return solve, q, solve(.5*v, 1), h1, h2, c


def _cyclic(a):
    return a+a.transpose(1, 2, 0)+a.transpose(2, 0, 1)


def _slic_cubic(solvent, interface, dm1):
    """Third density derivative of the stationary SLIC Lagrangian."""
    model, xp = solvent.model, solvent._xp
    _, q, y, h1, h2, _ = interface
    dv, dvn = solvent._potential(dm1)
    dq, de, _, dy = _interface_tangents(model, interface, dv.T, dvn.T)
    # h = a tanh(b E - g) + mu. Its third derivative needs h' through h''.
    _, b, g, _ = model.shape
    t = xp.tanh(-b*(solvent._fields[1]+model.t @ q)-g)
    h3 = -2.*b*b*(1.-3.*t*t)*h1
    # On a linear trial path only -y R''' and -sum(cyclic) y' R'' remain.
    def triple(a, v, w):
        return xp.einsum('gi,gj,gk->ijk', a, v, w)

    value = triple((y*q*h3)[:, None]*de, de, de)
    value += _cyclic(triple(h2[:, None]*(y[:, None]*dq+q[:, None]*dy), de, de))
    cross = triple(h1[:, None]*dy, dq, de)
    value += _cyclic(cross+cross.swapaxes(1, 2))
    return host(2.*moist.TWO_PI*model.f*value)


def _pressure_cubic(load, dm, dm1):
    """Differentiate the switched GOSTSHYP moment ratio at fixed geometry."""
    _, density = load._total(dm)
    g, f = load._moments(density[None])[:, 0]
    dg, df = load._moments(dm1)
    _, _, r2, r3 = load._weight*pressure._reciprocal(f, load.suppress_negative, third=True)
    return (np.einsum('ig,jg,kg->ijk', g*r3*df, df, df)
            + _cyclic(np.einsum('ig,jg,kg->ijk', r2*dg, df, df)))


def _kernel(solvent, interface):
    def action(dms):
        batch = dms.reshape(-1, solvent.mol.nao, solvent.mol.nao)
        return _normal_action(solvent, interface, batch).reshape(dms.shape)

    return lib.temporary_env(solvent, **({'_B_dot_x': action} if solvent.model.normal else {}))


def _response(mf, r, xp, tol, max_cycle):
    if (not isinstance(tol, Real) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0.
            or not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1):
        raise ValueError('use a positive tolerance and iteration count')
    solvent = mf.with_solvent
    interface = _interface(solvent)
    with _kernel(solvent, interface):
        return static_response(mf, r, xp, tol, max_cycle), interface


def analyze(mf, *, origin=None, tol=1.e-10, max_cycle=80, cubic=True, block_size=4096):
    """Relaxed solute dipole, static alpha and optional first hyperpolarizability.

    The field couples to the solute nuclei and electrons. The continuum and
    pressure follow the density self-consistently. Return host arrays in
    atomic units. The field origin is a fixed vector in bohr, default zero.
    """
    if not isinstance(cubic, (bool, np.bool_)):
        raise ValueError('cubic must be boolean')
    obj = _reference(mf)
    xp = array_module(obj.mo_coeff)
    if cubic:
        kind = multipole._cubic_kind(obj, block_size)
    origin = multipole._origin(obj, origin)
    with obj.mol.with_common_orig(origin):
        r = xp.asarray(obj.mol.intor_symmetric('int1e_r', comp=3))
    field, interface = _response(obj, r, xp, tol, max_cycle)
    dm1 = sum(field['dms'])
    dm = obj.make_rdm1()
    density = dm.sum(axis=0) if dm.ndim == 3 else dm
    dipole = obj.mol.atom_charges() @ (obj.mol.atom_coords()-origin)
    dipole -= host(xp.einsum('xij,ij->x', r, density))
    alpha = -host(xp.einsum('xij,yij->xy', r, dm1))
    result = dict(origin=origin, dipole=dipole, polarizability=.5*(alpha+alpha.T),
                  field_residual=field['residual'], reciprocity_error=float(abs(alpha-alpha.T).max()),
                  backend='cpu' if xp is np else 'gpu')
    if cubic:
        beta = -multipole._third(obj, field, kind, xp, block_size)
        terms = dict(orbital_xc=beta)
        if interface is not None:
            terms['slic'] = -_slic_cubic(obj.with_solvent, interface, dm1)
        load = getattr(obj, 'with_pressure', None)
        if load is not None and load.gostshyp:
            terms['gostshyp'] = -_pressure_cubic(load, dm, dm1)
        total = sum(terms.values())
        if not np.isfinite(total).all():
            raise FloatingPointError('nonfinite medium hyperpolarizability')
        result.update(hyperpolarizability=total, beta_terms=terms)
    return result


def polarizability(mf, *, origin=None, tol=1.e-10, max_cycle=80):
    """Static solute polarizability in atomic units, shape (3, 3)."""
    return analyze(mf, origin=origin, tol=tol, max_cycle=max_cycle, cubic=False)['polarizability']


def hyperpolarizability(mf, *, origin=None, tol=1.e-10, max_cycle=80, block_size=4096):
    """Static first hyperpolarizability in atomic units, shape (3, 3, 3)."""
    return analyze(mf, origin=origin, tol=tol, max_cycle=max_cycle,
                   block_size=block_size)['hyperpolarizability']


def raman_response(mf, *, tol=1.e-10, max_cycle=80, block_size=2048):
    """Analytic Cartesian d alpha/dR from two orders of field response.

    Also return beta from the second-order density. The derivative has
    axes (atom, displacement, field, field). For native DRACO, return
    fixed_radii, radius_derivative (radius, field, field), radius_jacobian
    (radius, atom, xyz), and radius_response. All quantities are in au.
    """
    from . import _moist_raman
    obj = _reference(mf)
    margin = None
    if obj.with_solvent.radii is None:
        _moist_raman._regular_surface(obj.with_solvent._host)
    else:
        from ._draco_surface import topology
        _, margin = topology(obj.with_solvent)
    xp = array_module(obj.mo_coeff)
    multipole._cubic_kind(obj, block_size)
    with obj.mol.with_common_orig((0., 0., 0.)):
        r = xp.asarray(obj.mol.intor_symmetric('int1e_r', comp=3))
    field, interface = _response(obj, r, xp, tol, max_cycle)
    with _kernel(obj.with_solvent, interface):
        result = _moist_raman.calculate(obj, field, interface, tol, max_cycle, block_size)
    alpha = -host(xp.einsum('xij,yij->xy', r, sum(field['dms'])))
    if margin is not None:
        result.update(minimum_margin=margin)
    result.update(polarizability=.5*(alpha+alpha.T), field_residual=field['residual'],
                  backend='cpu' if xp is np else 'gpu', stencil_evaluations=0,
                  translation=float(abs(result['derivative'].sum(axis=0)).max()))
    return result


def raman(mf, hessian=None, *, mass=None, laser_nm=None, temperature=298.15, **kwargs):
    """Static Raman activities on fixed-radius or native DRACO cavities.

    For SMD the nuclear Hessian includes fourth-order differences of the
    geometry-only CDS gradient. Report those evaluations separately.
    """
    from .vibrations import raman_modes
    out = raman_response(mf, **kwargs)
    out['cds_stencil_evaluations'] = 0
    if hessian is None:
        if mf.with_solvent.radii is None:
            hessian = moist_hessian.kernel(mf)
        else:
            from . import draco_hessian
            h = draco_hessian.analyze(mf, order=4)
            hessian = h['hessian']
            out['cds_stencil_evaluations'] = h['stencil_evaluations']
    out.update(raman_modes(mf.mol, hessian, out['derivative'], mass=mass,
                           laser_nm=laser_nm, temperature=temperature))
    return out
