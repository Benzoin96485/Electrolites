"""Equilibrium static electric response of an isodensity contour.

The dipole, multipole and surface responses use the analytic medium
kernel. For beta and Raman only the cubic medium contribution uses
density differences at fixed geometry. No displaced SCFs are performed.
"""
from copy import copy
from numbers import Integral, Real

import numpy as np

from . import _isodensity_models as models
from . import _isodensity_surface as contour
from . import _moist_raman as raman_solver
from . import isodensity_hessian as iso
from . import multipole, pressure
from ._polar_response import static_response
from ._population import array_module, host

__all__ = ['analyze', 'polarizability', 'multipoles', 'hyperpolarizability',
           'raman_response', 'raman']


def _reference(mf, tol, max_cycle):
    if (not isinstance(tol, Real) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0.
            or not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1):
        raise ValueError('use a positive tolerance and iteration count')
    if mf.mol.nelectron <= 1 or mf.mol.has_ecp() or getattr(mf.mol, 'pseudo', None):
        raise NotImplementedError('use at least two electrons and an all-electron basis')
    obj = iso._reference(mf, iso._require)
    obj.chkfile = obj.diis_file = None
    solvent, load = iso._models(obj)
    fixed = models.fixed(obj.make_rdm1(), solvent, load, obj.max_memory, surface_response=True)
    return obj, fixed


def _surface_response(mf, fixed, dm1):
    """Contract the implicit projection Jacobian with each direction."""
    z = contour.Coordinates(mf.mol)
    packed = z.pack(host(dm1))
    response = {}
    for key, v in fixed.pop('surface_jacobian').items():
        tangent = packed@v[..., z.n:].reshape(-1, packed.shape[1]).T
        response[key] = tangent.reshape(len(packed), *v.shape[:-1])
    surface = iso._surface(mf)
    response['volume'] = sum(response[key].reshape(len(packed), -1)@w.ravel()
                             for key, w in surface.volume_terms().items())
    response['total_area'] = response['area'].sum(axis=1)
    return response


def _region(load):
    """Regions of the switched pressure functional in active point order."""
    if load is None or not load.gostshyp:
        return None
    a = load.surface['area']
    region = np.zeros((len(a), 2), dtype=int)
    region[:, 0] = np.searchsorted(pressure.AREA_WINDOW, a)
    f = load.info['f']
    region[load._active, 1] = np.sign(f)*np.searchsorted(pressure.TRACE_WINDOW, abs(f))
    return region


def _sample(mf, dm, center, region, gradient):
    """Evaluate just the medium potential and explicit gradient on a trial density."""
    s, p = iso._models(mf)
    potential = np.zeros(dm.shape)
    grad = np.zeros((mf.mol.natm, 3))
    if s is not None:
        s = type(s)(mf.mol, **s.settings())
        potential += host(s.kernel(dm)[1])
    if p is not None:
        p = copy(p).reset()
        potential += host(p.kernel(dm)[1])
    surface = s._host if s is not None else p.surface
    if s is not None and p is not None and any(
            not np.array_equal(surface[key], p.surface[key])
            for key in ('anchor', 'grid_coords', 'area', 'norm_vec', 'switch_fun', 'charge_exp')):
        raise ValueError('pressure and solvent must share an isodensity contour')
    windows = (region, _region(p)) if region is not None else None
    change = iso._change(center, surface, region=windows)
    if change:
        raise ValueError(f'isodensity stencil crossed {change}, reduce the density step')
    raman_solver._regular_surface(surface)
    if gradient:
        for medium in (s, p):
            if medium is not None:
                grad += host(medium._gradient_at_surface(dm))
    return potential, grad


def _cubic(mf, fixed, dm, first, step, order, gradient):
    """Directional E_PPP and E_XPP at fixed geometry along the linear density path."""
    xp = array_module(first)
    directions = xp.einsum('ti,ijk->tjk', xp.asarray(raman_solver._DIRECTIONS), first)
    center = iso._surface(mf)
    region = _region(iso._models(mf)[1])
    f2, g2 = [], []
    for d in directions:
        def pair(k):
            a = _sample(mf, dm+k*step*d, center, region, gradient)
            b = _sample(mf, dm-k*step*d, center, region, gradient)
            return [(u-fixed[name])+(v-fixed[name]) for u, v, name in
                    zip(a, b, ('fock', 'gradient'))]

        values = pair(1)
        if order == 4:
            values = [(16.*a-b)/12. for a, b in zip(values, pair(2))]
        f2.append(values[0]/step**2)
        if gradient:
            g2.append(values[1]/step**2)
    return dict(fock=fixed['fock'], fock1=fixed['fock1'],
                fock2=np.stack(f2), gradient2=np.array(g2))


def _compute(mf, origin, tol, max_cycle, *, rank=1, cubic=False, raman=False,
             step=.0003, order=4, block_size=2048):
    if not isinstance(cubic, (bool, np.bool_)):
        raise ValueError('cubic must be boolean')
    if cubic and (not isinstance(step, Real) or isinstance(step, bool) or not np.isfinite(step)
                  or step <= 0. or not isinstance(order, Integral) or order not in (2, 4)):
        raise ValueError('use a positive density step and stencil order 2 or 4')
    origin = multipole._origin(mf, origin)
    obj, fixed = _reference(mf, tol, max_cycle)
    xp = array_module(obj.mo_coeff)
    count = 3 if rank == 1 else 9
    operators = xp.asarray(multipole._operators(obj.mol, origin)[:count])
    dm = obj.make_rdm1()
    density = dm.sum(axis=0) if dm.ndim == 3 else dm
    moments = multipole._nuclear(obj.mol, origin)[:count]
    moments -= host(xp.einsum('xij,ij->x', operators, density))
    result = dict(origin=origin, dipole=moments[:3], backend='cpu' if xp is np else 'gpu',
                  stencil_evaluations=0, displaced_scfs=0, points=fixed['points'],
                  branches=fixed['branches'], anchors=fixed['anchors'],
                  anchor=iso._surface(obj)['anchor'].copy())
    with iso._response_model(obj, fixed) as (bare, reaction):
        field = static_response(bare, operators, xp, tol, max_cycle)
        first = sum(field['dms'])
        alpha = -host(xp.einsum('xij,yij->xy', operators, first))
        symmetric = .5*(alpha+alpha.T)
        result.update(polarizability=symmetric[:3, :3], field_residual=field['residual'],
                      reciprocity_error=float(abs(alpha-alpha.T).max()),
                      density_response=host(first), medium_response=host(reaction(first)),
                      surface_response=_surface_response(obj, fixed, first))
        if rank == 2:
            result.update(quadrupole=moments[3:], **multipole._response_blocks(symmetric))
        if cubic:
            kind = multipole._cubic_kind(bare, block_size)
            terms = _cubic(obj, fixed, density, first, step, order, raman)
            orbital = -multipole._third(bare, field, kind, xp, block_size)
            medium = -raman_solver._tensor(np.einsum('tij,xij->tx', terms['fock2'], host(first)))
            beta = orbital+medium
            if not np.isfinite(beta).all():
                raise FloatingPointError('nonfinite isodensity first hyperpolarizability')
            result.update(hyperpolarizability=beta, step=step, order=order,
                          beta_terms=dict(orbital_xc=orbital, medium=medium),
                          stencil_evaluations=6*order,
                          permutation_error=float(abs(beta-beta.transpose(1, 0, 2)).max()))
            if raman:
                second = raman_solver.calculate(bare, field, None, tol, max_cycle, block_size,
                                                 contour=terms)
                other = second.pop('hyperpolarizability')
                result.update(**second, density_beta=other,
                              beta_difference=float(abs(beta-other).max()),
                              translation=float(abs(second['derivative'].sum(axis=0)).max()))
    return result


def analyze(mf, *, origin=None, tol=1.e-10, max_cycle=80, cubic=False,
            step=.0003, order=4, block_size=2048):
    """Analytic static polarizability and field-induced motion of the contour.

    All results are host arrays in atomic units. The field is the first
    axis of density and surface derivatives. The anchor array identifies
    the reference Lebedev site of every active point. With cubic=True only the
    third medium derivative for beta uses a density stencil.
    """
    return _compute(mf, origin, tol, max_cycle, cubic=cubic, step=step, order=order,
                    block_size=block_size)


def polarizability(mf, *, origin=None, tol=1.e-10, max_cycle=80):
    """Analytic equilibrium 3 by 3 dipole polarizability, in bohr cubed."""
    return analyze(mf, origin=origin, tol=tol, max_cycle=max_cycle)['polarizability']


def multipoles(mf, *, origin=None, tol=1.e-10, max_cycle=80):
    """Analytic dipole and quadrupole response in multipole.py component order."""
    return _compute(mf, origin, tol, max_cycle, rank=2)


def hyperpolarizability(mf, *, origin=None, tol=1.e-10, max_cycle=80,
                        step=.0003, order=4, block_size=2048):
    """Static beta by the 2n+1 rule with a semi-numerical medium term."""
    return analyze(mf, origin=origin, tol=tol, max_cycle=max_cycle, cubic=True,
                   step=step, order=order, block_size=block_size)['hyperpolarizability']


def raman_response(mf, *, tol=1.e-10, max_cycle=80, step=.0003, order=4, block_size=2048):
    """Cartesian d alpha/dX and beta with a semi-numerical medium term.

    Two coupled orbital solves use the analytic kernel. A fixed-geometry
    density stencil supplies the two third derivatives of the medium
    energy. The Raman axes are atom, displacement, field, field.
    """
    return _compute(mf, None, tol, max_cycle, cubic=True, raman=True, step=step,
                    order=order, block_size=block_size)


def raman(mf, hessian=None, *, mass=None, laser_nm=None, temperature=298.15, **kwargs):
    """Static Raman activities using the analytic equilibrium nuclear Hessian."""
    from .vibrations import raman_modes
    result = raman_response(mf, **kwargs)
    if hessian is None:
        hessian = iso.kernel(mf)
    result.update(raman_modes(mf.mol, hessian, result['derivative'], mass=mass,
                              laser_nm=laser_nm, temperature=temperature))
    return result
