"""Analytic nuclei, field and pressure derivatives of an isolated pressure TD root.

See docs/M3_PRESSURE_TD_HESSIAN.md. Use pressure_td.solve() first.
"""
from copy import copy
from numbers import Integral, Real

import numpy as np

from . import (_td_reference, _td_resolvent, _td_response, _utd_response, _utd_second,
               excited_population, multipole, pressure_td, tda_hessian, tda_response, utd_hessian)
from ._population import host
from ._pressure_td_surface import Stationary

__all__ = ['analyze', 'kernel', 'operators', 'multipoles', 'polarizability', 'vibrational', 'path']


def _check(result, state, min_gap, root_tol, max_memory):
    if not isinstance(result, pressure_td.PressureTD):
        raise TypeError('supply a result from pressure_td.solve')
    if isinstance(state, bool) or not isinstance(state, Integral) or not 1 <= state <= len(result.e):
        raise ValueError('choose a computed one-based state')
    if max_memory is None:
        max_memory = result._bare._scf.max_memory
    if not all(pressure_td._positive(x) for x in (min_gap, root_tol, max_memory)):
        raise ValueError('use positive finite tolerances and memory limit')
    result._check()
    field = result._field
    xp, dm = field.model._total(result._bare._scf.make_rdm1())
    if xp is not field.xp or not xp.allclose(dm, field.dm, rtol=0., atol=1.e-10):
        raise ValueError('stale pressure density, solve again')
    if result._field.pcm is not None:
        from . import _tda_cpcm
        _, pcm = _tda_cpcm.prepare(result._original, unrestricted=result.singlet is None)
        if pcm.transition != result._field.pcm.transition:
            raise ValueError('stale optical dielectric, solve again')
    return max_memory


def _workspace(result, work, nf, nuclear, memory):
    """Include Gaussian blocks, spin sums, the surface and the response work."""
    model, pcm = result._field.model, result._field.pcm
    m = nf+(3*model.mol.natm if nuclear else 0)
    n, g = model.mol.nao, len(model._active)
    work += 8.e-6*((48*m+140)*n*n+g*(n*(n+1)+160+24*m))
    if nuclear:
        work += 8.e-6*(12*m+220)*model.mol.nao_cart()**2
        work += min(240., .2*memory)+min(256., .2*memory)
    if pcm is not None:
        work += pcm.workspace(True, nfields=nf, fixed=not nuclear)
    if work > memory:
        raise MemoryError(f'estimated pressure TD Hessian workspace {work:.1f} MB exceeds max_memory')
    if result._field.xp is not np:
        from . import _tda_gpu
        _tda_gpu.check_memory(work)
    return work


def _restricted(result, state, nuclear, fields, nf, min_gap, root_tol, memory):
    block, field = result._block_size, result._field
    td, amps, _, work = _td_reference.prepare(
        result._bare, state, block, root_tol, memory, second=True, nfields=nf,
        fixed=not nuclear, tda_only=False)
    work = _workspace(result, work, nf, nuclear, memory)
    xp, occ, _, _, _, tda = amps
    mf = td._scf
    c = mf.mo_coeff
    operator = spectrum = charge = None
    if tda:
        # orbital_blocks uses ai ordering and the TDA resolvent takes ia.
        a, _ = _td_resolvent.orbital_blocks(mf, result.singlet, field)
        ids = xp.arange(len(a)).reshape(amps[3].shape).T.ravel()
        operator = a[ids[:, None], ids]
    else:
        spectrum, amps = _td_resolvent.refine(mf, result.singlet, amps, field, min_gap, root_tol)
    q = 2*c[:, occ == 0] @ amps[3] @ c[:, occ > 0].T if result.singlet else xp.zeros_like(field.dm)

    def solve(response, o, v, gap, rhs):
        nonlocal charge
        charge = tda_hessian._charge_matrix(tda_hessian._bounded_response(mf, response), o, v, gap)
        return xp.linalg.solve(charge.T, -rhs.ravel()).reshape(gap.shape)

    r = _td_response.quadratic(td, amps, block_size=block, root_tol=root_tol, solvent=field,
                               orbital_solver=solve, extra_source=field.third(q))
    gradient = tda_hessian._reference_gradient(td, r, block, field.pcm, not nuclear)
    dm = xp.stack((r.ground, r.difference, q))[None]
    surface = Stationary(result, dm, fields, nuclear, memory, operator)
    return surface, (gradient, mf, amps, r, work, field.pcm, charge, spectrum)


def _unrestricted(result, state, nuclear, fields, nf, min_gap, root_tol, memory):
    block, field = result._block_size, result._field
    _, c, occ, _, amps, tda = excited_population._fixed(result._bare, state)
    td, _, work = _utd_response.prepare(result._bare, c, occ, tda, block_size=block, derivatives=True,
                                        second=True, nfields=nf, fixed=not nuclear, max_memory=memory)
    work = _workspace(result, work, nf, nuclear, memory)
    kind, exchange = _td_response._functional(td._scf)
    # Keep the factored orbital matrix. Perturbed MO frames belong to this call.
    space = copy(result._space)
    root = _utd_second.Root(td, state, space, amps, tda, min_gap, root_tol)
    root.relax(td, field, block, root_tol, extra_source=field.third)
    if not nuclear and field.pcm is not None:
        field.pcm.potentials(root.d.sum(axis=0), root.delta.sum(axis=0), root.p.sum(axis=0)/np.sqrt(2.))
    dm = field.xp.stack((root.d, root.delta, root.p), axis=1)
    surface = Stationary(result, dm, fields, nuclear, memory)
    return surface, (td, root, kind, exchange, field.pcm, work)


def _second(result, state, fields, *, nuclear=False, origin=None, min_gap=1.e-6,
            root_tol=1.e-7, max_memory=None):
    memory = _check(result, state, min_gap, root_tol, max_memory)
    xp, pcm = result._field.xp, result._field.pcm
    if isinstance(fields, (list, tuple)):
        fields = xp.asarray(host(fields))
    if getattr(fields, 'ndim', 0) == 4:
        if result.singlet is not None or fields.shape[0] != 2 or nuclear:
            raise ValueError('separate spin fields require a fixed UHF/UKS reference')
        fields = xp.stack([tda_response._check_fields(result._bare, f) for f in fields])
    else:
        fields = tda_response._check_fields(result._bare, fields)
    if nuclear:
        tda_response._field_free(result._bare, origin)
    original = result._original
    eq = pcm is not None and (original.equilibrium_solvation if xp is np else
                              original.with_solvent.equilibrium_solvation)
    nparam = 2 if pcm is None else (3 if eq else 4)
    n = fields.shape[-3]
    nf = n+nparam
    prepare = _unrestricted if result.singlet is None else _restricted
    surface, data = prepare(result, state, nuclear, fields, nf, min_gap, root_tol, memory)
    # Parameter perturbations have no bare one-body AO potential.
    # Their explicit Fock and transition sources come from the two surfaces.
    ops = xp.zeros((*fields.shape[:-3], nf, *fields.shape[-2:]))
    ops[..., :n, :, :] = fields

    def mixed(mol, dm):
        cross = xp.zeros((3*mol.natm, nf))
        cross[:, :3] = tda_response._electronic_derivative(mol, dm, origin)
        return cross

    args = dict(fields=ops, field_derivative=mixed if nuclear else None, pressure=surface)
    td = result._original
    if result.singlet is None:
        out = utd_hessian._assemble(td, state, result._block_size, data, **args)
    else:
        out = tda_hessian._assemble(td, state, min_gap, result._block_size, root_tol,
                                    data, full=not result.tda, **args)
    if nuclear:
        f, h = out.pop('field_gradient'), out.pop('field_hessian')
        cross = out.pop('mixed_hessian')
    else:
        f, h = out.pop('gradient'), out.pop('hessian')
        cross = None
    m = surface.nuclear
    out.update(tda=result.tda, singlet=result.singlet, pressure=surface.details,
               fock_residual=result.fock_residual, energy=result._scf_energy+out['excitation'])
    if pcm is not None:
        out['cpcm'].update(surface.solvation)
    if xp is not np:
        out['host_terms'].extend(['pressure_integrals', 'surface_moments'])
        if nuclear:
            out['host_terms'].append('pressure_surface_derivatives')
    # Ground derivatives are contractions of the unrelaxed field operators
    # with the first SCF density response. Check reciprocity including all
    # independent pressure and dielectric controls before slicing the arrays.
    if fields.ndim == 4:
        gg = host(xp.einsum('skij,sij->k', fields, surface.dm[:, 0]))
    else:
        gg = host(xp.einsum('kij,ij->k', fields, surface.ground_dm))
    gh = np.vstack((surface.ground_fields[:, m:], surface.ground[:, m:]))
    error = float(abs(gh-gh.T).max())
    if not error <= 1.e-7:
        raise RuntimeError(f'inconsistent ground field response {error=}')
    g2 = .5*(gh+gh.T)
    out.update(ground_asymmetry=error)
    if not nuclear:
        out.update(gradient=f[:n], hessian=h[:n, :n], ground_gradient=gg,
                   ground_hessian=g2[:n, :n], excitation_gradient=f[:n]-gg,
                   excitation_hessian=h[:n, :n]-g2[:n, :n])
    total, ground = [], []
    for name in surface.names:
        rates = dict.fromkeys(('gostshyp', 'pv', 'static', 'optical'), 0.)
        rates[name] = 1.
        slope = pressure_td.slopes(out, **rates)
        total.append(slope['total'])
        ground.append(slope['ground'])
    params = dict(names=tuple(surface.names), gradient=np.array(total), hessian=h[n:, n:],
                  field=h[n:, :n], ground_gradient=np.array(ground), ground_hessian=g2[n:, n:],
                  ground_field=g2[n:, :n])
    if nuclear:
        params.update(geometry=cross[:, n:].T.reshape(nparam, -1, 3),
                      ground_geometry=surface.ground[:, :m].reshape(nparam, -1, 3))
    for key in ('gradient', 'hessian', 'field', 'geometry'):
        if key in params:
            params['excitation_'+key] = params[key]-params['ground_'+key]
    out['parameters'] = params
    if origin is not None:
        mol = result.mol
        moment = multipole._nuclear(mol, origin)[:n]
        out.update(origin=origin, dipole=moment-f[:n], dipole_dipole=-h[:n, :n],
                   ground_dipole=moment-gg, ground_dipole_dipole=-g2[:n, :n])
        if nuclear:
            nuc = mol.atom_charges()[:, None, None]*np.eye(3)
            out['dipole_derivative'] = nuc-cross[:, :3].reshape(-1, 3, 3)
            geom = tda_response._electronic_derivative(mol, surface.ground_dm, origin)
            out['ground_dipole_derivative'] = nuc-(host(geom)+surface.ground_fields[:, :m].T).reshape(-1, 3, 3)
        else:
            out['gradient'] -= moment
            out['ground_gradient'] -= moment
    return out


def analyze(result, state=1, *, origin=None, nuclear=True, min_gap=1.e-6, root_tol=1.e-7,
            max_memory=None):
    """Total nuclear Hessian, atomic polar tensors and static response in atomic units.

    Use an isolated one-based root from pressure_td.solve(). nuclear=False
    skips the geometry blocks. The fixed origin is in bohr. parameters
    contains derivatives in independent pressures (GPa) and, for C-PCM,
    dielectric constants. See path() for directional derivatives.
    """
    if not isinstance(nuclear, (bool, np.bool_)):
        raise ValueError('nuclear must be boolean')
    if not isinstance(result, pressure_td.PressureTD):
        raise TypeError('supply a result from pressure_td.solve')
    origin = multipole._origin(result._bare._scf, origin)
    with result.mol.with_common_orig(origin):
        fields = result.mol.intor_symmetric('int1e_r', comp=3)
    return _second(result, state, fields, nuclear=nuclear, origin=origin, min_gap=min_gap,
                   root_tol=root_tol, max_memory=max_memory)


def kernel(result, state=1, **kwargs):
    """Total excited-state Hessian, (atom, atom, xyz, xyz) in Eh/bohr²."""
    return analyze(result, state, nuclear=True, **kwargs)['hessian']


def operators(result, fields, state=1, *, min_gap=1.e-6, root_tol=1.e-7, max_memory=None):
    """Response to real symmetric AO operators added linearly to the core at fixed nuclei.

    Common operators have shape (npert, nao, nao). For an unrestricted
    reference use (2, npert, nao, nao) for independent spin operators.
    """
    return _second(result, state, fields, min_gap=min_gap, root_tol=root_tol, max_memory=max_memory)


def multipoles(result, state=1, *, origin=None, **kwargs):
    """Static dipole and quadrupole response at fixed geometry, including the nuclei."""
    if not isinstance(result, pressure_td.PressureTD):
        raise TypeError('supply a result from pressure_td.solve')
    origin = multipole._origin(result._bare._scf, origin)
    ops = multipole._operators(result.mol, origin)
    out = operators(result, ops, state, **kwargs)
    nuclear = multipole._nuclear(result.mol, origin)
    out['gradient'] -= nuclear
    out['ground_gradient'] -= nuclear
    out.update(origin=origin, **multipole._moment_blocks(-out['gradient']),
               **multipole._response_blocks(-out['hessian']))
    return out


def polarizability(result, state=1, **kwargs):
    """Static dipole polarizability in a.u., without nuclear relaxation."""
    return analyze(result, state, nuclear=False, **kwargs)['dipole_dipole']


def vibrational(result, state=1, *, mass=None, cutoff=0., **kwargs):
    """Add harmonic frequencies and IR intensities. Verify stationarity before use."""
    from .vibrations import ir_modes
    out = analyze(result, state, nuclear=True, **kwargs)
    out.update(ir_modes(result.mol, out['hessian'], out['dipole_derivative'], mass=mass, cutoff=cutoff))
    if 'host_terms' in out:
        out['host_terms'].append('normal_modes')
    return out


def path(analysis, *, gostshyp=1., pv=1., static=0., optical=0., gostshyp_curvature=0.,
         pv_curvature=0., static_curvature=0., optical_curvature=0.):
    """First and second derivatives along a pressure path at fixed geometry.

    The first four numbers are slopes per GPa. Optionally supply the second
    derivatives of any parameter per GPa². The field block is a
    mixed energy derivative. For dipole fields the sign of d mu / dp is its
    negative. geometry is the mixed derivative of the nuclear gradient.
    """
    params = analysis['parameters']
    names = params['names']
    slopes = dict(gostshyp=gostshyp, pv=pv, static=static, optical=optical)
    curvature = dict(gostshyp=gostshyp_curvature, pv=pv_curvature,
                     static=static_curvature, optical=optical_curvature)
    for name, x in [*slopes.items(), *curvature.items()]:
        if (isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x)
                or (name not in names and x)):
            raise ValueError('use finite slopes and curvatures matching the dielectric channels')
    v = np.array([slopes[k] for k in names])
    a = np.array([curvature[k] for k in names])
    out = {}
    for key, prefix in (('total', ''), ('ground', 'ground_'), ('excitation', 'excitation_')):
        grad = params[prefix+'gradient']
        row = dict(slope=float(v @ grad), curvature=float(v @ params[prefix+'hessian'] @ v+a @ grad),
                   field=v @ params[prefix+'field'])
        if 'geometry' in params:
            row['geometry'] = np.einsum('i,ijk->jk', v, params[prefix+'geometry'])
        out[key] = row
    return out
