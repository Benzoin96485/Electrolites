"""Fixed AO derivatives of molecular continuum and pressure models.

Differentiate each charge equation once and contract the curvature of
its Lagrangian at the central multipliers. Thus the adjoint weights used
for the first derivative are also the weights of the second derivatives
of the solute potentials, surface operators and projected geometry.
"""
from copy import copy

import numpy as np

from . import _isodensity_integrals as integrals
from . import _isodensity_surface as contour
from . import moist, nonelectrostatic, pressure
from ._isodensity_operators import Layers
from ._population import array_module, host, real_array
from .moist import TWO_PI


def _solve(model, b, trans=0, which='solve'):
    return host(getattr(model, which)(model.xp.asarray(b), trans))


def _dielectric(model, op, v, dv, q, y):
    """IEF-PCM and SS(V)PE with W = D diag(A)."""
    s, w = host(model.s), host(model.w)
    c, f = model.c, model.f
    alpha = .5 if model.symmetric else 1.
    a = v+alpha*(s @ q)
    dsq = op.S(q)
    rhs = c*(op.W(a)+w @ (dv+alpha*dsq))-dsq-f*dv
    if model.symmetric:
        # Symmetrization introduces S W^T q, also in the tangents.
        dwq = op.W(q, True)
        rhs += .5*c*(op.S(w.T @ q)+s @ dwq)
    dq = _solve(model, rhs)
    da = dv+alpha*(dsq+s @ dq)
    mix = (.5*dv+op.S(alpha*c*(w.T @ y)-y)).T @ dq+c*op.W(y, True).T @ da
    if model.symmetric:
        db = dwq+w.T @ dq
        mix += .5*c*(op.S(y).T @ db+op.W(s @ y).T @ dq)
    return mix, dq


def _layers(model, op, screened, v, dv, q, y):
    """LPB and the nonlocal dielectric using z, t, psi and chi of moist._Layers."""
    s, w, outer, kernel = map(host, (model.s, model.w, model.outer, model.y))
    c, g = model.c, model.g
    z = host(model._z(model.xp.asarray(v)))
    t = z+TWO_PI*q+w.T @ q
    chi = v+s @ q
    dz = _solve(model, w @ dv-TWO_PI*dv+op.W(v)-op.S(z), which='solve_s')
    dt0 = dz+op.W(q, True)
    dc0 = dv+op.S(q)
    yk, yt = outer.T @ y, g*(kernel @ y)
    if c:
        psi = _solve(model, s @ t, which='solve_w')
        psi0 = _solve(model, op.S(t)+s @ dt0-op.W(psi), which='solve_w')
        chi -= c*psi
        dc0 -= c*psi0
        yp = c*_solve(model, yk, 1, 'solve_w')
        yt -= s @ yp
    dq = _solve(model, screened.W(chi)-outer @ dc0-g*(screened.S(t)+kernel @ dt0))
    dt = dt0+TWO_PI*dq+w.T @ dq
    dc = dc0+s @ dq
    mix = (.5*dv-op.S(yk)-op.W(yt)).T @ dq
    if c:
        change = _solve(model, s @ (dt-dt0), which='solve_w')
        dc -= c*change
        mix += op.S(yp).T @ dt-op.W(yp, True).T @ (psi0+change)
    yz = _solve(model, yt, which='solve_s')
    mix += op.S(yz).T @ dz-op.W(yz, True).T @ dv
    mix += screened.W(y, True).T @ dc-g*screened.S(y).T @ dt
    return mix, dq


def _mixed_layers(model, op, screened, v, dv, vn, dvn, q, y):
    """Tangent solve and mixed terms of the NLE residual with two sources."""
    s, w, outer, kernel = map(host, (model.s, model.w, model.outer, model.y))
    c, g = model.c, model.g
    # t and psi are the reaction traces in S t = (W - 2 pi) psi
    # = (W + 2 pi) u. Differentiate the discrete system as solved.
    u, h = s @ q, op.area*vn
    b = w @ u+TWO_PI*u
    t = _solve(model, b, which='solve_s')
    psi = _solve(model, b, which='solve_w')
    chi = (1.-c)*v+u-c*psi
    du0 = op.S(q)
    db0 = op.W(u)+w @ du0+TWO_PI*du0
    dt0 = _solve(model, db0-op.S(t), which='solve_s')
    dh = op.area[:, None]*dvn+vn[:, None]*op.da
    dp0 = _solve(model, db0-op.W(psi), which='solve_w')
    dc0 = (1.-c)*dv+du0-c*dp0
    dsource = op.W(v)+w @ dv-TWO_PI*dv-op.S(h)-s @ dh
    rhs = screened.W(chi)-outer @ dc0-g*(screened.S(t+h)+kernel @ (dt0+dh)+dsource)
    dq = _solve(model, rhs)
    u1 = s @ dq
    b1 = w @ u1+TWO_PI*u1
    dt = dt0+_solve(model, b1, which='solve_s')
    dp = dp0+_solve(model, b1, which='solve_w')
    du, dc = du0+u1, (1.-c)*dv+du0+u1-c*dp

    yk = outer.T @ y
    yp = c*_solve(model, yk, 1, 'solve_w')
    yt = g*_solve(model, kernel @ y, 1, 'solve_s')
    yu = yk-w.T @ (yp-yt)-TWO_PI*(yp-yt)
    mixed = (.5*dv-op.S(yu)).T @ dq
    mixed += op.S(yt).T @ dt+op.W(yp-yt, True).T @ du-op.W(yp, True).T @ dp
    mixed += screened.W(y, True).T @ dc-g*screened.S(y).T @ (dt+dh)
    mixed += g*(op.S(y).T @ dh-op.W(y, True).T @ dv)
    mixed -= g*op.da.T @ (((kernel-s) @ y)[:, None]*dvn)
    return mixed, dq


def _slic(model, op, v, dv, vn, dvn, q):
    """Tangent solve and nonlinear residual curvature of SLIC."""
    xp, f = model.xp, model.f
    e, h1, h2, c, jac, residual = model._linear(xp.asarray(q), xp.asarray(vn))
    if float(abs(residual).max()) > 1.e-9:
        raise ValueError('unconverged SLIC surface response')
    solve = model._factor(jac)
    y = host(solve(.5*xp.asarray(v), 1))
    e, h1, h2, c = map(host, (e, h1, h2, c))
    a, da = op.area, op.da
    de0 = -dvn-op.D(q, True)+(TWO_PI*q/a**2)[:, None]*da
    dq = host(solve(-xp.asarray(c[:, None]*de0+(f*e)[:, None]*da)))
    de = de0-host(model.t) @ dq
    mixed = (.5*dv+op.D(c*y)).T @ dq
    mixed += dq.T @ ((2.*TWO_PI*f*y*h1)[:, None]*de-(TWO_PI*c*y/a**2)[:, None]*da)
    mixed += da.T @ ((TWO_PI*c*y*q/a**3)[:, None]*da-(f*y)[:, None]*de)
    mixed += de.T @ ((TWO_PI*f*y*q*h2)[:, None]*de)
    return mixed, dq, (de, y, h1, h2, c, solve)


def solvent_curvature(solvent, response, dm, max_memory):
    """Lagrangian Hessian minus the separate weighted curvature of the contour."""
    model, s = solvent.model, solvent._host
    jac, nv = response.jacobian, response.z.size
    ng = len(s['area'])
    conductor = isinstance(model, moist._Conductor)
    screened = isinstance(model, moist._Layers)
    # Allow for dense surface operators, local layer derivatives, tangents,
    # and several simultaneous matrices in the packed AO basis.
    size = (12 if conductor else 45 if screened else 26)*ng**2
    if nv == response.z.n:
        size += 4*nv*response.z.mol.nao**2
    if 8*(size+60*ng*nv+10*nv**2) > max_memory*8.e5:
        raise MemoryError('continuum response exceeds max_memory')
    potential, normal = solvent._fields
    v = host(potential)
    q = host(model.charges(potential, normal))
    terms = model.adjoint(potential, normal)
    for key in list(terms):
        if key != 'area':
            terms[key] = [(host(a), host(b)) for a, b in terms[key]]
    if model.normal:
        charge, mu = map(host, model.weights(potential, normal, model.xp.asarray(q)))
    else:
        charge, mu = host(solvent._matrix @ potential), np.zeros(ng)
    dv, dvn, curvature = integrals.solute(solvent, response, dm, charge, mu, max_memory)
    double = (None if conductor else host(model.w)/s['area'] if hasattr(model, 'w') else
              host(model.t).T-np.diag(TWO_PI/s['area']))
    op = Layers(s, jac, terms, double, max_memory)
    curvature += op.hessian
    yukawa = y = interface = None
    if conductor:
        b = dv-op.S(_solve(model, v))
        dq = -model.f*_solve(model, b)
        if response.z.size != response.z.n:
            return curvature+b.T @ dq
        mixed = .5*(b.T @ dq)
    elif isinstance(model, moist._Interface):
        mixed, dq, interface = _slic(model, op, v, dv, host(normal), dvn, q)
    else:
        y = _solve(model, .5*v, 1)
        if isinstance(model, moist._Field):
            # DPCM: (2 pi I - f W^T) q = f A v_n.
            f = model.f
            dq = _solve(model, f*(op.da*host(normal)[:, None]+op.area[:, None]*dvn+op.W(q, True)))
            mixed = (.5*dv+f*op.W(y)).T @ dq+op.da.T @ ((f*y)[:, None]*dvn)
        elif isinstance(model, moist._Dielectric):
            mixed, dq = _dielectric(model, op, v, dv, q, y)
        elif screened:
            dk = (TWO_PI*np.eye(ng)-host(model.outer))/s['area']
            yukawa = Layers(s, jac, terms, dk, max_memory, model.kappa)
            curvature += yukawa.hessian
            if isinstance(model, moist._MixedLayers):
                mixed, dq = _mixed_layers(model, op, yukawa, v, dv, host(normal), dvn, q, y)
            else:
                mixed, dq = _layers(model, op, yukawa, v, dv, q, y)
        else:
            raise NotImplementedError('unknown continuum surface operator')
    if response.z.size == response.z.n:
        from ._static_medium_response import fock1
        fock1(response.z, solvent, op, yukawa, dv, dq, y, interface, q)
    return curvature+mixed+mixed.T


def compatible(solvent, load):
    """Only the shared molecular isodensity contour can be differentiated here."""
    if solvent is None and load is None:
        raise ValueError('supply an isodensity solvent or pressure model')
    if solvent is not None:
        if (not isinstance(solvent, moist._Continuum) or not solvent.follows_density
                or solvent.frozen or not solvent.equilibrium_solvation
                or solvent.surface_discretization_method != 'ISODENSITY'
                or solvent.radii is not None or callable(solvent.nonelectrostatic)):
            raise NotImplementedError('equilibrium isodensity continuum with native terms required')
    if load is not None:
        if not isinstance(load, pressure.Pressure) or not load.follows_density:
            raise NotImplementedError('use an isodensity pressure model')
        if solvent is not None and load.mol is not solvent.mol:
            raise ValueError('solvent and pressure require the same molecule')


def fixed(dm, solvent, load, max_memory, *, static=False, compact=False, surface_response=False):
    if static:
        from ._static_medium_surface import StaticResponse, compatible_static
        compatible_static(solvent, load)
    else:
        compatible(solvent, load)
    mol = (solvent if solvent is not None else load).mol
    if not np.isfinite(max_memory) or max_memory <= 0.:
        raise ValueError('max_memory must be positive and finite')
    m = 3*mol.natm
    if compact:
        if not static:
            raise ValueError('compact derivatives require a fixed-radius medium')
        if 8*(6*m*m+4*m*mol.nao**2) > max_memory*1.e6:
            raise MemoryError('MOIST Fock derivatives exceed max_memory')
    else:
        m += mol.nao*(mol.nao+1)//2
    if 6*m*m*8 > max_memory*1.e6:
        raise MemoryError('packed continuum Hessian exceeds max_memory')
    xp = solvent._xp if solvent is not None else array_module(dm)
    density = real_array(xp, dm, 'density')
    if density.shape == (2, mol.nao, mol.nao):
        density = density[0]+density[1]
    if density.shape != (mol.nao, mol.nao):
        raise ValueError('expected a total AO density or two spin blocks')
    density = .5*(density+density.T)
    total = host(density)
    sources, surface = [], None
    gradient, fock = np.zeros((mol.natm, 3)), np.zeros_like(total)
    energy = 0.
    if solvent is not None:
        options = solvent.settings()
        if options['storage'] == 'matrix_free':
            # The second derivative contracts explicit two-point derivative tables.
            # Preserve GMRES, but store the layers in this private Hessian model.
            options['storage'] = 'dense'
        solvent = type(solvent)(mol, **options)
        solvent.max_memory = min(solvent.max_memory, max_memory)
        e, v = solvent.kernel(density)
        energy += float(e)
        fock += host(v)
        atoms, source = solvent._surface_derivatives(density)
        surface = solvent._host
        gradient += atoms
        sources.append(source)
    if load is not None:
        load = copy(load).reset()
        load.max_memory = min(load.max_memory, max_memory)
        e, v = load.kernel(density)
        energy += float(e)
        fock += host(v)
        if surface is not None and any(
                not np.array_equal(surface.get(k), load.surface.get(k))
                for k in ('anchor', 'grid_coords', 'area', 'norm_vec', 'switch_fun', 'charge_exp')):
            contour_name = 'static surface' if static else 'isodensity contour'
            raise ValueError(f'pressure and solvent must share a single {contour_name}')
        surface = load.surface
        if load.pv:
            sources.append({k: load.pv*pressure.GPA*v for k, v in surface.volume_terms().items()})
        if load.gostshyp:
            atoms, source = load._surface_derivatives(total)
            gradient += atoms
            sources.append(source)
    weights = contour.weights(surface, *sources)
    response = (StaticResponse(mol, surface, weights, max_memory, compact=compact) if static
                else contour.SurfaceResponse(surface, weights, max_memory))
    z = response.z
    first, h = response.gradient.copy(), response.hessian.copy()
    if solvent is not None:
        h += solvent_curvature(solvent, response, total, max_memory)
        if solvent.nonelectrostatic is not None:
            terms = nonelectrostatic.solvation(mol, gradient=True, hessian=True,
                                              **solvent.nonelectrostatic)
            gradient += terms['gradient']
            h[:z.n, :z.n] += terms['hessian'].transpose(0, 2, 1, 3).reshape(z.n, z.n)
    if load is not None:
        if load.pv:
            g, hv = response.volume()
            first += load.pv*pressure.GPA*g
            h += load.pv*pressure.GPA*hv
        if load.gostshyp:
            h += integrals.gostshyp(load, response, total, max_memory)
    gradient += first[:z.n].reshape(mol.natm, 3)
    if compact:
        from ._static_medium_response import results
        out = results(z, h, solvent, load, density)
    else:
        out = z.results(h)
    if surface_response:
        out['surface_jacobian'] = response.jacobian
    return dict(out, **response.info(), energy=energy, fock=fock, gradient=gradient,
                surface_curvature=response.hessian[:z.n, :z.n].copy())
