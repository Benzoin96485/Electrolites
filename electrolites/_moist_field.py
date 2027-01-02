"""Second field derivatives along a total AO density path at fixed nuclei."""
import numpy as np

from . import moist, pressure
from ._population import array_module, host
from ._static_medium_response import _interface_tangents


def _interface_path(solvent, interface, first, second):
    """Differentiate both the SLIC charge and its adjoint through order two."""
    model = solvent.model
    xp = model.xp
    solve, q, y, h1, h2, c = interface
    v, vn = solvent._fields
    v1, vn1 = solvent._potential(first)
    q1, e1, c1, y1 = _interface_tangents(model, interface, v1.T, vn1.T)
    v2, vn2 = (0., 0.) if second is None else (a.T for a in solvent._potential(second))
    e = -vn-model.t @ q
    _, b, g, _ = model.shape
    h3 = -2.*b*b*(1.-3.*xp.tanh(b*e-g)**2)*h1
    k = 2.*moist.TWO_PI*model.f
    q2 = solve(c[:, None]*vn2+k*(2.*h1[:, None]*q1*e1+(q*h2)[:, None]*e1**2))
    e2 = -vn2-model.t @ q2
    c2 = -k*(h1[:, None]*q2+2.*h2[:, None]*q1*e1+(q*h2)[:, None]*e2+(q*h3)[:, None]*e1**2)
    rhs = k*((y*h1)[:, None]*e2+(y*h2)[:, None]*e1**2+2.*h1[:, None]*y1*e1)
    rest = y[:, None]*c2+2.*y1*c1
    y2 = solve(.5*v2+rhs+model.t.T @ rest, 1)
    m1 = c[:, None]*y1+y[:, None]*c1
    return (q, q1.T, q2.T), (c*y, m1.T, (rest+c[:, None]*y2).T), (e, e1.T, e2.T), (y, y1.T, y2.T)


def _slic_gradient(solvent, dm, first, second, path, i):
    """Pull the differentiated normal-field weights back through the surface."""
    model, surf = solvent.model, solvent._host
    (q, dq, q2), (m, dm1, m2), (e, de, e2), (y, dy, y2) = (
        (a, b[i], c[i]) for a, b, c in path)
    area = -moist.TWO_PI*(q2*m+2.*dq*dm1+q*m2)/model.area**2
    area -= model.f*(y2*e+2.*dy*de+y*e2)
    pairs = [(q2, m), (2.*dq, dm1), (q, m2)]
    field = {k: host(v) for k, v in moist._operator_adjoint(model.xp, surf, [], pairs).items()}
    normal = surf['norm_vec']
    nucleus = solvent._nuclear(.5*host(q2), host(m2)[:, None]*normal)
    atoms = nucleus[0]
    field['coords'] += nucleus[1]
    field['exponent'] += nucleus[2]
    field['normals'] += host(m2)[:, None]*solvent._nuclear()[1]
    for density, a, b in ((dm, q2, m2), (first, 2.*dq, 2.*dm1), (second, q, m)):
        dipole = host(b)[:, None]
        electronic = solvent._electronic(density, .5*host(a), dipole*normal)
        atoms += electronic[0]
        field['coords'] += electronic[1]
        field['exponent'] += electronic[2]
        field['normals'] += dipole*electronic[3]
    return atoms+surf.pullback(**field, area=host(area))


def _pressure_path(load, dm, first, second):
    g, f = load._moments(dm[None])[:, 0]
    g1, f1 = load._moments(first)
    g2, f2 = (0., 0.) if second is None else load._moments(second)
    r, d, h, k = pressure._reciprocal(f, load.suppress_negative, third=True)
    # The term per point is w(A) g r(f) with g and f linear in the density.
    r1, r2 = d*f1, d*f2+h*f1**2
    eg = [load._weight*t for t in (r, r1, r2)]
    ef = [load._weight*t for t in (g*d, g1*d+g*h*f1,
                                    g2*d+2.*g1*h*f1+g*(h*f2+k*f1**2))]
    area = load._weight1*(g2*r+2.*g1*r1+g*r2)
    return eg, ef, area


def nonlinear(mf, interface, dm, first):
    """The cubic density gradient E_PPP[first,first] as a batch of AO matrices."""
    solvent, load = mf.with_solvent, getattr(mf, 'with_pressure', None)
    xp = array_module(first)
    value = xp.zeros_like(first)
    if interface is not None:
        q, m, _, _ = _interface_path(solvent, interface, first, None)
        value += solvent._fock(.5*q[2], m[2])
    if load is not None and load.gostshyp:
        eg, ef, _ = _pressure_path(load, dm, first, None)
        value += load._matrix(xp, eg[2], ef[2])
    return value


def gradient(mf, interface, dm, first, second, *, freeze_solvent=False):
    """D² of the fixed-density medium gradient along the density path."""
    solvent, load = mf.with_solvent, getattr(mf, 'with_pressure', None)
    # A clamped field response with an equilibrated geometry reference
    # contributes only Dg[second] for solvent. The load still follows.
    if solvent is None:
        out = np.zeros((len(first), mf.mol.natm, 3))
    elif interface is None:
        # For every linear solvent the fixed-density gradient is exactly
        # quadratic in P. Polarization identities isolate its two variations.
        out = np.array([.5*(solvent.grad(dm+y)-solvent.grad(dm-y)) for y in second])
        if not freeze_solvent:
            base = solvent.grad(dm)
            for i, x in enumerate(first):
                out[i] += solvent.grad(dm+x)+solvent.grad(dm-x)-2.*base
    else:
        variation = array_module(first).zeros_like(first) if freeze_solvent else first
        path = _interface_path(solvent, interface, variation, second)
        out = np.array([_slic_gradient(solvent, dm, x, y, path, i)
                        for i, (x, y) in enumerate(zip(variation, second))])
    if load is not None and load.gostshyp:
        eg, ef, area = _pressure_path(load, dm, first, second)

        def coefficients(values, i):
            return np.stack((values[2][i], 2.*values[1][i], values[0]))

        for i, (x, y) in enumerate(zip(first, second)):
            batch = np.stack(tuple(map(host, (dm, x, y))))
            atoms, surface = load._moment_derivatives(
                batch, coefficients(eg, i), coefficients(ef, i), area[i])
            out[i] += atoms+load.surface.pullback(**surface)
    return out
