"""Cross derivatives and density actions on density-independent cavities.

Only nuclear columns of the surface Jacobian and charge tangent are
needed. Differentiate the adjoint equations for the coefficients of the
potential and normal-field integrals. The nuclear variation of these
integrals themselves is accumulated separately in _isodensity_integrals.
"""
import numpy as np

from . import moist
from ._isodensity_models import _solve
from ._population import array_module, host, real_array
from .moist import TWO_PI


class Nuclear:
    """Only nuclear directions, with a separate nuclear derivative of the Fock."""

    def __init__(self, mol):
        self.mol = mol
        self.size = self.n = 3*mol.natm
        self.fock1 = np.zeros((self.n, mol.nao, mol.nao))
        self.interface = None


def _dielectric(model, op, dv, dq, y):
    s, w = host(model.s), host(model.w)
    # A = S - c W S, with an additional transpose term for SS(V)PE.
    ws = op.S(w.T @ y)+s @ op.W(y, True)
    if model.symmetric:
        ws = .5*(ws+op.W(s @ y)+w @ op.S(y))
    dy = _solve(model, .5*dv-op.S(y)+model.c*ws, 1)
    return .5*dq-model.f*dy+model.c*(op.W(y, True)+w.T @ dy), None


def _layers(model, op, yukawa, dv, dq, y):
    """Derivative of A^T y = v/2 via the individual Laplace and Yukawa traces."""
    s, w, kernel, outer = map(host, (model.s, model.w, model.y, model.outer))
    c, g = model.c, model.g
    yk, dyk = outer.T @ y, -yukawa.W(y, True)
    if c:
        yp = _solve(model, c*yk, 1, 'solve_w')
        dyp = _solve(model, c*dyk-op.W(yp, True), 1, 'solve_w')
    if isinstance(model, moist._MixedLayers):
        yt = _solve(model, g*(kernel @ y), 1, 'solve_s')
        dyt = _solve(model, g*yukawa.S(y)-op.S(yt), 1, 'solve_s')
        yu = yk+w.T @ (yt-yp)+TWO_PI*(yt-yp)
        dyu = dyk+op.W(yt-yp, True)+w.T @ (dyt-dyp)+TWO_PI*(dyt-dyp)
        dy = _solve(model, .5*dv-op.S(yu)-s @ dyu, 1)
        change = (1.-c)*(dyk+outer.T @ dy)+g*(op.W(y, True)+w.T @ dy-TWO_PI*dy)
        field = (kernel-s) @ y
        dfield = yukawa.S(y)-op.S(y)+(kernel-s) @ dy
        return .5*dq-change, -g*(op.da*field[:, None]+op.area[:, None]*dfield)

    yt, dyt = g*(kernel @ y), g*yukawa.S(y)
    if c:
        yt -= s @ yp
        dyt -= op.S(yp)+s @ dyp
    # A^T y = S yk + (W + 2 pi) yt. dyk and dyt above hold y fixed.
    da = op.S(yk)+s @ dyk+op.W(yt)+w @ dyt+TWO_PI*dyt
    dy = _solve(model, .5*dv-da, 1)
    dyk += outer.T @ dy
    dyt += g*(kernel @ dy)
    if c:
        dyt -= s @ _solve(model, c*(outer.T @ dy), 1, 'solve_w')
    yz = _solve(model, yt, which='solve_s')
    dyz = _solve(model, dyt-op.S(yz), which='solve_s')
    return .5*dq-dyk-op.W(yz, True)-w.T @ dyz+TWO_PI*dyz, None


def _slic(z, model, op, dv, dq, q, interface):
    xp, f = model.xp, model.f
    de, y, h1, h2, c, solve = interface
    # Keep the central Jacobian's factorization for all CPHF right hand sides.
    z.interface = (solve, *map(xp.asarray, (q, y, h1, h2, c)))
    dc = f*op.da-2.*TWO_PI*f*(dq*h1[:, None]+de*(q*h2)[:, None])
    # J = 4 pi diag(1-f h) - diag(c) T, T = D^T + diag(2 pi/A).
    rhs = .5*dv+2.*TWO_PI*f*de*(y*h1)[:, None]+host(model.t).T @ (dc*y[:, None])
    rhs += op.D(c*y)-op.da*(TWO_PI*c*y/op.area**2)[:, None]
    dy = host(solve(xp.asarray(rhs), 1))
    return .5*dq, dc*y[:, None]+dy*c[:, None]


def fock1(z, solvent, op, yukawa, dv, dq, y, interface, q):
    """Nuclear tangent of the weights of the one-electron operators."""
    model, xp = solvent.model, solvent._xp
    if isinstance(model, moist._Conductor):
        charge, mu = dq, None
    elif isinstance(model, moist._Field):
        dy = _solve(model, .5*dv+model.f*op.W(y), 1)
        charge, mu = .5*dq, model.f*(op.da*y[:, None]+op.area[:, None]*dy)
    elif isinstance(model, moist._Interface):
        charge, mu = _slic(z, model, op, dv, dq, q, interface)
    elif isinstance(model, moist._Dielectric):
        charge, mu = _dielectric(model, op, dv, dq, y)
    else:
        charge, mu = _layers(model, op, yukawa, dv, dq, y)
    z.fock1 += host(solvent._fock(xp.asarray(charge.T), None if mu is None else xp.asarray(mu.T)))


def _interface_tangents(model, interface, dv, dvn):
    """SLIC charge, field, residual coefficient and adjoint changes at fixed nuclei."""
    solve, q, y, h1, h2, c = interface
    dq = solve(c[:, None]*dvn)
    de = -dvn-model.t @ dq
    dc = -2.*TWO_PI*model.f*(dq*h1[:, None]+de*(q*h2)[:, None])
    rhs = .5*dv+2.*TWO_PI*model.f*de*(h1*y)[:, None]+model.t.T @ (dc*y[:, None])
    return dq, de, dc, solve(rhs, 1)


def _normal_action(solvent, interface, batch):
    """Batched response to electronic field changes at constant geometry."""
    model = solvent.model
    dv, dvn = map(lambda a: a.T, solvent._potential(batch))
    if interface is not None:
        _, _, y, _, _, c = interface
        dq, _, dc, dy = _interface_tangents(model, interface, dv, dvn)
        charge, mu = .5*dq, dc*y[:, None]+c[:, None]*dy
    elif isinstance(model, moist._Field):
        charge = .5*model.solve(model.f*model.area[:, None]*dvn)
        mu = model.f*model.area[:, None]*model.solve(.5*dv, 1)
    else:
        # Mixed NLE. Both field channels enter the adjoint.
        g, c, area = model.g, model.c, model.area[:, None]
        diff = model.y-model.s
        b = model.w @ dv-TWO_PI*dv+diff @ (area*dvn)
        dq = -model.solve((1.-c)*(model.outer @ dv)+g*b)
        y = model.solve(.5*dv, 1)
        charge = .5*dq-(1.-c)*(model.outer.T @ y)-g*(model.w.T @ y-TWO_PI*y)
        mu = -g*area*(diff @ y)
    return solvent._fock(charge.T, mu.T)


def results(z, h, solvent, load, density):
    """Apply the density response in the integral basis without an AO pair Hessian."""
    if not np.isfinite(h).all() or not np.isfinite(z.fock1).all():
        raise RuntimeError('nonfinite fixed-radius MOIST response')
    asym = float(abs(h-h.T).max())
    if asym > max(1.e-8, 1.e-8*abs(h).max()):
        raise RuntimeError('asymmetric fixed-radius MOIST Hessian, check the surface')

    interface = z.interface

    def response(dm1):
        xp = array_module(dm1)
        dm1 = real_array(xp, dm1, 'total density perturbation')
        if dm1.ndim < 2 or dm1.shape[-2:] != density.shape:
            raise ValueError('expected a total AO density perturbation or a batch')
        batch = dm1.reshape((-1,)+density.shape)
        if solvent._xp is np and xp is not np:
            batch = host(batch)
        else:
            batch = solvent._xp.asarray(batch)
        if solvent.model.normal:
            value = _normal_action(solvent, interface, batch)
        else:
            value = solvent._B_dot_x(batch)
        if load is not None and load.gostshyp:
            value += load.response(density, batch)
        return (host(value) if xp is np else xp.asarray(value)).reshape(dm1.shape)

    n = z.mol.natm
    return dict(hessian=(.5*(h+h.T)).reshape(n, 3, n, 3).transpose(0, 2, 1, 3),
                fock1=z.fock1.reshape(n, 3, *density.shape), response=response,
                fixed_asymmetry=asym)
