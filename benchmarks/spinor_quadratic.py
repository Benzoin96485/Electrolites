"""Quadratic TDHF checks in full density space and by finite electric fields."""
import argparse
import json

import numpy as np
import scipy.linalg as la

from electrolites import x2c_spinor as sp
from electrolites._population import host
from .spinor_london import _eri
from .spinor_response import molecule, _operators


def explicit(state, z, negative=True):
    """Invert z-L on *all* elements, including both diagonal blocks.

    Use generalized complex spherical spinor integrals and unconstrained
    densities. Do not use the real orbital Hessian or impose idempotency.
    Damping is needed because the full Liouvillian has stationary modes.
    """
    if any(t.imag <= 0. for t in z):
        raise ValueError('use damped inputs')
    u, d, s, h, r = _operators(state)
    g, _ = _eri(state.mol, False, False)
    jk = g.transpose(0, 1, 3, 2)-g.transpose(0, 3, 1, 2)
    f = h+np.einsum('pqrs,rs->pq', jk, d)
    _, p = la.eigh(f, s)
    if not negative:
        p = p[:, len(p)//2:]
    n = p.shape[1]
    adj = p.conj().T
    rho = adj@s@d@s@p
    h0 = adj@f@p
    a = adj@r@p
    w = np.einsum('pa,qb,rc,sd,pqrs->abcd', p.conj(), p, p, p.conj(), jk, optimize=True)
    kernel = w.reshape(n*n, n*n)

    def potential(x):
        return (x.reshape(-1, n*n)@kernel.T).reshape(x.shape)

    def comm(x, y):
        return x@y-y@x

    unit = np.eye(n*n)
    basis = unit.reshape(n*n, n, n)
    action = comm(h0, basis)+comm(potential(basis), rho)
    mat = action.reshape(n*n, n*n).T

    def solve(omega, source):
        y = la.solve(omega*unit-mat, source.reshape(-1, n*n).T)
        return y.T.reshape(source.shape)

    x, y = [solve(t, comm(a, rho)) for t in z]
    b = comm((a+potential(x))[:, None], y)
    b += comm(a+potential(y), x[:, None])
    dd = solve(sum(z), b)
    beta = -np.einsum('aij,bcji->abc', a, dd)
    return beta, u@p@dd@adj@u.conj().T


def field(state, direction, z, step=.0001):
    """Differentiate a reoptimized linear response along a static field."""
    sys = state._system

    def value(t):
        ref = sp.solve(state.mol, light_speed=sys.c, gpu=state.backend == 'gpu',
                       field=sys.field+t*direction, origin=sys.origin, dm0=host(state.density),
                       conv_tol=1.e-13, conv_tol_grad=5.e-12)
        r = ref.response(z.real, damping=z.imag, density=True)
        return host(r.alpha), host(r.rkb_density)

    return tuple((-a+8*b-8*c+d)/(12*step) for a, b, c, d in
                 zip(*(value(i*step) for i in (2, 1, -1, -2)), strict=True))


def check(label, *, gpu=False, negative=True, speed=12.):
    s = sp.solve(molecule(label), gpu=gpu, light_speed=speed,
                 origin=(.3, -.2, .1), field=(.003, -.001, .002),
                 conv_tol=1.e-13, conv_tol_grad=5.e-12)

    def diff(a, b):
        return float(np.max(abs(a-b)))

    r = s.quadratic((.052, -.031), damping=(.009, .012), density=True, negative=negative)
    beta, dd = explicit(s, r.z, negative)
    errors = dict(beta=diff(host(r.beta), beta), density=diff(host(r.rkb_density), dd),
                  idempotency=r.idempotency_error, residual=max(r.residual))
    if negative and label != 'H':
        direction = np.array([.31, -.13, .43])
        for key, z in [('static', 0j), ('optical', .046+.006j)]:
            r = s.quadratic((z.real, 0.), damping=(z.imag, 0.), density=True)
            b, d = field(s, direction, z)
            errors[key] = diff(host(r.beta)@direction, b)
            errors[key+'_dm'] = diff(np.einsum('abij,b->aij', host(r.rkb_density), direction), d)
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for label in ('HeH', 'LiH', 'H', 'water'):
        for negative in (True, False):
            print(label, negative, json.dumps(check(label, gpu=args.gpu, negative=negative)))
