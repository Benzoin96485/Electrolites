"""Independent integral perturbations for approximate triples adjoints.

A perturbation changes the parent normal-ordered Hamiltonian before the
energy solver builds any Slater-Condon links. The reference energy, Fock
matrix and two-body part are perturbed consistently, or independently
for the F and V checks. The signed orbital labels are never rotated.
"""
import argparse
import copy
import json

import numpy as np

from benchmarks import projected_grad as b
from electrolites import projected_grad as g
from electrolites._population import host


def operators(layout, seed):
    """Independent spin fields and chemists' integrals with the usual symmetries."""
    rng = np.random.default_rng(seed)
    na, nb = layout.nmo

    def sym(n):
        x = rng.normal(size=(n, n))
        return (x+x.T)/2.

    def pair(n, m, same):
        a = rng.normal(size=(n, n, m, m))
        a = .5*(a+a.swapaxes(0, 1))
        a = .5*(a+a.swapaxes(2, 3))
        if same:
            a = .5*(a+a.transpose(2, 3, 0, 1))
        return a

    x = [sym(na), sym(nb)]
    v = [pair(na, na, True), pair(na, nb, False), pair(nb, nb, True)]
    return x, v


def coulomb_exchange(v, nocc):
    """Fock increment in each spin from a change of the bare two-body operator."""
    aa, ab, bb = v
    a, b = nocc

    def same(z, o):
        return (np.einsum('pqii->pq', z[:, :, :o, :o])
                -np.einsum('piiq->pq', z[:, :o, :o, :]))

    return [same(aa, a)+np.einsum('pqii->pq', ab[:, :, :b, :b]),
            same(bb, b)+np.einsum('iipq->pq', ab[:a, :a, :, :])]


def finite(calc, df, dv, step=5.e-5):
    def energy(delta):
        def projection(layout, fock, eri, xp):
            f = fock if df is None else [a+delta*b for a, b in zip(fock, df)]
            v = eri if dv is None else [a+delta*b for a, b in zip(eri, dv)]
            return calc._projection(layout, f, v, xp)

        model = copy.copy(calc)
        model._projection = projection
        model.conv_tol = 1.e-14
        model.conv_tol_residual = 1.e-13
        model.build().run(calc.amplitudes)
        if not model.converged:
            raise RuntimeError(f'failed to converge displaced energy at {delta}')
        return model.e_corr

    return b.fd.slope([energy(i*step) for i in (-2, -1, 1, 2)], step)[-1]


def probe(calc, seed=1248):
    q, one, two = g._densities(calc, 1.e-11, 1.e-9, calc.max_memory, False, 'auto', 32, 160)
    d, p = g.integral_derivatives(calc, with_frozen=False, tol=1.e-11)
    nocc = q.op.layout.nocc
    x, v = operators(q.op.layout, seed)
    f = coulomb_exchange(v, nocc)

    def one_body(a, y):
        return sum(np.vdot(host(u), w) for u, w in zip(a, y))

    def two_body(a):
        return sum(k*np.vdot(host(u), w) for k, u, w in zip((.5, 1., .5), a, v))

    def trace(a):
        return sum(t[:o, :o].trace() for t, o in zip(a, nocc))

    field = finite(calc, x, None)
    fluctuation = finite(calc, None, v)
    physical = finite(calc, f, [calc.coupling*z for z in v])
    return dict(fock=abs(one_body(one, x)-field), residual_eri=abs(two_body(two)-fluctuation),
                one=abs(one_body(d, x)-trace(x)-field),
                two=abs(two_body(p)-.5*trace(f)-physical))


def contraction(d, p):
    """Report contraction errors of energy derivatives separately from finite differences."""
    a, b = d
    aa, ab, bb = p
    err = []
    for z, x, n in ((aa, a, a.trace()-1), (bb, b, b.trace()-1), (ab, a, b.trace()),
                    (ab.transpose(2, 3, 0, 1), b, a.trace())):
        err.append(abs(np.einsum('pqkk->pq', z)-n*x).max())
    return max(err)


def null_operator(calc, spin=0):
    """A two-body increment cancelled by a one-body term at fixed particle number.

    This is identically zero on every determinant of the selected spin
    sector. Approximate equations which separate F from V can still
    change. The integral derivative must reproduce this actual change.
    """
    layout = calc._prepare().layout
    n, o = layout.nmo[spin], layout.nocc[spin]
    if o >= n or calc.coupling != 1.:
        raise ValueError('requires a virtual orbital and unit coupling')
    x = np.zeros((n, n))
    x[o, o] = 1.
    v = [np.zeros_like(a) for a in operators(layout, 112)[1]]
    v[2*spin] = np.einsum('pq,rs->pqrs', x, np.eye(n))+np.einsum('pq,rs->pqrs', np.eye(n), x)
    f = coulomb_exchange(v, layout.nocc)
    f[spin] -= (o-1)*x
    d, p = g.integral_derivatives(calc, with_frozen=False, tol=1.e-11)
    predicted = np.trace(p[2*spin][o, o])-(o-1)*d[spin][o, o]
    return predicted, finite(calc, f, v, step=.001)


def check(name, method, device, fit, seed, null=False):
    mf, nf = b.fixed.system(name)
    calc = b.fixed.solve(mf, nf, method, fit, device)
    err = probe(calc, seed)
    residual = contraction(*g.integral_derivatives(calc, tol=1.e-11))
    if null:
        x, y = null_operator(calc)
        err['null_error'] = abs(x-y)
        print(name, method, 'number-identity probe', x, y, flush=True)
    print(name, method, fit, device, json.dumps(dict(**err, contraction=residual)), flush=True)
    if not all(val < 1.e-7 for val in err.values()):
        raise AssertionError((name, method, err))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', nargs='+', default=['water', 'h6_plus', 'ch2_rohf'])
    p.add_argument('--methods', nargs='+', default=b.APPROX, choices=b.METHODS+b.APPROX)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--fit', action='store_true')
    p.add_argument('--null', action='store_true')
    p.add_argument('--seed', type=int, default=1248)
    args = p.parse_args()
    for name in args.cases:
        for method in args.methods:
            check(name, method, 'cuda' if args.gpu else 'cpu',
                  b.fd.AUX if args.fit else None, args.seed, args.null)
