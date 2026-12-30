"""Compare sparse and dense response, fresh finite fields and relaxed forces.

The displaced, fixed-orbital calculations modify the active Fock matrix
at the *energy* solver boundary. They never call the sparse derivative
builder or construct the projected Jacobian. Relaxed checks rebuild both
the SCF solution and the correlated state.
"""
import argparse
import copy
import json
from time import perf_counter

import numpy as np

from benchmarks import projected_grad as force
from benchmarks import projected_response as base
from electrolites import projected_grad as grad
from electrolites import projected_response as pr
from electrolites._population import host


FREQ = [0., .03, .15j, .04+.02j]


def fixed(calc, u=force.fd.FIELD, step=1.5e-3, *, third=False):
    """Nine-point field differences with the reference energy removed."""
    mf = calc.mf
    x = np.einsum('x,xij->ij', u, mf.mol.intor('int1e_r'))
    c = host(mf.mo_coeff)
    if c.ndim == 2:
        c = [c, c]
    ops = [z[:, i].T @ x @ z[:, i] for z, i in zip(c, calc.active_indices)]
    dm = host(mf.make_rdm1())
    if dm.ndim == 3:
        dm = dm.sum(axis=0)
    mu = mf.mol.atom_charges() @ mf.mol.atom_coords() @ u-np.sum(dm*x)

    def energy(field):
        def projection(layout, fock, eri, xp):
            f = [h+field*a for h, a in zip(fock, ops)]
            return calc._projection(layout, f, eri, xp)

        model = copy.copy(calc)
        model._projection = projection
        model.conv_tol = 1.e-14
        model.conv_tol_residual = 1.e-13
        model.build()
        model.run(calc.amplitudes)
        if not model.converged:
            raise RuntimeError(f'field {field} did not converge')
        return model.e_corr

    e0 = energy(0.)
    v = np.array([energy(i*step)-e0 for i in (-1, 1, -2, 2, -3, 3, -4, 4)])
    minus, plus = v.reshape(-1, 2).T
    dipole = mu-np.dot([4/5, -1/5, 4/105, -1/280], plus-minus)/step
    alpha = -np.dot([8/5, -1/5, 8/315, -1/560], plus+minus)/step**2
    if third:
        beta = -np.dot([-61/30, 169/120, -3/10, 7/240], plus-minus)/step**3
        return dipole, alpha, beta
    return dipole, alpha


def check(case, method, *, device='cpu', fit=None, dense=False, finite=False, space=32,
          tol=1.e-10, memory=12000):
    mf, nf = base.system(case)
    mf.max_memory = memory
    calc = base.solve(mf, nf, method, fit, device)
    info = dict(case=case, method=method, fit=fit, device=device, energy=calc.e_tot,
                dense=pr.estimate(calc), krylov=pr.estimate_krylov(calc, max_space=space))
    start = perf_counter()
    solver = pr.Krylov(calc, max_space=space, tol=tol)
    solution = solver.polarizability(FREQ)
    a = solution['alpha']
    info.update(seconds=perf_counter()-start, adjoint=solver.adjoint_residual,
                residual=solution['residual'], iterations=list(solution['iterations'].values()),
                lambda_iterations=solver.adjoint_iterations,
                alpha=[[z.real, z.imag] for z in solution['isotropic']])
    print(json.dumps(info), flush=True)
    d = grad.kernel(calc, solver='krylov', tol=tol, max_space=space, z_tol=1.e-11)
    err = {'energy': abs(d.e_density-calc.e_corr),
           'fixed': abs(d.fixed_dipole-solver.dipole).max(),
           'net': abs(d.de.sum(axis=0)).max()}
    limits = dict(energy=2.e-8, fixed=1.e-10, net=1.e-9)
    if dense:
        ref = pr.Response(calc)
        err.update(left=abs(host(solver.lam)-host(ref.lam)).max(),
                   response=abs(a-ref.polarizability(FREQ)['alpha']).max(),
                   forces=abs(d.de-grad.kernel(calc, z_tol=1.e-11).de).max())
        limits.update(left=1.e-8, response=1.e-7, forces=2.e-8)
    if finite:
        v = force.fd.FIELD
        dp, pol = fixed(calc, v)
        g, dip, _, _ = force.finite(case, [method], auxbasis=fit, device=device)
        err.update(static=abs(v @ a[0].real @ v-pol),
                   moment=abs(v @ solver.dipole-dp),
                   gradient=abs(g[0, -1, 0]-np.vdot(force.fd.displacement(mf.mol), d.de)),
                   relaxed=abs(dip[0, -1, 0]-v @ d.dipole))
        limits.update(static=3.e-7, moment=5.e-9, gradient=5.e-8, relaxed=1.e-7)
    print(case, method, device, json.dumps(err), flush=True)
    for k, delta in err.items():
        if not delta < limits[k]:
            raise AssertionError((case, method, k, delta))
    return a, d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', default=['h6', 'h6_plus'])
    parser.add_argument('--methods', nargs='+', choices=force.METHODS, default=force.METHODS)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--compare', action='store_true', help='compare both backends')
    parser.add_argument('--finite', action='store_true')
    parser.add_argument('--dense', action='store_true')
    parser.add_argument('--fit')
    parser.add_argument('--space', type=int, default=32)
    parser.add_argument('--memory', type=int, default=12000)
    args = parser.parse_args()
    for case in args.cases:
        for method in args.methods:
            opts = dict(fit=args.fit, space=args.space, memory=args.memory)
            a, d = check(case, method, **opts, device='cuda' if args.gpu or args.compare else 'cpu',
                         dense=args.dense, finite=args.finite)
            if args.compare:
                x, y = check(case, method, **opts)
                err = {'alpha': abs(a-x).max(), 'dipole': abs(d.dipole-y.dipole).max(),
                       'gradient': abs(d.de-y.de).max()}
                print(case, method, 'cpu/cuda', json.dumps(err), flush=True)
                if not max(err.values()) < 5.e-8:
                    raise AssertionError(err)


if __name__ == '__main__':
    main()
