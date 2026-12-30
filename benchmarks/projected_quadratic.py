"""Electric response with full-sector, finite-field and frequency checks.

Run without --reference for calculations too large for the full spin
sector. All field differences hold the reference orbitals fixed.
"""

import argparse
import json
from time import perf_counter

import numpy as np

from benchmarks import projected_krylov as krylov
from benchmarks import projected_response as base
from benchmarks._projected_quadratic_reference import Cluster, Spectrum
from electrolites import projected_quadratic as q
from electrolites import projected_response as pr


PAIRS = [(0., 0.), (.02, .031), (.032j, .015j), (.06+.01j, .05+.015j)]
DIRECTIONS = np.array([[.6, -.48, .64], [.8, .36, -.48], [.0, .8, .6]])


def stencil(func, z, step):
    # A centered sixth-order difference of the independent left/right solves.
    return sum(w*(func(z+n*step)-func(z-n*step))
               for n, w in enumerate((3/4, -3/20, 1/60), 1))/step


def contract(t, directions=DIRECTIONS):
    return np.einsum('ijk,i,j,k->', t, *directions)


def independent(calc, solution, linear, pairs, full, method):
    """All tensor components, plus independent frequency derivatives."""
    rank = 3 if method != 'ccsdtq' else 4
    ci = method == 'cisdt'
    spectral = ci or full.ref.rank.max() <= rank
    ref = Spectrum(full, rank) if spectral else Cluster(full, rank)
    errors = {'energy': abs(calc.e_tot-ref.energy)}
    for i, (u, v) in enumerate(pairs):
        if spectral:
            alpha, slope = ref.linear(u)
            beta, du, dv = ref.beta(u, v)
        else:
            alpha = ref.linear(u)
            slope = stencil(ref.linear, u, 1.e-4)
            beta = ref.beta(u, v)
            # Two oblique contractions probe the mixed second-order equations.
            def value(a, b):
                return ref.beta(a, b, DIRECTIONS).item()
            du = stencil(lambda a: value(a, v), u, 1.e-4)
            dv = stencil(lambda a: value(u, a), v, 1.e-4)
        for k, x, target in [('alpha', linear['alpha'][i], alpha),
                             ('dalpha', linear['dalpha_dz'][i], slope),
                             ('beta', solution['beta'][i], beta),
                             ('du', solution['dbeta_du'][i], du),
                             ('dv', solution['dbeta_dv'][i], dv)]:
            if k in ('du', 'dv') and not spectral:
                x = contract(x)
            errors[k] = max(errors.get(k, 0.), np.max(abs(x-target)))
    return errors


def check(case, method, *, device='cpu', fit=None, reference=False, finite=False,
          space=32, tol=1.e-11, memory=16000, pairs=PAIRS, plan=False):
    mf, nf = base.system(case)
    mf.max_memory = memory
    calc = base.solver(mf, nf, method, fit, device)
    info = dict(case=case, method=method, fit=fit, device=device,
                dense_linear=pr.estimate(calc), sparse=q.estimate(calc, max_space=space))
    if plan:
        print(json.dumps(info), flush=True)
        return
    calc = base.solve(mf, nf, method, fit, device)
    start = perf_counter()
    solver = q.Quadratic(calc, max_space=space, tol=tol, max_cycle=300)
    solution = solver.hyperpolarizability(pairs, derivatives=True)
    z = [u for u, v in pairs]
    linear = solver.polarizability_derivative(z)
    info.update(seconds=perf_counter()-start, adjoint=solver.adjoint_residual,
                residual=max(solution['residual'], linear['residual']),
                iterations=max(solution['iterations'].values()),
                beta_norm=abs(solution['beta']).max(), slope_norm=abs(solution['dbeta_du']).max())
    print(json.dumps(info), flush=True)
    errors = {}
    if reference:
        errors.update(independent(calc, solution, linear, pairs, base.Full(mf, nf, fit), method))
    if finite:
        del solver
        d = DIRECTIONS[0]
        # The cation has a large third derivative. A decade scan
        # separates its sixth-order truncation error from roundoff.
        step = 6.5e-4 if case == 'h6_plus' else 2.5e-3
        _, _, value = krylov.fixed(calc, d, step, third=True)
        errors['third'] = abs(contract(solution['beta'][0], [d]*3)-value)
    if errors:
        print(json.dumps(dict(case=case, method=method, fit=fit, device=device, errors=errors)),
              flush=True)
        for k, x in errors.items():
            limit = 3.e-6 if k == 'third' else (3.e-7 if k in ('du', 'dv', 'dalpha') else 5.e-8)
            if not x < limit:
                raise RuntimeError(f'{case} {method} {k} error {x} exceeds {limit}')
    return info, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', default=['h3', 'h4', 'h6', 'nh2', 'ch2', 'water'])
    parser.add_argument('--methods', nargs='+', default=['cisdt', 'ccsdt', 'ccsdtq'])
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--reference', action='store_true')
    parser.add_argument('--finite', action='store_true')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--auxbasis')
    parser.add_argument('--space', type=int, default=32)
    parser.add_argument('--memory', type=float, default=16000)
    parser.add_argument('--tol', type=float, default=1.e-11)
    parser.add_argument('--short', action='store_true', help='static and complex pairs only')
    args = parser.parse_args()
    for case in args.cases:
        for method in args.methods:
            check(case, method, device='cuda' if args.gpu else 'cpu', fit=args.auxbasis,
                  space=args.space, tol=args.tol, memory=args.memory, reference=args.reference,
                  finite=args.finite, plan=args.plan, pairs=PAIRS[::3] if args.short else PAIRS)


if __name__ == '__main__':
    main()
