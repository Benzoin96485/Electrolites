"""Verify multipole response against reoptimized electronic energies and moments.

    python -m benchmarks.tda_response hf-s1-vac --fd full
    python -m benchmarks.tda_response pbe0-t1-opt cam-s1-eq --point --gpu
    python -m benchmarks.tda_response --orca
"""
import argparse
from functools import partial
import json

import numpy as np
from pyscf import gto

from electrolites import excited_population, multipole, tda_response
from electrolites._population import host
from .tda_cpcm import ATOMS, overlap
from .triplet_cpcm import solve

ORIGIN = np.array([.1, .2, -.3])
DIRECTION = np.array([.2, .6, .1, .05, -.17, .13, -.2, .05, .12])


def _max(a):
    return float(np.max(np.abs(a)))


def moments(td, state, fields):
    """Separate first-derivative path. No excited-state Hessian calls."""
    density = excited_population.densities(td, state, relaxed=True)['relaxed']
    return np.einsum('xij,ij->x', fields, host(density.sum(axis=0)))


def _energy_matrix(curvatures, n):
    h = np.diag(curvatures[:n])
    i, j = np.triu_indices(n, 1)
    h[i, j] = h[j, i] = .5*(curvatures[n:]-h[i, i]-h[j, j])
    return h


def differences(td, state, result, build, fields, nuclei, d, step, *, records=None):
    """Three step sizes for first derivatives and two for energy curvatures."""
    n = len(d)
    i, j = np.triu_indices(n, 1)
    directions = np.vstack((d, d[i]+d[j]))
    ops = np.einsum('xd,dij->xij', directions, fields)
    gradient, h = result['gradient'], result['hessian']
    targets = (d @ gradient, d @ h @ d.T, h @ d.T)
    estimates = []
    minimum = 1.
    derivatives = []
    for delta in (step, .5*step, .25*step):
        # Additional single directions resolve the fourth-order truncation
        # error of the relaxed moments. On the energy path shorter steps
        # amplify SCF noise, so keep the two original increments there.
        count = n if len(derivatives) == 2 else len(directions)
        energies, first = [], []
        for k, (v, op) in enumerate(zip(directions[:count], ops[:count])):
            for sign in (1, -1):
                t = sign*delta
                other = build(perturbation=t*op)
                match = overlap(td, other, state)
                minimum = min(minimum, match)
                e = float(other._scf.e_tot)+float(other.e[state-1])-t*(v @ nuclei)
                energies.append(e)
                if k < n:
                    first.append(moments(other, state, fields)-nuclei)
                if records is not None:
                    records.append(dict(field=(t*v).tolist(), energy=e, overlap=match,
                                        gradient=first[-1].tolist() if k < n else None))
        p, m = np.array(first).reshape(n, 2, -1).transpose(1, 2, 0)
        derivatives.append((p-m)/(2*delta))
        if len(derivatives) < 3:
            plus, minus = np.array(energies).reshape(-1, 2).T
            slopes = (plus[:n]-minus[:n])/(2*delta)
            h2 = _energy_matrix(((plus-result['energy'])+(minus-result['energy']))/delta**2, n)
            estimates.append((slopes, h2, derivatives[-1]))
    estimates.append(tuple((4*b-a)/3 for a, b in zip(*estimates)))
    refined = (16*(4*derivatives[2]-derivatives[1])/3-estimates[-1][2])/15
    return dict(minimum_overlap=minimum, solves=4*len(directions)+2*n,
                refined_moment_derivative=_max(refined-targets[2]),
                errors=[dict(zip(('energy_slope', 'energy_curvature', 'moment_derivative'),
                                 (_max(a-b) for a, b in zip(values, targets)))) for values in estimates])


def reference(case, basis='sto-3g', *, gpu=False, point=False, level=0, order=11):
    method, spin, regime = case.split('-')
    if regime not in ('opt', 'eq', 'vac') or spin[0] not in 'st':
        raise ValueError('expected METHOD-{s|t}ROOT-{vac|opt|eq}')
    mol = gto.M(atom=ATOMS['water'], basis=basis, verbose=0)
    # Tiny vacuum RHF DIIS Gram matrices can make LAPACK's MRRR fail
    # near convergence. Use plain SCF for that series at unchanged tolerance.
    build = partial(solve, mol, method, tda=True, singlet=spin[0] == 's', gpu=gpu,
                    eps=None if regime == 'vac' else 80.151, equilibrium=regime == 'eq',
                    point=point, level=level, order=order, diis=not (regime == 'vac' and method == 'hf'))
    return build, int(spin[1:])


def benchmark(case, *, fd='axis', step=.001, records=None, **kwargs):
    build, state = reference(case, **kwargs)
    td = build()
    result = tda_response.analyze(td, state, origin=ORIGIN)
    fields = multipole._operators(td.mol, ORIGIN)
    nuclei = multipole._nuclear(td.mol, ORIGIN)
    out = dict(case=case, backend=result['backend'], basis=td.mol.basis, gap=result['separation'],
               energy=result['energy'], gradient=result['gradient'].tolist(), hessian=result['hessian'].tolist(),
               density=_max(moments(td, state, fields)-nuclei-result['gradient']))
    if 'cpcm' in result:
        out['cpcm'] = result['cpcm']
    else:
        m = multipole.polarizability(td._scf, origin=ORIGIN, velocity=False)
        p = np.block([[m['dipole_dipole'], m['dipole_quadrupole']],
                      [m['quadrupole_dipole'], m['quadrupole_quadrupole']]])
        out['ground'] = _max(p+result['ground_hessian'])
    if fd != 'none':
        d = {'axis': DIRECTION[None], 'dipole': np.eye(9)[:3], 'full': np.eye(9)}[fd]
        out.update(step=step, **differences(td, state, result, build, fields, nuclei, d, step,
                                            records=records))
    return out


def orca(gpu=False):
    from .cas_xray import molecule
    from .tda_response_orca import CASES, archive, estimates, inputs
    rows = archive()
    for name in CASES:
        mol = molecule(dict(inputs())[name], 'def2-svp')
        td = solve(mol, tda=True, singlet=name[-2] == 's', eps=None, gpu=gpu)
        r = tda_response.analyze(td, int(name[-1]))
        yield dict(case=name, backend=r['backend'], energy=abs(r['energy']-rows[name]['energy']),
                   dipole=_max(r['dipole']-rows[name]['dipole']),
                   errors=[dict(dipole=_max(r['dipole']-v['dipole']),
                                response=_max(r['dipole_dipole']-v['response']),
                                energy_response=_max(r['dipole_dipole']-v['energy_response']))
                           for v in estimates(rows, name)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--orca', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--fd', choices=('none', 'axis', 'dipole', 'full'), default='axis')
    parser.add_argument('--step', type=float, default=.001)
    parser.add_argument('--point', action='store_true')
    parser.add_argument('--order', type=int, default=11)
    parser.add_argument('--level', type=int, default=0)
    parser.add_argument('--records', action='store_true')
    args = vars(parser.parse_args())
    cases = args.pop('cases')
    if args.pop('orca'):
        for row in orca(args['gpu']):
            print(json.dumps(row), flush=True)
    elif not cases:
        parser.error('provide cases or --orca')
    save = args.pop('records')
    for case in cases:
        records = [] if save else None
        row = benchmark(case, records=records, **args)
        if save:
            row['records'] = records
        print(json.dumps(row, allow_nan=False), flush=True)
