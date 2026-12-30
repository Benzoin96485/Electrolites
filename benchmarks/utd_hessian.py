"""Unrestricted TDA and full X/Y checks from fresh SCF, TD and first derivatives.

python -m benchmarks.utd_hessian nh2-uhf-tda-vac ch2-pbe0-td-opt --fd all
python -m benchmarks.utd_hessian nh2-uhf-td-eq --point --gpu --state 2
"""
import argparse
import json

import numpy as np
from pyscf import gto

from electrolites import excited_population, multipole, utd_cpcm, utd_response
from electrolites._population import host
from .td_hessian import ORIGIN, _move, report
from .utd_cpcm import molecule, solve


def overlap(td, other, state):
    """Spin-resolved determinant minors for the signed X.X - Y.Y projection."""
    return track(td.mol, other.mol, host(td._scf.mo_coeff), host(other._scf.mo_coeff),
                 td.xy[state-1], other.xy, state)


def track(mol, displaced, first, second, target, candidates, state):
    ao = gto.intor_cross('int1e_ovlp', mol, displaced)
    det = 1.
    terms = []
    for n, left, right in zip(mol.nelec, first, second):
        s = left.T @ ao @ right
        a = s[:n, :n]
        det *= np.linalg.det(a)
        inv = np.linalg.inv(a)
        col = inv @ s[:n, n:]
        row = s[n:, :n] @ inv
        terms.append((inv, col, row, s[n:, n:]-row @ s[:n, n:]))
    scores = np.zeros(len(candidates))
    for k, sign in enumerate((1., -1.)):
        bra, ket = 0., 0.
        for spin, (inv, col, row, schur) in enumerate(terms):
            x = host(target[k][spin])
            if x.ndim == 0:
                continue
            y = np.stack([host(pair[k][spin]) for pair in candidates])
            scores += sign*np.einsum('ia,kia->k', x, inv.T @ y @ schur.T)
            bra += (x*row.T).sum()
            ket += np.einsum('ia,kia->k', col, y)
        scores += sign*bra*ket
    values = abs(scores*det)
    if values.argmax() != state-1 or values[state-1] < .95:
        raise RuntimeError(f'check displaced root identity {values}')
    return float(values[state-1])


def _nuclear(td, state, offset, options):
    mol = _move(td.mol, offset)
    other = solve(mol, **options)
    grad = utd_cpcm._analyze(other, state, tol=1.e-12)
    field = multipole._operators(mol, ORIGIN)[:3]
    moment = multipole._nuclear(mol, ORIGIN)[:3]-np.einsum(
        'xij,ij->x', field, host(grad['density'].sum(axis=0)))
    return other, grad['gradient'].ravel(), moment, grad['energy']


def _prepare(mol, perturbation, **options):
    return solve(mol, probe=perturbation, **options)


def _gradient(other, state, derivative, field, *, return_density):
    grad = utd_cpcm._analyze(other, state, tol=1.e-12)
    density = host(grad['density'].sum(axis=0))
    potential = np.einsum('xfij,ij->xf', derivative, density)
    z = other.mol.atom_charges()
    gradient = grad['gradient'].ravel()+potential @ field-np.outer(z, field).ravel()
    return (gradient, density) if return_density else gradient


def reference(case, state, basis, point, kwargs):
    name, method, mode, env = case.split('-')
    if mode not in ('td', 'tda') or env not in ('vac', 'eq', 'opt'):
        raise ValueError('use molecule-method-{td,tda}-{vac,eq,opt}')
    options = dict(kwargs, tda=mode == 'tda', method=method, point=point, action=True,
                   roots=max(4, state+1), eps=None if env == 'vac' else 80.151, equilibrium=env == 'eq')
    return solve(molecule(name, basis), **options), options


def spin_fields(case, *, state=1, basis='sto-3g', point=False, records=None, **kwargs):
    """Mix a charge operator, its spin difference and separate spin-local probes."""
    td, options = reference(case, state, basis, point, kwargs)
    mol = td.mol
    op = multipole._operators(mol, ORIGIN)
    zero = np.zeros_like(op[2])
    fields = np.array([[op[2], op[2], op[1], zero], [op[2], -op[2], zero, op[1]]])
    result = utd_response.operators(td, fields, state)
    minimum = 1.
    values, slopes = [], []
    for step in (.0008, .0004, .0002):
        diagonal, row = [], []
        for i, field in enumerate(fields.swapaxes(0, 1)):
            energies, derivatives = [], []
            for sign in (1., -1.):
                other = solve(mol, probe=sign*step*field, **options)
                score = overlap(td, other, state)
                minimum = min(minimum, score)
                energy = float(other._scf.e_tot)+float(other.e[state-1])
                dm = excited_population.densities(other, state, relaxed=True)['relaxed']
                slope = np.einsum('sxij,sij->x', fields, host(dm))
                derivatives.append(slope)
                energies.append(energy)
                if records is not None:
                    records.append(dict(index=i, field=sign*step, energy=energy, overlap=score,
                                        slope=slope.tolist()))
            diagonal.append((sum(energies)-2*result['energy'])/step**2)
            row.append((derivatives[0]-derivatives[1])/(2*step))
        values.append(np.asarray(diagonal))
        slopes.append(np.asarray(row))

    def limit(a):
        return (64*a[2]-20*a[1]+a[0])/45

    h = result['hessian']
    return dict(case=case, point=point, state=state, basis=basis, overlap=minimum,
                reoptimizations=24, matrix=h.tolist(),
                energy=float(abs(limit(values)-h.diagonal()).max()),
                response=float(abs(limit(slopes)-h).max()))


def field_steps(case, *, state=1, basis='sto-3g', point=False, records=None, **kwargs):
    """Check all nine energy curvatures with a series of nested step sizes."""
    td, options = reference(case, state, basis, point, kwargs)
    electric = utd_response.analyze(td, state, origin=ORIGIN)
    ops = multipole._operators(td.mol, ORIGIN)
    initial = float(td._scf.e_tot)+float(td.e[state-1])
    target = electric['hessian'].diagonal()
    minimum, count = 1., 0
    values = []
    # Nuclear energies linear in the perturbation cancel in the pair sum.
    for h in (.002, .001, .0005, .00025, .000125):
        row = []
        for i, op in enumerate(ops):
            pair = []
            for sign in (-1, 1):
                other = solve(td.mol, probe=sign*h*op, **options)
                score = overlap(td, other, state)
                minimum, count = min(score, minimum), count+1
                energy = float(other._scf.e_tot)+float(other.e[state-1])
                pair.append(energy-initial)
                if records is not None:
                    records.append(dict(index=i, field=sign*h, energy=energy, overlap=score))
            row.append(sum(pair)/h**2)
        values.append(row)
    a = np.array(values)
    b = (4*a[1:]-a[:-1])/3
    c = (16*b[1:]-b[:-1])/15
    return dict(case=case, point=point, state=state, basis=basis, reoptimizations=count,
                overlap=minimum, target=target.tolist(), second=(a-target).tolist(),
                fourth=(b-target).tolist(), sixth=(c-target).tolist())


def benchmark(case, *, fd='none', records=None, state=1, basis='sto-3g', point=False, **kwargs):
    td, options = reference(case, state, basis, point, kwargs)
    result = utd_response.vibrational(td, state, origin=ORIGIN)
    electric = utd_response.analyze(td, state, origin=ORIGIN)
    return report(case, td, state, result, electric, options, fd, records, basis,
                  drivers=(_nuclear, _prepare, _gradient, overlap))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cases', nargs='+')
    cli.add_argument('--basis', default='sto-3g')
    cli.add_argument('--state', type=int, default=1)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument('--spin', action='store_true', help='24 reoptimized spin and charge probes')
    modes.add_argument('--steps', action='store_true', help='90 energy-only field perturbations per case')
    cli.add_argument('--point', action='store_true')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--level', type=int, default=0)
    cli.add_argument('--order', type=int, default=11)
    cli.add_argument('--fd', choices=['none', 'axis', 'all'], default='none')
    args = vars(cli.parse_args())
    spin, steps = args.pop('spin'), args.pop('steps')
    task = spin_fields if spin else field_steps if steps else benchmark
    if task is not benchmark and args.pop('fd') != 'none':
        cli.error('choose one of --fd, --spin or --steps')
    for name in args.pop('cases'):
        print(json.dumps(task(name, **args)), flush=True)
