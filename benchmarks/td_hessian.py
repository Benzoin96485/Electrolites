"""Full X/Y Hessians, response and IR against freshly solved signed displacements.

python -m benchmarks.td_hessian hf-s1-vac pbe0-t1-opt --fd all
python -m benchmarks.td_hessian hf-s2-eq --point --gpu
"""
import argparse
import json

import numpy as np
from pyscf import gto

from electrolites import multipole, td_response, triplet_grad
from electrolites._ic_subspace import _singles
from electrolites._population import host
from .tda_ir import _explicit, _gradient, _max, _move
from .tda_response import ORIGIN, reference
from .triplet_cpcm import solve


def overlap(td, other, state):
    """Track the signed X.X - Y.Y metric including the occupied determinant."""
    s = gto.intor_cross('int1e_ovlp', td.mol, other.mol)
    s = host(td._scf.mo_coeff).T @ s @ host(other._scf.mo_coeff)
    project = _singles(s, td.mol.nelectron//2, td.singlet)
    terms = []
    for component, left in enumerate(td.xy[state-1]):
        right = np.stack([host(pair[component]) for pair in other.xy])
        terms.append(np.einsum('ia,kia->k', host(left), project(right)))
    values = abs(terms[0]-terms[1])
    if values.argmax() != state-1 or values[state-1] < .95:
        raise RuntimeError(f'check displaced root identity {values}')
    return float(values[state-1])


def _curvature(result):
    h = result['hessian'].transpose(0, 2, 1, 3)
    return h.reshape(3*len(h), -1)


def _nuclear(td, state, offset, options):
    mol = _move(td.mol, offset)
    other = solve(mol, **options)
    grad = triplet_grad._restricted_gradient(other, state, True, 512, 1.e-12, 80, 1.e-7)
    field = multipole._operators(mol, ORIGIN)[:3]
    moment = multipole._nuclear(mol, ORIGIN)[:3]-np.einsum(
        'xij,ij->x', field, host(grad['density']))
    return other, grad['gradient'].ravel(), moment, grad['energy']


def differences(td, state, result, electric, options, fd, records=None, *, drivers=None):
    """Two nuclear/field step sizes with fresh SCF, TD, relaxed density and forces."""
    nuclear, prepare, gradient_fn, track = drivers or (_nuclear, solve, _gradient, overlap)
    mol = td.mol
    h = _curvature(result)
    apt = result['dipole_derivative'].reshape(-1, 3)
    ops = multipole._operators(mol, ORIGIN)
    nuclei = multipole._nuclear(mol, ORIGIN)
    derivative = _explicit(mol)
    nr, nf = len(h), len(ops)
    minimum, count = 1., 0
    checks = {}
    for mode, directions, step in [
            ('nuclear', np.eye(nr), .001), ('electric', np.eye(nf), .00025)]:
        if fd == 'axis':
            directions = directions[[1]] if mode == 'nuclear' else directions[[2, 6]]
        if mode == 'nuclear':
            expected = directions @ np.hstack((h, apt))
        else:
            expected = directions @ electric['hessian']
        estimates, energies, mixed = [], [], []
        for delta in (step, step/2):
            slopes, values, forces = [], [], []
            for d in directions:
                for sign in (1, -1):
                    shift = sign*delta*d
                    if mode == 'nuclear':
                        other, gradient, moment, energy = nuclear(td, state, shift, options)
                        value = np.hstack((gradient, moment))
                    else:
                        op = np.einsum('x,xij->ij', shift, ops)
                        other = prepare(mol, perturbation=op, **options)
                        energy = float(other._scf.e_tot)+float(other.e[state-1])-nuclei @ shift
                        if not d[3:].any():
                            gradient, density = gradient_fn(other, state, derivative, shift[:3],
                                                          return_density=True)
                            forces.append(-gradient)
                        else:
                            # No nuclear differentiation of quadrupole fields is needed.
                            from electrolites import excited_population
                            dm = excited_population.densities(other, state, relaxed=True)['relaxed']
                            density = host(dm.sum(axis=0))
                        value = np.einsum('xij,ij->x', ops, density)-nuclei
                    tracked = track(td, other, state)
                    minimum, count = min(minimum, tracked), count+1
                    slopes.append(value)
                    values.append(energy)
                    if records is not None:
                        records.append(dict(mode=mode, shift=shift.tolist(), energy=energy,
                                            slope=value.tolist(), overlap=tracked))
            estimates.append((np.array(slopes[::2])-slopes[1::2])/(2*delta))
            energies.append((np.array(values[::2])+values[1::2]-2*result['energy'])/delta**2)
            if forces:
                mixed.append((np.array(forces[::2])-forces[1::2])/(2*delta))
        estimate = (4*estimates[1]-estimates[0])/3
        diagonal = (4*energies[1]-energies[0])/3
        error = estimate-expected
        target = h if mode == 'nuclear' else electric['hessian']
        checks[mode+'_energy'] = _max(diagonal-np.einsum('xi,ij,xj->x', directions, target, directions))
        if mode == 'nuclear':
            checks.update(gradient=_max(error[:, :nr]), moment=_max(error[:, nr:]))
        else:
            d = directions[~directions[:, 3:].any(axis=1), :3]
            checks.update(multipoles=_max(error), force=_max((4*mixed[1]-mixed[0])/3-d @ apt.T))
    return dict(overlap=minimum, reoptimizations=count, **checks)


def benchmark(case, *, fd='none', records=None, **kwargs):
    build, state = reference(case, **kwargs)
    options = dict(build.keywords, tda=False, method=build.args[1])
    td = solve(build.args[0], **options)
    result = td_response.vibrational(td, state, origin=ORIGIN)
    electric = td_response.analyze(td, state, origin=ORIGIN)
    return report(case, td, state, result, electric, options, fd, records, kwargs.get('basis', 'sto-3g'))


def report(case, td, state, result, electric, options, fd, records, basis, drivers=None):
    def residual(r):
        return max(r['cptd_residual'], r['cpscf_residual'], r['asymmetry'])

    row = dict(case=case, backend=result['backend'], basis=basis,
               point=options['point'], gap=result['separation'], root=result['root_number'],
               residual=max(residual(result), residual(electric)), energy=result['energy'],
               gradient=result['gradient'].tolist(), hessian=_curvature(result).tolist(),
               dipole_derivative=result['dipole_derivative'].tolist(),
               multipole_response=(-electric['hessian']).tolist(), moments=(-electric['gradient']).tolist(),
               block_error=max(_max(result['dipole_dipole']+electric['hessian'][:3, :3]),
                               _max(result['dipole']+electric['gradient'][:3])))
    if fd != 'none':
        row['checks'] = differences(td, state, result, electric, options, fd, records, drivers=drivers)
    return row


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cases', nargs='+')
    cli.add_argument('--basis', default='sto-3g')
    cli.add_argument('--point', action='store_true')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--level', type=int, default=0)
    cli.add_argument('--order', type=int, default=11)
    cli.add_argument('--fd', choices=['none', 'axis', 'all'], default='none')
    args = vars(cli.parse_args())
    for name in args.pop('cases'):
        print(json.dumps(benchmark(name, **args)), flush=True)
