"""Reoptimized LR-C-PCM gradients, excited-state populations and dielectric derivatives.

    python -m benchmarks.td_cpcm water-hf-s1-opt --fd all --partitions --optical
    python -m benchmarks.td_cpcm water-pbe0-s2-eq --gpu --fd direction --partitions

Use atomic units throughout. No nuclear derivatives enter any displaced energy.
"""
import argparse
from functools import partial
import json
from time import perf_counter

import numpy as np
from pyscf import gto

from electrolites import excited_population, stockholder, td_cpcm
from electrolites._population import array_module, host
from .tda_cpcm import ATOMS
from .triplet_cpcm import differences, same_vectors, solve
from .triplet_fd import _match

PARTITIONS = ('mulliken', 'lowdin', 'hirshfeld')


def operators(mol, atom, level):
    """Construct fixed AO probes independent of the population contractions."""
    from pyscf.dft.gen_grid import Grids
    from pyscf.dft.numint import eval_ao

    if not 0 <= atom < mol.natm:
        raise ValueError('choose a zero-based atom')
    s = mol.intor_symmetric('int1e_ovlp')
    p = np.zeros_like(s)
    lo, hi = mol.aoslice_by_atom()[atom, 2:]
    p[lo:hi, lo:hi] = np.eye(hi-lo)
    yield 'mulliken', .5*(s @ p + p @ s)
    w, u = np.linalg.eigh(s)
    root = (u*np.sqrt(w)) @ u.T
    yield 'lowdin', root @ p @ root
    # Use the same pro-atom profiles but form a matrix instead of sampling
    # the final density. Restrict this small-system probe to one CPU grid.
    grid = Grids(mol).set(level=level).build()
    ao = eval_ao(mol, grid.coords)
    _, partition = stockholder._hirshfeld_weights(mol, mol.atom_coords(), 'orca7', np)
    weight = partition(ao, grid.coords)[atom] * grid.weights
    yield 'hirshfeld', ao.T @ (weight[:, None]*ao)


def field_checks(td, state, solver, pops, *, atom=0, level=2, optical=None, step=1.e-4):
    """Measure N_A = Z_A - charge_A and d(omega)/d(1-1/epsilon_opt)."""
    def probes():
        if pops is not None:
            for key, op in operators(td.mol, atom, level):
                target = float(td.mol.atom_charge(atom)-pops[key]['charges'][atom])
                yield key, target, op
        if optical is not None:
            if td.with_solvent.equilibrium_solvation:
                raise ValueError('vary only the optical dielectric on non-equilibrium roots')
            factor = 1.-1./td.with_solvent.eps
            if not step < factor < 1.-step:
                raise ValueError('optical probe requires 0 < f +/- step < 1')
            yield 'optical', optical/factor, None

    rows = []
    for key, target, op in probes():
        slopes, energies, overlaps, roots = [], [], [], []
        for h in (step, step/2):
            for shift in (h, -h):
                if op is None:
                    other = solver(td.mol, optical=1./(1./td.with_solvent.eps-shift))
                else:
                    other = solver(td.mol, perturbation=shift*op)
                k, score = _match(td, state, other)
                roots.append(k+1)
                overlaps.append(score)
                energies.append(float(other._scf.e_tot)+float(other.e[k]))
            slopes.append((energies[-2]-energies[-1])/(2*h))
        estimate = (4*slopes[1]-slopes[0])/3
        rows.append(dict(direction=key, step=step, target=target, energies=energies,
                         roots=roots, min_overlap=min(overlaps), slopes=slopes,
                         extrapolated=estimate, error=target-estimate))
    return rows


def _differences(a, b):
    return {key: float(abs(host(a[key])-host(b[key])).max())
            for key in ('energy', 'density', 'gradient', 'grid_gradient')}


def benchmark(case, *, gpu=False, basis='6-31g', fd='axis', field=False, step=.001,
              partitions=False, atom=0, optical=False, roots=4, **options):
    system, method, spin, regime = case.split('-')
    if (regime not in ('eq', 'opt') or not spin or spin[0] not in 'st'
            or not spin[1:].isdigit() or not 1 <= int(spin[1:]) <= roots):
        raise ValueError('use e.g. water-hf-s1-opt or liwater-pbe0-t2-eq')
    if step <= 0. or not np.isfinite(step):
        raise ValueError('choose a positive finite step')
    if optical and regime != 'opt':
        raise ValueError('optical check requires an opt case')
    mol = gto.M(atom=ATOMS[system], basis=basis, charge=int(system == 'liwater'), verbose=0)
    state = int(spin[1:])
    solver = partial(solve, method=method, equilibrium=regime == 'eq', singlet=spin[0] == 's',
                     gpu=gpu, nstates=roots, **options)
    td = solver(mol)
    xp = array_module(td._scf.mo_coeff)
    if gpu:
        xp.cuda.get_current_stream().synchronize()
    start = perf_counter()
    r = td_cpcm.analyze(td, state)
    if gpu:
        xp.cuda.get_current_stream().synchronize()
    elapsed = perf_counter()-start
    populations = None
    if partitions:
        populations = excited_population.analyze(td, state, methods=PARTITIONS, level=2, relaxed=True)
    result = dict(case=case, basis=basis, gradient_s=elapsed, roots=host(td.e).tolist(), **options)
    result.update((k, r[k]) for k in ('backend', 'energy', 'excitation', 'state', 'spin', 'tda',
                                     'workspace_mb', 'root_residual', 'orbital_residual'))
    result.update(y_norm=float(np.linalg.norm(host(td.xy[state-1][1]))),
                  gradient=r['gradient'].tolist(),
                  translation=float(abs(r['gradient'].sum(axis=0)).max()),
                  cpcm={k: v.tolist() if isinstance(v, np.ndarray) else v
                        for k, v in r['cpcm'].items()})
    if partitions:
        result.update(atom=atom, charges={k: populations[k]['charges'].tolist() for k in PARTITIONS})
    result['checks'] = differences(td, r, solver, fd=fd, field=field, step=step)
    result['checks'] += field_checks(td, state, solver, populations, atom=atom, step=step/10,
                                     optical=r['cpcm']['coupling'] if optical else None)
    if gpu:
        cpu = solver(mol, gpu=False, iterative=False)
        reference = td_cpcm.analyze(cpu, state)
        result['cpu_delta'] = _differences(r, reference)
        result['cpu_points'] = reference['cpcm']['points']
        if (r['cpcm']['points'] == result['cpu_points'] and
                np.allclose(cpu.with_solvent.surface['grid_coords'],
                            host(td.with_solvent.surface['grid_coords']), atol=1.e-11, rtol=0.)):
            same = td_cpcm.analyze(same_vectors(cpu, td), state)
            result['same_vector_delta'] = _differences(same, reference)
        if partitions:
            other = excited_population.analyze(cpu, state, methods=PARTITIONS, level=2, relaxed=True)
            result['charge_delta'] = {k: float(abs(other[k]['charges']-populations[k]['charges']).max())
                                      for k in PARTITIONS}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='+')
    for name in ('gpu', 'fast', 'iterative', 'tda', 'field', 'partitions', 'optical', 'point'):
        parser.add_argument('--'+name, action='store_true')
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--step', type=float, default=.001)
    parser.add_argument('--level', type=int, default=0)
    parser.add_argument('--atom', type=int, default=0)
    parser.add_argument('--roots', type=int, default=4)
    parser.add_argument('--order', type=int, default=11)
    parser.add_argument('--surface', choices=('ISWIG', 'SWIG'), default='ISWIG')
    parser.add_argument('--fd', choices=('none', 'axis', 'all', 'direction'), default='axis')
    args = vars(parser.parse_args())
    patches = ()
    if args.pop('fast'):
        if not args['gpu']:
            parser.error('--fast requires --gpu')
        import electrolites
        extras = ('fastpcmbatch',) if args.get('point') else ()
        patches = electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk', *extras)
    for name in args.pop('cases'):
        print(json.dumps(dict(benchmark(name, **args), patches=patches), allow_nan=False), flush=True)
