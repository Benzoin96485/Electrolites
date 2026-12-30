"""Point-solute LR-C-PCM TDA Hessians from energies, gradients and ORCA 7 data.

    python -m benchmarks.tda_point_hessian water-hf-s1-opt water-hf-t1-eq --fd full
    python -m benchmarks.tda_point_hessian water-hf-s2-opt --orca --gpu
"""
import argparse
from functools import partial
import json

import numpy as np
from pyscf import gto

from .tda_cpcm import ATOMS, METHODS, differences, overlap
from .tda_cpcm_orca import DATA
from .tda_hessian import flat
from .triplet_cpcm import solve
from electrolites import tda_hessian
from electrolites._population import host


def _case(case):
    system, method, root, regime = case.split('-')
    if (system not in ATOMS or method not in METHODS or regime not in ('eq', 'opt')
            or root not in {f'{s}{k}' for s in 'st' for k in range(1, 5)}):
        raise ValueError('expected system-method-s1|t1-eq|opt, e.g. water-hf-s1-opt')
    return system, method, root, regime == 'eq'


def _same_sites(a, b):
    """Compare retained angular directions per atom, including equal-count swaps."""
    return all(np.array_equal(host(a[k]), host(b[k])) for k in ('gslice_by_atom', 'norm_vec'))


def check(case, *, basis='sto-3g', order=11, level=0, surface='ISWIG', gpu=False,
          fd='direction', step=.001, width_table='jcp2005', switch_cutoff=None,
          iterative=False):
    """Check all Cartesian entries, one projection, or the full energy stencil."""
    system, method, root, eq = _case(case)
    if fd not in ('direction', 'full', 'energy') or not 0 < step < np.inf:
        raise ValueError('specify a displacement mode and a positive finite step')
    mol = gto.M(atom=ATOMS[system], basis=basis, charge=int(system == 'liwater'), verbose=0)
    state = int(root[1:])
    build = partial(solve, method=method, tda=True, singlet=root[0] == 's', equilibrium=eq,
                    point=True, order=order, surface=surface, level=level,
                    width_table=width_table, switch_cutoff=switch_cutoff)
    td = build(mol, gpu=gpu, iterative=iterative)
    result = tda_hessian.analyze(td, state)
    h = flat(result['hessian'])
    g = result['gradient']
    result.update(case=case, basis=basis, order=order, level=level, iterative=iterative, fd=fd,
                  hessian=h.tolist(), gradient=g.tolist(), displaced=[],
                  translation=float(abs(h.reshape(mol.natm, 3, -1).sum(axis=0)).max()))
    if gpu:
        cpu = build(mol)
        control = tda_hessian.analyze(cpu, state)
        result['cpu'] = dict(overlap=overlap(td, cpu, state), points=control['cpcm']['points'],
                             energy_delta=abs(result['energy']-control['energy']),
                             gradient_delta=float(abs(g-control['gradient']).max()),
                             hessian_delta=float(abs(h-flat(control['hessian'])).max()))

    def moved(geom):
        other = build(geom, gpu=gpu, iterative=iterative)
        if not _same_sites(td.with_solvent.surface, other.with_solvent.surface):
            raise RuntimeError('surface membership changed, reduce the step or inspect screening')
        return other

    d = np.eye(len(h))
    if fd == 'direction':
        d = np.random.default_rng(245).normal(size=(1, len(h)))
        d /= np.linalg.norm(d)
    result.update(differences(td, state, moved, d, result['energy'], h, g,
                              (step, step/2), energy_only=fd == 'energy',
                              records=result['displaced']))
    return result


def compare_orca(case, *, gpu=False, level=4):
    """Independent ORCA 7.0.0 oxygen-y column and available full matrices."""
    system, method, root, eq = _case(case)
    key = f'{method}-{root}-{eq}'
    if system != 'water' or key not in DATA['cases']['fixed']:
        raise ValueError('no fixed 110-direction ORCA control for this state')
    row = DATA['cases']['fixed'][key]
    axis = DATA['axis']
    gradients = dict(zip(DATA['steps'], np.asarray(row['gradients']), strict=True))
    columns = [(gradients[h]-gradients[-h])/(2*h) for h in (.002, .001)]
    columns.append((4*columns[1]-columns[0])/3)
    result = dict(case=case, level=level, orca_points=row['points'][0], axis=axis,
                  orca_steps=[.002, .001], orca_columns=np.asarray(columns).tolist())
    mol = gto.M(atom=ATOMS[system], basis='def2-svp', verbose=0)
    settings = dict(gaussian={}, point=dict(point=True),
                    point_jpcb_cutoff=dict(point=True, width_table='jpcb2005', switch_cutoff=1.e-7))
    reference = None
    state = int(root[1:])
    for label, options in settings.items():
        td = solve(mol, method=method, tda=True, singlet=root[0] == 's', equilibrium=eq,
                   order=17, level=level, gpu=gpu, **options)
        if reference is None:
            reference = td
        r = tda_hessian.analyze(td, state)
        h = flat(r['hessian'])
        out = dict(backend=r['backend'], points=r['cpcm']['points'], hessian=h.tolist(),
                   overlap_with_gaussian=overlap(reference, td, state),
                   energy_delta=r['energy']-row['energies'][0],
                   gradient_delta=float(abs(r['gradient'].ravel()-gradients[0]).max()),
                   column_delta=[float(abs(h[:, axis]-v).max()) for v in columns])
        for tag in ('Freq', 'NumFreq'):
            if tag in row:
                out[tag] = float(abs(h-row[tag]['hessian']).max())
        result[label] = out
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='+', help='system-method-root-opt|eq')
    parser.add_argument('--level', type=int)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--orca', action='store_true', help='compare the fixed water archive only')
    parser.add_argument('--basis')
    parser.add_argument('--order', type=int)
    parser.add_argument('--surface', choices=('ISWIG', 'SWIG'))
    parser.add_argument('--width-table', choices=('jcp2005', 'jpcb2005'))
    parser.add_argument('--switch-cutoff', type=float)
    parser.add_argument('--fd', choices=('direction', 'full', 'energy'))
    parser.add_argument('--step', type=float)
    parser.add_argument('--iterative', action='store_true', default=None)
    args = vars(parser.parse_args())
    cases = args.pop('cases')
    if args.pop('fast'):
        if not args['gpu']:
            parser.error('--fast requires --gpu')
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fastjkip1', 'fastejk2', 'fastpcmbatch')
    driver = compare_orca if args.pop('orca') else check
    args = {k: v for k, v in args.items() if v is not None}
    if driver is compare_orca and set(args)-{'level', 'gpu'}:
        parser.error('--orca uses the fixed def2-SVP archive settings')
    for case in cases:
        print(json.dumps(driver(case, **args), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
