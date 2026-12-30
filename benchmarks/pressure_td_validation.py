"""Named pressure-TD validation sets. One JSON record per converged root.

python -m benchmarks.pressure_td_validation small
python -m benchmarks.pressure_td_validation large 2 3
python -m benchmarks.pressure_td_validation energies --gpu
python -m benchmarks.pressure_td_validation combined --fast-gpu
"""
import argparse
import json

from .pressure_td_hessian import benchmark

SMALL = (
    ('water_rhf_pv', {}),
    ('water_rhf', dict(full=True, surface='SWIG', triplet=True)),
    ('water_cpcm', dict(full=True)),
    ('nh2_pbe0', dict(solvent='eq')),
    ('nh2_uhf', dict(full=True, surface='DROP')),
    ('water_pbe', dict(full=True, solvent='opt')),
    ('water_pbe', dict(triplet=True, xc='tpssh', surface='DROP')),
    ('nh2_uhf', dict(full=True, solvent='opt', xc='cam-b3lyp')),
    ('water_pv_only', dict(full=True, solvent='eq')),
    ('nh2_pbe0', dict(full=True, xc='tpss', surface='SWIG')),
    ('water_vacuum', dict(triplet=True, full=True)),
    ('nh2_uhf', dict(surface='SWIG', solvent='opt', state=2)),
    ('water_cpcm', dict(solvent='opt', triplet=True)),
    ('water_rhf_pv', dict(full=True, solvent='opt', ds=-7., do=1.-1.9)),
    ('water_rhf_pv', dict(full=True, surface='DROP')),
    ('water_tight', dict(full=True)),
    ('water_rhf_pv', dict(state=3, full=True)),
    ('nh2_uhf', dict(full=True, solvent='eq')),
    ('water_pbe', dict(full=True, xc='tpss', solvent='eq')),
    ('nh2_uhf', dict(solvent='opt', xc='pbe')),
)
LARGE = (
    ('water_rhf_pv', {}),
    ('water_rhf', dict(full=True, triplet=True, surface='SWIG')),
    ('water_negative', {}),
    ('water_negative', dict(suppress=True)),
    ('water_cpcm', dict(full=True)),
    ('nh2_uhf', dict(full=True, solvent='eq')),
    ('water_pbe', dict(level=3, full=True)),
    ('nh2_pbe0', dict(level=3, full=True)),
    ('nh2_uhf', dict(surface='DROP')),
    ('water_rhf_pv', dict(surface='DROP', full=True)),
)


def cases(group, gpu):
    """CPU derivative scans and device Hessians share identical central references."""
    table = LARGE if group == 'large' else SMALL
    ids = range(len(table))
    if group == 'energies':
        ids = (0, 2, 4) if gpu else (0, 2, 3, 4, 5, 11)
    if group == 'combined':
        ids = (0, 2, 3, 4, 5, 7) if gpu else (0, 2, 3, 4, 5, 7, 12, 17)
    for i in ids:
        name, opts = table[i]
        params = dict(basis='def2-svp' if group == 'large' else 'sto-3g', level=1, gpu=gpu)
        params.update(opts)
        if group == 'combined':
            # Use positive pV pressure for a two-sided simultaneous perturbation.
            if i in (3, 4, 5, 7, 17):
                params['dv'] = 5.
            params['combined'] = True
        elif group == 'energies':
            params['energy'] = True
        elif not gpu:
            params['fd'] = 'direction' if group == 'large' else 'all'
        yield i, name, params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=['small', 'large', 'energies', 'combined'])
    parser.add_argument('indices', nargs='*', type=int, help='zero-based cases within the named table')
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument('--gpu', action='store_true')
    backend.add_argument('--fast-gpu', action='store_true', help='also use Electrolites J/K and TD kernels')
    args = parser.parse_args()
    if args.fast_gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    rows = list(cases(args.group, args.gpu or args.fast_gpu))
    if set(args.indices).difference(i for i, _, _ in rows):
        parser.error('a requested index is absent in this group and backend')
    for index, name, params in rows:
        if not args.indices or index in args.indices:
            value = benchmark(name, **params)
            value.update(group=args.group, index=index, fast_gpu=args.fast_gpu)
            print(json.dumps(value, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
