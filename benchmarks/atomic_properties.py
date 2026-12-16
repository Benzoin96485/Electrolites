"""Independent ORCA 7 controls for the radial stockholder profiles."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from pyscf import dft, gto

from benchmarks.population_analysis import converge
from electrolites import stockholder

DATA = json.loads(Path(__file__).with_name('data').joinpath('atomic_orca7.json').read_text())
CASES = DATA['cases']


def molecule(name):
    deck = CASES[name]['input']
    header, *atoms = deck.split('* xyz ')[1].splitlines()
    charge, mult = map(int, header.split())
    return gto.M(atom=';'.join(atoms[:-1]), basis=deck.split()[2], charge=charge,
                 spin=mult-1, verbose=0)


def reference(name):
    mol = molecule(name)
    if not name.startswith('pbe-'):
        return converge(mol)
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='pbe')
    mf.grids.level = 4
    if name == 'pbe-cucl2':
        # Both programs have an inverted beta frontier at this stationary
        # point. Warm up with a shift, then optimize the occupied subspace
        # at zero shift without resetting the occupations by energy.
        mf.set(level_shift=.25, conv_tol=1e-10, conv_tol_grad=1e-6,
               max_cycle=25, diis_space=12, direct_scf=False).kernel()
        mf.level_shift = 0.
        so = mf.newton().set(conv_tol=1e-12, conv_tol_grad=2e-7, ah_lindep=1e-20,
                             ah_conv_tol=1e-15, max_cycle=50)
        so.kernel(mf.mo_coeff, mf.mo_occ)
        mf = so.undo_soscf()
    else:
        mf.run(conv_tol=1e-12, conv_tol_grad=2e-7, max_cycle=160)
    if not mf.converged:
        raise RuntimeError(f'PBE SCF failed for {name}')
    return mf


def compare(mf, name, level):
    ref = CASES[name]
    start = perf_counter()
    h = stockholder.hirshfeld(mf, proatoms='orca7', level=level, moments=False)
    return dict(name=name, backend=h['backend'], level=level, ngrid=h['ngrid'],
                seconds=perf_counter()-start, energy_error=float(mf.e_tot)-ref['energy'],
                charge_error=float(np.max(abs(h['charges']-ref['charges']))),
                spin_error=float(np.max(abs(h['spin']-ref['spin']))),
                electron_error=h['electron_error'], orca_electron_error=ref['electron_error'],
                charges=h['charges'].tolist(), spin=h['spin'].tolist())


def run(name, gpu=False, level=5, repeats=1):
    # Compare partitioning on common converged orbitals. The separate
    # population_analysis benchmark solves the whole problem on the GPU.
    mf = reference(name)
    if gpu:
        import cupy as cp
        mf = mf.to_gpu()
    for i in range(repeats):
        row = compare(mf, name, level)
        assert row['backend'] == ('gpu' if gpu else 'cpu')
        row['rep'] = i
        row['peak_rss_MiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        if gpu:
            row['device_pool_MiB'] = cp.get_default_memory_pool().total_bytes() / 2**20
        print('RESULT', json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or set(args.cases) - CASES.keys():
        parser.error('use positive repeats and cases from ' + ', '.join(CASES))
    for name in args.cases or CASES:
        run(name, args.gpu, args.level, args.repeats)
