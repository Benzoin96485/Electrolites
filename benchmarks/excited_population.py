"""Compare unrelaxed atomic populations with ORCA 7 UPop tables."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import dft, gto

from benchmarks.population_analysis import converge
from electrolites import excited_population

CASES = json.loads(Path(__file__).with_name('data').joinpath('upop_orca7.json').read_text())['cases']


def reference(name):
    """Match ORCA's orbital ranges and request enough roots to cover H2CO."""
    deck = CASES[name]['input']
    header, *atoms = deck.split('* xyz ')[1].splitlines()
    charge, mult = map(int, header.split())
    mol = gto.M(atom=';'.join(atoms[:-1]), basis='def2-svp', charge=charge,
                spin=mult-1, verbose=0)
    tda = 'TDA true' in deck
    if 'PBE' in deck:
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='pbe')
        mf.grids.level = 4
        mf.run(conv_tol=1e-12, conv_tol_grad=3e-7)
        td = mf.TDA() if tda else mf.TDDFT()
    else:
        mf = converge(mol)
        td = mf.TDA() if tda else mf.TDHF()
        td.frozen = 2 if name.endswith('h2co') else 1
    return td.set(nstates=8, conv_tol=1e-6, max_cycle=120).run()


def errors(name, td, result):
    ref = CASES[name]
    diffs = {key: max(float(np.max(abs(result[m][key]-ref[m][key])))
                      for m in ('mulliken', 'lowdin')) for key in ('charges', 'spin')}
    diffs['excitation'] = abs(float(td.e[ref['state']-1])-ref['excitation'])
    diffs['scf'] = abs(float(td._scf.e_tot)-ref['scf_energy'])
    return diffs


def run(name, gpu=False, repeats=1):
    td = reference(name)
    state = CASES[name]['state']
    if gpu:
        # Feed identical orbitals and amplitudes to both analysis paths.
        # A native GPU TD solve is exercised separately without frozen MOs.
        td = copy.copy(td)
        td._scf = td._scf.to_gpu()
    for i in range(repeats):
        start = perf_counter()
        x = excited_population.analyze(td, state)
        elapsed = perf_counter()-start
        assert x['backend'] == ('gpu' if gpu else 'cpu')
        row = dict(name=name, backend=x['backend'], rep=i, state=state, weight=x['weight'],
                   seconds=elapsed, errors=errors(name, td, x),
                   mulliken=x['mulliken']['charges'].tolist(), lowdin=x['lowdin']['charges'].tolist())
        print('RESULT', json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or set(args.cases) - set(CASES):
        parser.error('use positive repeats and cases from ' + ', '.join(CASES))
    for name in args.cases or CASES:
        run(name, args.gpu, args.repeats)
