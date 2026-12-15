"""Compare the individual UHF determinants and the fitted network to ORCA 7."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto

from electrolites.exchange import fit_exchange, multicenter_exchange


DATA = json.loads((Path(__file__).parent / 'data/exchange_orca7.json').read_text())['cases']


def run(name, gpu=False):
    if gpu:
        from gpu4pyscf import scf
    else:
        from pyscf import scf
    case = DATA[name]
    xyz = case['high_spin_input'].split('* xyz 0 ')[1].splitlines()
    mol = gto.M(atom=';'.join(xyz[1:-1]), spin=int(xyz[0])-1, basis='def2-svp', verbose=0)
    states = case['states']
    pop = np.array([x['mulliken'] for x in states])
    spins = [.5]*mol.natm
    ref = fit_exchange(spins, np.sign(pop), [x['energy'] for x in states])
    start = perf_counter()
    high = scf.UHF(mol).run(conv_tol=1e-12)
    t1 = perf_counter()
    calc = multicenter_exchange(high, [[i] for i in range(mol.natm)], spins,
                                min_spin=.5, conv_tol=1e-11)
    wall = perf_counter()-start
    f = calc.fit
    # Match states by measured local spin signs, independent of flip order.
    index = {tuple(row): i for i, row in enumerate(ref.signs)}
    match = [index[tuple(row)] for row in f.signs]
    if len(set(match)) != len(states):
        raise ValueError('spin configurations are incomplete')
    errors = dict(energy=float(np.max(np.abs(f.energies-ref.energies[match]))),
                  spin_square=float(np.max(np.abs(calc.spin_square-
                                      np.array([states[i]['spin_square'] for i in match])))),
                  population=float(np.max(np.abs(calc.spin_populations-pop[match]))),
                  coupling=float(np.max(np.abs(f.couplings-ref.couplings))))
    return dict(system=name, gpu=gpu, states=len(match), pairs=f.pairs,
                J_cm=f.couplings.tolist(), dof=f.dof, max_residual=float(max(abs(f.residuals))),
                errors=errors, wall=wall, high_spin=t1-start, flip_and_fit=wall-(t1-start))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    for rep in range(args.repeats):
        for name in DATA:
            print('RESULT', json.dumps(dict(repeat=rep, **run(name, args.gpu))), flush=True)
