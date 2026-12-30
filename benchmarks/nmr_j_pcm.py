"""Equilibrium C-PCM Ramsey couplings in water and NH2, including spin response.

    python -m benchmarks.nmr_j_pcm --write-inputs DIR
    python -m benchmarks.nmr_j_pcm --collect DIR
    python -m benchmarks.nmr_j_pcm water-hf nh2-pbe0
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import nmr, nmr_pcm
from electrolites import nmr as response

DATA = Path(__file__).with_name('data')/'nmr_j_pcm_orca7.json'
NAMES = [n for n, (mol, _) in nmr.CASES.items() if mol in ('water', 'nh2')]


def deck(name):
    return nmr_pcm.deck(name).replace('{ shift }', '{ shift, ssall }')


def collect(folder):
    rows = {}
    for name in NAMES:
        row = nmr_pcm.read(folder/name, deck(name))
        pairs = {tuple(sorted(k['pair'])) for k in row['K']}
        if len(row['K']) != 3 or pairs != {(0, 1), (0, 2), (1, 2)}:
            raise ValueError(f'unexpected pairs in {name}')
        rows[name] = row
    return dict(version='ORCA 7.0.0', cases=rows)


def compare(name, ref, gpu=False, *, diagnose=False):
    mf = nmr_pcm.solve(name, gpu)
    pcm = mf.with_solvent
    if len(pcm.surface['grid_coords']) != ref['points']:
        raise ValueError(f'unexpected cavity for {name}')
    pairs = [k['pair'] for k in ref['K']]
    full = response.spin_spin(mf, pairs)
    result = dict(energy=float(mf.e_tot-ref['energy']), **nmr.coupling_errors(full, ref))
    if diagnose:
        # Remove only the variation of the electrostatic potential.
        # The orbitals and their energies still include the equilibrium field.
        with patch.object(pcm, '_B_dot_x', lambda dm: 0.*dm):
            bare = response.spin_spin(mf, pairs, terms=('fc', 'sd'))
        for term in ('fc', 'sd', 'fc_sd'):
            native = np.array([k[term] for k in ref['K']])*(-2. if term == 'fc_sd' else 1.)
            a, b = full['K'][term], bare['K'][term]
            result[term+'_response'] = float(abs(a-b).max())
            result[term+'_fixed_error'] = float(abs(b-native).max())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--write-inputs', type=Path)
    g.add_argument('--collect', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--diagnose', action='store_true')
    p.add_argument('cases', nargs='*', help=', '.join(NAMES))
    args = p.parse_args()
    if args.write_inputs:
        for name in NAMES:
            path = args.write_inputs/name
            path.mkdir(parents=True, exist_ok=True)
            (path/'calc.inp').write_text(deck(name))
        return
    if args.collect:
        DATA.write_text(json.dumps(collect(args.collect), indent=1)+'\n')
        return
    rows = json.loads(DATA.read_text())['cases']
    for name in args.cases or NAMES:
        if name not in NAMES:
            p.error(f'unknown case {name}')
        print(name, json.dumps(compare(name, rows[name], args.gpu, diagnose=args.diagnose)),
              flush=True)


if __name__ == '__main__':
    main()
