"""Extract and compare native ORCA 7.0.0 Raman controls for 3c methods."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.composite_3c import deck
from benchmarks.composite_3c_hessian import MOLECULES
from benchmarks.composite_3c_hessian_orca import native
from benchmarks.minix_ecp_fd import run, TIGHT
from benchmarks.vibrations import cartesian, extract

DATA = Path(__file__).with_name('data')/'composite_3c_raman_orca7.json'
CASES = dict(water_hf=('water', 'HF-3c'), water_pbeh=('water', 'PBEh-3c'),
             nh2_pbeh=('nh2', 'PBEh-3c'), agh_pbeh=('agh', 'PBEh-3c'))


def tasks():
    for key, (name, method) in CASES.items():
        atoms, spin = MOLECULES[name]
        text = re.sub(r'%scf .*?end', TIGHT, deck(method, atoms, 0, spin))
        if method == 'HF-3c':
            text = text.replace('%scf ', '%scf SCFMode Direct ')
        yield 'raman', key, text.replace('! ', '! Freq Raman NoAutoStart NoSym NoSOSCF ')


def collect(root):
    data = extract(root/'raman')
    if data['cases'].keys() != CASES.keys():
        raise ValueError('unexpected native 3c Raman cases')
    for folder, key, text in tasks():
        row = data['cases'][key]
        out = (root/folder/key/'calc.out').read_text()
        if (row['input'] != text or 'SCF CONVERGED AFTER' not in out or 'not fully converged' in out
                or np.shape(row['derivative']) != (3*len(row['atoms']), 6)):
            raise ValueError(f'incomplete native 3c Raman case {key}')
    return data


def compare(key, row, *, gpu=False):
    from benchmarks.composite_3c_raman import solve
    mf = solve(key, gpu=gpu, level=(100, 434))
    calc = mf.raman(native(row), mass=row['mass'])
    return {name: float(np.max(abs(calc[name]-value))) for name, value in
            [('derivative', cartesian(row)), ('activity', row['activity']),
             ('depolarization', row['depolarization'])]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--run', type=Path)
    mode.add_argument('--collect', type=Path)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    if args.run:
        if not args.orca:
            p.error('--run requires --orca')
        run(args.run, args.orca, args.jobs, tasks=tasks())
    if args.run or args.collect:
        values = collect(args.run or args.collect)
        args.data.write_text(json.dumps(values, indent=2, allow_nan=False)+'\n')
    else:
        for key, row in json.loads(args.data.read_text())['cases'].items():
            print(key, compare(key, row, gpu=args.gpu), flush=True)


if __name__ == '__main__':
    main()
