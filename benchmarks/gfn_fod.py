"""Generate or re-extract the native xTB finite-temperature controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import re

import numpy as np

from benchmarks import gfn_parameters as gf

ARCHIVE = Path(__file__).with_name('data')/'gfn_fod.json'


def cases():
    yield from product(('GFN2', 'spGFN2', 'GFN1', 'spGFN1'),
                       ('oh', 'fecl2', 'water'), (300, 5000))
    yield from product(('GFN2', 'spGFN2'), ('oh',), (100, 200, 400, 475, 500, 1000))


def deck(method, name, temp):
    return gf.deck(method, name, 'builtin').replace(
        '%scf ', f'%scf XTBFOD true SmearTemp {temp} ')


def record(work, case, executable=None):
    method, name, temp = case
    key = f'{method}_{name}_{temp}'
    folder = work/key
    spec = deck(*case)
    if executable is not None:
        folder.mkdir(parents=True)
        gf._invoke(folder, executable, spec)
    text = (folder/'calc.out').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', text.split('****END OF INPUT****')[0], re.M)
    required = ('Program Version 7.0.0 ', 'ORCA TERMINATED NORMALLY',
                'SCF CONVERGED AFTER', 'FOD BASED MULLIKEN REDUCED ORBITAL CHARGES')
    if ((folder/'calc.inp').read_text() != spec or '\n'.join(echo).rstrip() != spec.rstrip()
            or not all(token in text for token in required)):
        raise ValueError(f'{key}: changed input or invalid ORCA output')
    r = _parse_fod(folder, text, method, name)
    r['fod_charge_column'] = [p[0] for p in r.pop('populations')]
    return key, r


def _parse_fod(folder, text, method, name):
    totals = re.findall(r'N_FOD\s+=\s+(\S+)', text)
    spin = re.findall(r'N_FOD\((?:alpha|beta)\)\s+=\s+(\S+)', text)
    # ORCA uses one restricted channel on the closed-shell water control.
    channels = method.startswith('sp') and gf.MOLECULES[name][1] != 1
    if len(totals) != 1 or len(spin) != 2*channels:
        raise ValueError(f'{folder}: unexpected FOD blocks')
    total = float(totals[0])
    by_spin = list(map(float, spin))
    if (not np.isfinite([total, *by_spin]).all() or total < 0
            or by_spin and abs(sum(by_spin)-total) > 2.e-6):
        raise ValueError(f'{folder}: inconsistent spin totals')
    r = gf._parse(folder, text, name, fod=total)
    r['fod'] = total
    r['fod_by_spin'] = by_spin
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run', type=Path)
    group.add_argument('--extract', type=Path)
    parser.add_argument('--orca', default=os.environ.get('ORCA_PATH'))
    parser.add_argument('--output', type=Path, default=ARCHIVE)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    executable = None
    if args.run:
        executable = Path(args.orca or '.').resolve()
        if executable.is_dir():
            executable /= 'orca'
        if not executable.is_file():
            parser.error('provide an ORCA executable with --orca')
        args.run.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = dict(pool.map(lambda c: record(args.run or args.extract, c, executable),
                                cases()))
    lines = [json.dumps(k)+': '+json.dumps(v, allow_nan=False) for k, v in records.items()]
    args.output.write_text('{\n'+',\n'.join(lines)+'\n}\n')
    print(f'{len(records)} finite-temperature controls written to {args.output}')


if __name__ == '__main__':
    main()
