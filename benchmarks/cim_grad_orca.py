"""Check ORCA's CIM energy and gradient dispatch, including displaced single points.

    python -m benchmarks.cim_grad_orca run DIRECTORY --orca /path/to/orca
    python -m benchmarks.cim_grad_orca collect DIRECTORY --json result.json
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf.data.nist import BOHR

from .cim import system
from .cim_orca import input_text

DATA = Path(__file__).parent/'data'/'cim_grad_orca7.json'
CASES = {'he2.5': ('off', '2.51', '2.49'), 'ice2': ('off', 'default', '0.001')}
STEPS = (.004, .002)


def inputs(name, value):
    """Displace the last atom along z in bohr. Keep all other settings fixed."""
    base = input_text('RI-MP2', name, value)
    yield 'engrad', base.replace('! ', '! ENGRAD ')
    yield 'sp', base
    symbol, (x, y, z) = system(name)[-1]
    lines = base.splitlines()
    for h in STEPS:
        for sign in (1, -1):
            step = sign*h
            lines[-2] = f'{symbol:<2s} {x:20.13f} {y:20.13f} {z+step*BOHR:20.13f}'
            yield str(step), '\n'.join(lines)+'\n'


def parse(path, inp, key):
    if (path/'job.inp').read_text() != inp:
        raise ValueError(f'input mismatch in {path}')
    text = (path/'job.out').read_text(errors='replace')
    row = dict(version=re.search(r'Program Version\s+(\S+)', text)[1],
               returncode=int((path/'returncode').read_text()),
               normal='ORCA TERMINATED NORMALLY' in text)
    if not row['normal'] or row['returncode']:
        return row
    row['final'] = float(re.search(r'FINAL SINGLE POINT ENERGY\s+([+-]?\d+\.\d+)', text)[1])
    m = re.search(r'There are\s+(\d+) Subsystems', text)
    row['subsystems'] = None if m is None else int(m[1])
    if key == 'engrad':
        row['ri_mp2_gradient'] = 'RI-MP2 ENERGY+GRADIENT' in text
        engrad = path/'job.engrad'
        if engrad.is_file():
            lines = [x.strip() for x in engrad.read_text().splitlines()
                     if x.strip() and not x.strip().startswith('#')]
            n = int(lines[0])
            if abs(float(lines[1])-row['final']) > 1e-10:
                raise ValueError('energy mismatch in engrad')
            row['gradient'] = np.array(lines[2:2+3*n], dtype=float).reshape(n, 3).tolist()
    return row


def collect(path, name, value, orca=None):
    points = {}
    for key, inp in inputs(name, value):
        folder = path/f'{name}_{value}_{key}'
        if orca is not None:
            folder.mkdir(parents=True, exist_ok=False)
            (folder/'job.inp').write_text(inp)
            with (folder/'job.out').open('w') as out:
                run = subprocess.run([str(orca), 'job.inp'], cwd=folder, stdout=out,
                                     stderr=subprocess.STDOUT, check=False)
            (folder/'returncode').write_text(str(run.returncode))
        points[key] = parse(folder, inp, key)
    row = dict(system=name, cimthresh=value, points=points)
    if all('final' in x for x in points.values()):
        def fd(h):
            return (points[str(h)]['final']-points[str(-h)]['final'])/(2*h)
        row['fd_z'] = [fd(h) for h in STEPS]
        row['sp_extrapolated_z'] = (4*row['fd_z'][1]-row['fd_z'][0])/3
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['run', 'collect'])
    p.add_argument('directory', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--json', type=Path)
    args = p.parse_args()
    if args.mode == 'run' and args.orca is None:
        p.error('run requires --orca')
    binary = args.orca.resolve(strict=True) if args.mode == 'run' else None
    rows = []
    for name, values in CASES.items():
        for value in values:
            row = collect(args.directory, name, value, binary)
            rows.append(row)
            print(json.dumps(row))
    if args.json is not None:
        args.json.write_text('[\n'+',\n'.join(json.dumps(x) for x in rows)+'\n]\n')


if __name__ == '__main__':
    main()
