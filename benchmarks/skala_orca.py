"""ORCA 7 Skala controls at two grids, with reoptimized displaced energies.

Use a compatible standalone LibTorch on LD_LIBRARY_PATH. See M6_SKALA.md.
The SCF marker, the final energy and the gradient file must all agree.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

SYSTEMS = {
    'water': (1, 'O', [[0, 0, 0], [.961, 0, .015], [-.251, .927, -.06]]),
    'amidogen': (2, 'N', [[0, 0, 0], [1.021, .03, 0], [-.285, .996, .055]])}
ECP_SYSTEMS = {
    'HI': (1, 'I', [[0, 0, 0], [1.68, .06, .13]]),
    'CdH': (2, 'Cd', [[0, 0, 0], [1.85, .12, -.07]])}
STEPS = (.004, .002, .001)


def calculate(options, name, level, h):
    mult, symbol, atoms = (ECP_SYSTEMS if options.def2_ecp else SYSTEMS)[name]
    xyz = np.array(atoms, dtype=float)
    xyz[1, 0] += h * .529177210903
    folder = options.work/f'{name}-{level}-{h:+.5f}'
    cutoff = 'WeightCut 0.0 ' if options.no_weight_cut else ''
    geom = ''.join(f'{atom} {x:.15f} {y:.15f} {z:.15f}\n'
                   for atom, (x, y, z) in zip([symbol] + ['H']*(len(atoms)-1), xyz))
    inp = (f'! Skala def2-SVP DefGrid{level} TightSCF NoRI EnGrad NoSym\n'
           f'%method NThreads_Skala 3 {cutoff}end\n'
           f'* xyz 0 {mult}\n{geom}*\n')
    if options.collect:
        if (folder/'job.inp').read_text() != inp:
            raise ValueError(f'different input in {folder}')
    else:
        folder.mkdir()
        (folder/'job.inp').write_text(inp)
        with (folder/'job.log').open('w') as out:
            subprocess.run([options.orca.resolve(), 'job.inp'], cwd=folder, stdout=out, check=True,
                           stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='1'))
    log = (folder/'job.log').read_text(errors='replace')
    if ('ORCA TERMINATED NORMALLY' not in log or 'SCF CONVERGED AFTER' not in log
            or 'not fully converged' in log or 'Call to otool_skala did not succeed' in log
            or 'Program Version 7.0.0 ' not in log):
        raise RuntimeError(f'failed Skala run in {folder}')
    energy, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)', log)
    points = re.findall(r'Total number of grid points\s+\.+\s+(\d+)', log)
    wcut, = re.findall(r'Integration weight cutoff\s+WCut\s+\.+\s+(\S+)', log)
    if float(wcut) != (0. if options.no_weight_cut else 1.e-14):
        raise ValueError(f'unexpected grid cutoff in {folder}')
    data = [line for line in (folder/'job.engrad').read_text().splitlines()
            if line.strip() and not line.strip().startswith('#')]
    if int(data[0]) != len(atoms) or abs(float(data[1])-float(energy)) > 1.e-9:
        raise ValueError(f'inconsistent energy in {folder}')
    result = dict(energy=float(energy), ngrid=int(points[-1]),
                  gradient=np.array(data[2:2+3*len(atoms)], dtype=float).reshape(len(atoms), 3).tolist())
    if options.def2_ecp:
        core, = re.findall(r'ECP Def2-ECP \(replacing (\d+) core electrons', log)
        nel, = re.findall(r'Number of Electrons\s+NEL\s+\.+\s+(\d+)', log)
        if int(core) != 28 or int(nel) != {'I': 26, 'Cd': 21}[symbol]:
            raise ValueError(f'unexpected ECP or electron count in {folder}')
        result.update(core=int(core), electrons=int(nel))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--orca', type=Path)
    mode.add_argument('--collect', action='store_true', help='read a completed calculation directory')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--no-weight-cut', action='store_true', help='set WeightCut 0.0')
    parser.add_argument('--def2-ecp', action='store_true', help='check HI and doublet CdH')
    options = parser.parse_args()
    systems = ECP_SYSTEMS if options.def2_ecp else SYSTEMS
    options.work.mkdir(parents=True, exist_ok=True)
    if not options.collect and any(options.work.iterdir()):
        parser.error('work directory must be empty')
    steps, levels = ((.004,), (2,)) if options.def2_ecp else (STEPS, (2, 3))
    displacements = [0., *(sign*h for h in steps for sign in (-1, 1))]
    keys = [(n, level, h) for n in systems for level in levels for h in displacements]
    with ThreadPoolExecutor(options.jobs) as pool:
        results = dict(zip(keys, pool.map(lambda k: calculate(options, *k), keys)))
    cases = {}
    for n, level, h in keys:
        if h:
            continue
        base = results[n, level, 0.]
        base['h1_x'] = [[step, results[n, level, -step]['energy'], results[n, level, step]['energy']]
                        for step in steps]
        base['displaced_ngrid'] = [[results[n, level, s*step]['ngrid'] for s in (-1, 1)]
                                   for step in steps]
        base['displaced_h1_x_grad'] = [
            [results[n, level, s*step]['gradient'][1][0] for s in (-1, 1)] for step in steps]
        cases[f'{n}-{level}'] = base
    data = dict(orca='7.0.0', basis='def2-svp', systems=systems,
                weight_cut=0. if options.no_weight_cut else 1.e-14, cases=cases)
    options.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
