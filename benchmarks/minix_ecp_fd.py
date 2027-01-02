"""Displaced ORCA 7.0.0 energies vs analytic HF-3c gradients with ECPs.

    python -m benchmarks.minix_ecp_fd --run DIR --orca /path/to/orca --jobs 3
    python -m benchmarks.minix_ecp_fd --collect DIR
    python -m benchmarks.minix_ecp_fd
"""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.data.nist import BOHR

from benchmarks.composite_3c import parse
from benchmarks.composite_3c_gradient import read
from benchmarks.minix_ecp import DATA as STANDARD
from benchmarks.minix_ecp import GEOMETRIES, check_ecps, inputs, solve

DATA = Path(__file__).with_name('data')/'minix_ecp_fd_orca7.json'
# One displaced atom, along z. Also test the partner in the zero-virtual He pair.
PROBES = {'orca7_xef2': [1], 'def2_xef2': [1], 'orca7_pbh4': [1], 'orca7_poh2': [1],
          'orca7_rnhe': [0, 1], 'orca7_pbh3': [1], 'orca7_hi': [1]}
STEPS = (.004, .002)
TIGHT = ('%scf Thresh 1e-14 TCut 1e-15 ConvCheckMode 0 MaxIter 250 TolE 1e-12 '
         'TolG 1e-10 TolErr 1e-10 TolX 1e-10 TolMaxP 1e-10 TolRMSP 1e-11 end')


def displaced():
    for name, mode, case, text in inputs():
        key = f'{mode}_{name}'
        if key not in PROBES:
            continue
        text = re.sub(r'%scf .*?end', TIGHT, text).replace('! ', '! NoAutoStart NoSOSCF ')
        yield key, 'engrad', text
        preamble = text.split('* xyz')[0].replace(' EnGrad ', ' ')
        coords = gto.format_atom(case[0], unit='Angstrom')
        for atom in PROBES[key]:
            for h in sorted({s*k for s in STEPS for k in (-2, -1, 1, 2)}):
                atoms = []
                for i, (symbol, xyz) in enumerate(coords):
                    x, y, z = np.asarray(xyz)*BOHR
                    if i == atom:
                        z += h*BOHR
                    atoms.append(f'{symbol} {x:.14f} {y:.14f} {z:.14f}')
                inp = preamble + f'* xyz {case[1]} {case[2]+1}\n' + '\n'.join(atoms) + '\n*\n'
                yield key, f'z{atom}_{h:.3f}', inp


def run(root, orca, jobs, *, tasks=None):
    def calc(task):
        key, tag, text = task
        folder = root/key/tag
        folder.mkdir(parents=True)
        (folder/'calc.inp').write_text(text)
        with (folder/'calc.out').open('w') as stream:
            result = subprocess.run([orca.resolve(), 'calc.inp'], cwd=folder, stdout=stream,
                                    stderr=subprocess.STDOUT)
        print(key, tag, result.returncode, flush=True)
        return result.returncode

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        failed = sum(code != 0 for code in pool.map(calc, displaced() if tasks is None else tasks))
    if failed:
        raise RuntimeError(f'{failed} ORCA jobs failed')


def rnhe_gcp(root, binary=None):
    """Reproduce the imbalanced EnGrad sum using the isolated gCP program."""
    folder = root/'orca7_rnhe'/'gcp'
    xyz = '2\n\n' + GEOMETRIES['rnhe'].replace('; ', '\n') + '\n'
    if binary is not None:
        folder.mkdir(parents=True)
        (folder/'m.xyz').write_text(xyz)
        text = subprocess.check_output([binary, 'm.xyz', '-l', 'hf/minix', '-grad', '-v'],
                                       cwd=folder, text=True, stderr=subprocess.STDOUT)
        (folder/'calc.out').write_text(text)
    text = (folder/'calc.out').read_text()
    if (folder/'m.xyz').read_text() != xyz or 'normal termination of gCP' not in text:
        raise ValueError(f'invalid isolated gCP calculation in {folder}')
    en = float(re.search(r'\bEgcp:\s+(\S+)', text).group(1))
    lines = text.split('gradient: Ggcp')[-1].strip().splitlines()[:2]
    gradient = np.array([line.split() for line in lines], dtype=float)
    if gradient.shape != (2, 3):
        raise ValueError(f'invalid isolated gCP gradient in {folder}')
    return {'energy': en, 'gradient': gradient.tolist()}


def collect(root, data):
    cases = {f'{m}_{n}': case for n, m, case, _ in inputs()}
    rows = {}
    for key, tag, inp in displaced():
        folder = root/key/tag
        if (folder/'calc.inp').read_text() != inp:
            raise ValueError(f'input mismatch in {folder}')
        text = (folder/'calc.out').read_text()
        if not re.search(r'Program Version\s+7\.0\.0\b', text):
            raise ValueError(f'unexpected ORCA version in {folder}')
        elements = [sym for sym, _ in gto.format_atom(cases[key][0])]
        check_ecps(text, elements, key.split('_')[0])
        if tag == 'engrad':
            entry = read(folder, 'HF-3c', cases[key])
            rows[key] = {'gradient': entry['gradient'], 'total': entry['total'], 'points': {}}
        else:
            energy = parse(folder/'calc.out')['total']
            if not energy:
                raise ValueError(f'missing ORCA total energy in {folder}')
            rows[key]['points'][tag] = energy
    rows['orca7_rnhe']['gcp'] = rnhe_gcp(root)
    data.write_text(json.dumps({'program': 'ORCA 7.0.0', 'units': 'Eh, Eh/bohr', 'rows': rows},
                               indent=1, allow_nan=False)+'\n')


def slope(points, atom, step):
    values = [points[f'z{atom}_{k*step:.3f}'] for k in (2, 1, -1, -2)]
    return np.dot(values, [-1, 8, -8, 1])/(12*step)


def compare(data):
    std = json.loads(STANDARD.read_text())['rows']
    rows = json.loads(data.read_text())['rows']
    print('case            atom      fd(.002)    fd(.004)-fd   default-fd     tight-fd    driver-fd')
    for key, atoms in PROBES.items():
        mode, name = key.split('_')
        driver = solve(name, mode).nuc_grad_method().kernel()
        for atom in atoms:
            fd1, fd2 = (slope(rows[key]['points'], atom, s) for s in STEPS)
            values = [fd1, std[key]['gradient'][atom][2], rows[key]['gradient'][atom][2],
                      driver[atom, 2]]
            print(f'{key:16s} {atom}  {fd2:14.9f}', *(f'{v-fd2:12.3e}' for v in values), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument('--run', type=Path)
    source.add_argument('--collect', type=Path)
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--jobs', type=int, default=1)
    cli.add_argument('--data', type=Path, default=DATA)
    opts = cli.parse_args()
    if opts.run:
        if opts.orca is None:
            cli.error('--run requires --orca')
        run(opts.run, opts.orca, opts.jobs)
        rnhe_gcp(opts.run, opts.orca.resolve().with_name('otool_gcp'))
    if opts.run or opts.collect:
        collect(opts.run or opts.collect, opts.data)
    compare(opts.data)
