"""Separate the PBE parameter and quadrature effects on ORCA 7 RPA sums.

    python -m benchmarks.velocity_grids
    python -m benchmarks.velocity_grids --run-orca DIR --compute --write /tmp/sweep.json

The archived diagnostic retains the first excitation energy, size of the
integration grids and the response tensors at a single frequency (0.04 au).
The original spectra and full input decks are in velocity_orca7.json.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft

from benchmarks import velocity_response as v

DATA = v.DATA.with_name('velocity_grids.json')
FOCUS = 'pbe-sto-3g'
SWEEP = [FOCUS, 'pbe-def2-SVP', 'cam-def2-SVP', 'tpss-def2-SVP']
UNPRUNED = [(90, 590), (110, 974), (140, 2030), (180, 3470)]
Z = .04
KEYS = ('dipole_dipole', 'velocity', 'modified_velocity', 'length_velocity', 'velocity_static')


def inputs():
    for name, case in json.loads(v.DATA.read_text()).items():
        inp = case['input']
        method = inp.split()[1]
        if method == 'HF':
            continue
        variants = ['lib-7']
        if name in SWEEP:
            variants.extend(['11', '16'])
        if method in ('PBE', 'PBE0'):
            variants.append('mu-beta-7')
        if name == FOCUS:
            variants.extend(['mu-16', 'beta-16', 'mu-beta-16', 'lib-16'])
        for variant in variants:
            acc = variant.split('-')[-1]
            text = inp
            if acc != '7':
                text = (text.replace('IntAcc 7', f'IntAcc {acc}\n  GridPruning 0')
                        .replace('IntAccXC 7', f'IntAccXC {acc}'))
            if 'beta' in variant:
                text = text.replace('%method\n', '%method\n  CBetaPBE 0.06672455060314922\n')
            if 'mu' in variant:
                text = text.replace('%method\n', '%method\n  XMuePBE 0.2195149727645171\n')
            if variant.startswith('lib'):
                text = text.replace('! '+method, f'! LibXC({method})')
            yield name+'-'+variant, dict(input=text)


def tensors(a):
    return {t: np.asarray(a[t]).tolist() for t in KEYS}


def collect(root):
    out = {}
    for name, deck in inputs():
        path = root/name
        row = v.collect(path)
        if row['input'] != deck['input']:
            raise ValueError(f'check input for {name}')
        pts = re.findall(r'Total number of grid points\s+\.\.\.\s+(\d+)',
                         (path/'s.out').read_text())
        if len(pts) != 2:
            raise ValueError(f'check SCF and TDDFT integration grids for {name}')
        out[name] = dict(first=row['energy'][0], points=list(map(int, pts)),
                         **tensors(v.sos(row, Z)))
    return out


def compute():
    cases = json.loads(v.DATA.read_text())
    out = {}
    for name in SWEEP:
        for level in [4, 5, 6]:
            mf = v.reference(cases[name], level=level)
            out[f'{name}-{level}'] = tensors(v.multipole.polarizability(mf, Z, velocity=True))
    for grid in UNPRUNED:
        mol = v.molecule(cases[FOCUS]['input'], 'sto-3g')
        mf = dft.KS(mol, xc='PBE')
        mf.grids.atom_grid, mf.grids.prune, mf.small_rho_cutoff = grid, None, 0.
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=120)
        if not mf.converged:
            raise RuntimeError(f'unconverged SCF on {grid}')
        out[f'fine-{grid[1]}'] = tensors(v.multipole.polarizability(mf, Z, velocity=True))
    return out


def errors(a, b):
    return np.array([np.max(abs(np.asarray(a[t])-b[t])) for t in KEYS])


def report(data):
    cases = json.loads(v.DATA.read_text())
    print('max absolute differences in order', KEYS)
    for name in SWEEP:
        for acc in ('7', '11', '16'):
            r = v.sos(cases[name], Z) if acc == '7' else data['orca'][name+'-'+acc]
            for level in (4, 5, 6):
                key = f'{name}-{level}'
                print(key, 'vs', acc, errors(r, data['cpu'][key]))
    for _, grid in UNPRUNED:
        key = f'fine-{grid}'
        print(key, 'vs 7', errors(data['cpu'][key], v.sos(cases[FOCUS], Z)))
    for key, row in data['orca'].items():
        if key.startswith(FOCUS+'-'):
            print('fine-3470 vs', key, 'first excitation', row['first'],
                  errors(row, data['cpu']['fine-3470']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--run-orca', type=Path)
    g.add_argument('--collect', type=Path)
    p.add_argument('--compute', action='store_true')
    p.add_argument('--write', type=Path)
    args = p.parse_args()
    if args.run_orca:
        v.run_orca(args.run_orca, dict(inputs()))
    folder = args.run_orca or args.collect
    data = json.loads(DATA.read_text()) if not (folder and args.compute) else {}
    if folder:
        data['orca'] = collect(folder)
    if args.compute:
        data['cpu'] = compute()
    if args.write:
        args.write.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    report(data)
