"""Full Cartesian ORCA NumGrad controls for TDA and TD-ADFT total gradients."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.adft import _read, excitation_output, frozen_count
from benchmarks.adft_excitation import ARCHIVE, H, reference

DATA = ARCHIVE.with_name('adft_numgrad_orca7.json')
NAMES = ('h2_td', 'h2_tda_t', 'water_td', 'water_tda_t_all',
         'cation_td', 'cation_tda_all', 'nh2_td', 'nh2_tda_all')


def decks():
    rows = json.loads(ARCHIVE.read_text())['cases']
    for name in NAMES:
        row = rows[name]
        for h in (H, 2*H):
            deck = row['input'].replace(
                ' EnGrad\n', f' EnGrad NumGrad\n%numgrad CentralDiff true DX {h} end\n')
            yield name, row, h, f'{name}_{h}', deck


def extract(folder):
    data = {}
    for name, row, h, key, deck in decks():
        path = folder/key
        text = _read(path, deck)
        result = excitation_output(path, text, 'IRootMult' in deck)
        n = len(row['gradient'])
        count = 6*(n-1)
        points = re.findall(r'Calculating energy on displaced geometry\s+(\d+)', text)
        if (not re.search(r'Central differences\s+\.\.\. used', text)
                or not re.search(r'Translation invariance\s+\.\.\. used', text)
                or 'CARTESIAN GRADIENT (NUMERICAL)' not in text
                or float(re.search(r'Numerical increment\s+\.\.\. (\S+) bohr', text)[1]) != h
                or list(map(int, points)) != list(range(1, count+1))
                or result['windows'] != row['windows']):
            raise ValueError(f'{key}: unexpected numerical gradient run')
        np.testing.assert_allclose(result['excitation'], row['roots'][0], atol=1e-9, rtol=0)
        lines = (path/'calc.engrad').read_text().splitlines()
        e = float(lines[7])
        if int(lines[3]) != n or abs(e-row['total'][0]) > 1e-9:
            raise ValueError(f'{key}: inconsistent energy or atom count')
        g = np.array(lines[11:11+3*n], float).reshape(-1, 3)
        data[key] = dict(displacements=count, energy=e, gradient=g.tolist())
    return dict(version='ORCA 7.0.0', steps=[H, 2*H], units='Hartree, bohr', cases=data)


def collect(data):
    if (data['version'] != 'ORCA 7.0.0' or data['steps'] != [H, 2*H]
            or set(data['cases']) != {key for _, _, _, key, _ in decks()}):
        raise ValueError('incomplete NumGrad control set')
    rows = json.loads(ARCHIVE.read_text())['cases']
    for name in NAMES:
        row = rows[name]
        g = []
        for step in (H, 2*H):
            sample = data['cases'][f'{name}_{step}']
            if (np.shape(sample['gradient']) != np.shape(row['gradient'])
                    or sample['displacements'] != 6*(len(row['gradient'])-1)
                    or abs(sample['energy']-row['total'][0]) > 1e-9):
                raise ValueError(f'{name}: inconsistent NumGrad control')
            g.append(np.asarray(sample['gradient']))
        yield name, row, g[0], g[1], (4*g[0]-g[1])/3


def replay(data):
    refs = {}
    errors = []
    for name, row, fine, coarse, fourth in collect(data):
        key = name.split('_')[0]
        if key not in refs:
            refs[key] = reference(row['input'], 'cpu')
        mf = refs[key]
        method = mf.TDA if 'TDA true' in row['input'] else mf.TDDFT
        td = method(frozen=frozen_count(mf.mol, row['windows']))
        if mf._fac == 2:
            td.singlet = 'IRootMult' not in row['input']
        td.dense_kernel(nstates=4)
        g = td.Gradients().kernel()
        errors.append([abs(g-v).max() for v in (fine, coarse, fourth)])
        print(f"{name:18s} EnGrad vs NumGrad(4) {abs(row['gradient']-fourth).max():.8f} "
              f"local vs NumGrad(h,2h,4)", *(f'{v:.4g}' for v in errors[-1]))
    maxima = np.max(errors, axis=0)
    print('Max |error| (Eh/bohr)', maxima)
    if not np.all(maxima < [2e-6, 7e-6, 5e-7]):
        raise AssertionError(maxima)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--inputs', type=Path)
    action.add_argument('--extract', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if bool(args.output) != bool(args.extract):
        parser.error('use --extract and --output together')
    if args.inputs:
        args.inputs.mkdir(parents=True)
        for _, _, _, key, deck in decks():
            path = args.inputs/key
            path.mkdir()
            (path/'calc.inp').write_text(deck)
    elif args.extract:
        result = extract(args.extract)
        list(collect(result))
        with args.output.open('x') as out:
            json.dump(result, out, indent=2)
            out.write('\n')
    else:
        replay(json.loads(DATA.read_text()))


if __name__ == '__main__':
    main()
