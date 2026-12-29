"""Investigate duplicated or out-of-series 57Fe densities on two sets of SI geometries.

Generate inputs from the article SI or replay the archived subset. The
RI-J controls are independent diagnostics and never enter a calibration.
"""
import argparse
from itertools import product
import json
from pathlib import Path
import re

from benchmarks import mossbauer_water as water

DATA = water.DATA.with_name('mossbauer_si_checks.json')
MODELS = {
    'feno6': (14, '[{Fe-NO}6]+', 1, 1, 42),
    'fe3cn6': (6, '[Fe(III)(CN)6]3-', -3, 2, 13),
    'fe2f6': (1, 'Fe(II)F64-', -4, 5, 7),
    'fe6o4': (14, 'Fe(VI)O42-', -2, 3, 5),
}


def decks(si):
    from pypdf import PdfReader

    pages = PdfReader(si).pages
    vacuum = json.loads(water.base.DATA.read_text())
    for name, geometry in product(MODELS, ('TPSS', 'BP86')):
        i, label, charge, mult, natm = MODELS[name]
        page = i-1 if geometry == 'TPSS' else i+16
        text = '\n'.join(p.extract_text(extraction_mode='layout') for p in pages[page:page+2])
        if text.count(label) != 1:
            raise ValueError(f'check {name} label on SI page {page+1}')
        block = text.split(label)[1].splitlines()[1:]
        coords = []
        for line in block:
            if not line.strip() or re.fullmatch(r'S\d+', line.strip()):
                continue
            if not re.match(r'^\s*[A-Z][a-z]?\s+-?\d+\.\d+', line):
                break
            coords.append(' '.join(line.split()))
        if len(coords) != natm or not coords[0].startswith('Fe '):
            raise ValueError(f'check {name} SI page {page+1}')
        for method in ('TPSS', 'BP86'):
            template = water.control_deck('fe6o4', method, 'tz', 'water', vacuum)
            prefix, suffix = template.split('* xyz')
            prefix = prefix.replace('NoRI', 'RI AutoAux')
            suffix = suffix[suffix.index('\n*'):]
            if mult == 1:
                suffix = suffix.replace('aiso, adip, ', '')
            config = f'{charge} {mult}\n'+'\n'.join(coords)
            yield f'{name}.{geometry}.{method}', prefix+'* xyz '+config+suffix


def collect(root, inputs):
    data = {}
    for key, inp in inputs.items():
        folder = root/key
        row = water.base.extract(folder)
        out = (folder/'scf.out').read_text()
        if (row['input'] != inp or row['version'] != '7.0.0'
                or not re.search(r'Epsilon function type\s+\.\.\.\s+COSMO', out)
                or not re.search(r'Epsilon\s+\.\.\.\s+80\.1510*\b', out)):
            raise ValueError(f'check {folder}')
        data[key] = {k: row[k] for k in ('input', 'version', 'energy_Eh', 'rho0', 'dEQ_MHz', 's2')
                     if k in row}
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--si', type=Path)
    p.add_argument('--run-orca', type=Path)
    p.add_argument('--collect', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.si:
        inputs = dict(decks(args.si))
    else:
        inputs = {k: v['input'] for k, v in json.loads(DATA.read_text()).items()}
    if args.run_orca:
        for k, inp in inputs.items():
            water.run_orca(args.run_orca/k, inp)
    root = args.collect or args.run_orca
    data = collect(root, inputs) if root else json.loads(DATA.read_text())
    if any(data[k]['input'] != v for k, v in inputs.items()):
        raise ValueError('recheck SI coordinates')
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    for name, geom in product(MODELS, ('TPSS', 'BP86')):
        a, b = [data[f'{name}.{geom}.{method}']['rho0'] for method in ('TPSS', 'BP86')]
        print(f'{name:8} {geom}  TPSS {a:.6f}  BP86 {b:.6f}  difference {a-b:+.6f}')


if __name__ == '__main__':
    main()
