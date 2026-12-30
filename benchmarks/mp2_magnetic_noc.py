"""ORCA 7.0.0 nucleus-orbit controls for the NH2 radical, in MHz.

    python -m benchmarks.mp2_magnetic_noc --write ROOT
    python -m benchmarks.mp2_magnetic_noc --extract ROOT
    python -m benchmarks.mp2_magnetic_noc

The last command uses only archived output. Each variant changes the list
of requested properties or the order of the hydrogens on the same molecule.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.mp2_magnetic import DH_DATA, _rows, deck, reference
from electrolites import epr_response as epr, mp2_magnetic as mag

DATA = DH_DATA.with_name('mp2_magnetic_noc_orca7.json')
METHODS = ('rsxqidh', 'rsx0dh', 'wb2plyp', 'wb2gpplyp', 'wb2gpplyp-native', 'b2plyp', 'pbe0dh')


def variants(method):
    base = deck('nh2-'+method)
    shift = base.replace(' gtensor true\n gtensor_1el2el true\n', '')
    both = shift.replace('shift, ', '')
    yield 'all', both
    if method != 'rsxqidh':
        return
    yield 'g', base.replace('shift, ', '')
    yield 'shift', shift
    h = both.replace(' Nuclei = all N { aiso, adip, aorb, fgrad }\n', '')
    yield 'H', h
    lines = h.splitlines(keepends=True)
    a, b = [i for i, s in enumerate(lines) if s.startswith('H ')]
    lines[a], lines[b] = lines[b], lines[a]
    yield 'H-swap', ''.join(lines)
    yield 'N', both.replace(' Nuclei = all H { aiso, adip, aorb, fgrad }\n', '')
    # ORCA numbers Nuclei selections from one, printed indices from zero.
    yield 'H1', h.replace('all H', '2')
    yield 'H2', h.replace('all H', '3')


def extract(directory, inp):
    out = (directory/'calc.out').read_text()
    if inp != (directory/'calc.inp').read_text():
        raise ValueError(f'input mismatch in {directory}')
    if 'Program Version 7.0.0' not in out or 'ORCA TERMINATED NORMALLY' not in out:
        raise ValueError(f'incomplete ORCA 7.0.0 output in {directory}')
    blocks = out.split('ELECTRIC AND MAGNETIC HYPERFINE STRUCTURE (')[1:]
    result = dict(input=inp)
    for which in ('SCF', 'MP2'):
        block = next(x for x in blocks if re.search(rf'Method +: {which}', x) and
                     (which == 'SCF' or re.search(r'Level +: Relaxed density', x)))
        pieces = re.split(r'\n Nucleus +(\d+)\w+ +: A', block)[1:]
        if not pieces:
            raise ValueError(f'no {which} hyperfine data in {directory}')
        result[which.lower()] = [dict(atom=int(i), axes=_rows(b, 'Orientation:', 3),
                                      orbital=_rows(b, 'A(ORB)'))
                                 for i, b in zip(pieces[::2], pieces[1::2], strict=True)]
    return result


def compare(method, data):
    name = 'nh2-'+method
    original = json.loads(DH_DATA.read_text())[name]
    mf, opts = reference(name, grid=(60, 302), ref=original)
    scf = epr.hyperfine_soc(mf, conv_tol=1e-10).A
    mp2 = [a['A_orb'] for a in mag.hyperfine(mf, mean_field='relaxed', **opts)]
    combined = {'input': original['input']}
    for k in ('scf', 'mp2'):
        combined[k] = [dict(atom=i, axes=a['axes'], orbital=a['A(ORB)'])
                       for i, a in enumerate(original[k]['hfc'])]
    result = {}
    for mode, inp in [('combined', deck(name)), *variants(method)]:
        row = combined if mode == 'combined' else data[method+'-'+mode]
        if row['input'] != inp:
            raise ValueError(f'archive mismatch for {method}-{mode}')
        order = (0, 2, 1) if mode == 'H-swap' else (0, 1, 2)
        errors = np.full((2, 3), np.nan)
        for j, (key, src) in enumerate((('scf', scf), ('mp2', mp2))):
            for site in row[key]:
                i = order[site['atom']]
                axes = np.array(site['axes'])
                errors[j, i] = abs(np.diag(axes.T @ src[i] @ axes)-site['orbital']).max()
        print(f'{method:10} {mode:10}', 'SCF', errors[0], 'relaxed', errors[1], flush=True)
        result[mode] = errors
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path)
    mode.add_argument('--extract', type=Path)
    args = parser.parse_args()
    if not args.write and not args.extract:
        data = json.loads(DATA.read_text())
        for method in METHODS:
            compare(method, data)
        return
    data = {}
    for method in METHODS:
        for mode, inp in variants(method):
            key = method+'-'+mode
            if args.write:
                path = args.write/key
                path.mkdir(parents=True, exist_ok=True)
                (path/'calc.inp').write_text(inp)
            else:
                data[key] = extract(args.extract/key, inp)
    if args.extract:
        DATA.write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    main()
