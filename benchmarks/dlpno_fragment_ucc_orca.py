"""Independent native directional derivatives in the expanded H2...H limit."""
import argparse
import json
from pathlib import Path
import re

from pyscf.data.nist import BOHR

from benchmarks.dlpno_fragment_orca import _input, _run
from benchmarks.dlpno_fragment_ucc import direction, problem


EXPANDED = '''TCutDO 1.e-12
 TCutMKN 1.e-12
 TCutPairs 0.0
 TCutPNO 1.e-14
 TCutPNOSingles 1.e-14'''


def deck(kind, displacement=0.):
    mol, _ = problem('full')
    coords = (mol.atom_coords() + displacement * direction(mol))*BOHR
    atoms = ';'.join('H '+' '.join(f'{x:.15f}' for x in r) for r in coords)
    text = _input(atoms, [1, 1, 2], 'ROHF' if kind == 'rohf' else 'UHF', 2,
                  EXPANDED, gradient=False)
    return text.replace('DLPNO-MP2', 'DLPNO-CCSD').replace(
        '%mp2', '%mdci\n PrintLevel 3\n LocRandom 0\n STol 1e-10')


def result(path):
    text = (path/'test.out').read_text(errors='replace')
    if 'ORCA TERMINATED NORMALLY' not in text or int((path/'returncode').read_text()):
        raise RuntimeError(f'ORCA failed in {path}')
    keys = ('IJ', 'IP', 'PQ')
    counts = [int(re.findall(r'Total Number of '+k+r'-PNOs\s+\.\.\.\s+(\d+)', text)[-1])
              for k in keys]
    if counts != [14]*3:
        raise RuntimeError(f'Expected 13 spatial virtuals and the beta SOMO in {path}, got {counts}')
    total = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-.\d]+)', text)[-1])
    return total


def run(root, kind, executable=None):
    if executable:
        root.mkdir(parents=True, exist_ok=False)

    def energy(step):
        folder = root / f'{step:+.6f}'
        _run(folder, executable, deck(kind, step))
        return result(folder)

    row = dict(reference=kind, energy=energy(0.), differences=[])
    for h in (8.e-4, 4.e-4):
        plus, minus = energy(h), energy(-h)
        row['differences'].append(dict(h=h, plus=plus, minus=minus, slope=(plus-minus)/(2*h)))
    a, b = row['differences']
    row['extrapolation'] = (4*b['slope'] - a['slope'])/3
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--kind', choices=('rohf', 'qro'), required=True)
    parser.add_argument('--orca', type=Path, help='omit to parse completed jobs')
    args = parser.parse_args()
    exe = args.orca.resolve(strict=True) if args.orca else None
    print(json.dumps(run(args.root, args.kind, exe), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
