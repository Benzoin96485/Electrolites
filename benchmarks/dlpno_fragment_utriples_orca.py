"""ORCA 7 energy and field controls for high-spin fragment triples."""
import argparse
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data.nist import BOHR

from benchmarks import dlpno_fragment_field_orca as field
from benchmarks.dlpno_fragment_orca import _run
from benchmarks.dlpno_fragment_triples import direction, STEPS
from benchmarks.dlpno_fragment_utriples import EXPANDED, problem


CONTROLS = ('ccsd', 'plain', 'coefficients', 'zero', 'tightcc')


def deck(case, kind, level, mode='geometry', displacement=0., control=None):
    if case not in EXPANDED or kind not in ('rohf', 'qro') or level not in ('t0', 't1'):
        raise ValueError('Expected expanded high-spin triples')
    if mode not in ('geometry', 'electric'):
        raise ValueError('Expected geometry or electric')
    if control and (control not in CONTROLS or case == 'exclude' or level != 't1' or displacement):
        raise ValueError('Static controls require a complete iterative calculation')
    mol, opts = problem(case, kind)
    ref = 'rohf' if kind == 'rohf' else 'uhf'
    field_strength = displacement if mode == 'electric' else 0.
    text = field.deck(ref, 'ccsd', field_strength, tol_e=1.e-12, strict=True).split('* xyz')[0]
    if control != 'ccsd':
        text = text.replace('DLPNO-CCSD', 'DLPNO-CCSD(T)' if level == 't0' else 'DLPNO-CCSD(T1)')
    extra = '\n TCutTNO 1.e-14\n TNOSCALES 1.0\n TNOSCALEW 1.0\n TriTolE 1.e-12'
    if level == 't1':
        extra += '\n TCutIter 0.0'
    if case == 'exclude':
        extra += '\n NoTriplesFragments 1, 2'
    if control == 'coefficients':
        extra += '\n TCutCMO 1.e-12\n TCutCPAO 1.e-12'
    if control == 'zero':
        extra = extra.replace('TCutTNO 1.e-14', 'TCutTNO 0.0')
    if control == 'tightcc':
        text = text.replace('STol 1e-10', 'STol 1e-12')
    text = text.replace(' TCutPNOSingles 1.e-14', ' TCutPNOSingles 1.e-14'+extra)
    coords = mol.atom_coords()
    if mode == 'geometry':
        coords += displacement*direction(mol)
    labels = {a: i+1 for i, atoms in enumerate(opts['fragments']) for a in atoms}
    text += '* xyz 0 2\n'
    for i, xyz in enumerate(BOHR*coords):
        symbol = 'H' if control == 'plain' else f'H({labels[i]})'
        text += symbol+' '+' '.join(f'{x:.15f}' for x in xyz)+'\n'
    return text+'*\n'


def point(path, executable, case, kind, level, mode='geometry', t=0., control=None):
    text = deck(case, kind, level, mode, t, control)
    _run(path, executable, text)
    out = (path/'test.out').read_text(errors='replace')
    if ((path/'test.inp').read_text() != text or 'ORCA TERMINATED NORMALLY' not in out
            or int((path/'returncode').read_text())):
        raise RuntimeError(f'Unexpected input or failed output in {path}')

    def value(pattern):
        matches = re.findall(pattern, out)
        if not matches:
            raise RuntimeError(f'No {pattern!r} in {path}')
        return float(matches[-1])

    if mode == 'electric' and t:
        requested = np.fromstring(text.split(' EField ')[1].splitlines()[0], sep=',')
        field_line = out.split('An Electric Field will be added:')[-1].splitlines()[0]
        actual = np.array(field_line.split()[:3], dtype=float)
        if not np.allclose(actual, requested, atol=1.e-15, rtol=5.1e-4):
            raise RuntimeError(f'Unexpected field in {path}')
    pnos = [int(value(rf'Total Number of {key}-PNOs\s+\.+\s+(\d+)'))
            for key in ('IJ', 'IP', 'PQ')]
    if pnos != ([14]*3 if case == 'full' else [92, 46, 23]):
        raise RuntimeError(f'Unexpected PNO counts in {path}')
    row = dict(energy=value(r'FINAL SINGLE POINT ENERGY\s+(\S+)'),
               version=re.findall(r'Program Version\s+(\S+)', out)[-1], pnos=pnos)
    if control == 'ccsd':
        if 'Triples-Correction  ' in out:
            raise RuntimeError(f'Found an unexpected triples correction in {path}')
        return row
    rank = value(r'Number of TNOs\s+\(0, 1, 2, 3 weak pairs\s*\):\s+(\S+)')
    skipped = re.findall(r'Triples (\d+) <-> (\d+) <-> (\d+) will be skipped', out)
    if (rank != (14 if case == 'full' else 23) or sorted(''.join(x) for x in skipped)
            != (['111', '211', '221', '222'] if case == 'exclude' else [])):
        raise RuntimeError(f'Unexpected TNO size or exclusions in {path}')
    row.update(t=value(r'Triples-Correction  +([-.\d]+)'), rank=int(rank),
               skipped=[''.join(x) for x in skipped])
    if level == 't1':
        pattern = r'Total No. of Triples, AAA=(\d+), BBB=(\d+), AAB=(\d+), ABB=(\d+)'
        counts = list(map(int, re.findall(pattern, out)[-1]))
        if counts != dict(full=[0, 0, 1, 0], compact=[1, 0, 6, 3], exclude=[1, 0, 4, 1])[case]:
            raise RuntimeError(f'Unexpected spin triple count in {path}')
        cut = re.findall(r'TCutIter\s+\.+\s+(\S+)', out)
        if (not cut and case != 'exclude') or (cut and float(cut[-1])):
            raise RuntimeError(f'Unexpected iterative stopping control in {path}')
        sectors = re.findall(r'TRIPLES CORRECTION \(([AB]+)\)', out)
        t0 = list(map(float, re.findall(r'The Conventional\s+\(T0\) is\s+(\S+)', out)))
        tn = list(map(float, re.findall(r'The corrected\s+\(T\) is\s+(\S+)', out)))
        if abs(sum(tn)-row['t']) > 2.1e-12:
            raise RuntimeError(f'The spin sum does not close in {path}')
        row.update(counts=counts, iteration_cut=float(cut[-1]) if cut else None,
                   spin_terms={k: [a, b] for k, a, b in zip(sectors, t0, tn, strict=True)})
    return row


def run(root, case, kind, level, executable=None):
    directory = root/f'{case}-{kind}-{level}'
    if executable:
        directory.mkdir(parents=True, exist_ok=False)
    row = dict(case=case, kind=kind, level=level,
               center=point(directory/'center', executable, case, kind, level))
    for mode in ('geometry', 'electric'):
        rows = []
        for h in STEPS[mode][:2]:
            points = [point(directory/f'{mode}{t:+.7f}', executable, case, kind, level, mode, t)
                      for t in (h, -h)]
            slope = {}
            for key in ('energy', 't'):
                a, b = (p[key] for p in points)
                slope[key] = [a, b, (a-b)/((2 if mode == 'geometry' else -2)*h)]
            rows.append(dict(step=h, **slope))
        row[mode] = dict(points=rows, extrapolation=[
            (4*rows[1][k][2]-rows[0][k][2])/3 for k in ('energy', 't')])
    if level == 't1' and case != 'exclude':
        row['controls'] = {
            k: point(directory/k, executable, case, kind, level, control=k) for k in CONTROLS}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--case', choices=EXPANDED)
    parser.add_argument('--kind', choices=('rohf', 'qro'))
    parser.add_argument('--level', choices=('t0', 't1'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    executable = args.orca.resolve(strict=True) if args.orca else None
    data = [run(args.root, *key, executable=executable) for key in product(
        (args.case,) if args.case else EXPANDED, (args.kind,) if args.kind else ('rohf', 'qro'),
        (args.level,) if args.level else ('t0', 't1'))]
    text = json.dumps(data, allow_nan=False, indent=2)+'\n'
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
