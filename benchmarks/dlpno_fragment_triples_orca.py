"""Fresh ORCA 7 fragment controls for the expanded RHF triples models."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data.nist import BOHR

from benchmarks import dlpno_fragment_field_orca as field
from benchmarks.dlpno_fragment_orca import _run
from benchmarks.dlpno_fragment_triples import direction, problem, STEPS


CASES = ('full', 'trimer', 'exclude', 'compact')


def deck(case, level, mode, displacement, *, native_stop=False):
    """Native (T) is the semicanonical model. Native (T1) is iterative."""
    mol, opts = problem(case)
    if case not in CASES or level not in ('t0', 't1') or mode not in ('geometry', 'electric'):
        raise ValueError('Expected an expanded no-core triples control')
    efield = displacement if mode == 'electric' else 0.
    text = field.deck('rhf', 'ccsd', efield, tol_e=1.e-12, strict=True).split('* xyz')[0]
    text = text.replace('DLPNO-CCSD', 'DLPNO-CCSD(T)' if level == 't0' else 'DLPNO-CCSD(T1)')
    controls = '\n TCutTNO 1.e-14\n TNOSCALES 1.0\n TNOSCALEW 1.0\n TriTolE 1.e-12'
    if level == 't1' and not native_stop:
        controls += '\n TCutIter 0.0'
    if case == 'exclude':
        controls += '\n NoTriplesFragments 1, 2'
    text = text.replace(' TCutPNOSingles 1.e-14', ' TCutPNOSingles 1.e-14'+controls)
    coords = mol.atom_coords()
    if mode == 'geometry':
        coords += displacement*direction(mol)
    label = {atom: i+1 for i, atoms in enumerate(opts['fragments']) for atom in atoms}
    text += '* xyz 0 1\n'
    for i, xyz in enumerate(BOHR*coords):
        text += f'{mol.atom_symbol(i)}({label[i]}) '+' '.join(f'{x:.15f}' for x in xyz)+'\n'
    return text+'*\n'


def point(root, executable, case, level, mode, t, *, native_stop=False):
    path = root/f'{mode}{t:+.7f}'
    text = deck(case, level, mode, t, native_stop=native_stop)
    _run(path, executable, text)
    out = (path/'test.out').read_text(errors='replace')
    if ((path/'test.inp').read_text() != text or 'ORCA TERMINATED NORMALLY' not in out
            or int((path/'returncode').read_text())):
        raise RuntimeError(f'Unexpected input or failed native run in {path}')

    def value(pattern):
        matches = re.findall(pattern, out)
        if not matches:
            raise RuntimeError(f'No {pattern!r} in {path}')
        return float(matches[-1])

    if mode == 'electric' and t:
        requested = np.fromstring(text.split(' EField ')[1].splitlines()[0], sep=',')
        applied = out.split('An Electric Field will be added:')[-1].splitlines()[0]
        actual = np.array(applied.split()[:3], dtype=float)
        if not np.allclose(actual, requested, atol=1.e-15, rtol=5.1e-4):
            raise RuntimeError(f'Applied field differs in {path}')
    count = value(r'Number of Triples that are to be computed\s+\.+\s+(\d+)')
    rank = value(r'Number of TNOs\s+\(0, 1, 2, 3 weak pairs\s*\):\s+(\S+)')
    pnos = value(r'Total Number of PNOs\s+\.+\s+(\d+)')
    skipped = re.findall(r'Triples (\d+) <-> (\d+) <-> (\d+) will be skipped', out)
    if (count != dict(full=2, trimer=7, exclude=5, compact=7)[case]
            or rank != (13 if case == 'full' else 27) or pnos != (39 if case == 'full' else 162)
            or sorted(''.join(x) for x in skipped) != (
                ['111', '211', '221', '222'] if case == 'exclude' else [])):
        raise RuntimeError(f'Unexpected ranks, skipped fragments or triple count in {path}')
    result = dict(energy=value(r'FINAL SINGLE POINT ENERGY\s+(\S+)'), count=int(count),
                  rank=int(rank), pnos=int(pnos), skipped=[''.join(x) for x in skipped],
                  version=re.findall(r'Program Version\s+(\S+)', out)[-1])
    if level == 't1':
        # NoTriplesFragments switches to a shorter settings table
        # in ORCA 7.0.0. Keep absent thresholds explicitly unverified.
        def threshold(name):
            pattern = rf'{name}\s+\.+\s+(\S+)'
            if case == 'exclude' and not re.search(pattern, out):
                return None
            return value(pattern)

        result.update(t0=value(r'The Conventional\s+\(T0\) is\s+(\S+)'),
                      truncated=value(r'The Truncated\s+\(T0\) is\s+(\S+)'),
                      t=value(r'The corrected\s+\(T\) is\s+(\S+)'),
                      iteration_cut=threshold('TCutIter'), fock_cut=threshold('TCutFock'))
        if not native_stop and result['iteration_cut'] not in (None, 0.):
            raise RuntimeError(f'TCutIter was not disabled in {path}')
    else:
        # The summary has only nine decimal places for (T). Use the
        # twelve-place single-point energy for its numerical derivatives.
        result.update(t=value(r'Triples Correction \(T\)\s+\.+\s+(\S+)'))
    return result


def run(root, case, level, executable=None, *, native_stop=False):
    if executable:
        root.mkdir(parents=True, exist_ok=False)

    def evaluate(mode, t):
        return point(root, executable, case, level, mode, t, native_stop=native_stop)

    center = evaluate('geometry', 0.)
    result = dict(case=case, level=level, native_stop=native_stop, center=center, comparisons={})
    for mode in ('geometry', 'electric'):
        rows = []
        for h in STEPS[mode][:2]:
            plus, minus = (evaluate(mode, t) for t in (h, -h))
            keys = ['energy', 't', 't0'] if level == 't1' else ['energy']
            sign = -1 if mode == 'electric' else 1
            derivatives = {k: sign*(plus[k]-minus[k])/(2*h) for k in keys}
            row = dict(step=h, plus=plus['energy'], minus=minus['energy'], derivatives=derivatives)
            if level == 't1':
                row['t'] = [plus['t'], minus['t']]
                row['t0'] = [plus['t0'], minus['t0']]
            rows.append(row)
        result['comparisons'][mode] = rows
    return result


def suite(root, executable=None):
    """Compress the two signs and two step lengths for each native control."""
    steps = {k: [h for step in STEPS[k][:2] for h in (step, -step)] for k in ('geometry', 'electric')}
    result = dict(steps=steps, cases={})
    for case in CASES:
        model = result['cases'][case] = {}
        for name, level in [('native', 't0'), ('native', 't1'), ('stop', 't1')]:
            trial = run(root/f'{name}-{case}-{level}', case, level, executable,
                        native_stop=name == 'stop')
            center = trial['center']
            settings = {k: center[k] for k in ('version', 'count', 'rank', 'pnos', 'skipped')}
            if settings != model.setdefault('settings', settings):
                raise RuntimeError('Native selection or version differs between controls')
            record = {k: v for k, v in center.items() if k not in settings}
            for mode, rows in trial['comparisons'].items():
                values = dict(energy=[x for row in rows for x in (row['plus'], row['minus'])])
                if level == 't1':
                    for key in ('t', 't0'):
                        values[key] = [x for row in rows for x in row[key]]
                record[mode] = values
            model['t1_default' if name == 'stop' else level] = record
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--level', choices=('t0', 't1'))
    parser.add_argument('--suite', action='store_true', help='Rebuild the compact archive')
    parser.add_argument('--native-stop', action='store_true',
                        help='Leave the native per-triple iteration cutoff unchanged')
    parser.add_argument('--orca', type=Path, help='Run a new series, otherwise parse existing files')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.suite:
        if args.case or args.level or args.native_stop:
            parser.error('The suite includes every setting')
        data = suite(args.root, args.orca)
    else:
        if not args.case or not args.level:
            parser.error('Choose --case and --level or request --suite')
        data = run(args.root, args.case, args.level, args.orca, native_stop=args.native_stop)
    text = json.dumps(data, indent=2, allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
