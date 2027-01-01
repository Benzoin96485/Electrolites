"""Verify ORCA 7 ADC2 solver dispatch, iterations and length-gauge tables.

python -m benchmarks.adc_lanczos_orca --run NEW_DIR --orca /path/to/orca
python -m benchmarks.adc_lanczos_orca --read DIR --save new.json
python -m benchmarks.adc_lanczos_orca --audit
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from . import adc_ri_orca as ri
from .adc_df_orca import WATER

ARCHIVE = Path(__file__).with_name('data') / 'adc_lanczos_orca7.json'
SYSTEMS = dict(water=('cc-pVDZ', WATER, 0), methanal=ri.HELD['methanal'],
               lih=('cc-pVDZ', 'Li 0 0 0; H 0 0 1.6', 0))
MODES = dict(default='', davidson=' DoLanczos false', lanczos=' DoLanczos true',
             dav3=' DoLanczos false NDav 3', lan3=' DoLanczos true NDav 3')


def inputs():
    for name, case in SYSTEMS.items():
        text = ri.molecule(*case)
        if name == 'lih':
            # Pin the Li d exponent and the complete correlation fit.
            both = dict(ri.lithium())['both']
            text = both.split('* xyz')[0]+'* xyz'+text.split('* xyz')[1]
        for label, keywords in MODES.items():
            yield name+'/'+label, text.replace('MaxIter 150 end', 'MaxIter 150'+keywords+' end')


def _length(out, name, nroots):
    group = out.split('SPECTRUM FOR '+name+' TRANSITION MOMENTS')
    ri._require(len(group) == 2, 'missing or repeated '+name+' table')
    table = group[1].split('ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS', 1)
    ri._require(len(table) == 2, 'missing length table')
    lines = table[1].split('ABSORPTION SPECTRUM VIA TRANSITION VELOCITY', 1)[0]
    rows = re.findall(r'^\s*0-1A\s+->\s+(\d+)-1A\s+(.+)$', lines, re.M)
    order = [int(i) for i, _ in rows]
    ri._require(sorted(order) == list(range(1, nroots+1)), 'wrong length table states')
    table = np.asarray([data.split() for _, data in rows], dtype=float)
    ri._require(table.shape == (nroots, 8) and np.isfinite(table).all(), 'malformed length table')
    return order, table


def _tables(row, out, *, sorted_batches=False):
    for name, key in [('RIGHT', 'right'), ('LEFT', 'left'), ('LEFT-RIGHT', 'left_right')]:
        order, table = _length(out, name, len(row['ev']))
        expected = (row.setdefault('printed_order', order) if sorted_batches
                    else list(range(1, len(order)+1)))
        ri._require(order == expected, 'wrong length table state order')
        np.testing.assert_allclose(table[:, 0], row['ev'], rtol=0., atol=5.01e-7)
        row[key] = table[:, 3].tolist()
        if key != 'left_right':
            row['dipole_'+key] = table[:, -3:].tolist()


def _strengths(row):
    # Components have five decimal places, oscillator strengths nine.
    # Bound the propagated dot product error using the printed components.
    right, left = (np.asarray(row['dipole_'+side]) for side in ('right', 'left'))
    factor = (2./3.)*np.array(row['ev'])/ri.EV
    n = len(factor)
    eps = .5e-5
    for key, a, b in [('right', right, right), ('left', left, left), ('left_right', left, right)]:
        ri._require(a.shape == b.shape == (n, 3) and len(row[key]) == n
                    and np.isfinite([a, b]).all(), 'invalid length table')
        tol = factor*(eps*(abs(a)+abs(b)).sum(axis=1)+3*eps**2)+.5e-9
        ri._require(np.all(abs(factor*(a*b).sum(axis=1)-row[key]) <= tol),
                    'inconsistent '+key+' oscillator strengths')


def extract(path, text):
    row = ri.extract(path, text)
    out = (path / 'calc.out').read_text()
    block = out.split('RHF ADC2 CALCULATION')[-1].split('EOM iterations have')[0]

    def setting(label):
        found = re.findall('^'+re.escape(label)+r'\s+\.\.\. (\S+)', block, re.M)
        ri._require(len(found) == 1, 'missing or repeated '+label)
        return found[0]

    row['solver'] = setting('Solver')
    row['ndav'] = int(setting('Reduced space size (times number of roots)'))
    row['cis_guess'] = int(setting('Number of roots in the CIS initial guess'))
    row['amplitudes'] = int(setting('Number of amplitudes to be optimized'))
    ri._require(setting('Root homing') == 'on' and setting('Preconditioning update') == 'CIS'
                and setting('Solving roots') == 'together'
                and setting('Number of roots to be optimized') == '3',
                'unexpected root controls')
    table = block.split('Iter    Delta-E          Residual')[-1]
    steps = re.findall(r'^\s*(\d+)\s+([\d.Ee+-]+)\s+([\d.Ee+-]+)\s+[\d.]+\s*$', table, re.M)
    ri._require(steps and [int(s[0]) for s in steps] == list(range(len(steps))),
                'missing iteration numbers')
    row['steps'] = len(steps)
    row['first_residual'] = float(steps[0][-1])
    row['last_residual'] = float(steps[-1][-1])
    if row['normal']:
        _tables(row, out)
    return row


def audit(rows):
    expected = dict(inputs())
    ri._require(rows.keys() == expected.keys(), 'incorrect set of ADC2 cases')
    for key, text in expected.items():
        row = rows[key]
        ri._validate(row, text)
        solver = 'Lanczos' if 'DoLanczos true' in text else 'Davidson'
        ri._require(row['solver'] == solver, 'wrong effective solver '+key)
        ri._require(row['ndav'] == (3 if 'NDav 3' in text else 40), 'unexpected reduced size')
        ri._require(row['amplitudes'] > row['cis_guess'] >= 3, 'invalid guess or amplitude count')
        ri._require(1 <= row['steps'] <= 150 and row['threshold'] == 1.e-8
                    and np.isfinite([row['first_residual'], row['last_residual']]).all()
                    and row['first_residual'] > 0. and row['last_residual'] >= 0.
                    and (row['last_residual'] < row['threshold']) == row['converged'],
                    'invalid iteration record')
        if row['normal']:
            _strengths(row)
        else:
            ri._require(not row['converged'] and row['steps'] == 150
                        and not any(k in row for k in ('right', 'left', 'left_right', 'ev',
                                                       'dipole_right', 'dipole_left')),
                        'expected an unconverged run without transition properties')
    return dict(count=len(rows), normal=sum(q['normal'] for q in rows.values()),
                zero_exit_abort=sum(not q['normal'] and not q['exit'] for q in rows.values()))


def archive():
    rows = json.loads(ARCHIVE.read_text())
    audit(rows)
    return rows


def _cli(description, cases, read, validate, load):
    parser = argparse.ArgumentParser(description=description)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument('--run', type=Path)
    task.add_argument('--read', type=Path)
    task.add_argument('--audit', action='store_true')
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(validate(load())))
        return
    if args.run and not args.orca:
        parser.error('provide --orca with --run')
    rows = {}
    for key, text in cases():
        path = (args.run or args.read) / key
        if args.run:
            path.mkdir(parents=True)
            (path / 'calc.inp').write_text(text)
            with (path / 'calc.out').open('w') as out:
                result = subprocess.run([str(args.orca.resolve()), 'calc.inp'], cwd=path,
                                        stdout=out, stderr=subprocess.STDOUT)
            (path / 'status').write_text(str(result.returncode))
        row = rows[key] = read(path, text)
        steps = ([(b['status'], b['steps']) for b in row['batches']]
                 if 'batches' in row else row['steps'])
        print(key, row['solver'], row['normal'], steps, flush=True)
    print(json.dumps(validate(rows)))
    if args.save:
        with args.save.open('x') as fp:
            json.dump(rows, fp, indent=2, allow_nan=False)
            fp.write('\n')


def main():
    _cli(__doc__, inputs, extract, audit, archive)


if __name__ == '__main__':
    main()
