"""Compare ORCA 7 EnGrad to its own displaced energies, with grid controls.

    python -m benchmarks.cosx_orca_derivatives --orca /path/to/orca --workers 2

All calculations use fresh directories in TMPDIR and archived molecular
inputs. The optional --out saves the small scalar results, not scratch files.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

BOHR = .529177210903  # angstrom
STEPS = (1e-3, 5e-4)
FINE = (2.5e-4, 1.25e-4)


def grids(mode, mp2):
    if mode == 'default':
        return ''
    if mode == 'no-final':
        return '%method\n UseFinalGridX false\nend\n'
    lines = ['%method', ' GridX 3,3,3', ' IntAccX 4.338,4.338,4.338']
    if mode in ('same', 'same-no-fit'):
        lines.append(' UseFinalGridX false')
    if mode == 'same-no-fit':
        lines.extend([' UseSFitting false', ' UseQGradFit false'])
    if mp2 and mode != 'three':
        lines.extend([' Z_GridX 3', ' Z_IntAccX 4.338', ' Z_GridX_RHS 2'])
    lines.append('end')
    if mp2 and mode != 'three':
        lines.extend(['%mp2', ' GridX 3', ' IntAccX 4.338', 'end'])
    return '\n'.join(lines) + '\n'


def run(exe, header, geometry, step):
    charge, mult, atoms = geometry
    atoms = [a.split() for a in atoms.split(';')]
    atoms[0][3] = f'{float(atoms[0][3]) + step * BOHR:.16f}'
    text = (header + f'* xyz {charge} {mult}\n'
            + '\n'.join(' '.join(a) for a in atoms) + '\n*\n')
    with tempfile.TemporaryDirectory(prefix='cosx-orca-') as root:
        root = Path(root)
        (root / 'job.inp').write_text(text)
        with (root / 'job.out').open('w') as f:
            result = subprocess.run([str(exe), 'job.inp'], cwd=root, stdout=f,
                                    stderr=subprocess.STDOUT)
        out = (root / 'job.out').read_text()
        if result.returncode or 'ORCA TERMINATED NORMALLY' not in out:
            raise RuntimeError(f'Failed input\n{text}\n{out[-2200:]}')
        vals = [float(line) for line in (root / 'job.engrad').read_text().splitlines()
                if '#' not in line and len(line.split()) == 1]
        if int(vals[0]) != len(atoms) or len(vals) != 2 + len(atoms) * 3:
            raise ValueError('unexpected .engrad format')
        points = [int(x) for x in re.findall(
            r'Total number of grid points\s+\.\.\.\s+(\d+)', out)]
        return dict(e=vals[1], g=vals[2:], grids=points,
                    final='Total energy after final integration' in out,
                    legacy='legacy implementation' in out)


def evaluate(job, mode, geometry, exe, fine=False):
    header = job['input'] + '\n' + grids(mode, job['method'] == 'RI-MP2')
    steps = FINE if fine else STEPS
    values = {0.: run(exe, header, geometry, 0.)}
    for h in steps:
        for sign in (1, -1):
            values[h * sign] = run(exe, header, geometry, h * sign)
    center = values[0.]
    d = [(values[h]['e'] - values[-h]['e']) / (2 * h) for h in steps]
    return dict(mol=job['mol'], method=job['method'], ri=job['ri'], mode=mode,
                input=header, values=values, slopes=d,
                error_uEh_per_bohr=[(s - center['g'][2]) * 1e6 for s in d])


def merge(main_file, fine_file, out):
    """Join the two runs, retaining raw energies, full gradients and grid sizes."""
    def key(row):
        return row['mol'], row['method'], row['ri'], row['mode']

    main = {key(row): row for row in json.loads(main_file.read_text())}
    for extra in json.loads(fine_file.read_text()):
        row = main[key(extra)]
        if (row['input'] != extra['input']
                or row['values']['0.0'] != extra['values']['0.0']):
            raise ValueError(f'central repeat differs in {key(row)}')
        row['values'].update(extra['values'])
        row['slopes'].extend(extra['slopes'])
        row['error_uEh_per_bohr'].extend(extra['error_uEh_per_bohr'])
    out.write_text(json.dumps([main[k] for k in sorted(main)], indent=2) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--orca')
    ap.add_argument('--merge', type=Path, nargs=2, metavar=('MAIN', 'FINE'))
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--fine', action='store_true',
                    help='repeat only the final-grid MP2 control at smaller steps')
    ap.add_argument('--molecules', choices=['h2o', 'nh2', 'h2co'],
                    nargs='+', default=['h2o', 'nh2'])
    args = ap.parse_args()
    if args.merge:
        if not args.out:
            ap.error('--merge requires --out')
        return merge(*args.merge, args.out)
    if not args.orca:
        ap.error('supply --orca /path/to/orca or --merge MAIN FINE')
    exe = Path(args.orca).resolve(strict=True)
    data = json.loads((Path(__file__).with_name('data') / 'cosx_orca7.json').read_text())
    cases = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for job in data['runs']:
            if (job['mol'] not in args.molecules or job['basis'].lower() != 'def2-svp'
                    or job['method'] not in ('HF', 'RI-MP2')):
                continue
            modes = ['default']
            if job['ri'] == 'RIJCOSX DEFGRID2':
                modes.extend(['no-final', 'three', 'same', 'same-no-fit'])
                if job['method'] == 'RI-MP2':
                    modes.append('three-response')
            if args.fine or job['mol'] != 'h2o':
                if job['ri'] != 'RIJCOSX DEFGRID2' or job['method'] != 'RI-MP2':
                    continue
                modes = ['default', 'no-final']
            for mode in modes:
                cases.append(pool.submit(evaluate, job, mode, data['geometry'][job['mol']],
                                         exe, args.fine))
        results = []
        for future in concurrent.futures.as_completed(cases):
            row = future.result()
            results.append(row)
            v = row['values'][0.]
            print(row['mol'], row['method'], row['ri'], row['mode'],
                  v['e'], v['g'][2], row['error_uEh_per_bohr'], v['grids'], flush=True)
    for name in args.molecules:
        mp = {r['mode']: r['values'] for r in results if r['mol'] == name
              and r['ri'] == 'RIJCOSX DEFGRID2' and r['method'] == 'RI-MP2'}
        a, b = mp['default'], mp['no-final']
        da = {h: a[h]['e'] - b[h]['e'] for h in a}
        dg = max(np.max(abs(np.array(a[h]['g']) - b[h]['g'])) for h in a)
        print(name, 'final correction', da[0.], 'largest gradient change', dg,
              'correction slopes', [(da[h] - da[-h]) / (2 * h)
                                    for h in (FINE if args.fine else STEPS)])
    if args.out:
        results.sort(key=lambda r: (r['mol'], r['method'], r['ri'], r['mode']))
        args.out.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
