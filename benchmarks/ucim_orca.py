"""Native open-shell CIM availability and molecular correlation controls.

    python -m benchmarks.ucim_orca run /scratch/ucim --orca /path/to/orca
    python -m benchmarks.ucim_orca collect /scratch/ucim --json ucim_orca7.json
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

DATA = Path(__file__).parent/'data'/'ucim_orca7.json'
SYSTEMS = {
    'nh2': (1, 'N 0 0 0\nH 0 .8 .63\nH 0 -.81 .63'),
    'ch2': (2, 'C 0 0 0\nH 0 .99 .5\nH 0 -.99 .5'),
    'h2o': (0, 'O 0 0 0\nH 0 .76 .58\nH 0 -.76 .58'),
}


def cases():
    for name, (spin, xyz) in SYSTEMS.items():
        reference = 'UHF' if spin else 'RHF'
        for method in ('RI-MP2', 'CCSD(T)'):
            for cim in (False, True):
                key = f'{name}-{method[:2]}-{"cim" if cim else "ref"}'
                yield key, dict(name=name, method=method, reference=reference, cim=cim), (
                    f'! {reference} {method} cc-pVDZ cc-pVDZ/C VeryTightSCF NoSym NoAutoStart'
                    +(' CIM' if cim else '')+f'\n%maxcore 1500\n* xyz 0 {spin+1}\n{xyz}\n*\n')


def parse(path, inp, row):
    if (path/'job.inp').read_text() != inp:
        raise ValueError(f'inconsistent input in {path}')
    text = (path/'job.out').read_text(errors='replace')
    row = dict(row, version=re.search(r'Program Version\s+(\S+)', text)[1],
               returncode=int((path/'returncode').read_text()),
               normal='ORCA TERMINATED NORMALLY' in text)
    row['scf'] = float(re.search(r'^Total Energy\s+:\s+([+-]?\d+\.\d+)\s+Eh', text, re.M)[1])
    if row['cim']:
        row['parameter'] = float(re.search(r'With Parameter\s*=\s*(\d+\.\d+)', text)[1])
        match = re.search(r'There are\s+(\d+) Subsystems', text)
        if match:
            row['subsystems'] = int(match[1])
    if row['normal'] and not row['returncode']:
        row['final'] = float(re.search(r'FINAL SINGLE POINT ENERGY\s+([+-]?\d+\.\d+)', text)[1])
        row['corr'] = round(row['final']-row['scf'], 12)
        if row['method'] == 'CCSD(T)' and not row['cim']:
            for key, label in [('mp2', 'E(MP2)'), ('ccsd', 'E(CORR)'), ('t', 'Triples Correction (T)')]:
                match = re.search(r'^'+re.escape(label)+r'\s+\.{3}\s+([+-]?\d+\.\d+)', text, re.M)
                row[key] = float(match[1])
            if abs(row['ccsd']+row['t']-row['corr']) > 2e-9:
                raise ValueError(f'inconsistent CCSD(T) components in {path}')
    else:
        row['diagnostic'] = list(dict.fromkeys(
            line.strip() for line in text.splitlines() if re.search(
                r'Error \(ORCA_CIM\)|Error \(CIM-RI-MP2\)|cannot retrieve the pair energy matrix|'
                r'error termination|fatal error', line, re.I)))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('inputs', 'run', 'collect'))
    p.add_argument('work', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--json', type=Path)
    args = p.parse_args()
    if args.mode == 'run' and args.orca is None:
        p.error('run requires --orca')
    result = []
    for key, row, inp in cases():
        path = args.work/key
        if args.mode == 'collect':
            result.append(parse(path, inp, row))
            continue
        path.mkdir(parents=True, exist_ok=False)
        (path/'job.inp').write_text(inp)
        if args.mode == 'run':
            with (path/'job.out').open('w') as out:
                proc = subprocess.run([args.orca.resolve(), 'job.inp'], cwd=path,
                                      stdout=out, stderr=subprocess.STDOUT)
            (path/'returncode').write_text(f'{proc.returncode}\n')
            print(key, proc.returncode, flush=True)
    if args.mode == 'collect':
        text = json.dumps(result, indent=2)+'\n'
        if args.json:
            args.json.write_text(text)
        else:
            print(text, end='')


if __name__ == '__main__':
    main()
