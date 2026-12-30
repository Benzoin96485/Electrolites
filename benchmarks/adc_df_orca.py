"""Probe ORCA 7.0 ADC2 and separate printed roots from completed runs.

    python -m benchmarks.adc_df_orca --run DIR --orca /absolute/path/to/orca
    python -m benchmarks.adc_df_orca --read DIR

Each case runs in its own scratch directory. A failed ORCA exit is retained
as a diagnostic only. Do not use properties or energies from it as a pass.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

from .uadc_xas import WATER


def deck(kind, mode):
    method = {'ee': 'ADC2', 'ip': 'IP-ADC2', 'ea': 'EA-ADC2'}[kind]
    scf = ''
    flags = 'VeryTightSCF NoFrozenCore NoRI NoSym NoAutoStart'
    mdci = 'NRoots 3'
    if mode == 'tight':
        flags += ' NoSOSCF NoTRAH'
        scf = ('%scf\n  TolE 1e-12 TolMaxP 1e-10 TolRMSP 1e-11\n'
               '  TolErr 1e-10 TolG 1e-10 TolX 1e-10\n'
               '  ConvCheckMode 0 MaxIter 250\nend\n')
        mdci += ' STol 1e-11 DTol 1e-10 CheckEachRoot true MaxIter 150'
        if kind != 'ee':
            mdci += ' DoDyson false'
    elif mode == 'simple':
        flags = 'TightSCF'
    elif mode == 'right':
        mdci += ' DoTDM false DoLeft false'
    elif mode != 'default':
        raise ValueError(mode)
    atoms = WATER.replace('; ', '\n')
    return (f'! RHF {method} cc-pVDZ cc-pVDZ/C {flags}\n'
            f'{scf}%mdci {mdci} end\n* xyz 0 1\n{atoms}\n*\n')


def extract(path):
    out = (path / 'calc.out').read_text()
    rows = re.findall(r'^IROOT=\s+\d+:\s+([-\d.]+) au', out, re.M)
    status = int((path / 'status').read_text())
    done = (status == 0 and 'ORCA TERMINATED NORMALLY' in out
            and 'EOM iterations have converged' in out and len(rows) >= 3)
    base = re.search(r'Second-order corrected state energy\s*\.\.\.\s*([-\d.]+)', out)
    return dict(case=path.name, exit=status, completed=done,
                mdci_error='error termination in MDCI' in out,
                printed_reference=float(base[1]) if base else None,
                printed_rhs=list(map(float, rows[:3])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument('--run', type=Path)
    task.add_argument('--read', type=Path)
    parser.add_argument('--orca', type=Path)
    args = parser.parse_args()
    if args.run and not args.orca:
        parser.error('supply --orca with --run')
    for kind in ('ee', 'ip', 'ea'):
        for mode in ('simple', 'default', 'tight', 'right'):
            path = (args.run or args.read) / (kind+'_'+mode)
            if args.run:
                path.mkdir(parents=True)
                (path / 'calc.inp').write_text(deck(kind, mode))
                with (path / 'calc.out').open('w') as fp:
                    cmd = [str(args.orca.resolve()), 'calc.inp']
                    p = subprocess.run(cmd, cwd=path, stdout=fp, stderr=subprocess.STDOUT)
                (path / 'status').write_text(str(p.returncode))
            print(json.dumps(extract(path)), flush=True)


if __name__ == '__main__':
    main()
