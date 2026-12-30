"""CIM controls for ORCA 7.0.0. Generate inputs, run, or parse prior outputs.

    python -m benchmarks.cim_orca inputs /scratch/cim
    python -m benchmarks.cim_orca run /scratch/cim --orca /path/to/orca
    python -m benchmarks.cim_orca collect /scratch/cim --json cim_orca7.json

Never overwrites an existing ORCA calculation. Use a fresh directory to repeat.
The optional CC controls are selected separately via --cc.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

from benchmarks.cim import system

FLOAT = r'[+-]?\d+\.\d+'
DATA = Path(__file__).parent/'data'/'cim_orca7.json'
_FAILURE_CONTROLS = {'clean': 'cc-pVDZ cc-pVDZ/C', 'def2': 'def2-SVP def2-SVP/C',
                     'tight': 'cc-pVDZ cc-pVDZ/C TightPNO', 'shark': 'cc-pVDZ cc-pVDZ/C'}


def cases(cc=False):
    if cc:
        for method in ('CCSD(T)', 'DLPNO-MP2', 'DLPNO-CCSD(T)'):
            for value in ('off', 'default', '0.001'):
                yield method, 'ice2', value
        for variant in _FAILURE_CONTROLS:
            yield 'DLPNO-MP2', 'ice2', variant
        return
    for distance in (2.5, 3., 4.5, 6.):
        for value in ('off', 'default', str(distance-.01), str(distance+.01)):
            yield 'RI-MP2', f'he{distance}', value
    for name in ('ice2', 'alkane2', 'ice6', 'alkane8'):
        for value in ('off', 'default', '1e-8', '0.001', '0.5', '5.5', '20.'):
            yield 'RI-MP2', name, value


def input_text(method, name, value):
    atoms = system(name)
    xyz = '\n'.join(f'{s:<2s} {x:20.13f} {y:20.13f} {z:20.13f}' for s, (x, y, z) in atoms)
    keyword = ' CIM' if value != 'off' else ''
    basis = _FAILURE_CONTROLS.get(value, 'cc-pVDZ cc-pVDZ/C VeryTightSCF NoSym NoAutoStart')
    if value in _FAILURE_CONTROLS:
        block = '%shark PGCFlag 0 end\n' if value == 'shark' else ''
    else:
        block = '' if value in ('off', 'default') else f'%cim\n CIMTHRESH {value}\nend\n'
    return (f'! {method} {basis}{keyword}\n'
            f'%maxcore 1500\n{block}* xyz 0 1\n{xyz}\n*\n')


def parse(path, method, name, value):
    """Derive the reported correlation from the SCF and final total energies.
    Keep independent low-precision subtotals without silently adding them."""
    if (path/'job.inp').read_text() != input_text(method, name, value):
        raise ValueError(f'input mismatch in {path}')
    text = (path/'job.out').read_text(errors='replace')
    row = dict(method=method, system=name, cimthresh=value,
               returncode=int((path/'returncode').read_text()),
               normal='ORCA TERMINATED NORMALLY' in text)
    if value in _FAILURE_CONTROLS:
        row.update(cimthresh='default', control=value)
    row['version'] = re.search(r'Program Version\s+(\S+)', text)[1]
    if row['returncode'] != 0 or not row['normal']:
        row['error'] = list(dict.fromkeys(line.strip() for line in text.splitlines()
                            if re.search('fatal error|cannot open file|Filename: job_SubSYS|'
                                         'cannot retrieve the pair energy matrix', line, re.I)))
        return row
    row['scf'] = float(re.search(r'^Total Energy\s+:\s+('+FLOAT+r')\s+Eh', text, re.M)[1])
    row['final'] = float(re.search(r'FINAL SINGLE POINT ENERGY\s+('+FLOAT+')', text)[1])
    row['corr'] = round(row['final']-row['scf'], 12)
    if value == 'off':
        return row
    row['parameter'] = float(re.search(r'With Parameter\s*=\s*('+FLOAT+')', text)[1])
    n = int(re.search(r'There are\s+(\d+) Subsystems', text)[1])
    table = re.search(r'No\.Basis\s+No\.Central\s*\n(.*?)\n\s*-+', text, re.S)[1]
    clusters = [[int(x) for x in line.split()] for line in table.strip().splitlines()]
    if [x for x, _, _ in clusters] != list(range(n)):
        raise ValueError(f'bad subsystem table in {path}')
    row['basis_central'] = [x[1:] for x in clusters]
    row['removed_virtual'] = text.count('One VIR MO in SYS is lower than LUMO')
    row['added_occupied'] = [int(x) for x in re.findall(r'(\d+) more OCC MOs are added', text)]
    summary = re.search(r'Total CIM MP2/CCSD Correlation Energy is\s+'
                        +r'\s*,\s*'.join(['('+FLOAT+')']*3), text)
    if summary:
        row['summary'] = [float(x) for x in summary.groups()]
    with_t = re.search(r'Total CIM CCSD\(T\) Correlation Energy is\s+('+FLOAT+')', text)
    if with_t:
        row['summary_with_t'] = float(with_t[1])
    lm = re.search(r'LMO Index\s+Correlation Energy\s+Distant Pair\s*\n(.*?)\n\s*=+', text, re.S)
    if lm:
        values = re.findall(r'^\s*\d+\s+('+FLOAT+r')\s+('+FLOAT+r')', lm[1], re.M)
        row['lmo_sums'] = [round(sum(map(float, col)), 6) for col in zip(*values)]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('inputs', 'run', 'collect'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--orca', type=Path, help='full path to the ORCA executable')
    parser.add_argument('--cc', action='store_true', help='CC and DLPNO controls only')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    rows = []
    for method, name, value in cases(args.cc):
        prefix = ('' if method == 'RI-MP2' else method+'_')
        path = args.directory/(prefix+('' if value in _FAILURE_CONTROLS else name+'_')+value)
        if args.mode != 'collect':
            path.mkdir(exist_ok=True, parents=True)
            inp = path/'job.inp'
            expected = input_text(method, name, value)
            if inp.exists() and inp.read_text() != expected:
                raise ValueError(f'input mismatch in {path}')
            if not inp.exists():
                inp.write_text(expected)
            if args.mode == 'run':
                if not args.orca:
                    parser.error('run requires --orca /path/to/orca')
                with (path/'job.out').open('x') as output:
                    p = subprocess.run([str(args.orca.resolve()), 'job.inp'], cwd=path,
                                       stdout=output, stderr=subprocess.STDOUT)
                (path/'returncode').write_text(str(p.returncode))
        if args.mode != 'inputs':
            row = parse(path, method, name, value)
            print(json.dumps(row), flush=True)
            rows.append(row)
    if args.json and rows:
        args.json.write_text('[\n'+',\n'.join(json.dumps(r) for r in rows)+'\n]\n')


if __name__ == '__main__':
    main()
