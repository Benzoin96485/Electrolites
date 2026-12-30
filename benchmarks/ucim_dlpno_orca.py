"""ORCA 7 local-solver controls at the geometries of benchmarks.ucim_orca.

    python -m benchmarks.ucim_dlpno_orca run /scratch/newdir --orca /path/to/orca
    python -m benchmarks.ucim_dlpno_orca collect /scratch/newdir --json table.json
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

from .ucim_orca import cases as canonical_cases, parse as canonical_parse

DATA = Path(__file__).parent/'data'/'ucim_dlpno_orca7.json'
WATER = {'normal': '', 'nofit': 'TCutMKN 0', 'nopao': 'TCutDO 0', 'nopno': 'TCutPNO 0',
         'full': 'TCutMKN 0 TCutDO 0 TCutPNO 0 FCut 0'}


def cases():
    for _, row, inp in canonical_cases():
        local = 'DLPNO-'+row['method'].removeprefix('RI-')
        key = f"{row['name']}-{local[6:8]}-{'cim' if row['cim'] else 'ref'}"
        inp = inp.replace(row['method'], local, 1)
        row = dict(row, method=local)
        yield key, row, inp
        if key == 'h2o-MP-ref':
            for tag, switches in WATER.items():
                header = inp.replace('! RHF', '! UHF')
                if switches:
                    header = header.replace('* xyz', f'%mp2 {switches} end\n* xyz')
                yield 'h2o-UHF-'+tag, dict(row, reference='UHF', control=tag), header


def parse(path, inp, row):
    rec = canonical_parse(path, inp, row)
    text = (path/'job.out').read_text(errors='replace')
    if not rec['normal'] or rec['returncode']:
        if not rec['diagnostic']:
            raise ValueError(f'no failure diagnostic in {path}')
        if 'job_SubSYS-0000.citations.tmp' in text:
            rec['missing'] = 'job_SubSYS-0000.citations.tmp'
        return rec
    if row['method'] == 'DLPNO-MP2':
        labels = ('aa', 'bb', 'ab') if row['reference'] == 'UHF' else ('rhf',)
        for name, label in [('iterated', 'LMP2 correlation energy (all non-screened pairs)'),
                            ('trunc', 'Semicanonical PNO correction to energy')]:
            values = re.findall(re.escape(label)+r'\s+\.{3}\s+([+-]?\d+\.\d+) Eh', text)
            rec[name] = dict(zip(labels, map(float, values), strict=True))
        if abs(rec['corr']-sum(rec['iterated'].values())-sum(rec['trunc'].values())) > 1e-10:
            raise ValueError(f'unaccounted MP2 component in {path}')
    else:
        def energy(label):
            values = re.findall('^'+re.escape(label)+r'\s+\.{3}\s+([+-]?\d+\.\d+)', text, re.M)
            if len(values) != 1:
                raise ValueError(f'expected one {label} in {path}')
            return float(values[0])

        rec['t'] = energy('Triples Correction (T)')
        if row['cim']:
            # For the one-subsystem RHF control the subsystem's reference
            # is printed as zero. Retain the molecular final-minus-SCF value.
            rec['subsystem_corr'] = energy('Final correlation energy')
        else:
            # ORCA's unrestricted DLPNO-CC driver may switch to QROs.
            # The final total minus the original SCF is then not E(corr).
            rec['delta_scf'] = rec['corr']
            rec['qro'] = 'Re-Reading QRO orbitals for the actual calculation' in text
            rec['cc_reference'] = energy('Reference energy')
            rec['ccsd'] = energy('E(CORR)(corrected)')
            rec['corr'] = energy('Final correlation energy')
            if (abs(rec['final']-rec['cc_reference']-rec['corr']) > 2.e-9
                    or abs(rec['ccsd']+rec['t']-rec['corr']) > 2.e-9):
                raise ValueError(f'unaccounted CC component in {path}')
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('inputs', 'run', 'collect'))
    p.add_argument('work', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--json', type=Path)
    args = p.parse_args()
    if args.mode == 'run' and args.orca is None:
        p.error('run requires --orca')
    rows = []
    for key, row, inp in cases():
        path = args.work/key
        if args.mode == 'collect':
            rows.append(parse(path, inp, row))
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
        text = json.dumps(rows, indent=2, allow_nan=False)+'\n'
        if args.json:
            args.json.write_text(text)
        else:
            print(text, end='')


if __name__ == '__main__':
    main()
