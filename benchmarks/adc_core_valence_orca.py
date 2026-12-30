"""Distinguish supported water ADC2 lines from ORCA 7 core-targeting probes.

    python -m benchmarks.adc_core_valence_orca --run DIR --orca /absolute/path/to/orca
    python -m benchmarks.adc_core_valence_orca --read DIR

The ADC2 cases with STEOM flags are unsupported diagnostics. Do not
interpret such roots as CVS eigenvalues. A new directory is required.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV

from electrolites import adc_ops

from .adc_core_valence import WATER
from .adc_df import ao_fit, fitted_reference
from .adc_df_orca import WATER as BASE
from .adc_df_orca import deck
from .adc_ops import solver

TARGET = 'DoCore true DoCVS true CoreOrb[0]=0,0'
FULL = TARGET+' FollowCIS true DoSimpleDens false'
CASES = {
    'frozen': ('ADC2', ''),
    'all': ('ADC2', ''),
    'trans': ('ADC2', 'DoTrans all'),
    'docvs': ('ADC2', 'DoCVS true'),
    'target': ('ADC2', TARGET),
    'simple': ('ADC2', TARGET+' DoSimpleDens false'),
    'follow': ('ADC2', TARGET+' FollowCIS true'),
    'full': ('ADC2', FULL),
    'steom': ('STEOM-CCSD', FULL),
    'eom': ('EOM-CCSD', FULL),
}


def input_deck(case):
    method, flags = CASES[case]
    text = deck('ee', 'tight').replace(' ADC2 ', f' {method} ').replace('NRoots 3', 'NRoots 4')
    text = text.replace(BASE.replace('; ', '\n'), WATER.replace('; ', '\n'))
    if case == 'frozen':
        text = text.replace(' NoFrozenCore ', ' FrozenCore ')
    return text.replace('150 end', f'150 {flags} end')


def read(path):
    out = (path / 'adc.out').read_text()
    data = (path / 'adc.inp').read_bytes()
    case = path.name
    if data != input_deck(case).encode():
        raise ValueError(f'{path}: input file does not match the probe')
    version = re.search(r'Program Version\s+(\S+)', out)
    status = int((path / 'status').read_text())
    normal = ('ORCA TERMINATED NORMALLY' in out and 'error termination' not in out)
    steom = case == 'steom'
    method = 'STEOM' if steom else 'EOM'
    label = ('STEOM-CCSD RESULTS (SINGLETS)' if steom else
             'EOM-CCSD RESULTS (RHS)' if case == 'eom' else 'ADC(2) RESULTS (RHS)')
    section = out.split(label, 1)[-1] if label in out else ''
    roots = list(re.finditer(r'^IROOT=\s+\d+:\s+([-\d.]+) au\s+([-\d.]+) eV', section, re.M))[:4]
    completed = (status == 0 and normal and f'The {method} iterations have converged' in out
                 and len(roots) == 4)
    row = dict(case=case, version=version[1] if version else None, status=status, normal=normal,
               completed=completed, input_sha256=hashlib.sha256(data).hexdigest(),
               output_sha256=hashlib.sha256(out.encode()).hexdigest(),
               svd_error='Error, in SVD compression' in out,
               active_warning='not converged with respect to active space' in out,
               excited_rows=len(re.findall(r'^\s*[1-9]\d*-\w+\s*->\s*\d+-\w+', out, re.M)),
               ground_rows=len(re.findall(r'^\s*0-\w+\s*->\s*\d+-\w+', out, re.M)))
    if not completed:
        return row
    row.update(ev=[float(x[2]) for x in roots], leading=[])
    row['positive'] = all(e > 0. for e in row['ev'])
    if steom:
        row['active_percent'] = []
    for x in roots:
        block = section[x.end():].split('IROOT=', 1)[0]
        if steom:
            active = re.search(r'Percentage Active Character\s+([\d.]+)', block)
            row['active_percent'].append(float(active[1]) if active else None)
            block = block.partition('Excitation in Canonical Basis')[-1]
        block = block.split('\n\n', 1)[0]
        amplitudes = re.finditer(r'^\s*([-\d.]+)\s+(\d+)\s+->\s+(\d+)', block, re.M)
        match = max(amplitudes, key=lambda m: abs(float(m[1])), default=None)
        row['leading'].append([int(match[2]), int(match[3]), float(match[1])] if match else None)
    # Right length table carries six decimal places in eV. ORCA may
    # sort this table by energy, changing the order of the root labels.
    table = out.partition('SPECTRUM FOR RIGHT TRANSITION MOMENTS')[-1]
    rows = re.findall(r'^\s*0-1A\s*->\s*(\d+)-1A\s+([-\d.]+)', table, re.M)
    row['right_ev'] = [float(energy) for _, energy in sorted(rows[:4])]
    return row


def comparison(rows):
    mf = scf.RHF(gto.M(atom=WATER, basis='cc-pvdz', verbose=0)).run(conv_tol=1.e-13)
    # Independent CPU Coulomb metric, correlative auxiliary basis only.
    ri = fitted_reference(mf, ao_fit(mf.mol))
    for name, frozen in [('frozen', (0,)), ('all', ())]:
        a = solver(ri, nroots=4, frozen=frozen)
        e = a._adc_es.E*HARTREE2EV
        ref = rows[name]
        row = dict(baseline=name, valence_ev=e.tolist())
        if ref['completed'] and len(ref['right_ev']) == 4:
            row['max_abs_ev'] = float(np.max(abs(e-ref['right_ev'])))
        if frozen:
            c = adc_ops.core_states(a, (0,), nroots=4)
            x = adc_ops.core_valence(a, c, 0)
            row.update(core_ev=(c.E*HARTREE2EV).tolist(), absorption_ev=x['energy_ev'].tolist(),
                       f_length=x['f_length'].tolist())
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', type=Path)
    mode.add_argument('--read', type=Path)
    parser.add_argument('--orca', type=Path)
    args = parser.parse_args()
    root = args.run or args.read
    if args.run:
        if args.orca is None or not args.orca.is_absolute():
            parser.error('provide --orca with an absolute path')
        root.mkdir(parents=True, exist_ok=False)
    rows = {}
    for case in CASES:
        path = root / case
        if args.run:
            path.mkdir()
            (path / 'adc.inp').write_text(input_deck(case))
            with (path / 'adc.out').open('w') as log:
                proc = subprocess.run([str(args.orca), 'adc.inp'], cwd=path,
                                      stdout=log, stderr=subprocess.STDOUT, check=False)
            (path / 'status').write_text(f'{proc.returncode}\n')
        rows[case] = read(path)
        print(json.dumps(rows[case]), flush=True)
    for row in comparison(rows):
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
