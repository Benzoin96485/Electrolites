"""Probe triplet targeting in ORCA 7.0.0 for ADC(2) and STEOM-CCSD.

python -m benchmarks.radc_triplet_orca "$SCRATCH/new-tribench" --run --workers 4
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from .adc_df_orca import deck
from .radc_triplet import ATOMS

DATA = Path(__file__).parent/'data'/'radc_triplet_orca7.json'


def inputs():
    for name in ('water', 'hf', 'lih', 'hydrogen', 'formaldehyde'):
        geom = ATOMS[name].replace('; ', '\n')
        text = deck('ee', 'tight').split('* xyz')[0] + f'* xyz 0 1\n{geom}\n*\n'
        for flag in ('default', 'true', 'false'):
            options = '' if flag == 'default' else f' DoTriplet {flag}'
            adc = text.replace('NRoots 3', 'NRoots 3'+options)
            yield name+'-adc-'+flag, adc
            if name in ('water', 'formaldehyde'):
                yield name+'-left-'+flag, adc.replace('NRoots 3', 'NRoots 3 DoLeft true')
                yield name+'-steom-'+flag, adc.replace('ADC2', 'STEOM-CCSD')
        if name == 'formaldehyde':
            for n in (1, 2, 4, 6, 8, 10, 12):
                for flag, opts in (('default', ''), ('true', ' DoTriplet true')):
                    yield f'{name}-roots{n}-{flag}', text.replace('NRoots 3', f'NRoots {n}{opts}')
        if name == 'water':
            for kw in ('DoTriplet true DoSinglet false', 'Triplets true',
                       'Triplets true Singlets false', 'Mult 3'):
                yield name+'-parse-'+kw.replace(' ', '_'), text.replace('NRoots 3', 'NRoots 3 '+kw)


def execute(task):
    folder, text = task
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'calc.inp').write_text(text)
    exe = Path(os.environ['ORCA_PATH']).resolve()/'orca'
    with (folder/'calc.out').open('w') as out:
        proc = subprocess.run([exe, 'calc.inp'], cwd=folder, stdout=out,
                              stderr=subprocess.STDOUT, timeout=900)
    (folder/'rc').write_text(str(proc.returncode)+'\n')


def compare(name, nroots=4):
    """Same RHF orbitals, cc-pVDZ/C correlation and spin-resolved adcc checks."""
    from pyscf.adc import radc
    from electrolites import radc_count, radc_triplet
    from .adc_df import RI, ao_fit, fitted_reference
    from .radc_cvs import external_states
    from .radc_triplet import reference

    mf = reference(name, 'cc-pvdz')
    eri = ao_fit(mf.mol)
    ad = external_states(mf, 0, nroots, eri)
    triplet = external_states(mf, 0, nroots, eri, triplet=True)
    solver = radc_triplet.solve(mf, nroots, tol_residual=1.e-9, auxbasis=RI)
    data = dict(singlet=ad.excitation_energy.tolist(),
                triplet=triplet.excitation_energy.tolist(),
                projected=solver.E.tolist(), residual=solver.residual.tolist())
    if name == 'formaldehyde':
        host = radc.RADC(fitted_reference(mf, eri))
        host.method_type, host.compute_properties = 'ee', False
        host.kernel(nroots=1)
        data['threshold'] = [.1, .2, .3, .35, .36]
        data['count'] = radc_count.below(host, data['threshold'])['count'].tolist()
    return data


def read(key, text, path):
    folder = path/key
    if (folder/'calc.inp').read_text() != text:
        raise ValueError(f'changed deck {key}')
    output = (folder/'calc.out').read_text()
    rc = int((folder/'rc').read_text())
    ok = 'ORCA TERMINATED NORMALLY' in output
    if 'Program Version 7.0.0 ' not in output:
        raise ValueError(f'unexpected ORCA version for {key}')
    row = dict(sha256=sha256(text.encode()).hexdigest(), rc=rc, normal=ok)
    if '-parse-' in key:
        match = re.search(r'Last token : (\w+)', output)
        if ok or not match or rc != 11:
            raise ValueError(f'unexpected parser result for {key}')
        row['token'] = match.group(1)
        return row
    if not ok or rc or 'error termination' in output.lower():
        raise ValueError(f'failed calculation for {key}')
    if '-steom-' in key:
        # STEOM output also includes earlier CIS and charged roots. Read
        # only the final method-labelled sections, including total spin.
        for kind in ('SINGLETS', 'TRIPLETS'):
            header = f'STEOM-CCSD RESULTS ({kind})'
            if header in output:
                pairs = re.findall(
                    r'^IROOT=\s+\d+:\s+([-\d.]+) au[^\n]+<S\*\*2> =\s+([-\d.]+)',
                    output.split(header)[1], re.M)
                row[kind.lower()] = [[float(x), float(s)] for x, s in pairs[:3]]
        return row
    if 'ADC(2) RESULTS (RHS)' not in output:
        raise ValueError(f'wrong driver for {key}')
    n = int(re.search(r'NRoots (\d+)', text).group(1))
    energies = re.findall(r'^IROOT=\s+\d+:\s+([-\d.]+) au', output, re.M)
    if len(energies) != 2*n:
        raise ValueError(f'incomplete right and left roots for {key}')
    row['rhs'], row['lhs'] = np.array(energies, float).reshape(2, n).tolist()
    pattern = r'^\s*0-1A\s+->\s+(\d+)-(\d+)A\s+([\d.]+)\s+\S+\s+\S+\s+([-\d.]+)'
    lines = re.findall(pattern, output, re.M)
    if (len(lines) < n or {int(i) for i, *_ in lines[:n]} != set(range(1, n+1))
            or re.search(r'0-1A\s+->\s+\d+-3A', output)):
        raise ValueError(f'check spin assignments in {key}')
    row['length'] = [[int(i), int(mult), float(e), float(f)] for i, mult, e, f in lines[:n]]
    return row


def validate(rows):
    if set(rows) != {key for key, _ in inputs()}:
        raise ValueError('incomplete ORCA audit')
    for key, text in inputs():
        r = rows[key]
        if r['sha256'] != sha256(text.encode()).hexdigest():
            raise ValueError(f'deck mismatch {key}')
        if '-parse-' in key:
            if r['rc'] != 11 or r['normal'] or r['token'] not in ('DOSINGLET', 'TRIPLETS', 'MULT'):
                raise ValueError(f'parser control changed for {key}')
            continue
        if r['rc'] or not r['normal']:
            raise ValueError(f'incomplete calculation for {key}')
        if '-steom-' in key:
            triplet = key.endswith('-true')
            if ('triplets' in r) != triplet or len(r['singlets']) != 3:
                raise ValueError(f'check STEOM state assignments for {key}')
            np.testing.assert_allclose(np.array(r['singlets'])[:, 1], 0., atol=1.e-7)
            if triplet:
                np.testing.assert_allclose(np.array(r['triplets'])[:, 1], np.full(3, 2.))
        else:
            n = len(r['rhs'])
            if (len(r['length']) != n or len(r['lhs']) != n
                    or {line[1] for line in r['length']} != {1}):
                raise ValueError(f'inconsistent spin labels for {key}')
            ev = [line[2] for line in sorted(r['length'])]
            np.testing.assert_allclose(np.array(r['rhs'])*27.211386, ev, atol=3.e-5, rtol=0.,
                                       err_msg=key)
    return len(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    p.add_argument('--run', action='store_true')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--write', type=Path)
    p.add_argument('--reference', type=Path, help='also evaluate independent adcc controls')
    args = p.parse_args()
    if args.run:
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(execute, ((args.path/key, text) for key, text in inputs())))
    rows = {key: read(key, text, args.path) for key, text in inputs()}
    print(validate(rows), 'ORCA 7.0.0 inputs checked')
    if args.reference:
        probes = {key: compare(key, n) for key, n in [('formaldehyde', 6), ('water', 6),
                  ('hydrogen', 5), ('lih', 6), ('hf', 5)]}
        args.reference.write_text(json.dumps(probes, sort_keys=True, indent=2, allow_nan=False)+'\n')
    if args.write:
        args.write.write_text(json.dumps(rows, sort_keys=True, indent=2, allow_nan=False)+'\n')
