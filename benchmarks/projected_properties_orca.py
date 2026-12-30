"""Native ORCA 7.0.0 electric moments and gradient controls.

Use --write <folder> to create inputs for the 48 controls, run case.inp
separately in each subdirectory, then --extract <folder> --output <file>.
The default compares unrelaxed moments from the archive at the lab origin.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.ccsdtq_orca import CASES, molecule, orca_input
from benchmarks import projected_response as bench


DATA = Path(__file__).with_name('data')/'projected_properties_orca7.json'
SYSTEMS = ('h4', 'h6', 'h6_plus', 'water', 'nh2', 'ch2')
FAILURES = {
    'gradient': 'AutoCI analytic gradient is not implemented for this method',
    'lambda': 'Unable to find an appropriate AUTOCI interface',
    '1rdm': '1RDM for the chosen method is not implemented',
}


def deck(case, method, ref, gradient=True):
    text = orca_input(case, method.upper(), ref)
    if gradient:
        text = text.replace('NoAutoStart', 'NoAutoStart EnGrad')
    density = 'Relaxed' if gradient else 'Unrelaxed'
    return (text.replace('MaxIter 120', f'MaxIter 120 Density {density}')
            .replace('%scf ', '%method Z_Tol 1e-11 end\n%scf '))


def jobs():
    for case in SYSTEMS:
        ref = 'UHF' if CASES[case][2] else 'RHF'
        for method in ('cisdt', 'ccsdt', 'cc3', 'ccsdtq', 'ccsdt-1', 'ccsdt-3'):
            spin = 'UHF' if method in ('cisdt', 'ccsdtq') else ref
            yield case, method, spin, True
        if ref == 'RHF':
            yield case, 'cisdt', 'RHF', True
        if case in ('ch2', 'nh2', 'water'):
            for method in ('ccsdt-2', 'ccsdt-4'):
                yield case, method, ref, True
    for case, method in (('ch2', 'ccsdt-1'), ('ch2', 'ccsdt-3'), ('h4', 'ccsdtq')):
        yield case, method, 'UHF', False


def key(case, method, ref, gradient):
    return f"{case}_{method}_{ref.lower()}_{'grad' if gradient else 'density'}"


def parse(path, case, method, ref, gradient):
    expected = deck(case, method, ref, gradient)
    out = (path/'case.out').read_text()
    if (path/'case.inp').read_text() != expected or 'Program Version 7.0.0' not in out:
        raise ValueError(f'wrong input or version in {path}')
    row = dict(case=case, method=method, reference=ref,
               input_sha256=sha256(expected.encode()).hexdigest())
    echo = re.findall(r'^\|\s*\d+> (.*)$', out, re.M)
    if echo and echo[:-1] != expected.splitlines():
        raise ValueError(f'input echo differs in {path}')
    if 'ORCA TERMINATED NORMALLY' not in out:
        for name, error in FAILURES.items():
            if error in out:
                return dict(row, unavailable=name)
        raise ValueError(f'unrecognized failure in {path}')
    if not (echo and 'SCF CONVERGED AFTER' in out and 'Calculation CONVERGED in' in out
            and 'not fully converged' not in out and 'CARTESIAN GRADIENT (ANALYTIC)' in out
            and gradient and re.search(r'Correlation treatment\s+\.+ '+method.upper()+r'\b', out)):
        raise ValueError(f'incomplete output in {path}')
    row['energy'] = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?[\d.]+)', out)[-1])
    raw = (path/'case.engrad').read_text()
    en = raw.split('# The current total energy in Eh')[1].split('# The current gradient')[0]
    if abs(float(en.strip('#\n '))-row['energy']) > 1.e-10:
        raise ValueError(f'energy and gradient files differ in {path}')
    values = re.findall(r'^\s*(-?\d+\.\d+)\s*$', raw.split('# The current gradient')[1], re.M)
    m = molecule(case)
    g = np.array(values, dtype=float).reshape(m.natm, 3)
    row['gradient'] = g.tolist()
    row['z_residual'] = float(re.findall(r'\|\|err\|\|_max\s+=\s+(\S+)', out)[-1])
    for part in out.split('DIPOLE MOMENT\n')[1:]:
        if not re.search(r'Method\s+:\s+AUTOCI\s', part):
            continue
        label = re.search(r'Level\s+:\s+(\w+) density', part)[1].lower()
        nuclear = np.fromstring(re.search(r'Nuclear contribution\s+:\s+(.+)', part)[1], sep=' ')
        value = np.fromstring(re.search(r'Total Dipole Moment\s+:\s+(.+)', part)[1], sep=' ')
        row[label] = value.reshape(3).tolist()
        if not np.allclose(row.get('nuclear', nuclear), nuclear, rtol=0., atol=1.e-9):
            raise ValueError(f'inconsistent origins in {path}')
        row['nuclear'] = nuclear.reshape(3).tolist()
    if not {'unrelaxed', 'relaxed'} <= row.keys():
        raise ValueError(f'missing dipoles in {path}')
    return row


def dipole(row, label='unrelaxed'):
    """Translate from the printed nuclear contribution, without fitting an origin."""
    m = molecule(row['case'])
    charges = m.atom_charges()
    shift = (charges @ m.atom_coords()-row['nuclear'])/charges.sum()
    return np.asarray(row[label])+m.charge*shift


def compare(row, device):
    name, method = row['case'], row['method']
    mf, nf = bench.system(name)
    q = bench.Response(bench.solve(mf, nf, method, device=device))
    energy, mu = q.e_tot-row['energy'], abs(q.dipole-dipole(row)).max()
    print(name, method, row['reference'], 'delta E, max dipole', energy, mu)
    return abs(energy), mu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write', type=Path)
    group.add_argument('--extract', type=Path)
    parser.add_argument('--output', type=Path, default=DATA)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.write:
        for job in jobs():
            path = args.write/key(*job)
            path.mkdir(exist_ok=False, parents=True)
            (path/'case.inp').write_text(deck(*job))
    elif args.extract:
        rows = {key(*j): parse(args.extract/key(*j), *j) for j in jobs()}
        data = dict(program='ORCA 7.0.0', units='Eh, Eh/bohr, e bohr',
                    failures=FAILURES, runs=rows)
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    else:
        rows = json.loads(DATA.read_text())['runs']
        errors = []
        for job in jobs():
            row = rows[key(*job)]
            assert row['input_sha256'] == sha256(deck(*job).encode()).hexdigest()
            if 'unavailable' not in row and row['method'] in ('cisdt', 'ccsdt'):
                errors.append(compare(row, 'cuda' if args.gpu else 'cpu'))
        maxima = np.max(errors, axis=0)
        print('maxima', maxima)
        if len(errors) != 12 or not np.all(maxima < [5.e-9, 5.e-8]):
            raise AssertionError('native energy or unrelaxed dipole differs')


if __name__ == '__main__':
    main()
