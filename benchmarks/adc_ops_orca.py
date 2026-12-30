"""Reproduce ORCA 7 peroxide optical tables, preserving right and left labels.

    python -m benchmarks.adc_ops_orca --run DIR --orca /absolute/path/to/orca
    python -m benchmarks.adc_ops_orca --read DIR

Only the RHF-CIS check uses the same transition model in both codes.
The ADC2 tables are diagnostics of a different moment convention.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf.data.nist import ALPHA

from electrolites import adc_ops, ecd, ops

from .adc_df import ao_fit, fitted_reference
from .adc_df_orca import WATER, deck
from .adc_ops import peroxide, reference, solver

CASES = ('cis', 'adc2', 'left', 'six', 'mirror')


def input_deck(case):
    coords = peroxide().atom_coords(unit='Angstrom')
    if case == 'mirror':
        coords[:, 1] *= -1
    xyz = '\n'.join('%s %.14f %.14f %.14f' % (symbol, *row)
                    for symbol, row in zip('OOHH', coords, strict=True))
    text = deck('ee', 'tight').replace(WATER.replace('; ', '\n'), xyz)
    flags = 'DoCD true DoDipoleLength true DoDipoleVelocity true DoFullSemiclassical true'
    if case == 'cis':
        base = text.split('%mdci')[0].replace(' ADC2 ', ' ').replace(' cc-pVDZ/C ', ' ')
        return f'{base}%cis NRoots 8 TDA true {flags} end\n* xyz 0 1\n{xyz}\n*\n'
    if case == 'six':
        text = text.replace('NRoots 3', 'NRoots 6')
    if case in ('left', 'six', 'mirror'):
        flags += ' DoLeft true'
    return text.replace('MaxIter 150 end', f'MaxIter 150 {flags} end')


def read(path):
    out = (path / 'calc.out').read_text()
    status = int((path / 'status').read_text())
    adc = '%mdci' in (path / 'calc.inp').read_text()
    done = (status == 0 and 'ORCA TERMINATED NORMALLY' in out
            and (not adc or 'EOM iterations have converged' in out))
    record = dict(case=path.name, status=status, completed=done,
                  approximate_left='Excited LHS states are approximate' in out)
    if not done:
        return record
    tables = {}
    label = 'cis'
    key = None
    for line in out.splitlines():
        if 'SPECTRUM FOR ' in line:
            label = line.split()[2].lower()
            key = None
        if ' SPECTRUM VIA ' in line:
            model = ('semiclassical' if 'SEMI-CLASSICAL' in line else
                     'velocity' if 'VELOCITY' in line else 'length')
            key = ('R_' if 'CD SPECTRUM' in line else 'f_') + model
            if key.startswith('R_'):
                key += '_cgs'
            tables.setdefault(label, {})[key] = []
        if key and re.match(r'^\s*0-1A\s*->\s*\d+-1A\s+', line):
            energy, _, _, value = map(float, line.split()[3:7])
            tables[label][key].append(value)
            if key == 'f_length':
                tables[label].setdefault('energy_ev', []).append(energy)
    for block in tables.values():
        if not block or any(len(values) < 3 for values in block.values()):
            raise ValueError(f'incomplete ORCA table in {path}')
    if not tables:
        raise ValueError(f'no optical tables in {path}')
    return dict(record, tables=tables)


def cis(mf):
    """Same-state check of both helicities with a separate TD solver."""
    td = mf.TDA().set(nstates=8, conv_tol=1.e-10, lindep=1.e-22, max_cycle=150).run()
    if not np.all(td.converged):
        raise RuntimeError('unconverged CIS')
    out = ops.analyze(td, semiclassical=True)
    c, no = mf.mo_coeff, mf.mol.nelectron//2
    rho = np.array([2*c[:, :no] @ x @ c[:, no:].T for x, _ in td.xy])
    f, df = ops._plane_wave(mf.mol, out['energy'], rho.__getitem__, 110, np, circular=True)
    np.testing.assert_allclose(f, out['f_semiclassical'], atol=1.e-12, rtol=0.)
    out['R_semiclassical_cgs'] = 3*df/(4*ALPHA*out['energy'])*ecd.AU2CGS_R
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', type=Path)
    mode.add_argument('--read', type=Path)
    parser.add_argument('--orca', type=Path)
    args = parser.parse_args()
    if args.run and not args.orca:
        parser.error('provide --orca with --run')
    mf = reference(basis='cc-pvdz')
    for case in CASES:
        path = (args.run or args.read) / case
        if args.run:
            path.mkdir(parents=True, exist_ok=False)
            (path / 'calc.inp').write_text(input_deck(case))
            with (path / 'calc.out').open('w') as fp:
                job = subprocess.run([str(args.orca.resolve()), 'calc.inp'], cwd=path,
                                     stdout=fp, stderr=subprocess.STDOUT)
            (path / 'status').write_text(str(job.returncode))
        record = read(path)
        if case == 'cis' and record['completed']:
            ctl = cis(mf)
            tab = record['tables']['cis']
            record['first_three_errors'] = {k: float(max(abs(ctl[k][:3]-v[:3])))
                                            for k, v in tab.items()}
        print(json.dumps(record), flush=True)
    # Direct same-orbital Coulomb metric solve for the separate ISR result.
    fitted = fitted_reference(mf, ao_fit(mf.mol))
    result = adc_ops.analyze(solver(fitted), semiclassical=True)
    keys = ('energy_ev', 'f_length', 'f_velocity', 'f_semiclassical',
            'R_length_cgs', 'R_velocity_cgs', 'R_semiclassical_cgs')
    print(json.dumps(dict(case='ISR', **{k: result[k].tolist() for k in keys})), flush=True)


if __name__ == '__main__':
    main()
