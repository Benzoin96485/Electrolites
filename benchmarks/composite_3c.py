"""ORCA 7 references of HF-3c, PBEh-3c and B3LYP-3c.

    python benchmarks/composite_3c.py                    # compare with the stored data
    python benchmarks/composite_3c.py --write DIR        # write the ORCA inputs
    python benchmarks/composite_3c.py --collect DIR      # rebuild the data from DIR/*/calc.out
    python benchmarks/composite_3c.py --make-basis FILE  # rebuild basis_3c.json (needs basis_set_exchange)

In def2-mSVP, ORCA 7.0.0 uses the d exponents 0.8 for B and 0.5 for F. The articles
and this package use 0.5 and 0.8. The comparison uses the values of ORCA, unless
``--published`` is given. ``--polarization Li=X Na=Y ...`` overrides the MINIX
polarization exponents. Use ORCA 7 large cores for HF-3c by default.
With ``--published``, HI and XeF2 keep 28-electron cores and the comparison
omits their SCF differences.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from pyscf import gto

from electrolites.composite_3c import basis_3c, composite

DATA = Path(__file__).with_name('data')/'composite_3c_orca7.json'

# name: (atoms in Angstrom, charge, 2S)
SMALL = {
    'water_dimer': ('O -1.551007 -0.114520 0; H -1.934259 0.762503 0; H -0.599677 0.040712 0;'
                    'O 1.350625 0.111469 0; H 1.680398 -0.373741 -0.758561;'
                    'H 1.680398 -0.373741 0.758561', 0, 0),
    'formamide_hf': ('C 0 0 0; O 1.21 0 0; N -0.75 1.13 0; H -0.55 -0.95 0; H -1.75 1.08 0;'
                     'H -0.30 2.03 0; F 2.6 2.2 0.3; H 2.1 1.4 0.2', 0, 0),
    'bf3_he_ne': ('B 0 0 0; F 1.31 0 0; F -0.655 1.13449 0; F -0.655 -1.13449 0; He 0 0 2.6;'
                  'Ne 0 0.4 -3.0', 0, 0),
    'oh': ('O 0 0 0; H 0 0 0.975', 0, 1),
    'no2': ('N 0 0 0; O 1.10 0.47 0; O -1.10 0.47 0', 0, 1),
    'kf': ('K 0 0 0; F 0 0 2.17', 0, 0),
    'tif4': ('Ti 0 0 0; F 1.01 1.01 1.01; F -1.01 -1.01 1.01; F -1.01 1.01 -1.01;'
             'F 1.01 -1.01 -1.01', 0, 0),
    'znme2': ('Zn 0 0 0; C 0 0 1.93; C 0 0 -1.93; H 1.03 0 2.30; H -0.515 0.892 2.30;'
              'H -0.515 -0.892 2.30; H 1.03 0 -2.30; H -0.515 0.892 -2.30;'
              'H -0.515 -0.892 -2.30', 0, 0),
    'ch3br': ('C 0 0 0; Br 0 0 1.94; H 1.03 0 -0.33; H -0.515 0.892 -0.33;'
              'H -0.515 -0.892 -0.33', 0, 0),
    'geh4': ('Ge 0 0 0; H 0.88 0.88 0.88; H -0.88 -0.88 0.88; H -0.88 0.88 -0.88;'
             'H 0.88 -0.88 -0.88', 0, 0),
    'hi': ('I 0 0 0; H 0 0 1.61', 0, 0),
    'agf': ('Ag 0 0 0; F 0 0 1.98', 0, 0),
    'xef2': ('Xe 0 0 0; F 0 0 1.98; F 0 0 -1.98', 0, 0),
    'csf': ('Cs 0 0 0; F 0 0 2.35', 0, 0),
    'auf': ('Au 0 0 0; F 0 0 1.92', 0, 0),
    'pbh4': ('Pb 0 0 0; H 1.01 1.01 1.01; H -1.01 -1.01 1.01; H -1.01 1.01 -1.01;'
             'H 1.01 -1.01 -1.01', 0, 0),
}
THIRD = {
    'lih': ('Li 0 0 0; H 0 0 1.60', 0, 0),
    'beh2': ('Be 0 0 0; H 0 0 1.33; H 0 0 -1.33', 0, 0),
    'naf_mg': ('Na 0 0 0; F 0 0 1.93; Mg 0 0 5.5', 0, 0),
    'alh3_ar': ('Al 0 0 0; H 1.58 0 0; H -0.79 1.368 0; H -0.79 -1.368 0; Ar 0 0 3.6', 0, 0),
    'sih3ph2': ('Si 0 0 0; P 2.25 0 0; H -0.49 1.40 0; H -0.49 -0.70 1.21; H -0.49 -0.70 -1.21;'
                'H 2.50 1.0 1.0; H 2.50 1.0 -1.0', 0, 0),
    'h2s_hcl': ('S 0 0 0; H 0.96 0.93 0; H -0.96 0.93 0; Cl 0 -3.8 0; H 0 -2.5 0', 0, 0),
}
CASES = {m: {**SMALL, **THIRD} for m in ('HF-3c', 'PBEh-3c', 'B3LYP-3c')}

OTHER_ECP = ('HF-3c_hi', 'HF-3c_xef2')


def deck(method, atoms, charge, spin):
    xc = '' if method == 'HF-3c' else ' NoRI NoCOSX DefGrid3'
    grid = '' if method == 'HF-3c' else '%method AngularGrid 7 IntAcc 6.5 end\n'
    xyz = '\n'.join(a.strip() for a in atoms.split(';'))
    return (f'! {method} VeryTightSCF{xc}\n{grid}%scf Thresh 1e-13 TCut 1e-14 end\n'
            f'%output Print[P_gCP] 3 end\n* xyz {charge} {spin+1}\n{xyz}\n*\n')


def write(folder):
    for method, cases in CASES.items():
        for name, case in cases.items():
            d = Path(folder)/f'{method}_{name}'
            d.mkdir(parents=True)
            (d/'calc.inp').write_text(deck(method, *case))


def parse(path):
    """Energies printed by ORCA. Egcp and Ebas have ten decimals."""
    text = path.read_text()
    if 'ORCA TERMINATED NORMALLY' not in text or 'SCF CONVERGED' not in text:
        raise ValueError(f'incomplete ORCA calculation {path}')

    def last(pattern):
        found = re.findall(pattern + r'\s*:?\s+(-?\d+\.\d+)', text)
        return float(found[-1]) if found else 0.
    row = dict(total=last('FINAL SINGLE POINT ENERGY'), d3=last('Dispersion correction'),
               gcp=last('Egcp'), srb=last('Ebas'), nao=int(re.findall(
                   r'Basis Dimension\s+Dim\s*\.+\s*(\d+)', text)[-1]))
    row['scf'] = row['total'] - row['d3'] - row['gcp'] - row['srb']
    return row


def collect(folder):
    rows = {f'{m}_{n}': parse(Path(folder)/f'{m}_{n}'/'calc.out')
            for m, cases in CASES.items() for n in cases}
    DATA.write_text(json.dumps({'program': 'ORCA 7.0.0', 'unit': 'Eh', 'rows': rows},
                               indent=1) + '\n')


def orca_d(method):
    """B and F shells of def2-mSVP with the d exponents that ORCA 7.0.0 uses."""
    if method == 'HF-3c':
        return None
    shells = basis_3c(['B', 'F'], method)[0]
    return {x: [[2, [e, 1.]] if s[0] == 2 else s for s in shells[x]]
            for x, e in (('B', .8), ('F', .5))}


def solve(method, name, grid=(150, 770), **kwargs):
    """Converged composite mean field for one stored case."""
    atoms, charge, spin = CASES[method][name]
    mol = gto.M(atom=atoms, charge=charge, spin=spin, verbose=0,
                basis={'default': [[0, [1., 1.]]]})   # replaced by composite
    mf = composite(mol, method, **kwargs)
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    if hasattr(mf, 'grids'):
        mf.grids.atom_grid, mf.grids.prune = grid, None
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'{method} {name} did not converge')
    return mf


def run(method, name, grid=(150, 770), **kwargs):
    """Energy components for one stored case."""
    mf = solve(method, name, grid, **kwargs)
    return {**mf.components_3c(), 'nao': int(mf.mol.nao)}


def compare(only=None, published=False, polarization=None):
    rows = json.loads(DATA.read_text())['rows']
    print(f'{"case":27s}{"nao":>5s}' + ''.join(f'{k:>11s}' for k in ('scf', 'd3', 'gcp', 'srb')))
    worst = np.zeros(4)
    for key, ref in rows.items():
        method, name = key.split('_', 1)
        if only and not re.search(only, key):
            continue
        try:
            e = run(method, name, basis=None if published else orca_d(method),
                    polarization=polarization if method == 'HF-3c' else None,
                    minix_ecp='orca7' if method == 'HF-3c' and not published else None)
        except (ValueError, RuntimeError) as error:   # missing tables
            print(f'{key:27s} {str(error)[:70]}')
            continue
        diff = np.array([e[k] - ref[k] for k in ('scf', 'd3', 'gcp', 'srb')])
        if published and key in OTHER_ECP:
            diff[0] = np.nan
        worst = np.fmax(worst, abs(diff))
        note = '' if e['nao'] == ref['nao'] else f' nao ORCA {ref["nao"]}'
        print(f'{key:27s}{e["nao"]:5d}' + ''.join(f'{x:11.2e}' for x in diff) + note, flush=True)
    print(f'{"largest":32s}' + ''.join(f'{x:11.2e}' for x in worst))


def make_basis(path):
    """Extract the parent basis sets from the Basis Set Exchange package."""
    import basis_set_exchange as bse
    from importlib.metadata import distribution

    import dz_basis
    parents = {'Scaled MINI': range(1, 19), 'Ahlrichs VDZ': range(19, 31),
               'Ahlrichs pVDZ': range(31, 37), 'def2-SV(P)': [*range(1, 21), *range(31, 37)],
               'def2-SVP': [*range(21, 31), *range(37, 87)]}
    sets, versions = {}, {}
    for name, span in parents.items():
        data = bse.get_basis(name, elements=list(span))
        versions[name] = data['version']
        sets[name] = {
            z: [[sh['angular_momentum'][0],
                 [[float(e), float(c)] for e, c in zip(sh['exponents'], coeff)]]
                for sh in entry['electron_shells'] for coeff in sh['coefficients']]
            for z, entry in data['elements'].items()}
    sets['Ahlrichs DZ'] = dz_basis.derive(sets['def2-SV(P)'])
    ecp = {}
    for z, entry in bse.get_basis('def2-SVP', elements=list(range(58, 72)))['elements'].items():
        parts, top = [], max(p['angular_momentum'][0] for p in entry['ecp_potentials'])
        for pot in entry['ecp_potentials']:
            powers = [[] for _ in range(max(pot['r_exponents']) + 1)]
            for r, e, c in zip(pot['r_exponents'], pot['gaussian_exponents'],
                               pot['coefficients'][0]):
                powers[r].append([float(e), float(c)])
            am = pot['angular_momentum'][0]
            parts.append([-1 if am == top else am, powers])
        ecp[z] = [entry['ecp_electrons'], sorted(parts, key=lambda x: x[0])]
    out = {'source': f'Basis Set Exchange {bse.version()}, https://www.basissetexchange.org',
           'license': 'BSD-3-Clause, Copyright (c) 2020 The Molecular Sciences Software '
                      'Institute, Virginia Tech',
           'derived': 'Ahlrichs DZ: energy minimization of benchmarks/dz_basis.py',
           'license_text':
           distribution('basis_set_exchange').read_text('licenses/LICENSE'),
           'versions': versions, 'sets': sets, 'ecp': ecp}
    text = json.dumps(out, separators=(',', ':'))
    Path(path).write_text(re.sub(r'("\d+":\[\[)', r'\n\1', text) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write')
    parser.add_argument('--collect')
    parser.add_argument('--make-basis')
    parser.add_argument('--only', help='regular expression on the case names')
    parser.add_argument('--published', action='store_true')
    parser.add_argument('--polarization', nargs='+', default=[])
    args = parser.parse_args()
    if args.write:
        write(args.write)
    elif args.collect:
        collect(args.collect)
    elif args.make_basis:
        make_basis(args.make_basis)
    else:
        compare(args.only, args.published,
                {k: float(v) for k, v in (x.split('=') for x in args.polarization)})
