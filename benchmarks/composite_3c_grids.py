"""Fluoride quadrature checks at fixed basis, geometry and functional.

    python -m benchmarks.composite_3c_grids
    python -m benchmarks.composite_3c_grids --run DIR --orca /path/to/orca --jobs 3
    python -m benchmarks.composite_3c_grids --collect DIR

Replaying the small energy archive only requires the composite extra.
Original orbital files are needed for regenerating the frozen-density data.
"""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.cas_xray import orbitals
from benchmarks.composite_3c import CASES, deck, orca_d, parse, solve
from benchmarks.ormas import BOHR
from electrolites.composite_3c import composite

DATA = Path(__file__).with_name('data')/'composite_3c_grids_orca7.json'
SYSTEMS = ('csf', 'kf', 'naf_mg', 'agf')
METHODS = ('PBEh-3c', 'B3LYP-3c')
BASE = 'AngularGrid 7 IntAcc 6.5'
GC = 'RadialGrid GaussChebyshev'
PRODUCT = 'AngularGrid 0 IntAcc 8'
THETA = 'GridPruning Unpruned NThetaMax 0.50'
GRIDS = {
    'archive': BASE,
    'rad': f'{BASE} {GC}',
    'dense': f'AngularGrid 7 IntAcc 10 {GC} GridPruning Unpruned',
    'gcgl': f'{PRODUCT} {GC} {THETA}',
}
EXTRA = {
    'radial': 'AngularGrid 7 IntAcc 10',
    'unpruned': 'AngularGrid 7 IntAcc 10 GridPruning Unpruned',
    'acc': 'AngularGrid 7 IntAcc 14',
    'basis': f'{BASE} BFCut 1e-14 WeightCut 1e-16',
    'gl': f'{PRODUCT} {THETA}',
}


def inputs():
    for method in METHODS:
        for name in SYSTEMS:
            key = f'{method}_{name}'
            options = GRIDS | EXTRA if key == 'B3LYP-3c_csf' else GRIDS
            text = deck(method, *CASES[method][name])
            for tag, params in options.items():
                yield key, tag, text.replace(BASE, params)


def _run_2json(orca, folder):
    with (folder/'calc-2json.out').open('w') as stream:
        subprocess.run([orca.with_name('orca_2json'), 'calc.gbw'], cwd=folder,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def run(root, orca, jobs):
    def calc(task):
        key, tag, text = task
        folder = root/f'{key}_{tag}'
        folder.mkdir(parents=True)
        (folder/'calc.inp').write_text(text)
        with (folder/'calc.out').open('w') as stream:
            subprocess.run([orca, 'calc.inp'], cwd=folder, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        if key == 'B3LYP-3c_csf':
            _run_2json(orca, folder)
        print(folder.name, flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(calc, inputs()))


def fixed_orbitals(folder, scf, xc):
    """Use the orbitals and actual shells exported in this calculation."""
    data = json.loads((folder/'calc.json').read_text())
    ref = data['Molecule']
    if data['ORCA Header']['Version'] != '7.0.0' or ref['CoordinateUnits'] != 'Angs':
        raise ValueError(f'unexpected orbital file in {folder}')
    basis = {}
    atoms = []
    for atom in ref['Atoms']:
        sym = atom['ElementLabel']
        atoms.append((sym, np.asarray(atom['Coords'])/BOHR))
        basis[sym] = [['spdf'.index(sh['Shell']),
                       *[list(ec) for ec in zip(sh['Exponents'], sh['Coefficients'], strict=True)]]
                      for sh in atom['Basis']]
    mol = gto.M(atom=atoms, basis=basis, unit='Bohr', parse_arg=False, verbose=0)
    mf = composite(mol, 'B3LYP-3c', basis=basis)
    c = orbitals(mf.mol, data)
    metric = abs(c.T @ mf.get_ovlp() @ c - np.eye(mf.mol.nao)).max()
    occ = np.array([x['Occupancy'] for x in ref['MolecularOrbitals']['MOs']])
    dm = (c*occ) @ c.T
    j, k = mf.get_jk(dm=dm)
    alpha = mf._numint.hybrid_coeff(mf.xc)
    rest = mf.mol.energy_nuc() + np.sum(dm*(mf.get_hcore() + .5*j - .25*alpha*k))
    if metric > 1.e-8 or abs(rest + xc - scf) > 1.e-8:
        raise ValueError(f'unmatched basis or Hamiltonian in {folder}')
    out = {'metric_error': metric, 'non_xc_difference': rest + xc - scf}
    for nr, na in ((170, 2030), (180, 4334)):
        mf.grids.reset()
        mf.grids.atom_grid, mf.grids.prune = (nr, na), None
        mf.grids.build()
        ne, exc, _ = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, dm)
        out[f'{nr}x{na}'] = dict(electrons=ne, xc_difference=exc-xc, scf=rest+exc)
    return out


def parse_grid(folder, inp):
    text = (folder/'calc.out').read_text()
    if (folder/'calc.inp').read_text() != inp or 'Program Version 7.0.0' not in text:
        raise ValueError(f'unexpected input or version in {folder}')
    energy = parse(folder/'calc.out')

    def value(field):
        pattern = re.escape(field) + r'\s*:\s*(-?\d+\.\d+)'
        return float(re.findall(pattern, text)[-1])

    scf = value('Total Energy')
    if abs(scf-energy['scf']) > 1.e-9:
        raise ValueError(f'inconsistent SCF energy in {folder}')
    accuracy = float(re.search(r'\bIntAcc\s+([\d.]+)', inp).group(1))
    expected = {
        'RadialGrid': 'Gauss-Chebyshev' if GC in inp else 'OptM3 with GC (2021)',
        'AngularGrid': '0 (Product grid)' if PRODUCT in inp else '7 (Lebedev-770)',
        'GridPruning': '0 (no pruning)' if 'Unpruned' in inp else '4 (adaptive)',
        'WeightScheme': 'mBecke (2022)',
        'IntAcc': f'{accuracy:.3f}',
        'BFCut': '1.0000e-14' if 'BFCut' in inp else '1.0000e-12',
        'WCut': '1.0000e-16' if 'WeightCut' in inp else '1.0000e-14',
    }
    if PRODUCT in inp:
        expected['NThetaMax'] = '0.500'
    for key, setting in expected.items():
        if not re.search(key+r'\s*\.\.\.\s*'+re.escape(setting)+r'\s', text):
            raise ValueError(f'unexpected {key} in {folder}')
    points = int(re.search(r'Total number of grid points\s+\.\.\.\s+(\d+)', text).group(1))
    return dict(points=points, electrons=value('N(Total)'), scf=scf,
                total=energy['total'], xc=value('E(XC)'))


def collect(root, data, orca=None):
    rows = {}
    for key, tag, inp in inputs():
        folder = root/f'{key}_{tag}'
        row = parse_grid(folder, inp)
        if key == 'B3LYP-3c_csf':
            if orca and not (folder/'calc.json').exists():
                _run_2json(orca, folder)
            row['fixed'] = fixed_orbitals(folder, row['scf'], row['xc'])
        rows.setdefault(key, {})[tag] = row
        print(folder.name, row['electrons'], row['scf'], flush=True)
    out = dict(program='ORCA 7.0.0', units='Eh, electrons', grids=GRIDS | EXTRA, rows=rows)
    data.write_text(json.dumps(out, indent=1, allow_nan=False)+'\n')


def compare(data):
    refs = json.loads(data.read_text())['rows']
    print('system          PySCF grid     scf (Eh)         dN     ORCA minus PySCF (microEh)')
    print('                                                         ', *GRIDS)
    for method in METHODS:
        for name in SYSTEMS:
            key = f'{method}_{name}'
            for grid in ((90, 590), (150, 974)):
                mf = solve(method, name, grid, basis=orca_d(method))
                density = mf._numint.get_rho(mf.mol, mf.make_rdm1(), mf.grids)
                dn = np.dot(mf.grids.weights, density) - mf.mol.nelectron
                e = mf.components_3c()['scf']
                diffs = [(refs[key][tag]['scf']-e)*1.e6 for tag in GRIDS]
                print(f'{key:17s} {grid!s:10s} {e:16.10f} {dn:10.3e}',
                      *(f'{x:9.3f}' for x in diffs), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument('--run', type=Path)
    source.add_argument('--collect', type=Path)
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--jobs', type=int, default=1)
    cli.add_argument('--data', type=Path, default=DATA)
    opts = cli.parse_args()
    exe = opts.orca.resolve() if opts.orca else None
    if opts.run:
        if not exe:
            cli.error('--run requires --orca')
        run(opts.run, exe, opts.jobs)
    if opts.run or opts.collect:
        collect(opts.run or opts.collect, opts.data, exe)
    else:
        compare(opts.data)
