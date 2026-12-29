"""Dynamic atomic response compared with ORCA 7 PolarAtom tables."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks._orca_property import read_array
from benchmarks.atomic_response import CASES, NAMES, converge, molecule
from benchmarks.velocity_response import run_orca
from electrolites import atomic_response


DATA = Path(__file__).parent/'data/atomic_dynamic_orca7.json'
SCAN = DATA.with_name('atomic_lif_grids.json')
ACCURACIES = ('6.5', '8', '10', '14', '20', '32', '48', '64')


def inputs(lif_scan=False):
    for name in ('lif',) if lif_scan else NAMES:
        for axis in 'ri':
            inp = CASES[name]['input'].replace('Tol 1e-9', f'Tol 1e-10 Freq_{axis} 0.08')
            inp = inp.replace('%method', '''%scf
  ConvCheckMode 0
  TolG 1e-9
  TolErr 1e-9
  TolE 1e-12
  TolRMSP 1e-9
  TolMaxP 1e-8
  MaxIter 100
end
%method''')
            key = name+'-'+axis
            inp = inp.replace('6.5 end', '6.5 Z_Tol 1e-10 end')
            if lif_scan:
                for g in ACCURACIES:
                    yield key+'-'+g, inp.replace('6.5 Z_Tol', g+' GridPruning 0 Z_Tol')
            else:
                yield key, inp


def collect(root, lif_scan=False):
    """Check full input, actual frequency, reported atom labels and isotropic means."""
    data = {}
    for key, deck in inputs(lif_scan):
        path = root/key
        out = (path/'s.out').read_text()
        name, axis = key.split('-')[:2]
        tag = 'real' if axis == 'r' else 'imag'
        if ((path/'s.inp').read_text() != deck
                or not all(t in out for t in ('Program Version 7.0.0', 'SCF CONVERGED AFTER',
                                               'ORCA TERMINATED NORMALLY'))
                or not re.search(tag+r' frequency\s*:\s*0\.080\b', out)):
            raise ValueError(f'check {key} input, convergence and response frequency')
        prop = (path/'s.property.txt').read_text().split('$SCF_Polarizability')[1].split('$End')[0]
        total = read_array(prop, 'rawCartesian', 3, 3)
        mol = molecule(name)
        iso = read_array(prop, 'atomicPolarIso', mol.natm, 1)
        table = out.split('ATOMIC POLARIZABILITIES')[1].split('Sum polar.')[0]
        rows = re.findall(r'^\s*(\d+)-(\w+)\s*:\s*(.+?)\s*iso=', table, re.M)
        if [(int(i), s) for i, s, _ in rows] != [(i, mol.atom_symbol(i)) for i in range(mol.natm)]:
            raise ValueError(f'check {key} atom order')
        parts = np.array([line.split() for _, _, line in rows], float)
        if parts.shape != (mol.natm, 6):
            raise ValueError(f'check {key} tensor dimensions')
        np.testing.assert_allclose(parts[:, :3].mean(axis=1), iso, atol=6.e-10, rtol=0)
        nelec = sum(float(re.search(r'Total integrated '+spin+r' density\s*=\s*(\S+)', out)[1])
                    for spin in ('alpha', 'beta'))
        points = int(re.search(r'Total number of grid points\s+\.\.\.\s+(\d+)', out)[1])
        data[key] = dict(input=deck, polarizability=parts.tolist(), analytic=total.tolist(),
                         electrons=nelec, points=points)
    return data


def compare(key, row, level=5, gpu=False):
    name, axis = key.rsplit('-', 1)
    mf = converge(molecule(name))
    if gpu:
        mf = mf.to_gpu()
    result = atomic_response.analyze(mf, freq=.08 if axis == 'r' else .08j, level=level)
    return dict(parts=float(abs(result['orca_components']-row['polarizability']).max()),
                total=float(abs(result['analytic']-row['analytic']).max()),
                dipole_sum=float(abs(result['quadrature_error']).max()),
                quadrupole_sum=float(abs(result['quadrupole_error']).max()),
                charge_sum=float(abs(result['charge_response'].sum(axis=0)).max()))


def grid_errors(row):
    """Two internal sum rules using only one ORCA calculation."""
    parts = np.asarray(row['polarizability'])
    return 12-row['electrons'], parts[:, 2].sum()-row['analytic'][2][2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-orca', type=Path)
    p.add_argument('--collect', type=Path)
    p.add_argument('--write', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--lif-scan', action='store_true', help='LiF radial grid convergence')
    args = p.parse_args()
    if args.run_orca:
        run_orca(args.run_orca, {k: dict(input=d) for k, d in inputs(args.lif_scan)})
    root = args.collect or args.run_orca
    path = SCAN if args.lif_scan else DATA
    data = collect(root, args.lif_scan) if root else json.loads(path.read_text())
    if args.write:
        args.write.write_text(json.dumps(data, indent=2)+'\n')
        return
    if args.lif_scan:
        for key, row in data.items():
            missing, delta = grid_errors(row)
            print(key, row['points'], 'electron deficit', missing, 'zz difference', delta)
        return
    if args.gpu:
        import electrolites
        electrolites.enable('atomic_response')
    for key, row in data.items():
        print(key, compare(key, row, gpu=args.gpu), flush=True)


if __name__ == '__main__':
    main()
