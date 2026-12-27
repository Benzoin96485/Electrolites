"""Compare projection with independent Boys localization on a Cartesian scan.

Example: python benchmarks/dlpno_selection_tracking.py molecule.xyz --axis 0
Uses only RHF and orbital preparation. Times exclude SCF and correlation.
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import gto

from dlpno_selection_opt import driver, reference
from electrolites.dlpno.selection import SelectionError, _track


def scan(mol, axis, lower):
    center = driver(reference(mol))
    center.setup()
    data = dict(xyz=mol.atom_coords(), lmo=center._orbital_reference.C_lmo)
    for length in (.0002, .002, .02, .08, .16, .32):
        for h in (-length, length):
            x = data['xyz'].copy()
            x.flat[axis] += h
            displaced = driver(reference(mol.set_geom_(x, unit='Bohr', inplace=False)))
            orbitals = {}
            row = dict(h_bohr=h)
            for mode in ('project', 'match'):
                start = perf_counter()
                try:
                    c, quality, subspace = _track(displaced, data, mode, lower)
                except SelectionError as exc:
                    row[mode] = dict(rejected=str(exc))
                else:
                    row[mode] = dict(seconds=perf_counter()-start, overlap=quality, subspace=subspace)
                    orbitals[mode] = c
            if len(orbitals) == 2:
                overlap = orbitals['project'].T @ displaced.mf.get_ovlp() @ orbitals['match']
                row['agreement'] = float(abs(np.diag(overlap)).min())
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('xyz')
    parser.add_argument('--basis', default='cc-pvdz')
    parser.add_argument('--axis', type=int, default=0, help='Zero-based Cartesian component')
    parser.add_argument('--min-overlap', type=float, default=.98)
    args = parser.parse_args()
    scan(gto.M(atom=args.xyz, basis=args.basis, verbose=0), args.axis, args.min_overlap)
