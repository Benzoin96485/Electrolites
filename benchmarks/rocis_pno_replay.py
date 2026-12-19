"""Check core-PNO sensitivity to orbital orientation at fixed threshold.

Export calc.molden.input from the converged *reference* calc.gbw in each
listed ORCA directory with orca_2mkl calc -molden. Give their common root.
"""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import dft, gto, scf
from scipy.linalg import polar

from .rocis_dft_replay import _columns
from .rocis_pno import DATA, compare, reference, solve


CASES = ('edgeset/cu-K-11', 'edgeset/cu-L-11', 'edgeset/cuf2-K-11', 'edgeset/cuf2-L-11',
         'series/nh2-hf-11', 'series/ph2-hf-11', 'series/ch2-b3-11', 'series/hco-b3-11',
         'survey/no2-1', 'survey/no2-2', 'survey/n2-0', 'survey/n2-1', 'survey/n2-0,1')


def imported_reference(root, name, row):
    key = reference(row['input'])
    atom, charge, spin, basis, label = key
    mol = gto.M(atom=atom, charge=charge, spin=spin, basis=basis, verbose=0)
    if label == 'ROHF':
        mf = scf.ROHF(mol)
    elif label == 'B3LYP':
        mf = dft.ROKS(mol, xc='B3LYP5')
        mf.grids.level = 4
    else:
        raise ValueError('unexpected reference')
    path = root / name
    if ((path/'calc.inp').read_text() != row['input'] or
            'SCF CONVERGED AFTER' not in (path/'calc.out').read_text()):
        raise ValueError('expected a matching converged reference')
    with redirect_stdout(sys.stderr):
        mf.mo_coeff, mf.mo_occ = _columns(mol, path/'calc.molden.input')
    mf.e_tot = mf.energy_tot(dm=mf.make_rdm1())
    mf.converged = True
    return mf


def replay(root, name, row):
    mf = imported_reference(root, name, row)
    # For the homonuclear ion select the canonical MO(s) indicated by
    # the printed energies, not a localized 1s on either nitrogen.
    core = {'survey/n2-0': (0,), 'survey/n2-1': (1,), 'survey/n2-0,1': (0, 1)}.get(name)
    out = dict(imported=compare(mf, row, core=core, stationarity_tol=1.e-5))
    if 'cuf2' in name or 'no2' in name:
        ref = solve(reference(row['input']))
        if not np.array_equal(ref.mo_occ, mf.mo_occ):
            raise ValueError('inconsistent occupations')
        # Orthogonal changes within one subspace. Density, SCF solution,
        # occupations and PNO threshold stay fixed.
        groups = dict(virtual=np.flatnonzero(ref.mo_occ == 0),
                      closed=np.flatnonzero(ref.mo_occ == 2))
        if 'cuf2' in name:
            groups.update(p2=[3, 4], p3=[9, 10])
        else:
            groups.update(oxygen=[0, 1])
        for group, idx in groups.items():
            trial = ref.copy()
            c = trial.mo_coeff = np.array(ref.mo_coeff)
            cross = c[:, idx].T @ ref.get_ovlp() @ mf.mo_coeff[:, idx]
            c[:, idx] = c[:, idx] @ polar(cross)[0]
            out[group] = compare(trial, row)
            out[group]['min_cosine'] = np.linalg.svd(cross, compute_uv=False).min()
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    data = json.loads(DATA.read_text())
    print(json.dumps({k: replay(args.root, k, data[k]) for k in CASES}, indent=2))
