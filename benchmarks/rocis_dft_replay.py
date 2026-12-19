"""Diagnose reference and orbital orientation effects on ORCA 7 DFT/ROCIS.

For the spinset decks run orca_2mkl calc -molden in each output directory.
Pass the parent of spinset as the argument to this module.
"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pyscf.tools import molden
from scipy.linalg import polar

from .rocis_dft_orca import DATA, build, compare, reference


def _columns(mol, path):
    basis, _, c, occ, _, _ = molden.load(str(path), verbose=0)
    if (mol.cart or basis.cart or c.shape != (mol.nao, mol.nao)
            or not np.array_equal(basis.atom_charges(), mol.atom_charges())
            or np.max(abs(basis.atom_coords()-mol.atom_coords())) > 1.e-6):
        raise ValueError('unexpected Molden geometry or basis')
    # ORCA def2-SVP may list a diffuse p shell after d. PySCF orders
    # shells by angular momentum. The real f functions at |m|=3 differ
    # in sign. An overlap check alone cannot detect that phase on an atom.
    order = sorted(range(basis.nbas), key=lambda i: (basis.bas_atom(i), basis.bas_angular(i)))
    for i, j in enumerate(order):
        if (basis.bas_angular(j) != mol.bas_angular(i) or mol.bas_angular(i) > 3
                or not np.allclose(basis.bas_exp(j), mol.bas_exp(i), rtol=1.e-6)):
            raise ValueError('expected the def2-SVP shell sequence')
    loc = basis.ao_loc_nr()
    c = c[np.concatenate([np.arange(loc[i], loc[i+1]) for i in order])]
    for i, label in enumerate(mol.ao_labels()):
        if label.strip().endswith(('f-3', 'f+3')):
            c[i] *= -1
    vals, v = np.linalg.eigh(c.T @ mol.intor_symmetric('int1e_ovlp') @ c)
    if max(abs(vals-1)) > 2.e-7:
        raise ValueError('imported orbitals do not match the PySCF metric')
    return c @ (v*vals**(-.5)) @ v.T, occ


def align(c, occ, target, overlap):
    """Closest rotation within each occupation class for a common MO ordering."""
    a = c.copy()
    for k in (0, 1, 2):
        mask = occ == k
        u = c[:, mask]
        a[:, mask] = u @ polar(u.T @ overlap @ target[:, mask])[0]
    return a


def replay(args):
    root, name, row = args
    path = root / name
    mf = build(reference(row['input']))
    if (path/'calc.inp').read_text() != row['input']:
        raise ValueError('reference deck differs')
    text = (path/'calc.out').read_text()
    # Attribute convergence to the original SCF driver only. The PySCF
    # gradient is measured on a different quadrature in this fixed replay.
    mf.converged = 'SCF CONVERGED AFTER' in text and 'ORCA TERMINATED NORMALLY' in text
    mf.mo_coeff, mf.mo_occ = _columns(mf.mol, path/'calc.molden.input')
    dm = mf.make_rdm1()
    mf.e_tot = mf.energy_tot(dm=dm)
    fixed = compare(mf, row, stationarity_tol=3.e-4)
    results = dict(fixed=fixed)
    if mf.mol.spin == 5:
        # The d5 atomic cases have a second comparison on tightly converged
        # PySCF orbitals before and after a density-preserving rotation.
        other = build(reference(row['input']))
        other.run(dm, conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=100)
        if not other.converged:
            raise RuntimeError(f'{name} reference did not reconverge')
        results['unrotated'] = compare(other, row)
        before = other.make_rdm1()
        if not np.array_equal(other.mo_occ, mf.mo_occ):
            raise ValueError('orbital order changed')
        other.mo_coeff = align(other.mo_coeff, other.mo_occ, mf.mo_coeff, other.get_ovlp())
        results['density_error'] = float(np.max(abs(other.make_rdm1()-before)))
        results['aligned'] = compare(other, row)
    return name, results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    rows = [(args.root, k, v) for k, v in json.loads(DATA.read_text()).items()
            if k.startswith('spinset/')]
    with get_context('spawn').Pool(args.workers) as pool:
        print(json.dumps(dict(pool.map(replay, rows)), indent=2))
