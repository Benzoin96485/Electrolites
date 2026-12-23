"""MP2 and double-hybrid polarizabilities against stored ORCA 7.0.0 results.

Compare:  python -m benchmarks.mp2_polar [--gpu] [--case NAME]
Extract:  python -m benchmarks.mp2_polar --extract ROOT   (ROOT/<case>/calc.{inp,out})
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, gto, scf

from electrolites import mp2_polar
from electrolites.dhdft import PARAMETERS

DATA = Path(__file__).with_name('data')/'mp2_polar_orca7.json'
KEYS = ('e_scf', 'e_corr', 'scf_dipole', 'dipole', 'scf_polarizability', 'polarizability')


def _number(text, pattern):
    return float(re.findall(pattern+r'\s*(-?\d+\.\d+)', text)[-1])


def extract(root):
    cases = {}
    for path in sorted(Path(root).glob('*/calc.out')):
        text = path.read_text()
        if 'Program Version 7.0.0' not in text or 'ORCA TERMINATED NORMALLY' not in text:
            print('skip', path.parent.name)
            continue
        blocks = re.split(r'\nMethod +: ', text)[1:]
        found = {}
        for block in blocks:
            method = block.split()[0]
            level = re.search(r'\nLevel +: (\w+)', block)
            if method == 'MP2' and level[1] != 'Relaxed':
                continue
            name = 'scf_' if method == 'SCF' else ''
            dipole = re.search(r'Total Dipole Moment +:(.*)', block)
            if dipole:
                found.setdefault(name+'dipole', [float(x) for x in dipole[1].split()])
            if 'raw Cartesian tensor' in block:
                rows = block.split('raw Cartesian tensor (atomic units):')[1].splitlines()[1:4]
                found[name+'polarizability'] = [[float(x) for x in r.split()] for r in rows]
        case = dict(input=(path.parent/'calc.inp').read_text(),
                    e_scf=_number(text, r'\nTotal Energy +:'),
                    e_corr=_number(text, r'MP2 CORRELATION ENERGY *:'), **found)
        assert all(k in case for k in KEYS), path
        cases[path.parent.name] = case
    return cases


def setup(deck):
    """PySCF reference and MP2 options of one stored ORCA input."""
    words = re.search(r'^! *(.*)', deck, re.M)[1].split()
    charge, mult = map(int, re.search(r'\* xyz (\S+) (\S+)', deck).groups())
    atom = deck.split('* xyz')[1].split('\n', 1)[1].split('\n*')[0]
    basis = next(w for w in words if w+'/C' in words)
    mol = gto.M(atom=atom, charge=charge, spin=mult-1, basis=basis, verbose=0)
    scale = 1., 1.
    if 'RI-SCS-MP2' in words:
        scale = 6/5, 1/3
    if words[0].endswith('KS'):
        xc, *scale = PARAMETERS[re.sub(r'LibXC\((.*)\)', r'\1', words[1])]
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
        mf.grids.level = 5
    else:
        mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    return mf, dict(c_os=scale[0], c_ss=scale[1], auxbasis=basis+'-ri',
                    frozen=1 if 'FrozenCore' in words else 0)


def compare(case, gpu=False):
    """Largest differences from ORCA and the computed result."""
    mf, options = setup(case['input'])
    # ORCA counts the 1s orbital of each first-row atom
    options['frozen'] *= int((mf.mol.atom_charges() > 2).sum())
    if gpu:
        mf = mf.to_gpu()
    mf.kernel()
    result = mp2_polar.polarizability(mf, **options)
    result['e_scf'] = float(mf.e_tot)
    return {k: float(np.abs(np.subtract(result[k], case[k])).max()) for k in KEYS}, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--case')
    args = parser.parse_args()
    if args.extract:
        args.data.write_text(json.dumps(extract(args.extract), indent=1)+'\n')
        return
    print(f'{"case":14}', *(f'{k:>18}' for k in KEYS), ' iso(corr)')
    for name, case in json.loads(args.data.read_text()).items():
        if args.case in (None, name):
            error, result = compare(case, args.gpu)
            print(f'{name:14}', *(f'{error[k]:18.2e}' for k in KEYS),
                  f'{np.trace(result["corr_polarizability"])/3:9.5f}', flush=True)


if __name__ == '__main__':
    main()
