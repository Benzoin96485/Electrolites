"""Separate SCF stopping error and population definitions for FeCl4- and CuCl2."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from benchmarks.efg_hfc_grad import TightDIIS

BASE = Path(__file__).parent
DATA = BASE/'data'/'population_stationary_orca7.json'
CASES = {'fecl4': (-1, 6), 'cucl2': (0, 2)}
TIGHT = ('%scf Thresh 1e-14 TCut 1e-15 ConvCheckMode 0 MaxIter 500 TolE 1e-11 TolG 1e-8 '
         'TolErr 1e-9 TolX 1e-8 TolMaxP 1e-9 TolRMSP 1e-10 end')


def geometry(key):
    return BASE/'molecules'/f'tmc_{key}.xyz'


def inputs():
    for key, (charge, mult) in CASES.items():
        atoms = '\n'.join(geometry(key).read_text().splitlines()[2:])
        for name, level, extra in [('v', 'VeryTightSCF', ''), ('x', 'ExtremeSCF', ''),
                                   ('q', 'ExtremeSCF', TIGHT)]:
            yield f'{key}-{name}', (f'! UHF NoRI NoCOSX NoAutoStart NoSym def2-SVP {level}\n'
                                    f'{extra}\n*xyz {charge} {mult}\n{atoms}\n*\n')


def extract(root):
    result = {}
    for name, deck in inputs():
        path = root/name
        output = (path/'calc.out').read_text()
        if ((path/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in output
                or 'ORCA TERMINATED NORMALLY' not in output or 'SCF CONVERGED' not in output):
            raise ValueError(f'invalid native run {name}')
        n = int(geometry(name.split('-')[0]).read_text().splitlines()[0])
        props = (path/'calc.property.txt').read_text()
        grad = re.findall(r'Last Orbital Gradient\s+\.\.\.\s+(\S+)', output)
        energy = re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', output)
        row = result[name] = dict(input=deck, energy=float(energy[-1]), gradient=float(grad[-1]))
        for method, key in [('Mulliken', 'mulliken'), ('Loewdin', 'lowdin')]:
            block = props.split(f'$SCF_{method}_Population_Analysis\n')[1].split('$End')[0]
            for field, suffix in [('AtomicCharges', 'charge'), ('AtomicSpin', 'spin')]:
                lines = block.split('&'+field+' ')[1].splitlines()[3:3+n]
                if [int(x.split()[0]) for x in lines] != list(range(n)):
                    raise ValueError(f'incomplete population analysis {name}')
                row[f'{key}_{suffix}'] = [float(x.split()[1]) for x in lines]
    return result


def independent(key, shift=0.):
    """Converge UHF from scratch and evaluate PS and S^(1/2) P S^(1/2)."""
    charge, mult = CASES[key]
    m = gto.M(atom=str(geometry(key)), basis='def2-svp', charge=charge, spin=mult-1, verbose=0)
    mf = scf.UHF(m)
    mf.direct_scf = False
    mf.max_cycle = 160
    mf.level_shift = shift
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 3.e-7
    mf.kernel()
    mf.level_shift = 0.
    mf.DIIS = TightDIIS
    mf.conv_tol, mf.conv_tol_grad = 1.e-11, 1.e-10
    mf.kernel(dm0=mf.make_rdm1())
    d, s = mf.make_rdm1(), mf.get_ovlp()
    grad = abs(mf.get_grad(mf.mo_coeff, mf.mo_occ, mf.get_fock(dm=d))).max()
    if not mf.converged or not np.isfinite(grad) or grad > 1.e-9:
        raise RuntimeError(f'nonstationary UHF solution for {key} ({grad:.4g})')
    vals, vecs = np.linalg.eigh(s)
    root = (vecs*np.sqrt(vals)) @ vecs.T
    result = dict(energy=float(mf.e_tot), gradient=float(grad))
    for label, matrix in [('mulliken', d @ s), ('lowdin', root @ d @ root)]:
        ao = matrix.diagonal(axis1=-2, axis2=-1)
        pop = np.stack([ao[:, i:j].sum(axis=1) for _, _, i, j in m.aoslice_by_atom()])
        result[label+'_charge'] = (m.atom_charges()-pop.sum(axis=1)).tolist()
        result[label+'_spin'] = (pop[:, 0]-pop[:, 1]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--read', type=Path)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    if args.write:
        for tag, deck in inputs():
            path = args.write/tag
            path.mkdir(parents=True)
            (path/'calc.inp').write_text(deck)
        return
    data = extract(args.read) if args.read else json.loads(DATA.read_text())
    if args.save:
        args.save.write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')
    for key in CASES:
        ref = independent(key)
        for label, row in data.items():
            if label.startswith(key+'-'):
                delta = {k: float(abs(np.asarray(v)-row[k]).max()) for k, v in ref.items()
                         if k != 'gradient'}
                print(label, 'max errors', delta, 'gradients', ref['gradient'], row['gradient'])


if __name__ == '__main__':
    main()
