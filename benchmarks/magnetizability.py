"""ORCA 7 magnetizability and spin-rotation controls.

    python benchmarks/magnetizability.py                  # compare with the stored data
    python benchmarks/magnetizability.py --collect DIR    # rebuild the data from DIR/*/calc.*

The stored inputs reproduce the reference calculations.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf

from electrolites import magnetizability as mag

DATA = Path(__file__).with_name('data')/'magnetizability_orca7.json'
XC = {'HF': None, 'UHF': None, 'CAM-B3LYP': 'camb3lyp'}


def _rows(lines, start, skip=0):
    return [[float(x) for x in s.split()[skip:]] for s in lines[start:start+3]]


def parse(folder):
    """Read the input, energy and tensors of one calculation."""
    deck, out = (folder/'calc.inp').read_text(), (folder/'calc.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in out or 'Program Version 7.0.0' not in out:
        raise ValueError(f'incomplete ORCA 7 calculation {folder.name}')
    prop = (folder/'calc.property.txt').read_text().splitlines()
    start = next(i for i, s in enumerate(prop) if '&mag_matrix' in s)
    row = dict(input=deck, magnetizability=_rows(prop, start+3, 1),
               energy=float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', out)[-1]))
    lines = out.splitlines()
    names = {'Total shielding tensor': 'shielding', 'Nuclear contribution to the spin-r': 'nuclear',
             'Electronic contribution to the spin-r': 'electronic'}
    for i, s in enumerate(lines):
        head = re.match(r'\s*Nucleus\s+(\d+)[A-Z]', s)
        if head:
            atom = head[1]
        for title, key in names.items():
            if s.startswith(title):
                row.setdefault(key, {})[atom] = _rows(lines, i+1)
    return row


def driver(row):
    """The PySCF reference that corresponds to a stored ORCA input."""
    words = re.search(r'^! (.*)$', row['input'], re.M)[1].split()
    if words[0] == 'UKS':
        words = words[1:]
    head, geometry = re.search(r'\* xyz (\d+ \d+)\n(.*?)\n\*', row['input'], re.S).groups()
    charge, mult = map(int, head.split())
    mol = gto.M(atom=geometry, unit='Bohr', basis='def2-svp', charge=charge, spin=mult-1, verbose=0)
    xc = XC.get(words[0], words[0].lower())
    if xc is None:
        return (scf.UHF if mol.spin else scf.RHF)(mol)
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
    mf.grids.level = 5
    return mf


def compare(row, mf=None):
    """Largest absolute differences: a.u. for the magnetizability, ppm and kHz."""
    if mf is None:
        mf = driver(row).run(conv_tol=1e-12, conv_tol_grad=1e-7)
    # masses of 1H and 16O, as the Mass2016 keyword
    mass = [{'O': 15.99491461957, 'H': 1.00782503223}[mf.mol.atom_symbol(i)]
            for i in range(mf.mol.natm)]
    m, s = mag.magnetizability(mf), mag.spin_rotation(mf, mass=mass)
    inverse = mag._inertia(mf.mol, mass)[2]
    ref = {k: np.array([row[k][str(i)] for i in s['atoms']])
           for k in ('shielding', 'nuclear', 'electronic')}
    # ORCA prints shieldings as (field, moment) and M = -C. Its electronic M
    # contracts the moment index with the inverse inertia tensor.
    sigma = s['electronic'] @ np.linalg.inv(inverse)
    swapped = sigma.transpose(0, 2, 1) @ inverse
    result = dict(energy=mf.e_tot-row['energy'],
                  magnetizability=abs(m['total']-row['magnetizability']).max(),
                  shielding=abs(s['shielding'].transpose(0, 2, 1)-ref['shielding']).max(),
                  nuclear=abs(s['nuclear']+ref['nuclear']).max(),
                  electronic=abs(s['electronic']+ref['electronic']).max(),
                  electronic_isotropic=abs(np.einsum(
                      'ixx->i', s['electronic']+ref['electronic'])).max()/3,
                  electronic_swapped=abs(swapped+ref['electronic']).max())
    if hasattr(mf, 'xc') and mf._numint.rsh_coeff(mf.xc)[0]:
        # The explicit second derivative with unscaled full-range exchange
        # in place of the attenuated exchange.
        kind = mf._numint._xc_type(mf.xc)
        first, response, _ = mag._tensor(mf, np, mag._reference(mf, 1e-10, 80)[1], 1e-10, 80)
        explicit = -mag._second_order(mf, first.co, first.energies, first.fac,
                                      (0., 1., 1., kind), first.centers)
        result['magnetizability_full_exchange'] = abs(
            response+explicit-row['magnetizability']).max()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.collect:
        cases = {p.parent.name: parse(p.parent) for p in sorted(args.collect.glob('*/calc.inp'))}
        DATA.write_text(json.dumps(dict(version='ORCA 7.0.0', cases=cases), indent=1)+'\n')
        return
    cases = json.loads(DATA.read_text())['cases']
    for name in args.cases or cases:
        r = compare(cases[name])
        print(f'{name:22}', '  '.join(f'{k} {v:.1e}' for k, v in r.items()), flush=True)


if __name__ == '__main__':
    main()
