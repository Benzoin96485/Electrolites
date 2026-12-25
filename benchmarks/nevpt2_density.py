"""Unrelaxed FIC-NEVPT2 densities against ORCA 7.0.0
(docs/M4_NEVPT2_DENSITY.md), at ORCA's CASSCF orbitals.  Needs a GPU.

ORCA's full densities are reproduced if i and j are interchanged in the
amplitudes of the class V1_ija ('swapped' below); this interchange is not
consistent with the wavefunction (tests/test_nevpt2_density.py).

    python -m benchmarks.nevpt2_density                 # replay the stored data
    python -m benchmarks.nevpt2_density --collect DIR   # from <case>/calc.{inp,out,json}
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import mcscf, scf

from benchmarks.ormas import molecule, orbitals

DATA = Path(__file__).with_name('data')/'nevpt2_density_orca7.json'


def collect(root):
    out = {}
    for path in sorted(Path(root).iterdir()):
        deck, text = (path/'calc.inp').read_text(), (path/'calc.out').read_text()
        mol = molecule(deck)
        c = orbitals(mol, json.loads((path/'calc.json').read_text()))
        occ = text.split('Natural Orbital Occupation Numbers:')[-1]
        level = text.split('Level              : Unrelaxed density')[-1]
        dip = [[float(x) for x in re.search(k + r' *:(.*)', level).group(1).split()]
               for k in ('Electronic contribution', 'Nuclear contribution')]
        nn = re.findall(r'NORM= *([\d.]+)', text)
        out[path.name] = {
            'deck': deck, 'mo': c.round(12).tolist(),
            'e2': float(re.findall(r'Total Energy Correction : dE = *(-[\d.]+)', text)[-1]),
            'norm': float(nn[-1]) if nn else None,
            'trace': float(re.findall(r'Trace RDM1 +\.\.\. +([\d.]+)', text)[-1]),
            'occupations': [float(x) for x in re.findall(
                r'N\[ *\d+\] = +(-?[\d.]+)', occ)][:mol.nao],
            'dipole': np.sum(dip, axis=0).round(9).tolist()}
    return out


def run(case):
    from electrolites import fic_nevpt2_gpu, nevpt2_density
    mol, deck = molecule(case['deck']), case['deck']
    ne, no = (int(re.search(rf'{k} (\d+)', deck).group(1)) for k in ('nel', 'norb'))
    mc = mcscf.CASCI(scf.RHF(mol), no, ne)
    mc.canonicalization = False
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel(np.array(case['mo']))
    pt = fic_nevpt2_gpu.FICNEVPT2(mc)
    pt.h_class = 'store'
    pt.kernel()
    order = 'full' if 'Unrelaxed' in deck else 'first'
    d = nevpt2_density.density(pt, order=order)
    amp = nevpt2_density.amplitudes(pt)
    amp['E'] = amp['E'].swapaxes(1, 3)
    nc = mc.ncore
    dm, nn = nevpt2_density.unrelaxed_rdm1s(
        pt.ci, no, mc.nelecas, amp, nc, mol.nao - nc - no, order)
    s = nevpt2_density.Density(mol, pt.mo_coeff, dm, nn, pt.e_tot)
    return {'e2': pt.e_corr - case['e2'],
            'norm': 1 + d.norm - case['norm'] if case['norm'] else None,
            'trace': np.trace(d.dm1) - mol.nelectron,
            'occupations': abs(d.occupations - case['occupations']).max(),
            'dipole': abs(d.dipole() - case['dipole']).max(),
            'swapped_occupations': abs(s.occupations - case['occupations']).max(),
            'swapped_dipole': abs(s.dipole() - case['dipole']).max(),
            'reference_dipole': np.linalg.norm(
                d.dipole() - scf.hf.dip_moment(mol, mc.make_rdm1(), unit='AU', verbose=0))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--collect')
    a = p.parse_args()
    if a.collect:
        DATA.write_text(json.dumps(collect(a.collect), separators=(',', ':')) + '\n')
        return
    for name, case in json.loads(DATA.read_text()).items():
        print(name, ' '.join(f'{k}=' + ('-' if v is None else f'{v:.2e}')
                             for k, v in run(case).items()), flush=True)


if __name__ == '__main__':
    main()
