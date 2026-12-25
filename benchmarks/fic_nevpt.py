"""FIC-NEVPT3, NEVPT4(SD) and NEVPTX(SD) against stored ORCA 7.0.0 results.

The JSON file holds the CASSCF orbitals and the energy of each order.
ORCA prints the coefficient of |0>, the square root of our weight c0.

    python benchmarks/fic_nevpt.py [gpu]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import gto, mcscf, scf

from electrolites.fic_nevpt import fic_nevpt

DATA = Path(__file__).with_name('data') / 'fic_nevpt_orca7.json'

if __name__ == '__main__':
    backend = 'gpu' if 'gpu' in sys.argv[1:] else 'cpu'
    print('largest differences of the energies of each order, of sqrt(c0) and of the '
          'natural occupations')
    print(f'{"case":21s} {"root":>4s} {"nfrozen":>7s} {"order":>5s} {"E_corr":>13s} {"dE":>8s} '
          f'{"dc0":>8s} {"docc":>8s} {"s":>6s}')
    for name, case in json.loads(DATA.read_text()).items():
        mol = gto.M(atom=case['atom'], unit='B', basis=case['basis'], spin=case['spin'],
                    verbose=0)
        mc = mcscf.CASCI(scf.ROHF(mol), case['ncas'], case['nelecas'])
        mc.fix_spin_(ss=case['spin'] / 2 * (case['spin'] / 2 + 1))
        mc.fcisolver.nroots, mc.fcisolver.conv_tol = case['nroots'], 1e-13
        mc.kernel(np.array(case['mo']))
        for calc in case['calculations']:
            order = len(calc['energies']) + 1
            t = time.perf_counter()
            r = fic_nevpt(mc, order, root=calc['root'], nfrozen=calc['nfrozen'], backend=backend)
            t = time.perf_counter() - t
            de = abs(r.energies[2:] - calc['energies']).max()
            occ = '-'
            if 'occupations' in calc:
                diff = r.natural_orbitals()[0] - calc['occupations']
                occ = f'{abs(diff).max():.1e}'
            print(f'{name:21s} {calc["root"]:4d} {calc["nfrozen"]:7d} {order:5d} '
                  f'{r.e_corr:13.9f} {de:8.1e} {abs(np.sqrt(r.c0) - calc["c0"]):8.1e} '
                  f'{occ:>8s} {t:6.1f}')
