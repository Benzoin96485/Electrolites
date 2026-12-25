"""FIC-MRCI, CEPA(0), ACPF and AQCC against stored ORCA 7.0.0 energies.

The JSON file holds the CASSCF orbitals of each ORCA run.

    python benchmarks/fic_mrci.py [gpu]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import gto, mcscf, scf

from electrolites.fic_mrci import fic_mrci

DATA = Path(__file__).with_name('data') / 'fic_mrci_orca7.json'

if __name__ == '__main__':
    backend = 'gpu' if 'gpu' in sys.argv[1:] else 'cpu'
    print(f'{"case":20s} {"method":7s} {"nfrozen":>7s} {"E - E(ORCA)":>12s} {"cycles":>6s} {"s":>6s}')
    for name, case in json.loads(DATA.read_text()).items():
        mol = gto.M(atom=case['atom'], unit='B', basis=case['basis'], spin=case['spin'],
                    verbose=0)
        mc = mcscf.CASCI(scf.ROHF(mol), case['ncas'], case['nelecas'])
        mc.fix_spin_(ss=case['spin'] / 2 * (case['spin'] / 2 + 1))
        mc.kernel(np.array(case['mo']))
        for calc in case['calculations']:
            t = time.perf_counter()
            r = fic_mrci(mc, calc['method'], nfrozen=calc['nfrozen'], backend=backend)
            t = time.perf_counter() - t
            e = r.e_tot + (r.e_davidson if calc['davidson'] else 0.)
            print(f'{name:20s} {calc["method"]:7s} {calc["nfrozen"]:7d} '
                  f'{e - calc["e_tot"]:12.1e} {r.cycles:6d} {t:6.1f}')
