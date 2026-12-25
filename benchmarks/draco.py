"""Recompute stored ORCA 7 energies with C-PCM and SMD on the DRACO radii that ORCA printed.

python benchmarks/draco.py      (no ORCA installation is needed)
"""
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from electrolites import draco, moist

DATA = Path(__file__).parent/'data'/'draco_orca7.json'


def main():
    data = json.loads(DATA.read_text())
    print(f"{'case':20s} {'model':5s} {'radius/static radius':>28s} {'d energy':>9s} "
          f"{'d polar.':>9s} {'d CDS':>9s}")
    for name, case in data['cases'].items():
        mol = gto.M(atom=case['atoms'], charge=case['charge'], basis='def2-svp', verbose=0)
        smd = draco.smd(mol, 'water')
        for model, table in (('CPCM', draco.Draco({}).table), ('SMD', smd['table'])):
            ref = case[model]
            radii = np.array(ref['radii'])
            mf = moist.attach(scf.RHF(mol), 'C-PCM', ref['eps'], cavity='ISWIG', lebedev_order=23,
                              point_potential=True, radii=lambda mol, r=radii: (r, None))
            mf.conv_tol = 1e-11
            mf.kernel()
            cds = smd['e_cds'] if model == 'SMD' else 0.
            ratio = ' '.join(f'{v:6.3f}' for v in radii/table[mol.atom_charges()])
            print(f'{name:20s} {model:5s} {ratio:>28s} {mf.e_tot+cds-ref["e_tot"]:9.1e} '
                  f'{mf.scf_summary["e_solvent"]-ref["e_diel"]:9.1e} '
                  f'{cds-ref.get("e_cds", 0.):9.1e}')


if __name__ == '__main__':
    main()
