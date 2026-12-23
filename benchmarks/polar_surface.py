"""Compare polar surface areas with stored ORCA 7.0.0 data.

    python benchmarks/polar_surface.py

The script does not need ORCA.
"""
import json
from pathlib import Path

from pyscf import gto, scf
from pyscf.data import radii

from electrolites import polar_surface as ps

DATA = json.loads((Path(__file__).parent/'data/polar_surface_orca7.json').read_text())


def main():
    print('Atomic spheres (Angstrom^2). Difference = largest per atom, this module - ORCA')
    print('molecule        area     polar  difference  polar atoms here / ORCA')
    geometry = {}
    for row in DATA['van_der_waals']:
        mol = gto.M(atom=row['atom'], basis='def2-svp', spin=None, verbose=0)
        geometry[row['name']] = row['atom']
        r = ps.van_der_waals(mol)
        mine = r['polar_atoms'].tolist()
        print(f"{row['name']:10} {r['area']:9.4f} {r['polar_area']:9.4f}"
              f" {abs(r['atom_area']-row['atom_area']).max():11.1e}  {mine}"
              + ('' if mine == row['polar_atoms'] else f"  / {row['polar_atoms']}"))
    print('\nIsodensity surface, 1e-3 e/Bohr^3, HF/def2-SVP (Bohr^2, Bohr^3)')
    b = radii.BOHR
    for row in DATA['isodensity']['molecules']:
        mol = gto.M(atom=geometry[row['name']], basis='def2-svp', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1.e-11)
        print(f"{row['name']}, energy difference {mf.e_tot-row['energy']:.1e}")
        for h in (.5, .25, .125):
            r = ps.isodensity(mf, spacing=h)
            e = r['error']
            print(f"  spacing {h:5.3f}  area {r['area']/b**2:9.3f} +- {e['area']/b**2:5.3f}"
                  f"  volume {r['volume']/b**3:9.3f} +- {e['volume']/b**3:5.3f}"
                  f"  polar {r['polar_area']/b**2:9.3f} +- {e['polar_area']/b**2:5.3f}")
        for s in row['surface']:
            print(f"  ORCA {s['lebedev']:5}     area {s['area_bohr2']:9.3f}"
                  f"          volume {s['volume_bohr3']:9.3f}")


if __name__ == '__main__':
    main()
