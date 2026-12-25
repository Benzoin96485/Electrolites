"""Compare openCOSMO-RS solvation free energies with stored ORCA 7 results.

python benchmarks/cosmors.py [case ...]      (no ORCA installation is needed)

First the statistical thermodynamics on ORCA's surface segments, then complete
calculations. ORCA passes no ring atoms to its program, hence rings=0 here.
"""
import json
import sys
from pathlib import Path

from pyscf import dft, gto

from electrolites import cosmors

DATA = Path(__file__).parent/'data'/'cosmors_orca7.json'
BOHR = .529177210903


def stored(data, name, e_gas=None, rings=0):
    """Segments of an ORCA calculation."""
    s = data['segments'][name]
    n = len(s['area'])
    coords = [[BOHR*v for v in s['coords'][3*i:3*i+3]] for i in range(n)]
    e = None if e_gas is None else s['e']-e_gas+s['e_correction']
    return cosmors.Segments(coords, [BOHR**2*a for a in s['area']], s['charge'], s['atom'], s['z'],
                            BOHR**3*s['volume'], e, rings)


def calculated(atoms, **settings):
    ecp = {'I': cosmors.BASIS} if 'I ' in atoms else {}
    mol = gto.M(atom=atoms, basis=cosmors.BASIS, ecp=ecp, verbose=0)
    mf = dft.RKS(mol, xc=cosmors.XC).density_fit(auxbasis='def2-universal-jfit')
    mf.grids.level = 4
    mf.conv_tol = 1e-10
    return cosmors.segments(mf, rings=0, **settings)


def main(names):
    data = json.loads(DATA.read_text())
    print('segments of ORCA, kcal/mol')
    for name, case in data['cases'].items():
        solute, solvent = name.split(' in ')
        if (names and name not in names) or not {solute, 'solvent '+solvent} <= set(data['segments']):
            continue
        for rings in [0]+[int(k) for k in case.get('dgsolv_with_count', {})]:
            out = cosmors.gsolv(stored(data, solute, case['e_gas'], rings),
                                stored(data, 'solvent '+solvent))
            ref = case['dgsolv_with_count'][str(rings)] if rings else case['dgsolv']
            print(f'{name:30s} ring count {rings} {out["dgsolv_kcal"]:9.4f} {ref:9.4f} '
                  f'{out["dgsolv_kcal"]-ref:9.4f}', flush=True)
    print('complete calculations, kcal/mol: ORCA, differences on iSwiG and on SvdW-DROP')
    for name, case in data['cases'].items():
        if names and name not in names:
            continue
        row = []
        for cavity in ('ISWIG', 'DROP'):
            pair = [calculated(case[k], cavity=cavity) for k in ('solute', 'solvent')]
            row.append(cosmors.gsolv(*pair)['dgsolv_kcal']-case['dgsolv'])
        print(f'{name:30s} {case["dgsolv"]:9.4f} {row[0]:9.4f} {row[1]:9.4f}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
