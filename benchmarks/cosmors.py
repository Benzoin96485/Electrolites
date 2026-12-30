"""Compare openCOSMO-RS solvation free energies with stored ORCA 7 results.

python benchmarks/cosmors.py [--gpu] [case ...]      (no ORCA installation is needed)

First the statistical thermodynamics on ORCA's surface segments, then complete
calculations. Select ORCA 7.0.0 parameters, its generated ring counts and its
volume origin for comparison. See cosmors_orca.py for native controls.
"""
import argparse
import json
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
                            BOHR**3*s['volume'], e, rings, parameters='orca7')


def calculated(atoms, gpu, **settings):
    ecp = {'I': cosmors.BASIS} if 'I ' in atoms else {}
    mol = gto.M(atom=atoms, basis=cosmors.BASIS, ecp=ecp, verbose=0)
    mf = dft.RKS(mol, xc=cosmors.XC).density_fit(auxbasis='def2-universal-jfit')
    mf.grids.level = 4
    mf.conv_tol = 1e-10
    if gpu:
        mf = mf.to_gpu()
    return cosmors.segments(mf, rings=0, parameters='orca7', volume_origin='zero', **settings)


def main(names, gpu=False):
    backend = 'gpu' if gpu else 'cpu'
    data = json.loads(DATA.read_text())
    print('segments of ORCA, kcal/mol')
    for name, case in data['cases'].items():
        solute, solvent = name.split(' in ')
        if (names and name not in names) or not {solute, 'solvent '+solvent} <= set(data['segments']):
            continue
        for rings in [0]+[int(k) for k in case.get('dgsolv_with_count', {})]:
            out = cosmors.gsolv(stored(data, solute, case['e_gas'], rings),
                                stored(data, 'solvent '+solvent), backend=backend)
            ref = case['dgsolv_with_count'][str(rings)] if rings else case['dgsolv']
            print(f'{name:30s} ring count {rings} {out["dgsolv_kcal"]:11.7f} {ref:11.7f} '
                  f'{out["dgsolv_kcal"]-ref:11.7f}', flush=True)
    print('complete calculations, kcal/mol: ORCA, differences on iSwiG and on SvdW-DROP')
    for name, case in data['cases'].items():
        if names and name not in names:
            continue
        row = []
        for cavity in ('ISWIG', 'DROP'):
            pair = [calculated(case[k], gpu, cavity=cavity) for k in ('solute', 'solvent')]
            row.append(cosmors.gsolv(*pair, backend=backend)['dgsolv_kcal']-case['dgsolv'])
        print(f'{name:30s} {case["dgsolv"]:9.4f} {row[0]:9.4f} {row[1]:9.4f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    main(args.names, args.gpu)
