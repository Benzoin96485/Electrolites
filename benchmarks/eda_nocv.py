"""EDA-NOCV against stored ORCA 7.0.0 output (def2-SVP, no RI).

    python benchmarks/eda_nocv.py [case ...]

Prints Electrolites minus ORCA for each term and for the leading NOCV pairs.
"""
import json
import pathlib
import sys

from pyscf import dft, gto, scf

from electrolites import eda_nocv

DATA = pathlib.Path(__file__).parent/'data'/'eda_nocv_orca.json'
SYSTEMS = {'water_dimer': ([[0, 1, 2], [3, 4, 5]], [0, 0], [0, 0]),
           'li_nh3': ([[0], [1, 2, 3, 4]], [1, 0], [0, 0]),
           'ethane': ([[0, 1, 2, 3], [4, 5, 6, 7]], [0, 0], [-1, 1])}
TERMS = ('interaction', 'electrostatic', 'pauli_kinetic_potential', 'delta_xc0',
         'orbital_ts', 'dispersion')


def main(names):
    data = json.loads(DATA.read_text())
    for name, ref in data['results'].items():
        if names and name not in names:
            continue
        frags, charges, spins = SYSTEMS[ref['system']]
        mol = gto.M(atom=data['geometries_angstrom'][ref['system']], basis='def2-svp',
                    charge=sum(charges), verbose=0)
        if ref['xc'] == 'hf':
            mf = scf.RHF(mol)
        else:
            mf = dft.RKS(mol, xc=ref['xc'])
            mf.grids.level = 5
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-7
        mf.run()
        res = eda_nocv.eda(mf, frags, charges, spins, counterpoise=ref['counterpoise'],
                           quadrature=ref['quadrature'], conv_tol=1e-12)
        print(f'\n{name}: term, Electrolites (Eh), minus ORCA')
        for t in TERMS:
            print(f'  {t:26s}{res[t]:16.8f}{res[t] - ref[t]:12.1e}')
        print(f'  {"quadrature_residual":26s}{res["quadrature_residual"]:16.8f}')
        print(f'  sum of ORCA terms - ORCA interaction  '
              f'{sum(ref[t] for t in TERMS[1:]) - ref["interaction"]:12.1e}')
        n = next(iter(res['nocv'].values()))
        k = eda_nocv.HARTREE2KCAL
        for i, (v, e, t) in enumerate(ref['nocv']):
            print(f'  pair {i}: v {n["eigenvalues"][i]:.6f} ({n["eigenvalues"][i] - v:+.1e})'
                  f'  dE {n["energies"][i]*k:9.3f} ({n["energies"][i]*k - e:+.3f})'
                  f'  dT {n["kinetic"][i]*k:9.3f} ({n["kinetic"][i]*k - t:+.3f}) kcal/mol')


if __name__ == '__main__':
    main(sys.argv[1:])
