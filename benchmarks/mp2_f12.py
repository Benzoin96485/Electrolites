"""MP2-F12 against stored ORCA 7.0.0 energies and basis set limits (D06).

    python -m benchmarks.mp2_f12                 # RI-MP2-F12/C and /D, ORCA's fitting metric
    python -m benchmarks.mp2_f12 --fitting       # both fits and a large fitting basis against unfitted ORCA
    python -m benchmarks.mp2_f12 --limit         # He, Ne, H2O against L^-3 extrapolation
    python -m benchmarks.mp2_f12 --gpu           # pair contractions on the GPU
"""
import argparse
import json
import pathlib
import time

import numpy as np
from pyscf import gto, mp, scf

from electrolites.mp2_f12 import MP2F12

DATA = pathlib.Path(__file__).parent / 'data/mp2_f12_orca7.json'
FITTING = {'D': 'cc-pvtz-ri', 'T': 'cc-pvqz-ri', 'Q': 'cc-pv5z-ri'}


def reference(case, basis, gpu=False):
    mol = gto.M(atom=case['atom'], basis=basis, charge=case['charge'], spin=case['spin'],
                verbose=0)
    mf = (scf.UHF if mol.spin else scf.RHF)(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    return mf.to_gpu() if gpu else mf


def cabs_basis(data, name, zeta):
    return data['he_cabs'][zeta] if name == 'he' else f'cc-pv{zeta}z-f12-optri'


def dense_fitting(mol, lmax=6, ratio=1.5, cut=8e3):
    """Even-tempered uncontracted fitting basis from the orbital exponents."""
    out = {}
    for symbol, shells in mol._basis.items():
        e = [p[0] for b in shells for p in b[1:]]
        z = 1.2 * min(e) * ratio**np.arange(np.log(2 * max(e) / min(e)) / np.log(ratio))
        # products with ang > 0 contain at least one exponent of the outer shells
        out[symbol] = [[ang, [x, 1.]] for ang in range(lmax + 1) for x in z
                       if ang < 2 or x < cut / 2**ang]
    return out


def compare(data, gpu):
    print('case basis method   SCF       MP2       F12       CABS   (Eh, minus ORCA)      F12 energy    s')
    for name, case in data['cases'].items():
        for zeta, energies in case['energies'].items():
            mf = reference(case, data['basis'][zeta], gpu)
            for method, approximation in (('ri', 'C'), ('rid', 'D')):
                t = time.time()
                pt = MP2F12(mf, cabs_basis(data, name, zeta), FITTING[zeta],
                            frozen=case['frozen'], gamma=data['gamma'][zeta],
                            approximation=approximation, fit='operator').run()
                t = time.time() - t
                d = np.array([mf.e_tot, pt.e_mp2, pt.e_f12, pt.e_cabs]) - energies[method]
                print(f'{name:4s} {zeta}Z    {approximation}    '
                      + ' '.join(f'{x:9.1e}' for x in d) + f'   {pt.e_f12:.9f} {t:6.1f}', flush=True)


def fitting(data):
    print('case basis fit      aux    MP2       F12   (Eh, minus unfitted ORCA)')
    for name, case in data['cases'].items():
        for zeta, energies in case['energies'].items():
            if 'conv' not in energies:
                continue
            mf = reference(case, data['basis'][zeta])
            sets = [FITTING[zeta]]
            if mf.mol.natm == 1:
                sets.append(dense_fitting(mf.mol))
            for aux in sets:
                for fit in ('operator', 'robust'):
                    pt = MP2F12(mf, cabs_basis(data, name, zeta), aux, frozen=case['frozen'],
                                gamma=data['gamma'][zeta], fit=fit).run()
                    print(f'{name:4s} {zeta}Z  {fit:9s} {pt.space.aux.nao:4d}'
                          f' {pt.e_mp2 - energies["conv"][1]:9.1e}'
                          f' {pt.e_f12 - energies["conv"][2]:9.1e}', flush=True)


def limit(data):
    """Valence correlation energies next to conventional extrapolation."""
    for name in ('he', 'ne', 'h2o'):
        case = data['cases'][name]
        e = {}
        for n in (4, 5):
            mf = reference(case, {4: 'aug-cc-pvqz', 5: 'aug-cc-pv5z'}[n])
            e[n] = mp.MP2(mf, frozen=case['frozen']).density_fit(
                auxbasis='aug-cc-pv5z-ri').run().e_corr
            print(f'{name:4s} aug-cc-pV{n}Z  MP2 {e[n]:.6f}', flush=True)
        print(f'{name:4s} extrapolated {(125 * e[5] - 64 * e[4]) / 61:.6f}')
        for zeta, gamma in (('D', .9), ('T', 1.), ('Q', 1.1)):
            if name == 'he' and zeta == 'Q':
                continue
            mf = reference(case, data['basis'][zeta])
            pt = MP2F12(mf, cabs_basis(data, name, zeta), FITTING[zeta],
                        frozen=case['frozen'], gamma=gamma).run()
            print(f'{name:4s} {zeta}Z-F12  MP2 {pt.e_mp2:.6f}  MP2-F12 {pt.e_corr:.6f}  '
                  f'HF+CABS {mf.e_tot + pt.e_cabs:.6f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('fitting', 'limit', 'gpu'):
        parser.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    data = json.loads(DATA.read_text())
    if args.fitting:
        fitting(data)
    elif args.limit:
        limit(data)
    else:
        compare(data, args.gpu)
