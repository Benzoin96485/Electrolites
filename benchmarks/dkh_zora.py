"""Scalar Hamiltonians against ORCA 7.0.0: energies, dipole, EFG and contact density.

    python benchmarks/dkh_zora.py            # compare with the stored references
    python benchmarks/dkh_zora.py --inputs DIR   # write the ORCA inputs

RHF, conventional integrals, the same speed of light, the same primitive basis.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.gto.basis import load

from electrolites.scalar_rel import contact_density, scalar_relativistic

DATA = Path(__file__).parent / 'data/dkh_zora_orca7.json'
C_ORCA = 137.0359895
SYSTEMS = {'hbr': ('Br', 'cc-pvdz-dk', 2.7, True), 'hbr_con': ('Br', 'cc-pvdz-dk', 2.7, False),
           'hi': ('I', 'dzp-dkh', 3.04, True)}
# name: (our options, ORCA keyword, ORCA %rel lines)
CASES = {
    'nr': (dict(method='nr'), '', ''),
    'dkh1': (dict(method='dkh1'), 'DKH1', 'PictureChange 1'),
    'dkh2': (dict(method='dkh2'), 'DKH2', 'PictureChange 2'),
    'dkh2_gauss': (dict(method='dkh2'), 'DKH2', 'PictureChange 2\n FiniteNuc true'),
    'dkh2_1c': (dict(method='dkh2', one_centre=True), 'DKH2 Rel1C', 'PictureChange 0'),
    'x2c': (dict(method='x2c'), 'X2C', 'PictureChange 2'),
    'x2c_gauss': (dict(method='x2c'), 'X2C', 'PictureChange 2\n FiniteNuc true'),
    'x2c_1c': (dict(method='x2c', one_centre=True), 'X2C Rel1C', 'PictureChange 0'),
    'zora_nuc': (dict(method='zora', potential='nuclear'), 'ZORA', 'ModelPot 1,0,0,0'),
    'zora_nuc_1c': (dict(method='zora', potential='nuclear', one_centre=True),
                    'ZORA Rel1C', 'ModelPot 1,0,0,0'),
    'zora_sap': (dict(method='zora', potential='sap'), 'ZORA', ''),
}


def names(system):
    if system == 'hbr':
        return list(CASES)
    return ['nr', 'dkh2', 'x2c', 'zora_nuc'] + (['dkh2_gauss'] if system == 'hi' else [])


def shells(system):
    heavy, basis, _, unc = SYSTEMS[system]
    return {a: gto.uncontract(load(basis, a)) if unc else load(basis, a) for a in ('H', heavy)}


def molecule(system, case):
    heavy, _, r, _ = SYSTEMS[system]
    nucmod = gto.mole.dyall_nuc_mod if case.endswith('gauss') else {}
    return gto.M(atom=f'{heavy} 0 0 0; H 0 0 {r}', unit='Bohr', basis=shells(system),
                 nucmod=nucmod, verbose=0)


def orca_input(system, case):
    heavy, _, r, _ = SYSTEMS[system]
    _, key, rel = CASES[case]
    text = [f'! HF {key} NoRI NoCOSX VeryTightSCF Bohrs', '%scf Thresh 1e-14 TCut 1e-15 end']
    if key:
        text += ['%rel', f' {rel}', 'end']
    if 'ZORA' in key:       # the default grid is off by 3e-3 Eh for contracted HBr
        text += ['%method IntAcc 12 end']
    text += ['%basis']
    for sym, basis in shells(system).items():
        text += [f'NewGTO {sym}']
        for shell in basis:
            table = np.array(shell[1:])
            for k in range(1, table.shape[1]):
                rows = table[table[:, k] != 0]
                text += [f' {"SPDFG"[shell[0]]} {len(rows)}']
                text += [f'  {i + 1} {x[0]:.12f} {x[k]:.12f}' for i, x in enumerate(rows)]
        text += ['end']
    text += [f'DelECP {heavy}', 'end', '* xyz 0 1', f'{heavy} 0 0 0', f'H 0 0 {r}', '*',
             '%eprnmr', f' Nuclei = all {heavy} {{ rho, fgrad }}', 'end', '']
    return '\n'.join(text)


def solve(system, case):
    mf = scalar_relativistic(scf.RHF(molecule(system, case)), light_speed=C_ORCA,
                             **CASES[case][0])
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    return mf


def values(mf, picture_change=True):
    efg = mf.with_x2c.field_gradient(mf.make_rdm1(), [0], picture_change)[0]
    return dict(energy=mf.e_tot,
                dipole=mf.dip_moment(unit='au', verbose=0, picture_change=picture_change)[2],
                efg=-(efg[2, 2] - np.trace(efg) / 3),
                rho=contact_density(mf, [0], picture_change=picture_change)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', type=Path)
    args = ap.parse_args()
    if args.inputs:
        for system in SYSTEMS:
            for case in names(system):
                path = args.inputs / f'{system}__{case}'
                path.mkdir(parents=True)
                (path / 'calc.inp').write_text(orca_input(system, case))
        return
    ref = json.loads(DATA.read_text())['results']
    for system in SYSTEMS:
        for case in names(system):
            mf = solve(system, case)
            # ORCA has none for the one-centre form or ZORA
            picture_change = not (case == 'nr' or case.endswith('_1c') or 'zora' in case)
            ours, orca = values(mf, picture_change), ref[system][case]
            print(f'{system:8s} {case:12s}', ' '.join(
                f'{k} {ours[k]:.8f} ({ours[k] - orca[k]:+.1e})' for k in ours if k in orca),
                flush=True)


if __name__ == '__main__':
    main()
