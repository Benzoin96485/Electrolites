"""RI-RPA energies, relaxed dipoles and gradients against ORCA 7.0.0.

    python benchmarks/rpa.py                 # compare with the stored values
    python benchmarks/rpa.py --inputs DIR    # write the ORCA inputs
    python benchmarks/rpa.py --collect DIR   # read the outputs into the JSON
"""
import json
import pathlib
import re
import sys

import numpy as np

DATA = pathlib.Path(__file__).parent / 'data' / 'rpa_orca7.json'
GEOM = {
    'water': (0, 'O 0 0 0.05\nH 0 -0.757 0.587\nH 0.1 0.79 0.55\n'),
    'NH2': (1, 'N 0 0 0\nH 0.05 0.80 0.60\nH 0 -0.82 0.63\n'),
}
# name: molecule, reference (None is HF), sigma-functional, points, scale
CASES = {
    'water HF': ('water', None, None, 60, 2.5),
    'water PBE': ('water', 'PBE', None, 60, 2.5),
    'NH2 HF': ('NH2', None, None, 60, 2.5),
    'NH2 PBE': ('NH2', 'PBE', None, 60, 2.5),
    'NH2 PBE0': ('NH2', 'PBE0', None, 60, 2.5),
    'water PBE_S1': ('water', 'PBE', 'PBE_S1', 50, 2.5),
    'water PBE_S2': ('water', 'PBE', 'PBE_S2', 50, 2.5),
    'water PBE0_S1': ('water', 'PBE0', 'PBE0_S1', 50, 2.5),
    'water PBE0_S2': ('water', 'PBE0', 'PBE0_S2', 50, 2.5),
    'NH2 PBE_S1': ('NH2', 'PBE', 'PBE_S1', 50, 2.5),
    'water PBE_W1': ('water', 'PBE', 'PBE_W1', 50, 2.5),
    'water PBE_P1': ('water', 'PBE', 'PBE_P1', 50, 2.5),
    'water PBE0_W1': ('water', 'PBE0', 'PBE0_W1', 50, 2.5),
    'water PBE0_W2': ('water', 'PBE0', 'PBE0_W2', 50, 2.5),
    'water PBE0_W3': ('water', 'PBE0', 'PBE0_W3', 50, 2.5),
    'water TPSS_W1': ('water', 'TPSS', 'TPSS_W1', 50, 2.5),
    'water B3LYP_W1': ('water', 'B3LYP', 'B3LYP_W1', 50, 2.5),
}


def inputs(path):
    for name, (mol, xc, sigma, nw, _) in CASES.items():
        spin, xyz = GEOM[mol]
        ref = 'UR'[spin == 0] + ('HF' if xc is None else 'KS ' + xc)
        d = pathlib.Path(path) / name.replace(' ', '_')
        d.mkdir(parents=True, exist_ok=True)
        extra = '' if sigma is None else f' DFTRPAC RPA_Sigma\n Sigma_DataSet "{sigma}"\n'
        (d / 'calc.inp').write_text(
            f'! {ref} def2-SVP def2-SVP/C NORI VeryTightSCF DefGrid3 RPAC EnGrad NoFrozenCore\n'
            f'%method\n RPACNPoints {nw}\n Density 2\n Z_Tol 1e-9\n{extra}end\n'
            f'%scf TolE 1e-11 TolG 1e-9 end\n* xyz 0 {spin + 1}\n{xyz}*\n')


def collect(path):
    out = {}
    for name in CASES:
        d = pathlib.Path(path) / name.replace(' ', '_')
        text = (d / 'calc.out').read_text()
        if 'ORCA TERMINATED NORMALLY' not in text:
            raise RuntimeError(f'{name}: ORCA did not finish')

        def last(pattern):
            return re.findall(pattern, text)[-1]
        dip = last(r'Total Dipole Moment\s*:\s*(\S+)\s+(\S+)\s+(\S+)')
        grad = (d / 'calc.engrad').read_text().split('gradient in Eh/bohr\n#\n')[1]
        e_hf = float(last(r'RPA-Reference energy\s*:\s*(\S+)'))
        e_tot = float(last(r'RPA-Total energy\s*:\s*(\S+)'))
        # the printed correlation energy leaves out the sigma-functional term
        out[name] = dict(
            e_hf=e_hf, e_corr=e_tot - e_hf, e_tot=e_tot,
            dipole=[float(x) for x in dip],
            gradient=[float(x) for x in grad.split('#')[0].split()])
    DATA.write_text(json.dumps(out, indent=1) + '\n')


def compute(name):
    from pyscf import dft, gto, scf

    from electrolites.rpa import RPA
    key, xc, sigma, nw, x0 = CASES[name]
    spin, xyz = GEOM[key]
    mol = gto.M(atom=xyz, basis='def2-svp', spin=spin, verbose=0)
    if xc is None:
        mf = scf.UHF(mol) if spin else scf.RHF(mol)
    else:
        xc = {'B3LYP': 'b3lyp5'}.get(xc, xc)        # VWN5 as in ORCA
        mf = dft.UKS(mol, xc=xc) if spin else dft.RKS(mol, xc=xc)
        mf.grids.atom_grid = (99, 590)
        mf.grids.prune = None
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    mp = RPA(mf.run(), auxbasis='def2-svp-ri', sigma=sigma, nw=nw, x0=x0).run()
    return mp, mp.dip_moment(), mp.gradient(grid_response=True).ravel()


def main():
    ref = json.loads(DATA.read_text())
    print('ours - ORCA            E_HF       E_c      E_tot   dipole     gradient (max)')
    for name in CASES:
        mp, dip, grad = compute(name)
        r = ref[name]
        print(f'{name:16s} {mp.e_hf - r["e_hf"]:10.1e} {mp.e_corr - r["e_corr"]:9.1e} '
              f'{mp.e_tot - r["e_tot"]:9.1e} {abs(dip - r["dipole"]).max():9.1e} '
              f'{abs(grad - np.array(r["gradient"])).max():9.1e}   E_c = {mp.e_corr:.8f}', flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] in ('--inputs', '--collect'):
        dict(zip(('--inputs', '--collect'), (inputs, collect)))[sys.argv[1]](sys.argv[2])
    else:
        main()
