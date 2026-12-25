"""Gradients and relaxed dipoles of ``cc_family_grad`` against ORCA 7.0.0.

    python benchmarks/cc_family_grad.py                 # compare with the data
    python benchmarks/cc_family_grad.py --inputs DIR    # write the ORCA inputs
    python benchmarks/cc_family_grad.py --extract DIR   # collect */calc.out

Run ``orca calc.inp > calc.out`` in each directory in between. ORCA has
analytic gradients for the AUTOCI methods below. Those of the other methods
are its central differences of energies, extrapolated from two steps. The SCF
and Z-vector thresholds matter: VeryTightSCF and the default Z_Tol leave
errors of about 1e-5 Eh/bohr.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

DATA = Path(__file__).with_name('data') / 'cc_family_grad_orca7.json'
BASIS = 'cc-pVDZ'
MOLECULES = {                                   # reference, spin, geometry in angstrom
    'h2o': ('RHF', 0, 'O 0 0 0; H .1 .76 .6; H 0 -.8 .55'),
    'nh2': ('UHF', 1, 'N 0 0 0; H .1 .8 .63; H 0 -.85 .6'),
}
ANALYTIC = 'MP3', 'MP4(SDQ)', 'MP4', 'CID', 'CCD', 'CISD', 'CEPA(0)'
STEPS = .004, .008
NUMERICAL = 'QCISD', 'QCISD(T)', 'CEPA/1', 'ACPF', 'AQCC'


def cases():
    for mol in MOLECULES:
        for fc in (False, True):
            for key in ANALYTIC:
                yield mol, 'AUTOCI-'+key, fc
        for key in NUMERICAL:
            yield mol, key, True


def paths(root, mol, key, fc):
    """One run, or one for each step of a numerical gradient."""
    name = '_'.join((mol, re.sub(r'[()/]', '', key), 'fc' if fc else 'all'))
    return [root / name] if 'AUTOCI' in key else [root / f'{name}_{h}' for h in STEPS]


def write_inputs(root):
    for mol, key, fc in cases():
        ref, spin, atoms = MOLECULES[mol]
        for path, step in zip(paths(root, mol, key, fc), STEPS):
            path.mkdir(parents=True)
            if 'AUTOCI' in key:
                grad, block = 'EnGrad', '%autoci STol 1e-9 density relaxed end'
            else:
                grad = 'EnGrad NumGrad'
                block = ('%mdci STol 1e-9 MaxIter 100 end\n'
                         f'%numgrad CentralDiff true DX {step} end')
            (path / 'calc.inp').write_text('\n'.join([
                f'! {ref} {key} {BASIS} ExtremeSCF {grad} {"" if fc else "No"}FrozenCore',
                '%maxcore 3000', '%scf Thresh 1e-14 TCut 1e-15 end', '%method Z_Tol 1e-10 end',
                block, f'* xyz 0 {spin+1}', *atoms.split('; '), '*', '']))


def extract(root):
    rows = []
    for mol, key, fc in cases():
        row = dict(molecule=mol, keyword=key, frozen_core=fc, energy=None, gradient=None,
                   dipole=None)
        grads = []
        for path in paths(root, mol, key, fc):
            text = (path / 'calc.out').read_text()
            if 'Program Version 7.0.0' not in text:
                raise ValueError(f'{path.name}: not ORCA 7.0.0')
            if 'ORCA TERMINATED NORMALLY' not in text:
                break
            row['energy'] = float(re.findall(r'FINAL SINGLE POINT ENERGY +(-?[\d.]+)', text)[-1])
            x = (path / 'calc.engrad').read_text().split('# The current gradient')[1]
            grads.append(np.array(re.findall(r'^\s*(-?\d+\.\d+)\s*$', x, re.M)[:9], float))
            if 'AUTOCI' in key:
                x = re.findall(r'Total Dipole Moment +: +(.+)', text)[-1]
                row['dipole'] = [float(y) for y in x.split()]
        else:
            g = grads[0] if len(grads) == 1 else (4*grads[0]-grads[1])/3
            row['gradient'] = [round(float(y), 11) for y in g]
        rows.append(row)
    text = json.dumps(dict(program='ORCA 7.0.0', basis=BASIS,
                           unit='hartree, hartree/bohr, e bohr', rows=rows))
    DATA.write_text(text.replace(' {"molecule"', '\n{"molecule"')+'\n')


def compare():
    from pyscf import gto, scf
    from pyscf.data import nist

    from electrolites import cc_family_grad
    mfs = {}
    for mol, (ref, spin, atoms) in MOLECULES.items():
        m = gto.M(atom=atoms, basis=BASIS, spin=spin, verbose=0)
        mfs[mol] = getattr(scf, ref)(m).run(conv_tol=1e-13, conv_tol_grad=1e-9)
    print('mol keyword           core       dE     max|dg|  max|d mu|/a.u.')
    for row in json.loads(DATA.read_text())['rows']:
        mol, key, fc = row['molecule'], row['keyword'], row['frozen_core']
        r = cc_family_grad.kernel(mfs[mol], key.removeprefix('AUTOCI-'), frozen=int(fc),
                                  localize=key == 'CEPA/1')
        assert r.converged
        line = f'{mol:4s}{key:18s}{"fc" if fc else "all":5s}'
        if row['gradient'] is None:
            print(line+'  no ORCA result')
            continue
        dg = abs(np.reshape(row['gradient'], (-1, 3))-r.de).max()
        line += f'{row["energy"]-r.e_tot:10.1e}{dg:12.1e}'
        if row['dipole'] is not None:
            line += f'{abs(np.array(row["dipole"])-r.dipole/nist.AU2DEBYE).max():12.1e}'
        print(line)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--extract', type=Path)
    args = parser.parse_args()
    if args.inputs:
        write_inputs(args.inputs)
    elif args.extract:
        extract(args.extract)
    else:
        compare()
