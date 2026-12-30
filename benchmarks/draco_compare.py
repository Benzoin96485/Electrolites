"""Compare native EEQ or xTB CEH radii and C-PCM/SMD observables with ORCA 7.

The external DRACO program is a separate control (--standalone). A second
control replaces only the SMD refractive index with the printed ORCA value.
No production defaults or global PySCF data are changed.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.solvent import smd

from electrolites import draco


def reference(charges='eeq', controls=False, iodine=False):
    suffix = 'iodine' if iodine else ('controls' if controls else 'orca7')
    path = Path(__file__).parent/'data'/f'draco_{charges}_{suffix}.json'
    return json.loads(path.read_text())['cases']


def molecule(case, basis='def2-svp'):
    return gto.M(atom=case['atoms'], charge=case['charge'], spin=case['mult']-1,
                 basis=basis, ecp=case.get('ecp', {}), verbose=0)


def cds_control(mol, case):
    """Change only the parameter soln in an isolated copy of the SMD descriptors."""
    if case['model'] != 'smd':
        return 0., np.zeros((mol.natm, 3))
    key = 'dimethylsulfoxide' if case['solvent'] == 'dmso' else case['solvent']
    data = list(smd.solvent_db[key])
    data[0] = case['soln']
    return draco._cds(mol, key, data)


def solve(mol, case, *, gpu=False, standalone=False, matched=False):
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
    options = dict(width_table='jpcb2005', switch_cutoff=1.e-7) if matched else {}
    if standalone:
        options['executable'] = os.environ['ELECTROLITES_DRACO']
    mf = draco.attach(mf, case['solvent'], case['model'], eps=case['eps'],
                      charges=case['charges'], **options)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-12, 1.e-7, 100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    return mf


def values(mf, gradient=True):
    solvent = mf.with_solvent
    cds = solvent._terms(gradient)
    surface = solvent._host
    data = dict(energy=float(mf.e_tot), cds=float(cds['energy']),
                radii=surface['R_J'].tolist(), points=len(surface['area']),
                dielectric=float(mf.scf_summary['e_solvent']-cds['energy']))
    if gradient:
        g = mf.nuc_grad_method().kernel()
        data['gradient'] = (g.get() if hasattr(g, 'get') else g).tolist()
        data['balance'] = float(abs(np.array(data['gradient']).sum(axis=0)).max())
    return data


def compare(mol, case, data):
    """Actual model first, followed by an additive descriptor substitution."""
    diff = {k: data[k]-case[k] for k in ('points', 'energy', 'dielectric', 'cds')}
    diff['radii'] = float(np.max(abs(np.array(data['radii'])-case['radii'])))
    e2, g2 = cds_control(mol, case)
    diff['controlled_cds'] = float(e2-case['cds'])
    diff['controlled_energy'] = float(diff['energy']+(e2-data['cds']))
    if 'gradient' in data and 'gradient' in case:
        delta = np.array(data['gradient'])-case['gradient']
        diff['gradient'] = float(np.max(abs(delta)))
        if case['model'] == 'smd':
            delta = delta+g2-draco.smd(mol, case['solvent'])['grad_cds']
        diff['controlled_gradient'] = float(np.max(abs(delta)))
    return diff


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--charges', choices=['eeq', 'ceh'], default='eeq')
    cli.add_argument('--select', default='', help='substring of case name')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--standalone', action='store_true')
    cli.add_argument('--controls', action='store_true',
                     help='compare to tighter ORCA SCF, including DMSO with corrected soln')
    cli.add_argument('--matched', action='store_true',
                     help='use JPCB widths and a 1.e-7 switching threshold')
    cli.add_argument('--ceh-gradient', action='store_true', help='also compute CEH derivatives')
    cli.add_argument('--output', type=Path)
    cli.add_argument('--iodine', action='store_true', help='compare CH3I with its iodine ECP')
    opt = cli.parse_args()
    if opt.iodine and (opt.charges != 'eeq' or opt.controls):
        cli.error('--iodine is a separate EEQ control set')
    results = {}
    for key, case in reference(opt.charges, opt.controls, opt.iodine).items():
        if opt.select not in key:
            continue
        mol = molecule(case)
        mf = solve(mol, case, gpu=opt.gpu, matched=opt.matched, standalone=opt.standalone)
        data = values(mf, gradient=opt.charges == 'eeq' or opt.ceh_gradient)
        diff = compare(mol, case, data)
        results[key] = dict(values=data, differences=diff)
        print(key, ' '.join(f'{k}={v:+.4g}' for k, v in diff.items()), flush=True)
    if not results:
        cli.error('no matching case')
    if opt.output:
        opt.output.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
