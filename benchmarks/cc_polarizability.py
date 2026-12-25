"""Static CCSD polarizabilities against ORCA 7 AUTOCI, both definitions.

python -m benchmarks.cc_polarizability                    compare with the stored tensors
python -m benchmarks.cc_polarizability --orca DIR         parse DIR/<case>_ae_<density>/calc.out first
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf

from electrolites import cc_polarizability as cp

DATA = Path(__file__).with_name('data')/'cc_polarizability_orca7.json'
CASES = {
    'heh': dict(atom='He 0 0 0; H 0 0 .9', charge=1, spin=0, basis='aug-cc-pvdz'),
    'h2o': dict(atom='O 0 0 0; H 0 .757 .586; H 0 -.757 .586', charge=0, spin=0,
                basis='aug-cc-pvdz'),
    'nh2': dict(atom='N 0 0 0; H 0 .803 .634; H 0 -.803 .634', charge=0, spin=1,
                basis='cc-pvdz'),
}


def parse(path):
    """(total CCSD energy, tensor, density label) of an AUTOCI response job."""
    out = path.read_text()
    if 'ORCA TERMINATED NORMALLY' not in out or 'Program Version 7.0.0' not in out:
        raise ValueError(f'{path}: not a completed ORCA 7.0.0 job')
    body = out.split('STATIC POLARIZABILITY TENSOR (Dipole/Dipole)')[-1]
    if 'AUTOCI' not in body.split('tensor')[0]:
        raise ValueError(f'{path}: no AUTOCI tensor')
    level = body.split('Level')[1].splitlines()[0].split(':')[1].strip()
    rows = body.split('raw Cartesian tensor (atomic units):')[1].splitlines()[1:4]
    energy = float(out.split('FINAL SINGLE POINT ENERGY')[-1].split()[0])
    return energy, [[float(x) for x in r.split()] for r in rows], level


def record(folder):
    data = {}
    for name in CASES:
        data[name] = {}
        for density in ('unrelaxed', 'relaxed'):
            energy, tensor, level = parse(folder/f'{name}_ae_{density}'/'calc.out')
            if level != density.capitalize()+' density':
                raise ValueError(f'unexpected density level {level}')
            data[name]['energy'] = energy
            data[name][density] = tensor
    DATA.write_text(json.dumps(data, indent=1)+'\n')


def compute(name):
    mol = gto.M(verbose=0, **CASES[name])
    mf = (scf.UHF if mol.spin else scf.RHF)(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    mc = cc.CCSD(mf)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-11, 1e-8, 200
    mc.kernel()
    lr = cp.polarizability(mc, eom=True, tol=1e-8)
    relaxed = cp.relaxed_polarizability(mc)
    return dict(energy=float(mc.e_tot), unrelaxed=lr['alpha'], relaxed=relaxed['alpha'],
                eom=lr['alpha_eom'], field_error=relaxed['field_error'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('cases', nargs='*', default=list(CASES))
    args = parser.parse_args()
    if args.orca:
        record(args.orca)
    data = json.loads(DATA.read_text())
    np.set_printoptions(precision=5, suppress=True)
    for name in args.cases:
        ours, ref = compute(name), data[name]
        print(f'{name}: E(CCSD) {ours["energy"]:.8f}, minus ORCA {ours["energy"]-ref["energy"]:.1e}')
        for key in ('unrelaxed', 'relaxed'):
            diff = abs(ours[key]-np.array(ref[key])).max()
            print(f'  {key:10s} diagonal {np.diag(ours[key])}  ORCA {np.diag(ref[key])}'
                  f'  max difference {diff:.1e}')
        print(f'  EOM        diagonal {np.diag(ours["eom"])}  field error {ours["field_error"]:.1e}',
              flush=True)


if __name__ == '__main__':
    main()
