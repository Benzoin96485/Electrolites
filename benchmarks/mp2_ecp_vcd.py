"""Scalar-ECP RI-MP2 Hessian, polar tensor and VCD property probes in ORCA 7."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf.gto.basis import parse_gaussian

from benchmarks import mp2_ri_vcd_orca as native
from benchmarks import vibrations
from benchmarks.mp2_magnetizability_orca import generate
from benchmarks.mp2_ri_vcd import ri
from benchmarks.vcd_ecp import TEOH
from electrolites import mp2_vcd

DATA = Path(__file__).with_name('data')/'mp2_ecp_vcd_orca7.json'


def inputs():
    for name, deck in native.inputs():
        if name.startswith('exact-'):
            text = deck.replace('STO-3G', 'def2-SVP').replace('FrozenCore', 'NoFrozenCore')
            text = text.replace(' Bohrs', '').replace('*xyz', '* xyz')
            yield 'teoh-'+name.split('-')[1], text.replace(native.conventional.PEROXIDE, TEOH)


def collect(root):
    data = native.extract(root, decks=inputs)
    for name, row in data.items():
        if name.startswith('teoh-num'):
            log = (root/name/'calc.out').read_text()
            if 'replacing 28 core electrons' not in log:
                raise ValueError(f'missing ECP in {name}')
            row['energy'] = float(log.rsplit('FINAL SINGLE POINT ENERGY', 1)[1].split()[0])
    return data


def compare(data, aux, gpu=False):
    for name, deck in inputs():
        if data[name]['input'] != deck:
            raise ValueError(f'inconsistent input for {name}')
    row = data['teoh-num1']
    mol, _, mass = vibrations.inputs(row)
    mol.ecp = {'Te': 'def2-svp'}
    mol.build()
    if mol.atom_nelec_core(1) != 28:
        raise ValueError('expected a Te def2-ECP')
    basis = {s: parse_gaussian.load(aux, s) for s in set(row['atoms'])}
    mf = ri.solve(mol, method='exact')
    result = mp2_vcd.kernel(mf.to_gpu() if gpu else mf, gauge='london', ecp_path='center',
                            auxbasis=basis, mass=mass)
    lines = result['length']
    h = result['hessian'].transpose(0, 2, 1, 3).reshape(12, 12)
    apt = result['apt'].reshape(12, 3)
    out = dict(energy=float(mf.e_tot+result['e_corr']-row['energy']),
               response=result['response_residual'],
               asymmetry=result['hessian_asymmetry'],
               frequency=lines['all_frequencies'].tolist(),
               prediction=result['expectation']['rotatory_strength'].tolist())
    diffs = []
    for step in (2, 1):
        key = f'teoh-num{step}'
        rec = data[key]
        if rec['mass'] != row['mass'] or rec['bohr'] != row['bohr']:
            raise ValueError(f'inconsistent frame in {key}')
        freq = np.asarray(rec['frequency'])[6:]
        if not np.array_equal(lines['mode_index'], np.flatnonzero(freq > 0)):
            raise ValueError(f'different vibrational modes in {key}')
        dh = h[np.triu_indices(12)]-np.concatenate(rec['hessian_upper'])
        da = apt-rec['apt']
        diffs.append((dh, da))
        out[key] = dict(hessian=ri.maximum(dh), apt=ri.maximum(da),
                        frequency=ri.maximum(lines['all_frequencies']-freq),
                        ir=ri.maximum(lines['ir_intensity']-np.asarray(rec['ir'])[6:][freq > 0]))
    out['extrapolated'] = {k: ri.maximum((4*b-a)/3) for k, a, b in
                           zip(('hessian', 'apt'), *diffs, strict=True)}
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--collect', type=Path)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--aux', type=Path, help='complete def2-svp-ri.gbs file from Psi4')
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    if args.run:
        if not args.orca or args.collect:
            p.error('use --run with --orca and without --collect')
        generate(args.run, args.orca, args.jobs, cases=inputs)
    if args.run or args.collect:
        records = collect(args.run or args.collect)
        args.data.write_text(json.dumps(records, indent=2, allow_nan=False)+'\n')
    else:
        if not args.aux:
            p.error('use --aux to give the path to the complete def2-svp-ri.gbs')
        print(json.dumps(compare(json.loads(args.data.read_text()), args.aux, args.gpu),
                         indent=2, allow_nan=False))
