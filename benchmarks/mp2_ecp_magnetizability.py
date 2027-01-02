"""Valence London RI-MP2 curvature and native scalar-ECP SCF property controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf.gto.basis import parse_gaussian

from benchmarks import magnetizability_ecp as scf
from benchmarks import mp2_magnetizability_orca as native
from benchmarks.mp2_ri_vcd import ri
from electrolites import mp2_magnetizability as mag

DATA = Path(__file__).with_name('data')/'mp2_ecp_magnetizability_orca7.json'
CASES = ('rbh', 'hi', 'teh2')


def inputs():
    template = dict(native.inputs())['riall-london']
    for name in CASES:
        _, atoms, pos = scf.spec(name)
        geom = '\n'.join(f'{s} {x:.8f} {y:.8f} {z:.8f}' for s, (x, y, z) in zip(atoms, pos))
        yield name+'-london', template.replace(native.WATER, geom)


def collect(root):
    data = native.extract(root, cases=inputs)
    for key, row in data.items():
        text = (root/key/'calc.out').read_text()
        if ('replacing 28 core electrons' not in text or 'GIAO ECP integrals' not in text
                or row['method'] != 'SCF'):
            raise ValueError(f'unexpected ECP response at {key}')
    return data


def compare(name, data, aux, *, gpu=False):
    row = data[name+'-london']
    if row['input'] != dict(inputs())[name+'-london'] or row['method'] != 'SCF':
        raise ValueError(f'inconsistent input or property method at {name}')
    ref = json.loads(scf.DATA.read_text())['cases'][name]
    _, atoms, geom = scf.spec(name)
    basis = {s: parse_gaussian.load(aux, s) for s in set(atoms)}
    mf = scf.run(name)
    if mf.mol.atom_nelec_core(0) != 28 or abs(mf.mol.atom_coords()-geom).max() > 1.e-11:
        raise ValueError('expected a def2-ECP with a 28-electron core')
    if gpu:
        mf = mf.to_gpu()
    out = dict(native_scf=ri.maximum(np.asarray(ref['magnetizability'])-row['tensor']))
    for path in ('center', 'straight'):
        r = mag.kernel(mf, gauge='london', ecp_path=path, auxbasis=basis)
        out[path] = dict(energy=float(mf.e_tot+r['e_corr']-row['energy']),
                         scf=ri.maximum(r['scf']-row['tensor']),
                         corr=float(np.trace(r['corr'])/3), total=r['isotropic'],
                         residual=r['response_residual'])
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--collect', type=Path)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--aux', type=Path, help='path to Psi4 def2-svp-ri.gbs including heavy elements')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    args = p.parse_args()
    if args.run:
        if not args.orca or args.collect:
            p.error('use --run with --orca and without --collect')
        native.generate(args.run, args.orca, args.jobs, cases=inputs)
    if args.run or args.collect:
        records = collect(args.run or args.collect)
        args.data.write_text(json.dumps(records, indent=2, allow_nan=False)+'\n')
    else:
        if not args.aux:
            p.error('use --aux to give the path to the complete def2-svp-ri.gbs')
        data = json.loads(args.data.read_text())
        for name in args.cases:
            print(name, json.dumps(compare(name, data, args.aux, gpu=args.gpu), allow_nan=False), flush=True)
