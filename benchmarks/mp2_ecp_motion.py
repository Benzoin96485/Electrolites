"""Native relaxed valence MP2 density responses on moving planes."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.gto.basis import parse_gaussian

from benchmarks import magnetizability_ecp as systems
from benchmarks import mp2_density_motion_orca as motion
from benchmarks import mp2_spatial_raman_orca as raman
from benchmarks.mp2_ri_motion_orca import solve

DATA = Path(__file__).with_name('data')/'mp2_ecp_motion_orca7.json'
SPACING = {'rbh': dict(field=.000375, motion=.0005),
           'hi': dict(field=.001, motion=.0005)}
STUDIES = {'motion': motion, 'raman': raman}


def reference(key):
    charge, atoms, pos = systems.spec(key)
    m = gto.M(atom=list(zip(atoms, pos)), charge=charge, basis='def2-SVP',
              ecp={atoms[0]: 'def2-svp'}, verbose=0, unit='Bohr')
    if m.atom_nelec_core(0) != 28:
        raise ValueError(f'missing def2-ECP for {key}')
    v = np.random.default_rng(773).normal(size=(m.natm, 3))
    return m, 0, v/np.linalg.norm(v)


def geometry(key, kind, k):
    params = dict(make_system=reference, spacing=SPACING[key])
    if kind.startswith('m') and kind.endswith('f'):
        m, deck = motion.geometry(key, 'motion', int(kind[1:-1]), field=k, **params)
    else:
        m, deck = motion.geometry(key, kind, k, **params)
    if key == 'rbh':
        deck = deck.replace('MP2 NoRI', 'RI-MP2 def2-SVP/C NoRI')
    return m, deck


def records(root, cases, exe=None, workers=1):
    data = {}
    for key in cases:
        data[key] = {}
        for tag, study in STUDIES.items():
            opts = dict(stencil=study.steps, make_input=geometry)
            if exe:
                motion.generate(root, exe.resolve(), workers, cases=(key,), **opts)
            rows = motion.extract(root, key, make_system=reference, **opts)
            for kind, k in study.steps():
                text = (root/f'{key}-{kind}-{k}'/'calc.out').read_text()
                if 'replacing 28 core electrons' not in text:
                    raise ValueError(f'missing ECP in native {key}-{kind}-{k}')
            data[key][tag] = rows
            print('checked', key, tag, len(rows), flush=True)
    return data


def compare(key, data, aux, *, gpu=False, corr=False):
    basis = None
    if key == 'rbh':
        if aux is None:
            raise ValueError('provide the full def2-svp-ri.gbs file for RbH')
        basis = {s: parse_gaussian.load(aux, s) for s in ('Rb', 'H')}
    solver = partial(solve, method='exact')
    return {tag: study.compare(key, data[key][tag], gpu, corr, make_input=geometry, solver=solver,
                               auxbasis=basis, make_system=reference, spacing=SPACING[key])
            for tag, study in STUDIES.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--aux', type=Path, help='complete def2-svp-ri.gbs')
    parser.add_argument('--cases', nargs='+', choices=SPACING, default=list(SPACING))
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--correlation-only', action='store_true')
    args = parser.parse_args()
    if args.run and (not args.orca or args.collect):
        parser.error('use --run with --orca and without --collect')
    if args.run or args.collect:
        data = records(args.run or args.collect, args.cases, args.orca if args.run else None,
                       args.jobs)
        args.data.write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')
    else:
        data = json.loads(args.data.read_text())
        for name in args.cases:
            out = compare(name, data, args.aux, gpu=args.gpu, corr=args.correlation_only)
            print(name, json.dumps(out, allow_nan=False), flush=True)
