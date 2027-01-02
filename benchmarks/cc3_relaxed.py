"""Relaxed CC3 and CCSD polarizabilities: ORCA controls, fixed orbitals, timings.

    python -m benchmarks.cc3_relaxed --orca [--gpu]
    python -m benchmarks.cc3_relaxed --time water --basis aug-cc-pvtz [--frozen 1] [--gpu]
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto

from benchmarks.cc3_response import reference
from electrolites.cc3_relaxed import polarizability
from electrolites.cc3_response import CC3

DATA = Path(__file__).with_name('data') / 'cc3_relaxed.json'


def molecule(name, basis):
    m = json.loads(DATA.read_text())['molecules'][name]
    return gto.M(atom=m['geometry'], spin=m['spin'], basis=basis, verbose=0, max_memory=60000)


def orca(device):
    data = json.loads(DATA.read_text())
    for row in data['orca']:
        mf = reference(molecule(row['molecule'], data['basis']), diis_space=12)
        r = polarizability(mf, row['method'], tol=1e-9, device=device)
        a = np.array(row['alpha'])
        print(row['molecule'], row['method'], f'E {r["e_tot"]:.9f} (ORCA {row["energy"]:.9f})')
        print(np.array2string(r['alpha'], precision=7, suppress_small=True))
        print('  deviation from ORCA: alpha', abs(r['alpha']-a).max(),
              'dipole', abs(r['dipole']-np.array(row['dipole'])).max(),
              'SCF alpha', abs(r['scf_alpha']-np.array(row['scf_alpha'])).max(), flush=True)


def timing(name, basis, frozen, device):
    mf = reference(molecule(name, basis))
    for m in ('ccsd', 'cc3'):
        t0 = perf_counter()
        cc = CC3(mf, m, frozen=frozen, device=device)
        t1 = perf_counter()
        r = polarizability(cc, m)
        t2 = perf_counter()
        fixed = cc.polarizability()['alpha']
        print(f'{name} {basis} {m} o {cc.eq.no} v {cc.eq.nv} spin orbitals: '
              f'ground {t1-t0:.1f} s, relaxed {t2-t1:.1f} s, fixed {perf_counter()-t2:.1f} s')
        print('  relaxed', r['alpha'].diagonal(), r['isotropic'])
        print('  fixed  ', fixed.diagonal(), fixed.trace()/3)
        print('  SCF    ', r['scf_alpha'].diagonal(), r['scf_alpha'].trace()/3)
        print('  dipole relaxed, fixed', r['dipole'], cc.dipole, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orca', action='store_true')
    p.add_argument('--time')
    p.add_argument('--basis', default='aug-cc-pvdz')
    p.add_argument('--frozen', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    a = p.parse_args()
    dev = 'gpu' if a.gpu else 'cpu'
    if a.orca:
        orca(dev)
    if a.time:
        timing(a.time, a.basis, a.frozen, dev)
