"""Reproduce the ORCA 7 HF stockholder and HF/CASSCF local-spin controls."""
import argparse
import json
import re
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto, mcscf, scf

from electrolites import local_spin, stockholder

DATA = json.loads(Path(__file__).with_name('data').joinpath('population_orca7.json').read_text())
CASES = DATA['cases']


def system(name):
    deck = CASES[name]['input']
    header, *rows = deck.split('* xyz ')[1].splitlines()
    charge, mult = map(int, header.split())
    labels = [int(re.search(r'\((\d+)\)', row)[1]) for row in rows[:-1]]
    groups = [[i for i, atom in enumerate(labels) if atom == f] for f in sorted(set(labels))]
    atoms = re.sub(r'\(\d+\)', '', ';'.join(rows[:-1]))
    mol = gto.M(atom=atoms, basis=deck.split()[2], charge=charge, spin=mult-1, verbose=0)
    return mol, groups


def reference(name, gpu=False):
    mol, groups = system(name)
    return converge(mol, gpu), groups


def converge(mol, gpu=False):
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    if gpu:
        mf = mf.to_gpu()
    mf.set(conv_tol=1e-12, conv_tol_grad=3e-7, max_cycle=200, direct_scf=False)
    mf.kernel()
    if not mf.converged:
        mf.level_shift = .25
        mf.kernel(dm0=mf.make_rdm1())
        mf.level_shift = 0
        mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f'SCF failed for {mol.atom}')
    return mf


def errors(values, ref):
    out = {}
    for key, expected in ref.items():
        a = values[key]
        if key in ('quadrupole', 'octupole'):
            indices = [('xyz'.index(letter) for letter in label) for label in DATA[key].split()]
            a = np.column_stack([a[(slice(None), *idx)] for idx in indices])
        if np.shape(a) != np.shape(expected):
            raise ValueError(f'unexpected {key} shape')
        out[key] = float(np.max(abs(a - np.array(expected))))
    return out


def run(name, gpu=False, level=3, repeats=1):
    ref = CASES[name]
    cas = '%casscf' in ref['input']
    start = perf_counter()
    # CAS references use the same PySCF orbitals on both backends. Only the
    # local spin contractions are dispatched to the requested device here.
    mf, groups = reference(name, gpu and not cas)
    if cas:
        mc = mcscf.CASSCF(mf, 2, 2).run(conv_tol=1e-11)
        if not mc.converged:
            raise RuntimeError(f'CASSCF failed for {name}')
    energy = float(mc.e_tot if cas else mf.e_tot)
    init = perf_counter()-start
    for rep in range(repeats):
        stats = dict(name=name, gpu=gpu, rep=rep, nao=mf.mol.nao, scf_cas_s=init,
                     energy_error=energy-ref['energy'])
        if 'mbis' in ref:
            start = perf_counter()
            result = stockholder.analyze(mf, level=level)
            stats['stockholder_s'] = perf_counter()-start
            for k in ('mbis', 'hirshfeld'):
                stats[k] = errors(result[k], ref[k])
            stats['proatoms'] = result['hirshfeld']['proatoms']
            m = result['mbis']
            stats.update({k: m[k] for k in ('ngrid', 'iterations', 'electron_error', 'spin_error')})
            assert m['backend'] == ('gpu' if gpu else 'cpu')
        if 'local_spin' in ref:
            start = perf_counter()
            if cas:
                spin = local_spin.from_cas(mc, groups, backend='gpu' if gpu else 'cpu')
            else:
                spin = local_spin.local_spin(mf, groups)
            stats['local_spin_s'] = perf_counter()-start
            stats['local_spin'] = errors(spin, ref['local_spin'])
            assert spin['backend'] == ('gpu' if gpu else 'cpu')
        if gpu:
            import cupy as cp
            stats['device_pool_MiB'] = cp.get_default_memory_pool().total_bytes() / 2**20
        stats['peak_rss_MiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print('RESULT', json.dumps(stats, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or set(args.cases) - CASES.keys():
        parser.error('use positive repeats and cases from ' + ', '.join(CASES))
    for name in args.cases or CASES:
        run(name, args.gpu, args.level, args.repeats)
