"""Compare core PNO-ROCIS ranks, populations, excitation gaps and strengths."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from multiprocessing import get_context
import re

import numpy as np
from pyscf import dft, gto, scf

from electrolites import rocis
from .rocis_dft_orca import soc
from .rocis_pno_orca import DATA


def reference(deck):
    charge, mult, atom = deck.split('* xyz ')[1].split('*')[0].split(maxsplit=2)
    label = deck.split()[1]
    basis = deck.split(' NoRI')[0].split()[-1]
    return atom, int(charge), int(mult)-1, basis, label


@lru_cache(maxsize=4)
def solve(key):
    atom, charge, spin, basis, label = key
    mol = gto.M(atom=atom, charge=charge, spin=spin, basis=basis, verbose=0)
    if label == 'ROHF':
        mf = scf.ROHF(mol)
    else:
        mf = dft.ROKS(mol, xc='B3LYP5' if label == 'B3LYP' else label)
        mf.grids.level = 4
    return mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)


def options(row):
    deck = row['input']
    win = tuple(int(i) if i != '999' else -1
                for i in re.search(r'OrbWin = (.+)', deck)[1].split(','))
    opts = dict(orbwin=win, dftcis='default' if ' ROKS ' in deck else None)
    if 'cutoff' in row:
        match = re.search(r'XASElems +(.+)', deck)
        if not match:
            raise ValueError('unspecified absorber')
        atoms = tuple(map(int, match[1].split(',')))
        opts['pno'] = rocis.CorePNO(atoms=atoms, cutoff=row['cutoff'])
    return opts


def compare(mf, row, *, core=None, stationarity_tol=1.e-6):
    deck = row['input']
    if 'DoGenROCIS true' in deck:
        return dict(excluded='general-spin driver')
    if 'DoRI true' in deck:
        return dict(excluded='RI control')
    if not mf.converged:
        return dict(excluded='unconverged SCF')
    delta = mf.e_tot-row['scf']
    if abs(delta) > 5.e-4:
        return dict(excluded='different SCF state', scf=delta)
    if 'cutoff' in row and 'XASElems' not in deck:
        return dict(excluded='unspecified absorber')
    opts = options(row)
    if 'pno' in opts:
        if any(i >= mf.mol.natm or mf.mol.atom_charge(i) < 3 for i in opts['pno'].atoms):
            return dict(excluded='invalid or coreless absorber')
        if opts['orbwin'][-1] != -1:
            return dict(excluded='different finite-window conventions')
        if core is not None:
            opts['pno'] = rocis.CorePNO(core=core, cutoff=row['cutoff'])
    mult = mf.mol.spin+1
    free = np.array([e for m, e in row['roots'] if m == mult])
    high = np.array([e for m, e in row['roots'] if m == mult+2])
    n, hi = len(free)-1, len(high)
    opts['stationarity_tol'] = stationarity_tol
    result = rocis.analyze(mf, n, higher=hi, **opts)
    report = dict(scf=delta, dimension=result['dimension'], weight=result['reference_weight'],
                  gradient=result['orbital_residual'], roots=n, first=result['energy'][0],
                  energy=max(abs(result['energy']-(free[1:]-free[0]))),
                  workspace_mb=result['workspace_mb'])
    split = (np.diff(free[1:]) > 1.e-6) | (np.diff(result['energy']) > 1.e-6)
    diff = result['f_length']-row['f_length']
    report.update(intensity=max(abs(np.add.reduceat(diff, np.r_[0, 1+np.flatnonzero(split)]))),
                  total=abs(diff.sum()))
    if hi:
        report.update(nupper=hi, higher=max(abs(result['higher']['energy']-(high-free[0]))))
    if 'pno' in opts:
        info = result['pno']
        count = info['retained']
        if len(info['virtual']) != row['before']:
            raise ValueError('different virtual dimension')
        target = np.array(row['occupations'])
        error = info['occupations'][:len(target)]-target
        report.update(core=info['core'], retained=count, discarded=info['discarded_weight'],
                      population=max(abs(error)), relative=max(abs(error/target)))
        report.update(boundary=info['occupations'][len(target)-1],
                      last_printed=target[-1])
    if 'levels' in row:
        report.update(soc(mf, row, n, hi, opts))
    return report


def batch(items):
    key, rows = items
    mf = solve(key)
    out = {}
    for name, row in rows.items():
        try:
            out[name] = compare(mf, row)
        except (ValueError, RuntimeError, MemoryError) as exc:
            if name.startswith('survey/n2-') and str(exc).startswith('ambiguous PNO core'):
                out[name] = dict(excluded='ambiguous absorber')
            else:
                out[name] = dict(error=str(exc))
    return out


def audit(data, workers):
    groups = defaultdict(dict)
    for name, row in data.items():
        groups[reference(row['input'])][name] = row
    with get_context('spawn').Pool(workers) as pool:
        return {k: v for r in pool.map(batch, groups.items(), chunksize=1) for k, v in r.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(DATA.read_text()), args.workers), indent=2))
