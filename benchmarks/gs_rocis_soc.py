"""Compare spin-orbit ROCIS on reference CSFs with stored ORCA 7.0.0 GS-ROCIS levels.

    python -m benchmarks.gs_rocis_soc [name ...]
    python -m benchmarks.gs_rocis_soc --read DIR > benchmarks/data/gs_rocis_soc_orca7.json

DIR holds one directory per run with calc.inp, calc.out and calc.json (orca_2json with
MO coefficients). The comparison uses the ORCA orbitals and needs neither ORCA nor SCF.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import scf

from electrolites import gs_rocis, rocis_soc
from electrolites._rocis_matrix import links

from .cas_xray import molecule, orbitals
from .rocis_soc_orca import _extract

DATA = Path(__file__).with_name('data') / 'gs_rocis_soc_orca7.json'


def collect(root):
    """Runs with equal orbitals share one entry."""
    runs, orbs = {}, {}
    for path in sorted(root.glob('*/calc.inp')):
        row = _extract(path.parent)
        deck = row['input']
        basis = deck.split()[2]
        c = orbitals(molecule(deck, basis), json.loads((path.parent/'calc.json').read_text()))
        name = next((k for k, v in orbs.items() if v.shape == c.shape and abs(v-c).max() < 1.e-7),
                    path.parent.name)
        orbs.setdefault(name, c)
        runs[path.parent.name] = dict(row, orbitals=name)
    return dict(program='ORCA 7.0.0', runs=runs,
                orbitals={k: np.round(v, 12).tolist() for k, v in orbs.items()})


def _settings(deck):
    """CSF, window, SOMF method and the classes of each spin."""
    found = re.search(r'ROHF_Ref \{ (.*) \}', deck)
    csf = (''.join('+' if x == '1' else '-' for x in found[1].split()) if found
           else '+'*int(re.search(r'ROHF_NEl\[1\] (\d+)', deck)[1]))
    window = tuple(map(int, re.search(r'OrbWin = ([\d,]+)', deck)[1].split(',')))
    off = re.findall(r'(Do_\w+) false', deck)
    classes = {change: [k for k in (*gs_rocis.CLASSES, 'ss') if tag+k not in off]
               for change, tag in ((0, 'Do_'), (1, 'Do_HM_'), (-1, 'Do_LM_'))}
    return csf, window, '1e' if 'SOCFlags 1,0,0,0' in deck else 'exact', classes


def _sector(m, keep, count):
    """Lowest roots in the kept CSFs, as in rocis_soc._roots."""
    w, x = np.linalg.eigh(m['hamiltonian'][np.ix_(keep, keep)])
    n = len(m['active'])
    occupation = [2 if x == '2' else 0 if x == '0' else 1 for x in m['couplings'][0]]
    changed, weights, singles = links(m['determinants'], occupation)[:3]
    return dict(energy=w[:count], coeff=m['transform'][:, keep] @ x[:, :count],
                determinants=m['determinants'], spin=(m['multiplicity']-1)/2,
                links=(changed % n, weights, singles))


def compare(name, data):
    """Level errors for three choices of the spin-free energies."""
    x = data['runs'][name]
    deck = x['input']
    csf, window, method, classes = _settings(deck)
    mf = scf.ROHF(molecule(deck, deck.split()[2]))
    c = np.array(data['orbitals'][x['orbitals']])
    w, u = np.linalg.eigh(c.T @ mf.get_ovlp() @ c)
    c = c @ (u/np.sqrt(w)) @ u.T
    mult = csf.count('+')-csf.count('-')+1
    sectors, target = {}, []
    for change in (0, 1, -1):
        roots = [e for k, e in x['roots'] if k == mult+2*change]
        if roots:
            kinds = [k for k in gs_rocis.CLASSES if k in classes[change]]
            m = gs_rocis.matrices(mf, (csf, c), spin_change=change, orbwin=window, classes=kinds,
                                  max_memory=32000)
            keep = np.array([k for k, label in enumerate(m['labels'])
                             if label[0] != 'ss' or 'ss' in classes[change]])
            sectors[change] = _sector(m, keep, len(roots))
            target.append(roots)
    shift = m['reference_energy']-m['high_spin_energy']
    nc = (mf.mol.nelectron-len(csf))//2
    dm = 2*c[:, :nc] @ c[:, :nc].T+c[:, nc:nc+len(csf)] @ c[:, nc:nc+len(csf)].T
    z, r = rocis_soc._integrals(mf, dm, c[:, m['active']], np.zeros(3), method, 'cpu', None, True)
    free = [sec['energy'].copy() for sec in sectors.values()]
    e0 = free[0][0]
    levels = np.array(x['levels'])
    row = dict(name=name, csf=csf, method=method, roots=[len(e) for e in free], shift=shift,
               spin_free=max(float(abs(e-e0+shift*(k > 0)-t).max())
                             for k, (e, t) in enumerate(zip(free, target))))
    found = {}
    for kind in ('ours', 'shifted', 'orca'):
        for k, (sec, e, t) in enumerate(zip(sectors.values(), free, target)):
            sec['energy'] = dict(ours=e, shifted=e+shift*(k > 0), orca=e0+np.array(t))[kind]
        found[kind] = rocis_soc._mix(sectors, z, r)
        gaps = found[kind]['energies']-found[kind]['energies'][0]
        row[kind] = float(abs(gaps-levels).max())
    last = found['orca']
    row['soc_effect'] = float(abs(last['energies']-last['energies'][0]
                                  - np.sort(last['spin_free'])+min(last['spin_free'])).max())
    # Equal averages over the initial levels differ from the thermal weights of ORCA.
    initial = len(levels)-len(x['strengths'])
    if initial < len(levels):
        rocis_soc._sticks(last, initial, 10.)
        f = last['f_length'].reshape(initial, -1).sum(axis=0)
        groups = np.r_[0, 1+np.flatnonzero(np.diff(levels[initial:]) > 1.e-6)]
        row.update(strength=float(abs(np.add.reduceat(f-x['strengths'], groups)).max()),
                   largest_strength=float(np.add.reduceat(f, groups).max()))
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--read', type=Path)
    args = parser.parse_args()
    if args.read:
        print(json.dumps(collect(args.read)))
    else:
        stored = json.loads(DATA.read_text())
        for name in args.names or stored['runs']:
            print(json.dumps(compare(name, stored)), flush=True)
