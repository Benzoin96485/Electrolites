"""Circular dichroism in a field from spin-orbit ROCIS states against ORCA 7.0.0 tables.

    python -m benchmarks.rocis_mcd [--spin-only] [name ...]
    python -m benchmarks.rocis_mcd --read DIR > benchmarks/data/rocis_mcd_orca7.json

DIR holds one directory per run with calc.inp, calc.out and calc.json (orca_2json with
MO coefficients). The comparison uses the ORCA orbitals and needs neither ORCA nor SCF.
--spin-only drops the orbital Zeeman term, as the high-spin driver of ORCA does.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import scf
from pyscf.data import nist

from electrolites import gs_rocis, gs_rocis_soc, mcd, rocis_soc

from .cas_xray import molecule, orbitals
from .gs_rocis_soc import _settings

DATA = Path(__file__).with_name('data') / 'rocis_mcd_orca7.json'
GAUGES = dict(length='electric dipole moments', velocity='velocity dipole moments',
              semiclassical='full Semi-classical formulation')
TITLE = re.compile(r'MCD Transitions via (?:transition )?(.*?) *\n +B = +([\d.]+) Gauss +T = +([\d.]+) K')
LINE = re.compile(r'^ +(\d+) -> +(\d+) +([-\d.]+) +([-\d.]+) +[-\d.]+ *$', re.M)
GRID = np.linspace(-3., 3., 601)
WIDTH = .2


def _tables(text):
    """Orientation averages (Delta f, f) of every pair, for each field and gauge."""
    heads = list(TITLE.finditer(text))
    fields = []
    for k, head in enumerate(heads):
        stop = heads[k+1].start() if k+1 < len(heads) else len(text)
        rows = LINE.findall(text[head.end():stop])
        gauge = next(g for g, name in GAUGES.items() if name == head[1])
        key = [float(head[2])*1e-4, float(head[3])]
        if gauge == 'length':
            fields.append(dict(field=key[0], temperature=key[1],
                               initial=1+max(int(r[0]) for r in rows)))
        if [fields[-1]['field'], fields[-1]['temperature']] != key:
            raise ValueError('unexpected order of MCD tables')
        # Most entries are zero. Keep pair numbers with the others.
        fields[-1][gauge] = [[i, float(a), float(b)] for i, (_, _, a, b) in enumerate(rows)
                             if float(a) or float(b)]
        fields[-1]['pairs'] = len(rows)
    return fields


def collect(root):
    """Runs with equal orbitals share one entry."""
    runs, orbs = {}, {}
    for path in sorted(root.glob('*/calc.inp')):
        deck, text = path.read_text(), (path.parent/'calc.out').read_text()
        if 'ORCA TERMINATED NORMALLY' not in text:
            continue
        if not re.search(r'Program Version +7\.0\.0 ', text):
            raise ValueError('expected ORCA 7.0.0')
        c = orbitals(molecule(deck, deck.split()[2]), json.loads((path.parent/'calc.json').read_text()))
        name = next((k for k, v in orbs.items() if v.shape == c.shape and abs(v-c).max() < 1.e-7),
                    path.parent.name)
        orbs.setdefault(name, c)
        roots = re.findall(r'^ +\d+ +(\d+) +([-\d]+\.\d{8}) +[-\d.]+ +[-\d.]+ *$',
                           text.split('Excitation energies (after SOC)')[0], re.M)
        table = text.split('Excitation energies (after SOC)')[1]
        levels = re.findall(r'^ +\d+ +([-\d.]+\.\d{8}) +[-\d.]+ +[-\d.]+ *$', table, re.M)
        row = runs[path.parent.name] = dict(input=deck, orbitals=name, fields=_tables(text),
                                      roots=[[int(m), float(e)] for m, e in roots],
                                      levels=[float(e) for e in levels])
        if molecule(deck, deck.split()[2]).natm == 1:
            # Lines (cm^-1, Delta f, f) of the lowest level for the first orientation.
            text = (path.parent/'calc.rocis-el.dipole-length.3.mcd').read_text()
            row['lines'] = [[float(v) for v in t.split()] for t in text.splitlines()[:3]]
    return dict(program='ORCA 7.0.0', runs=runs,
                orbitals={k: np.round(v, 12).tolist() for k, v in orbs.items()})


def states(name, data, driver=None):
    """Our mixed states from the ORCA orbitals. Shift S+1 and S-1 roots as ORCA does."""
    x = data['runs'][name]
    deck = x['input']
    csf, window, method, classes = _settings(deck)
    mf = scf.ROHF(molecule(deck, deck.split()[2]))
    c = np.array(data['orbitals'][x['orbitals']])
    w, u = np.linalg.eigh(c.T @ mf.get_ovlp() @ c)
    c = c @ (u/np.sqrt(w)) @ u.T
    n, ne = c.shape[1], mf.mol.nelectron
    nc = (ne-len(csf))//2
    mf.mo_coeff, mf.mo_occ = c, np.array([2]*nc+[1]*len(csf)+[0]*(n-nc-len(csf)))
    mf.converged, mf.max_memory = True, 32000
    mf.mo_energy = np.zeros(n)
    mf.e_tot = mf.energy_tot(mf.make_rdm1())
    mult = csf.count('+')-csf.count('-')+1
    count = [sum(m == mult+2*k for m, _ in x['roots']) for k in (0, 1, -1)]
    window = None if window == (0, 999, 0, 999) else tuple(min(k, n-1) for k in window)
    kw = dict(higher=count[1], lower=count[2], orbwin=window, method=method, magnetic=True,
              stationarity_tol=1.e-5, temperature=10.)
    driver = driver or ('gs' if 'DoGenROCIS true' in deck else 'hs')
    if driver == 'hs':
        return rocis_soc.analyze(mf, count[0]-1, **kw)
    kinds = [k for k in gs_rocis.CLASSES if k in classes[0]]
    first = gs_rocis_soc.analyze(mf, (csf, c), count[0]-1, classes=kinds, **kw)
    shift = first['reference_energy']-first['high_spin_energy']
    if abs(shift) < 1.e-9:
        return first
    shifts = tuple(shift*bool(k) for k in count[1:])
    return gs_rocis_soc.analyze(mf, (csf, c), count[0]-1, classes=kinds, shifts=shifts, **kw)


def compare(name, data, origin='mass', driver=None, spin_only=False, fields=slice(None)):
    """Largest differences, per field and gauge, of pairs and of broadened curves.

    curve_df and curve_f are relative to the largest reference value on the grid.
    """
    x = data['runs'][name]
    r = states(name, data, driver)
    model = mcd.from_rocis(r, origin=origin)
    if spin_only:
        u = r['magnetic'].vectors
        model.zeeman = nist.G_ELECTRON*u.conj().T @ r['magnetic'].spin @ u
    levels = np.array(x['levels'])
    initial = len(r['populations'])
    out = dict(name=name, levels=float(abs(r['energies']-r['energies'][0]-levels).max()), fields=[])
    for row in x['fields'][fields]:
        ours = mcd.analyze(model, row['field'], temperature=row['temperature'],
                           ninitial=row['initial'], semiclassical=True)
        i, j = ours['initial'], ours['final']
        if len(i) != row['pairs']:
            raise ValueError('different numbers of pairs')
        # Pairs inside the initial multiplet have tiny gaps and are not compared.
        optical = j >= initial
        entry = dict(field=row['field'], temperature=row['temperature'])
        center = (levels[j]-levels[i])*nist.HARTREE2EV
        points = np.unique(np.round((center[optical][:, None]+GRID[::20]).ravel(), 2))
        z = (points[:, None]-center[optical])*np.sqrt(8*np.log(2.))/WIDTH
        shape = np.exp(-.5*z*z)
        for gauge in GAUGES:
            ref = np.zeros((2, len(i)))
            for k, *values in row[gauge]:
                ref[:, k] = values
            got = np.array([ours['weights'] @ ours[key+gauge] for key in ('df_', 'f_')])
            a, b = got[:, optical], ref[:, optical]
            ca, cb = a @ shape.T, b @ shape.T
            entry[gauge] = dict(
                df=float(abs(a[0]-b[0]).max()), f=float(abs(a[1]-b[1]).max()),
                max_df=float(abs(b[0]).max()), max_f=float(abs(b[1]).max()),
                curve_df=float(abs(ca[0]-cb[0]).max()/max(abs(cb[0]).max(), 1.e-12)),
                curve_f=float(abs(ca[1]-cb[1]).max()/abs(cb[1]).max()))
        out['fields'].append(entry)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--read', type=Path)
    parser.add_argument('--origin', default='mass', choices=('mass', 'charge'))
    parser.add_argument('--spin-only', action='store_true')
    args = parser.parse_args()
    if args.read:
        print(json.dumps(collect(args.read)))
    else:
        stored = json.loads(DATA.read_text())
        for name in args.names or stored['runs']:
            print(json.dumps(compare(name, stored, args.origin, spin_only=args.spin_only)), flush=True)
