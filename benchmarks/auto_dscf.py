"""Compare automatic Delta-SCF spectra with AutoDeltaSCF of ORCA 7.0.0.

The stored numbers come from Compound jobs after the manual's example scripts
(def2-SVP, VeryTightSCF, dipole origin at the center of nuclear charge, NORI
and DEFGRID3 for PBE0). The replay repeats all SCF calculations with PySCF and
needs no ORCA files:

    python -m benchmarks.auto_dscf [case ...]

--extract DIR writes the reference from ORCA outputs DIR/<case>/calc.out.
"""
import argparse
import json
from pathlib import Path
import re
import warnings

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data.nist import HARTREE2EV

from electrolites import auto_dscf

DATA = Path(__file__).with_name('data')/'auto_dscf_orca7.json'
# name: scheme, functional, spin
CASES = {'water_hf': ('purified', None, 0), 'nh3_hf': ('purified', None, 0),
         'h2co_hf': ('purified', None, 0), 'co_hf': ('purified', None, 0),
         'water_rohf': ('csf', None, 0), 'h2co_rohf': ('csf', None, 0),
         'water_pbe0': ('purified', 'pbe0', 0), 'water_libxc': ('purified', 'pbe0', 0),
         'h2co_libxc': ('purified', 'pbe0', 0), 'water_mixed': ('mixed', None, 0),
         'nh2_hf': ('mixed', None, 1)}


def decode(text, nocc):
    """Orbital pair of an AlphaConf string such as 0,1,1 or 1,2,1 (ROHF)."""
    occ = [int(x) for x in text.split(',')]
    top = 2 if occ[0] == 1 else 1
    i = nocc-1-occ.count(top)+(top == 1)
    return [i, i+len(occ)-1]


def extract(root):
    out = {}
    for name, (scheme, xc, spin) in CASES.items():
        text = (root/name/'calc.out').read_text()
        if 'Program Version 7.0.0' not in text:
            raise ValueError(f'unfinished reference {name}')
        xyz = (root/name/'inp.xyz').read_text().split('\n', 2)[2].strip()
        mol = gto.M(atom=xyz, spin=spin, verbose=0)
        first = 'SINGLET' if scheme == 'csf' else 'MIXED'
        rows = re.findall(rf'^{first} (\d+) (\S+)\s+(\S+)$', text, re.M)
        triplet = re.findall(r'^TRIPLET \d+ (?:\S+ )?\s*(-\d\S+)$', text, re.M)
        lines = re.findall(r'^\s*0-1A  ->\s+\d+-1A(.*)$', text, re.M)
        ground = float(re.search(r'^FINAL SINGLE POINT ENERGY\s+(\S+)', text, re.M)[1])
        out[name] = dict(atom=xyz, scheme=scheme, xc=xc, spin=spin, ground=ground,
                         pairs=[decode(r[1], mol.nelec[0]) for r in rows],
                         energy=[float(r[2]) for r in rows], triplet=[float(x) for x in triplet],
                         lines=[[float(line.split()[k]) for k in (0, 3)] for line in lines])
    DATA.write_text(json.dumps(out, indent=1)+'\n')


def run(row, **kwargs):
    mol = gto.M(atom=row['atom'], basis='def2-svp', spin=row['spin'], verbose=0)
    mf = dft.KS(mol, xc=row['xc']) if row['xc'] else (scf.UHF if row['spin'] else scf.RHF)(mol)
    if row['xc']:
        mf.grids.level = 6
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        # ORCA excites alpha electrons only, also in an open shell.
        choice = dict(pairs=row['pairs']) if row['spin'] else dict(
            nroots=len(row['pairs']), complete=True)
        return mf, auto_dscf.spectrum(mf, scheme=row['scheme'], max_cycle=200, conv_tol=1e-11,
                                      **choice, **kwargs)


def strength(result, rec, state):
    """ORCA's oscillator strength: the electronic dipole without orthogonalization,
    and sqrt(2) times the one of the mixed determinant for a purified singlet."""
    raw = auto_dscf.no.matrices([result['ground'], rec.get('mixed', state)])['dipole'][:, 0, 1]
    factor = 2. if rec.get('partner') is not None else 1.
    return 2/3*(state.energy-result['ground'].energy)*factor*raw @ raw


def match(row, result):
    """The record for each excitation of ORCA. Members of a set of equal gaps are
    assigned by their energies, because the two programs orient degenerate
    orbitals differently."""
    free, out = list(result['records']), []
    for k, pair in enumerate(row['pairs']):
        home = next(r for r in result['records'] if list(r['pair']) == pair)

        def distance(r):
            e = [r.get('e_singlet', r.get('e_mixed', np.inf))-row['energy'][k]]
            if row['triplet']:
                e.append(r.get('e_triplet', np.inf)-row['triplet'][k])
            return sum(map(abs, e)), list(r['pair']) != pair

        group = [r for r in free if r['set'] == home['set']]
        out.append(min(group, key=distance))
        free = [r for r in free if r is not out[-1]]
    return out


def table(row, result):
    """One entry for each excitation with the differences from the reference."""
    out = []
    by_energy = {s.energy: (k, s) for k, s in enumerate(result['states'])}
    for k, rec in enumerate(match(row, result)):
        first = rec.get('e_singlet', rec.get('e_mixed'))
        e = dict(pair=rec['pair'], status=rec['status'], partner=rec.get('partner'),
                 energy=None if first is None else first-row['energy'][k], triplet=None,
                 ev=None, f=None, f_orca_rule=None)
        if row['triplet'] and 'e_triplet' in rec:
            e['triplet'] = rec['e_triplet']-row['triplet'][k]
        if rec['status'] == 'accepted':
            n, state = by_energy[rec['energy']]
            e.update(ev=float(result['lines']['energy_ev'][n]),
                     f=float(result['lines']['f_length'][n]),
                     f_orca_rule=float(strength(result, rec, state)))
        out.append(e)
    return out


def orca_line(row, k):
    """Energy (eV) and strength that ORCA prints for excitation k."""
    e = 2*row['energy'][k]-row['triplet'][k] if row['scheme'] == 'purified' else row['energy'][k]
    ev = (e-row['ground'])*HARTREE2EV
    if not row['lines']:
        return ev, None
    line = min(row['lines'], key=lambda x: abs(x[0]-ev))
    return ev, line[1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.extract:
        extract(args.extract)
    data = json.loads(DATA.read_text())

    def show(x, form):
        return format(x, form) if x is not None else '-'

    for name in args.cases or data:
        row = data[name]
        mf, result = run(row)
        print(f"{name}: ground state {mf.e_tot-row['ground']:+.1e} Eh")
        for k, e in enumerate(table(row, result)):
            ev, f = orca_line(row, k)
            print(f"  {e['pair'][0]:>2} -> {e['pair'][1]:<2} dE {show(e['energy'], '+.1e'):>8} "
                  f"dE_T {show(e['triplet'], '+.1e'):>8} partner {show(e['partner'], '.2f'):>4}  "
                  f"eV {show(e['ev'], '.4f'):>8} ORCA {ev:8.4f}  f {show(e['f'], '.5f'):>8} "
                  f"ORCA rule {show(e['f_orca_rule'], '.5f'):>8} ORCA {show(f, '.5f'):>8}  "
                  f"{e['status']}")
