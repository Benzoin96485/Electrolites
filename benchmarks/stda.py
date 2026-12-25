"""Compare sTDA and sTD-DFT with stored ORCA 7.0.0 results.

    python benchmarks/stda.py [NAME ...]     # compare all or selected cases
    python benchmarks/stda.py --extract DIR  # rebuild the data from ORCA outputs

ORCA removes orbitals outside an energy window before the selection. The
printed cut-offs equal 2 (1 + 0.8 ax) EThresh above the HOMO and below the LUMO.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, gto
from pyscf.data.nist import HARTREE2EV

from electrolites import stda
from electrolites._population import host

DATA = Path(__file__).with_name('data') / 'stda_orca7.json'
#: Small cases for the test suite
FAST = ('formaldehyde/cam-b3lyp/stda', 'formaldehyde/pbe/stddft', 'formyl/pbe0/stddft',
        'formamide/pbe0/stda', 'formamide/pbe0/stda/triplet', 'formamide-tight/pbe0/stda',
        'peroxide/pbe0/stda', 'peroxide/pbe0/stddft')


def extract(directory):
    """Geometry, parameters, orbital energies and roots from calc.inp and calc.out."""
    deck, text = ((Path(directory)/f'calc.{k}').read_text() for k in ('inp', 'out'))
    if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text:
        raise ValueError(f'incomplete ORCA 7.0.0 output in {directory}')
    head = deck.splitlines()[0].split()
    spin = int(re.search(r'\*xyz 0 (\d)', deck)[1])-1
    xyz = deck.split('*xyz')[1].split('\n', 1)[1].split('*')[0].strip()
    active = [int(k) for k in re.search(r'occ\. MOs in sT.*?\.\.\. +(\d+)(?: +(\d+))?', text).groups() if k]
    values = {k: float(re.search(pattern+r' *: +([\d.]+)', text)[1])
              for k, pattern in (('ax', r'ax\(DF\)'), ('beta', r'beta +\(J\)'), ('alpha', r'alpha \(K\)'))}
    orbitals = []
    for block in text.split('ordered frontier orbitals')[1:]:
        # Index in the active window, energy in eV, number of centers
        found = re.findall(r'^ +(\d+) +(-?[\d.]+) +[\d.]+ *$', block.split('excitation')[0], re.M)
        orbitals.append([int(found[0][0]), [float(k[1]) for k in found]])
    table = text.split('state   eV')[1].split('-----')[0]
    rows = re.findall(r'^ +\d+ +([\d.]+) +[\d.]+ +([-\d.]+) +([-\d.]+) +([-\d.]+) +([-\d.]+) +(.*)$', table, re.M)
    spectra = {}
    for gauge in ('ELECTRIC', 'VELOCITY'):
        block = text.split(f'ABSORPTION SPECTRUM VIA TRANSITION {gauge} DIPOLE')[1].split('SPECTRUM')[0]
        spectra[gauge] = re.findall(r'-> +\d+-\d+A +([\d.]+) +[\d.]+ +[\d.]+ +([\d.]+)', block)
    states = []
    for row, length, velocity in zip(rows, spectra['ELECTRIC'], spectra['VELOCITY'], strict=True):
        c, i, spin_label, a = re.search(r'(-?[\d.]+) \( *(\d+)([ab]?) *-> *(\d+)[ab]?\)', row[5]).groups()
        states.append([float(length[0]), float(length[1]), float(velocity[1]), float(row[3]), float(row[4]),
                       float(c), int(spin_label == 'b'), int(i), int(a)])
    counts = [[int(k) for k in re.findall(pattern, text)] for pattern in
              (r'CSF included by energy: +(\d+)', r'total number of (?:\w+ )?CSF included: +(\d+)')]
    options = dict(ethresh=float(re.search(r'EThresh +(\S+)', deck)[1]),
                   pthresh=float(re.search(r'PThresh +(\S+)', deck)[1]))
    limit = re.search(r'PTLimit +(\S+)', deck)
    if limit:
        options['ptlimit'] = float(limit[1])
    return dict(options=options, primary=counts[0], selected=counts[1], xyz=xyz, spin=spin, xc=head[2] if spin else head[1], triplet='Triplets true' in deck,
                mode='stddft' if 'sTDDFT' in deck else 'stda', active_occupied=active,
                orbital_ev=orbitals, states=states, **values)


def cases():
    return json.loads(DATA.read_text())['cases']


def _functional(ref):
    return ref['xc'].lower().replace('-', '')


def reference(ref):
    mol = gto.M(atom=ref['xyz'], basis='def2-svp', spin=ref['spin'], verbose=0)
    mf = (dft.UKS if ref['spin'] else dft.RKS)(mol, xc=_functional(ref))
    mf.grids.level = 5
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-7)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    return mf


def _orbital_error(mf, ref):
    worst = 0.
    for e, occupied, active, (start, listed) in zip(np.atleast_2d(host(mf.mo_energy)), mf.mol.nelec,
                                                    ref['active_occupied'], ref['orbital_ev']):
        start += occupied-active
        worst = max(worst, abs(e[start:start+len(listed)]*HARTREE2EV-listed).max())
    return float(worst)


def _groups(energy, tol=1e-2):
    edges = np.r_[0, np.where(np.diff(energy) > tol)[0]+1, len(energy)]
    return list(zip(edges[:-1], edges[1:]))


def compare(name, mf=None, window=True, hardness=None):
    """Largest differences over all ORCA roots, in eV, f and 1e-40 cgs."""
    ref = cases()[name]
    mf = reference(ref) if mf is None else mf
    options = ref['options']
    width = 2*(1+.8*ref['ax'])*options['ethresh'] if window else None
    # ORCA evaluates the magnetic dipole about the coordinate origin.
    r = stda.analyze(mf, hardness, tda=ref['mode'] == 'stda', singlet=not ref['triplet'],
                     mo_window=width, origin=np.zeros(3), **options)
    spin = r['configurations'][:, 0]
    selected = [int((spin == m).sum()) for m in range(len(ref['selected']))]
    primary = [int((r['primary'] & (spin == m)).sum()) for m in range(len(ref['primary']))]
    states, par = np.array(ref['states']), stda.parameters(mf)
    result = dict(parameters=max(abs(getattr(par, k)-ref[k]) for k in par._fields),
                  orbital_ev=_orbital_error(mf, ref), roots=(len(r['energy']), len(states)),
                  same_selection=primary == ref['primary'] and selected == ref['selected'])
    if len(states) != len(r['energy']):
        return result
    result['energy_ev'] = float(abs(r['energy_ev']-states[:, 0]).max())
    # Individual strengths are not defined for degenerate roots.
    groups = _groups(states[:, 0])
    for column, key in enumerate(('f_length', 'f_velocity', 'R_length_cgs', 'R_velocity_cgs'), 1):
        result[key] = float(max(abs(r[key][lo:hi].sum()-states[lo:hi, column].sum()) for lo, hi in groups))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.extract:
        found = {}
        for d in sorted(args.extract.iterdir()):
            if (d/'calc.out').exists():
                ref = extract(d)
                found['/'.join((d.name.split('_')[0], ref['xc'].lower(), ref['mode']))
                      + ('/triplet' if ref['triplet'] else '')] = ref
        text = json.dumps(dict(program='ORCA 7.0.0', basis='def2-SVP',
                               columns=['energy_ev', 'f_length', 'f_velocity', 'R_length', 'R_velocity',
                                        'coefficient', 'spin', 'occupied', 'virtual'], cases=found))
        DATA.write_text(re.sub(r'(\], |\}, )(?=[\["])', lambda m: m[1].rstrip()+'\n', text)+'\n')
        return
    scf = {}
    for name, ref in cases().items():
        if args.names and name not in args.names:
            continue
        key = (ref['xyz'], ref['xc'])
        if key not in scf:
            scf[key] = reference(ref)
        full = compare(name, scf[key], window=False)
        print(name, compare(name, scf[key]), 'all orbitals:', full.get('energy_ev', full['roots']))


if __name__ == '__main__':
    main()
