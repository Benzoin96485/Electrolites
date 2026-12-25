"""Compare sTDA and sTD-DFT with stored ORCA 7.0.0 results.

    python benchmarks/stda.py                      # roots that need no hardness
    python benchmarks/stda.py --hardness eta.json  # all states, {"H": eV, ...}
    python benchmarks/stda.py --extract DIR        # rebuild the data from ORCA outputs

In a planar molecule the excitations between in-plane and out-of-plane
orbitals have no atomic transition charge. Without Fock exchange (PBE) their
energies and strengths do not depend on the hardness.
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
from electrolites._state_population import _metric

DATA = Path(__file__).with_name('data') / 'stda_orca7.json'
#: Fast PBE cases and the number of hardness-independent roots up to 10 eV
HARDNESS_FREE = {'formaldehyde/pbe/stda': 3, 'formaldehyde/pbe/stddft': 3,
                 'formyl/pbe/stda': 5, 'formyl/pbe/stddft': 5}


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
    return dict(xyz=xyz, spin=spin, xc=head[2] if spin else head[1], triplet='Triplets true' in deck,
                mode='stddft' if 'sTDDFT' in deck else 'stda', active_occupied=active,
                orbital_ev=orbitals, states=states, **values)


def cases():
    return json.loads(DATA.read_text())['cases']


def reference(ref, gpu=False):
    if gpu:
        from gpu4pyscf import dft as module
    else:
        module = dft
    mol = gto.M(atom=ref['xyz'], basis='def2-svp', spin=ref['spin'], verbose=0)
    mf = (module.UKS if ref['spin'] else module.RKS)(mol, xc=ref['xc'].lower())
    if mol.natm > 12:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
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


def compare(name, mf=None):
    """Largest differences in the roots that carry no transition charge."""
    ref = cases()[name]
    if ref['ax'] or ref['triplet']:
        raise ValueError('choose a singlet or open-shell PBE case')
    mf = reference(ref) if mf is None else mf
    par = stda.parameters(mf)
    tda = ref['mode'] == 'stda'
    # Two arbitrary, very different hardness scales must agree on these roots.
    r, other = (stda.analyze(mf, dict.fromkeys(mf.mol.elements, eta), tda=tda) for eta in (4., 12.))
    keys = ('energy_ev', 'f_length', 'f_velocity')
    config, states = r['configurations'], np.array(ref['states'])
    free = _charge_norm(mf, config) < 1e-6
    pure = ((r['x']**2-r['y']**2)*free).sum(axis=1) > 1-1e-8
    table = np.column_stack([r[k] for k in keys])[pure]
    first = [n-k for n, k in zip(mf.mol.nelec, ref['active_occupied'])]
    labels = {(m, i-first[m], a-first[m]) for m, i, a in config[free].tolist()}
    listed = states[[tuple(map(int, k)) in labels for k in states[:, 6:]]]
    result = dict(parameters=max(abs(getattr(par, k)-ref[k]) for k in ('ax', 'alpha', 'beta')),
                  orbital_ev=_orbital_error(mf, ref), states=len(table), hardness_ev=0.)
    worst = np.zeros(3)
    for lo, hi in _groups(table[:, 0]):
        # Sum the strengths over degenerate and nearly degenerate roots.
        width = 4e-3+np.ptp(table[lo:hi, 0])/2
        near = listed[abs(listed[:, 0]-table[[lo, hi-1], 0].mean()) < width]
        if len(near) != hi-lo:
            raise RuntimeError(f'{name}: cannot assign the ORCA roots at {table[lo, 0]:.3f} eV')
        difference = abs(table[lo:hi].sum(axis=0)-near[:, :3].sum(axis=0))
        worst = np.maximum(worst, difference/[hi-lo, 1, 1])
        close = max(abs(other['energy_ev']-k).min() for k in table[lo:hi, 0])
        result['hardness_ev'] = max(result['hardness_ev'], float(close))
    result.update(zip(keys, worst.tolist()))
    return result


def _charge_norm(mf, config):
    """Largest atomic transition charge of each configuration."""
    root = _metric(mf.mol, np)[1]
    coeff = host(mf.mo_coeff)
    coeff = coeff if coeff.ndim == 3 else coeff[None]
    out = []
    for s, i, a in config:
        rho = (root @ coeff[s][:, i])*(root @ coeff[s][:, a])
        out.append(max(abs(rho[p:q].sum()) for p, q in mf.mol.aoslice_by_atom()[:, 2:]))
    return np.array(out)


def compare_all(name, hardness, mf=None):
    """Every ORCA root in energy order with a supplied hardness table."""
    ref = cases()[name]
    mf = reference(ref) if mf is None else mf
    r = stda.analyze(mf, hardness, tda=ref['mode'] == 'stda', singlet=not ref['triplet'])
    states = np.array(ref['states'])
    n = min(len(states), len(r['energy']))
    return dict(roots=(len(r['energy']), len(states)),
                energy_ev=float(abs(r['energy_ev'][:n]-states[:n, 0]).max()),
                f_length_sum=(float(r['f_length'].sum()), float(states[:, 1].sum())),
                f_velocity_sum=(float(r['f_velocity'].sum()), float(states[:, 2].sum())))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--hardness', type=Path)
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
    hardness = json.loads(args.hardness.read_text()) if args.hardness else None
    scf = {}
    for name, ref in cases().items():
        if args.names and name not in args.names or hardness is None and (ref['ax'] or ref['triplet']):
            continue
        key = (name.split('/')[0], ref['xc'])
        if key not in scf:
            scf[key] = reference(ref)
        print(name, compare(name, scf[key]) if hardness is None else compare_all(name, hardness, scf[key]))


if __name__ == '__main__':
    main()
