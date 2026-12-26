"""Reproduce NDO comparisons without an ORCA installation.

The archive contains decks and measured numbers only. --inputs DIR emits
the decks for an independent ORCA 7.0.0 run in scratch. --extract DIR
validates the input and output for each case before saving a new archive.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto
from pyscf.data.elements import ELEMENTS
from scipy.optimize import linear_sum_assignment

from electrolites.nddo import NDDO
from electrolites.ndo import NDO

ARCHIVE = Path(__file__).with_name('data')/'ndo.json'
EXTENDED = ARCHIVE.with_name('ndo_periodic.json')
CUSTOM = ARCHIVE.with_name('ndo_custom.json')
BOHR = .5291772083
EV = 27.2113834
AXES = {'h2': (1, 2), 'water': (1, 0), 'co': (1, 2), 'nh2': (1, 0),
        'cuh': (1, 2), 'scf3': (1, 0)}
STEPS = (.01, .002, .001)
# Retain the occupied orbitals for independent same-state checks, including
# low-lying alternative stationary points on the first-row transition metals.
TRACK = {'CNDO_2_zn', 'INDO_2_zn', 'ZINDO_1_zn',
         'CNDO_2_znh2', 'INDO_2_znh2', 'ZINDO_1_znh2', 'CNDO_2_znf2',
         'INDO_2_znf2', 'CNDO_2_zno', 'INDO_2_zno', 'INDO_2_feo', 'ZINDO_1_feo'}
LABELS = ('s', 'px', 'py', 'pz', 'dxy', 'dyz', 'dz2', 'dxz', 'dx2y2')
P = {0: 'us', 1: 'up', 25: 'betas', 32: 'nd', 34: 'gss', 44: 'f2pp', 48: 'g1sp'}
for i, label in enumerate('spd'):
    P.update(enumerate(('nz'+label, 'z'+label+'1', 'z'+label+'2',
                        'c'+label+'1', 'c'+label+'2'), 5+i*5))


def reference(deck, backend='cpu'):
    charge, mult, geom = re.search(r'\* xyz (-?\d+) (\d+)\n([^*]*)\*', deck).groups()
    atoms = [(z, np.asarray(x, float)/BOHR) for z, *x in
             (line.split() for line in geom.strip().splitlines())]
    mol = gto.M(atom=atoms, basis='def2-svp', unit='Bohr', verbose=0,
                charge=int(charge), spin=int(mult)-1)
    method = re.search(r'%method Method (\w+)', deck)[1]
    if method in ('MNDO', 'AM1', 'PM3'):
        return NDDO(mol, method, profile='orca7', backend=backend)
    params = defaultdict(dict)
    for z, k, value in re.findall(r'P\[(\d+),(\d+)\] ([-.\d]+)', deck):
        if k == '29':
            # Correct the electron count in the ORCA input only. The
            # native model uses the element's integer valence by default.
            if int(float(value)) != int(z)-36:
                raise ValueError('unexpected reference electron count')
            continue
        params[ELEMENTS[int(z)]][P[int(k)]] = float(value)
    match = re.search(r'FGamma ([.\d]+)', deck)
    fg = float(match[1]) if match else None
    factors = {key: float(x) for key, x in re.findall(r'IntFA\[(\w+)\] ([-.\d]+)', deck)}
    return NDO(mol, method, backend=backend, parameters=params, fgamma=fg,
               interaction_factors=factors)


def _orbitals(mf, text):
    section = text.split('MOLECULAR ORBITALS')[-1].split('MULLIKEN')[0]
    rows = defaultdict(list)
    for line in section.splitlines():
        m = re.match(r'^ +(\d+)[a-zA-Z]+ +\d(\w+) +(.+)$', line)
        if m:
            rows[int(m[1]), m[2]].extend(map(float, m[3].split()))
    c = np.array([rows[i, ao] for i, atom in enumerate(mf._atoms)
                  for ao in LABELS[:atom.nbf]])
    c = c.reshape(mf.nao, len(mf._occupied), mf.nao).transpose(1, 0, 2)
    if abs(c.transpose(0, 2, 1) @ c-np.eye(mf.nao)).max() > 1.e-5:
        raise ValueError('invalid printed MO ordering')
    return [a[:, :n].tolist() for a, n in zip(c, mf._occupied)]


def determinant(record):
    occ = [np.linalg.qr(np.asarray(c))[0] for c in record['occupied']]
    blocks = [a @ a.T for a in occ]
    return np.array(blocks) if len(blocks) == 2 else 2*blocks[0]


def _spectrum(text, mult):
    section = text.split('ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')[1]
    section = section.split('ABSORPTION SPECTRUM VIA TRANSITION VELOCITY')[0]
    rows = [line.split() for line in section.splitlines()
            if '->' in line and line.split()[2].endswith(f'-{mult}A')]
    rows.sort(key=lambda x: int(x[2].split('-')[0]))
    if not rows or [r[2] for r in rows] != [f'{i+1}-{mult}A' for i in range(len(rows))]:
        raise ValueError('missing or duplicated CIS state')
    return [[float(r[3]), float(r[6])] for r in rows]


def extract(folder, deck, *, follow=False):
    text = (folder/'calc.out').read_text()
    echoed = re.findall(r'^\|\s*\d+> (.*)$', text.split('****END OF INPUT****')[0], re.M)
    if ('Program Version 7.0.0 ' not in text or (folder/'calc.inp').read_text() != deck
            or '\n'.join(echoed).rstrip() != deck.rstrip()):
        raise ValueError(f'{folder}: unexpected version or deck')
    record = {'deck': deck}
    if 'ORCA TERMINATED NORMALLY' not in text:
        parity = re.search(r'number of electrons \((\d+)\) is (?:even|odd) -> impossible', text)
        if parity:
            return dict(record, failure='electron parity', nel=int(parity[1]))
        if 'SCF NOT CONVERGED' in text and 'error termination in LEANSCF' in text:
            return dict(record, failure='unconverged')
    if 'DoMP2 true' in deck:
        if ('cannot recover matrix(calc.SP12.tmp)' not in text
                or 'ORCA finished by error termination in LEANSCF' not in text
                or 'ORCA TERMINATED NORMALLY' in text):
            raise ValueError(f'{folder}: MP2 failure signature changed, review the new output')
        record['failure'] = 'LEANSCF / matrix calc.SP12.tmp'
        return record
    if 'ORCA TERMINATED NORMALLY' not in text:
        raise ValueError(f'{folder}: abnormal termination')
    if 'NoIter' in deck:
        return dict(record, nel=int(re.search(r'Number of Electrons +NEL +\.+ +(\d+)', text)[1]),
                    nuclear=float(re.search(r'ENuc +\.+ +(\S+)', text)[1]))
    if '%cis' in deck:
        for mult in (1, 3):
            record[str(mult)] = _spectrum(text, mult)
    else:
        parts = (folder/'calc.engrad').read_text().split('#')
        energy = float(parts[6])
        final = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
        grad = np.fromstring(parts[9], sep=' ').reshape(-1, 3)
        if (not np.isfinite([energy, final]).all() or not np.isfinite(grad).all()
                or abs(energy-final) > 1.e-9 or len(grad) != int(parts[3])):
            raise ValueError(f'{folder}: inconsistent engrad')
        record.update(energy=energy, gradient=grad.tolist())
    if follow or (folder.name in TRACK and folder.parent.name == 'pre'):
        record['occupied'] = _orbitals(reference(deck), text)
    return record


def save(path, data):
    rows = [json.dumps(k)+': '+json.dumps(v, allow_nan=False) for k, v in sorted(data.items())]
    path.write_text('{\n'+',\n'.join(rows)+'\n}\n')


def hydrogen(record):
    """H2, H2+ and H2- closed forms, independent of the integral engine."""
    deck = record['deck']
    q = int(re.search(r'\* xyz (-?\d+)', deck)[1])
    r = float(deck.strip().splitlines()[-2].split()[-1])/BOHR
    fg = float(re.search(r'FGamma ([.\d]+)', deck)[1])
    par, val = re.search(r'P\[1,(\d+)\] ([.\d]+)', deck).groups()
    beta = float(val) if par == '25' else 12.
    direct = float(val) if par == '34' else 12.85

    def energy(x, alternate=False):
        t = 1.2*x
        overlap = (1+t+t*t/3)*np.exp(-t)
        gamma = fg/(x+(1. if alternate else fg*EV)/direct)
        return (1/x-(2-q)*13.06/EV-(2-abs(q))*beta*overlap/EV
                + .5*(1-q)*direct/EV-(1. if q else 1.5)*gamma)

    def central(alt):
        return (energy(r+.01, alt)-energy(r-.01, alt))/.02

    return energy(r), central(False), central(True)


def _central(data, key, i):
    return ((data[f'fd/{i}/{key}']['energy']-data[f'fd/{-i}/{key}']['energy'])
            / (2*STEPS[i-1]))


def strengths(roots, obs, window=1.e-5):
    """Compare sums within unresolved multiplets, ignoring an incomplete final group."""
    stop = len(obs)
    x = roots.energies
    diff = []
    start = 0
    for end in range(1, stop+1):
        if end < len(x) and abs(x[end]-x[end-1]) < window:
            continue
        block = slice(start, end)
        diff.append(abs(roots.oscillator_strengths[block].sum()-obs[block, 1].sum()))
        start = end
    return max(diff, default=0.)


def replay(data, backend='cpu'):
    errors = defaultdict(list)
    for key, record in data.items():
        folder, case = key.split('/', 1)
        if 'failure' in record or 'nel' in record or folder == 'fd':
            continue
        if folder in ('fg', 'gd'):
            e, _, alt = hydrogen(record)
            errors['H2 energy'].append(abs(e-record['energy']))
            errors['H2 alternative quotient'].append(abs(alt-record['gradient'][1][2]))
            continue
        mf = reference(record['deck'], backend)
        if 'occupied' in record:
            mf.kernel(determinant(record), mom=True)
        else:
            mf.kernel()
        if 'energy' in record:
            delta = abs(mf.e_tot-record['energy'])
            if not np.isfinite(delta) or delta > 1.e-5:
                raise ValueError(f'{key}: energy mismatch {delta:.9g} Eh')
            errors[folder+' energy'].append(delta)
            if folder == 'pre' and f'fd/1/{case}' in data:
                axis = AXES[case.rsplit('_', 1)[1]]
                ref = _central(data, case, 3)
                errors['SCF derivative at h=.001'].append(abs(mf.gradient()[axis]-ref))
            continue
        for mult in (1, 3):
            obs = np.asarray(record[str(mult)])
            roots = mf.cis(singlet=mult == 1)
            assigned = roots.energies
            if folder == 'newcis' and case in ('ZINDO_1_zrh4', 'CNDO_2_zrh4'):
                # Keep the discrepancy visible and test root-set recovery
                # separately against the 16- and 28-root ORCA calculations.
                diff = abs(assigned[:len(obs)]-obs[:, 0]/EV)
                errors['ZrH4 unmatched 8-root spectrum'].append(diff.max())
                cost = abs(obs[:, 0, None]/EV-assigned[None, :])
                rows, cols = linear_sum_assignment(cost)
                errors['CIS assigned energies'].extend(cost[rows, cols])
                continue
            omitted = {('INDO_2_eth', 1): 2, ('INDO_2_eth', 3): 3, ('CNDO_S_coh2', 1): 2}
            if folder == 'cis4a1' and (case, mult) in omitted:
                assigned = np.delete(assigned, omitted[case, mult])
            else:
                errors['summed strengths'].append(strengths(roots, obs))
            errors['CIS assigned energies'].extend(abs(assigned[:len(obs)]-obs[:, 0]/EV))
    for label, values in errors.items():
        print(f'{label:30s} {len(values):5d}  max |delta| {max(values):.5g}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ARCHIVE)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--inputs', type=Path)
    group.add_argument('--extract', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    if args.inputs:
        for key, value in data.items():
            folder = args.inputs/key
            folder.mkdir(parents=True)
            (folder/'calc.inp').write_text(value['deck'])
    elif args.extract:
        if not args.output:
            parser.error('--extract requires --output')
        new = {k: extract(args.extract/k, v['deck'], follow='occupied' in v)
               for k, v in data.items()}
        for key, record in new.items():
            if record.get('failure') != data[key].get('failure'):
                raise ValueError(f'{key}: termination status changed, inspect the new output')
        save(args.output, new)
    else:
        replay(data, args.backend)


if __name__ == '__main__':
    main()
