"""Check ADFT orbital windows, adiabatic excitation energies and nuclear gradients.

Use --inputs to create ORCA decks, --extract to collect converged calculations
and the default run to compare against the committed scalar data. The derivative
of the excited-state *total* energy is tested at two displacements.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.adft import (BOHR, DATA, EXCITED, _number, _read, excitation_output,
                             frozen_count, molecule)
from electrolites import adft

ARCHIVE = DATA.with_name('adft_excitation_orca7.json')
H = .002
STEPS = (0, -2, -1, 1, 2)
PARTS = dict(nuclear='Nuclear Repulsion', one='One Electron Energy',
             coulomb='ADFT Coulomb', exchange='ADFT Exchange')


def systems():
    original = json.loads(DATA.read_text())
    for name in EXCITED:
        xyz = original[name]['input'].split('* xyz ')[1]
        base = ('! ADFT def2-SVP def2/J VeryTightSCF NoAutoStart EnGrad\n'
                '%scf\n TolE 1e-13\n TolG 1e-9\n TolRMSP 1e-10\n TolMaxP 1e-9\nend\n'
                '%method\n ADFTNRTol 1e-11\n ADFTNRMaxIter 40\nend\n')
        yield name, base+'* xyz '+xyz
        for mode in ('tda', 'td'):
            for triplet in (False, True) if name in ('h2', 'water') else (False,):
                for full in (False,) if name == 'h2' else (False, True):
                    key = f'{name}_{mode}' + ('_t' if triplet else '') + ('_all' if full else '')
                    td = ('%tddft\n NRoots 4\n IRoot 1\n RTol 1e-10\n ETol 1e-11\n'
                          f' MaxIter 150\n TDA {str(mode == "tda").lower()}\n')
                    if triplet:
                        td += ' Triplets true\n IRootMult Triplet\n'
                    if full:
                        td += ' OrbWin[0] = 0,-1,-1,-1\n'
                        if name in ('cation', 'nh2'):
                            td += ' OrbWin[1] = 0,-1,-1,-1\n'
                    yield key, base+td+'end\n* xyz '+xyz


def displacements(name, center):
    for i in STEPS:
        if not i:
            yield name, center
            continue
        before, atoms = center.replace(' EnGrad', '').split('* xyz ')
        lines = atoms.splitlines()
        row = lines[2].split()
        row[-1] = f'{float(row[-1])+i*H*BOHR:.15f}'
        lines[2] = ' '.join(row)
        yield f'{name}_{i:+d}', before+'* xyz '+'\n'.join(lines)+'\n'


def inputs(folder):
    folder.mkdir(parents=True)
    for name, center in systems():
        for key, deck in displacements(name, center):
            path = folder/key
            path.mkdir()
            (path/'calc.inp').write_text(deck)


def extract(folder):
    cases = {}
    for name, center in systems():
        mol = molecule(center)
        row = dict(input=center, total=[], scf=[], parts={k: [] for k in PARTS})
        td = '%tddft' in center
        triplet = 'IRootMult Triplet' in center
        if td:
            row['roots'] = []
        for key, deck in displacements(name, center):
            path = folder/key
            text = _read(path, deck)
            e0 = _number(text, 'Total Energy')
            total = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-0-9.]+)', text)[-1])
            for k, label in PARTS.items():
                row['parts'][k].append(_number(text, label))
            row['scf'].append(e0)
            row['total'].append(total)
            target = e0
            if td:
                out = excitation_output(path, text, triplet)
                if key == name:
                    row['windows'] = out['windows']
                    frozen_count(mol, row['windows'])
                elif row['windows'] != out['windows']:
                    raise ValueError(f'changed orbital window in {key}')
                row['roots'].append(out['excitation'])
                target += out['excitation'][0]
            if abs(total-target) > 1e-10:
                raise ValueError(f'inconsistent total energy in {key}')
            if key == name:
                if td and 'EXCITED STATE GRADIENT DONE' not in text:
                    raise ValueError(f'missing excited state gradient in {key}')
                lines = (path/'calc.engrad').read_text().splitlines()
                if int(lines[3]) != mol.natm or abs(float(lines[7])-total) > 1e-10:
                    raise ValueError(f'inconsistent gradient file in {key}')
                row['gradient'] = np.array(lines[11:11+3*mol.natm], float).reshape(-1, 3).tolist()
        cases[name] = row
    return dict(version='ORCA 7.0.0', units='Hartree, bohr', steps=[i*H for i in STEPS],
                axis='second atom z', cases=cases)


def differences(energies):
    """Central derivatives at h, 2h and their fourth-order extrapolation."""
    _, mm, m, p, pp = energies
    derivative = (p-m)/(2*H)
    coarse = (pp-mm)/(4*H)
    return derivative, coarse, (4*derivative-coarse)/3


def audit(data):
    """Validate the ORCA records independently of Electrolites energies."""
    if (data['version'] != 'ORCA 7.0.0' or data['steps'] != [i*H for i in STEPS]
            or set(data['cases']) != {name for name, _ in systems()}):
        raise ValueError('incomplete ADFT excitation archive')
    for name, deck in systems():
        row = data['cases'][name]
        mol = molecule(deck)
        if row['input'] != deck or np.shape(row['gradient']) != (mol.natm, 3):
            raise ValueError(f'{name}: changed input or gradient dimensions')
        expected = np.asarray(row['scf'])
        components = np.array([row['parts'][label] for label in PARTS])
        np.testing.assert_allclose(components.sum(axis=0), expected, atol=1e-10, rtol=0)
        ground = data['cases'][name.split('_')[0]]
        np.testing.assert_allclose(expected, ground['scf'], atol=1e-10, rtol=0)
        if '%tddft' in deck:
            roots = np.asarray(row['roots'])
            if roots.shape != (len(STEPS), 4) or not np.min(roots[:, 1:] - roots[:, :1]) > 0.01:
                raise ValueError(f'{name}: missing or ambiguous first root')
            if frozen_count(mol, row['windows']) != int('OrbWin' not in deck and mol.natm > 2):
                raise ValueError(f'{name}: unexpected excitation window')
            expected = expected+roots[:, 0]
        np.testing.assert_allclose(row['total'], expected, atol=1e-10, rtol=0)
        fine, coarse, fd = differences(row['total'])
        if abs(fine-coarse) > 1e-5:
            raise ValueError(f'{name}: inconsistent two-step energy differences')
        yield name, row, fd


def reference(deck, backend):
    mf = adft.ADFT(molecule(deck), fit_tol=5e-13, fit_backend=backend)
    mf.run(conv_tol=1e-13, conv_tol_grad=5e-10, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('unconverged ADFT calculation')
    return mf


def analytical(td):
    """Return the physical gradient and the sum of three explicit X terms.

    Record each exchange derivative without modifying any potential,
    amplitude, response equation or contracted gradient. Subtracting this
    sum afterwards is an omission control only.
    """
    from unittest.mock import patch

    mf = td._scf
    skeleton = mf.fit._x_skeleton
    terms = []

    def record(*args):
        value = skeleton(*args)
        terms.append(mf._fac*value)
        return value

    with patch.object(mf.fit, '_x_skeleton', side_effect=record):
        g = td.Gradients().kernel(state=1)
    if len(terms) != 3:
        raise RuntimeError('expected three analytical exchange contributions')
    return g, sum(terms)


def replay(data, backend='cpu'):
    refs = {}
    worst = {}
    for name, row, fd in audit(data):
        key = name.split('_')[0]
        points = list(displacements(name, row['input']))
        if key not in refs:
            refs[key] = [reference(deck, backend) for _, deck in points]
        energies = [mf.e_tot for mf in refs[key]]
        checks = dict(scf=(abs(np.subtract(energies, row['scf'])).max(), 2e-9))
        if 'roots' in row:
            roots = []
            for i, mf in enumerate(refs[key]):
                make = mf.TDA if 'TDA true' in row['input'] else mf.TDDFT
                td = make(frozen=frozen_count(mf.mol, row['windows']))
                if mf._fac == 2:
                    td.singlet = 'IRootMult Triplet' not in row['input']
                e = td.dense_kernel(nstates=4)[0]
                if i == 0:
                    g, gx = analytical(td)
                energies[i] += e[0]
                roots.append(e)
            checks['roots'] = abs(np.subtract(roots, row['roots'])).max(), 2e-9
            control = abs(g-gx-row['gradient']).max()
            print(f'{name:18s} local Gz {g[1, 2]:+.9f} omit X, max |ΔORCA| {control:.6g}')
        else:
            g = refs[key][0].Gradients().kernel()
        own_fd = differences(energies)[2]
        checks['energy_fd'] = abs(own_fd-fd), 1e-7
        checks['gradient_vs_own_fd'] = abs(g[1, 2]-own_fd), 1e-7
        checks['gradient_vs_orca_fd'] = abs(g[1, 2]-fd), 1e-7
        checks['translation'] = abs(g.sum(axis=0)).max(), 1e-8
        orca = row['gradient'][1][2]
        dj = differences(row['parts']['coulomb'])[2]
        dx = differences(row['parts']['exchange'])[2]
        print(f'{name:18s} ORCA Gz {orca:+.9f} FD {fd:+.9f} Δ {orca-fd:+.3g} '
              f'dJ {dj:+.7f} dX {dx:+.7f}')
        for label, (error, tol) in checks.items():
            if not error <= tol:
                raise AssertionError((name, label, error, tol))
            worst[label] = max(worst.get(label, 0.), error)
    for label, value in worst.items():
        print(f'Maximum {label:20s} {value:.3g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inputs', type=Path)
    mode.add_argument('--extract', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--fit-backend', choices=['cpu', 'gpu'], default='cpu')
    args = parser.parse_args()
    if bool(args.output) != bool(args.extract):
        parser.error('use --extract and --output together')
    if args.inputs:
        inputs(args.inputs)
    elif args.extract:
        result = extract(args.extract)
        list(audit(result))
        with args.output.open('x') as out:
            json.dump(result, out, indent=2)
            out.write('\n')
    else:
        replay(json.loads(ARCHIVE.read_text()), args.fit_backend)


if __name__ == '__main__':
    main()
