"""Replay the ORCA 7 Ni(II) RAS state-average control in docs/M4_AILFT_CAHF.md.

python -m benchmarks.ailft_orbital_orca
python -m benchmarks.ailft_orbital_orca --decks DIR
python -m benchmarks.ailft_orbital_orca --collect DIR --data DIR/result.json
"""
import argparse
import json
from math import radians
from pathlib import Path
import re

import numpy as np
from pyscf import scf
from pyscf.tools import molden

from .ailft import molecule
from electrolites import ailft_orbital as opt

DATA = Path(__file__).with_name('data') / 'ailft_orbital_orca7.json'
# Original root requests, before the warning and clipping to available CSFs.
REQUESTS = dict(ras=(30, 35), both=(31, 36), high=(100, 100),
                triplet=(30, 36), singlet=(31, 35), valence=(10, 15),
                zero=(10, 15), smaller=(25, 30), full=(36, 45),
                equal=(30, 35), unequal=(30, 35))
ANGLES = dict(fixed=0., unrestricted=0., pos1=.01, neg1=-.01, pos2=.02, neg2=-.02)
REPLAY = ('ras', 'triplet', 'singlet')
PROBES = ('CAHF', 'DoCAHF', 'UseCAHF')


def deck(name):
    """An independent optimization or fixed-MO run using ras/calc.gbw."""
    fixed = name in ANGLES
    full = name in ('full', 'unrestricted')
    n, m = (14, 8) if name == 'smaller' else (16, 9)
    counts = REQUESTS.get(name, (36, 45) if full else (30, 35))
    lines = ['! def2-SVP VeryTightSCF NoFrozenCore NoSym']
    if fixed:
        angle = ANGLES[name]
        order = '9,22' if angle < 0. else '22,9'
        lines[-1] += ' NoIter Moread'
        lines.extend(['%moinp "seed.gbw"',
                      f'%scf Rotate {{{order},{abs(angle):.11f}}} end end'])
    lines += ['%maxcore 2500', '%casscf',
              f' nel {n} norb {m} mult 3,1 nroots {counts[0]},{counts[1]}']
    if not full:
        lines.append(f' refs RAS({n}: {m-5} {int(name != "zero")} / 5 / 0 0) end')
    if name in ('equal', 'unequal'):
        for block, (value, count) in enumerate(zip((7, 6), counts)):
            delta = 1.e-5 if name == 'unequal' else 0
            vals = [value+delta, value-delta]+[value]*(count-2)
            lines.append(f' Weights[{block}] = '+','.join(map(str, vals)))
    if name in PROBES:
        lines.append(f' {name} false')
    lines += [' trafostep exact', ' etol 1e-11 gtol 1e-7', f' maxiter {1 if fixed else 150}',
              ' ActOrbs unchanged', 'end', '* xyz 2 3', 'Ni 0 0 0', '*']
    return '\n'.join(lines)+'\n'


def write(path):
    for name in (*REQUESTS, *ANGLES, *PROBES):
        folder = path/name
        folder.mkdir(exist_ok=False, parents=True)
        (folder/'calc.inp').write_text(deck(name))


def _orbitals(path):
    """Reorder the Molden spherical AOs as in benchmarks.ailft.orca_active."""
    mol = molecule('Ni2+')
    other, _, coeff, *_ = molden.load(str(path))
    coeff = np.array(coeff)
    for i, lab in enumerate(other.ao_labels(fmt=False)):
        if lab[2].endswith(('f+3', 'f-3')):
            coeff[i] *= -1

    def keys(m):
        seen = {}
        for atom, _, nl, label in m.ao_labels(fmt=False):
            k = atom, nl.lstrip('0123456789'), label
            seen[k] = seen.get(k, 0)+1
            yield (*k, seen[k])

    where = {k: i for i, k in enumerate(keys(other))}
    coeff = coeff[[where[k] for k in keys(mol)]]
    s = coeff.T @ mol.intor_symmetric('int1e_ovlp') @ coeff
    if np.max(abs(s-np.eye(mol.nao))) > 1.e-8:
        raise ValueError(f'{path} has inconsistent MO normalization')
    w, u = np.linalg.eigh(s)
    return coeff @ (u/np.sqrt(w)) @ u.T


def _parse(name, path):
    inp = (path/'calc.inp').read_text()
    log = (path/'calc.out').read_text()
    echo = ' '.join(re.findall(r'^\| *\d+> *(.*)', log.split('****END OF INPUT')[0], re.M))
    if (inp.split() != deck(name).split() or echo.split() != inp.split()
            or 'Program Version 7.0.0' not in log
            or 'ORCA TERMINATED NORMALLY' not in log):
        raise ValueError(f'expected the complete ORCA 7.0.0 run for {name}')
    if name not in ANGLES and not re.search(r'CAS-SCF (?:GRADIENT|ENERGY)\s+HAS CONVERGED', log):
        raise ValueError(f'{name} did not converge before the final CI')
    states = re.findall(r'CAS-SCF STATES FOR BLOCK\s+\d+\s+MULT=\s*(\d+)\s+NROOTS=\s*(\d+)', log)
    counts = [int(k) for _, k in states]
    dims = list(map(int, re.findall(r'#\(CSFs\)\s+\.\.\.\s+(\d+)', log)))
    requested = REQUESTS.get(name, (36, 45) if name == 'unrestricted' else (30, 35))
    if ([s for s, _ in states] != ['3', '1'] or len(dims) != 2 or
            counts != [min(k, n) for k, n in zip(requested, dims)]):
        raise ValueError(f'inconsistent spin or CI dimension in {name}')
    energy = list(map(float, re.findall(r'E\(CAS\)=\s+(-\S+) Eh', log)))
    gradient = list(map(float, re.findall(r'\|\|g\|\| =\s+(\S+)', log)))
    occ = [list(map(float, x.split())) for x in re.findall(r'N\(occ\)= *(.*)', log)]
    skipped = sorted(set(map(int, re.findall(r'Skipping CI for imult=\d+ MULT=(\d+)', log))))
    if (len(counts) != 2 or len(energy) != len(gradient) or len(occ) != len(energy)
            or len(energy) < (1 if name in ANGLES else 2)):
        raise ValueError(f'incomplete orbital history in {name}')
    final = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(-\S+)', log)[1])
    if abs(final-energy[-1]) > 1.e-8:
        raise ValueError(f'inconsistent final energy in {name}')
    row = dict(roots=counts, skip=skipped, energy=final, gradient=gradient[-1])
    if name in REQUESTS:
        row.update(iter_energy=energy[-2], iter_gradient=gradient[-2],
                   iter_occ=occ[-2], final_occ=occ[-1])
    if name in REPLAY:
        row['mo'] = _orbitals(path/'calc.molden.input').round(13).tolist()
    return row


def collect(path):
    for name in PROBES:
        log = (path/name/'calc.out').read_text()
        if ('Unknown identifier in CASSCF block' not in log or
                f'Last token : {name.upper()}' not in log):
            raise ValueError(f'recheck the CASSCF parser response to {name}')
    return {k: _parse(k, path/k) for k in (*REQUESTS, *ANGLES)}


def replay(data, backend='cpu'):
    """Evaluate the specified CI average and the alternative trace at fixed MOs."""
    mf = scf.ROHF(molecule('Ni2+'))
    columns = {'3s': [5], '3p': [6, 7, 8], '3d': list(range(9, 14))}
    for name in REPLAY:
        row = data[name]
        mo = np.array(row['mo'])
        restricted = opt.Problem(mf, mo, columns, 16, core_holes=1, backend=backend)
        point = restricted.evaluate()
        # Independently choose a full or restricted spin trace for each block.
        alt = [opt.Problem(mf, mo, columns, 16, spins=[s], backend=backend,
                           core_holes=None if 2*s+1 in row['skip'] else 1).evaluate()
               for s in (1, 0)]
        print(name, 'RAS E, |g|', point.energy, point.grad_norm,
              'iteration model', (alt[0].energy+alt[1].energy)/2,
              np.linalg.norm(alt[0].gradient+alt[1].gradient)/np.sqrt(8))
        if name == 'ras':
            print('signed gradient (22,9)', point.gradient[22, 9])
            x = restricted.optimize(conv_tol_grad=1.e-7, fit=False)
            print('RAS continuation', len(x.history)-1, x.point.energy, x.point.grad_norm)
    for i in (1, 2):
        v = f'pos{i}'
        print(ANGLES[v], 'degrees, native centered derivative',
              (data[v]['energy']-data[f'neg{i}']['energy'])/(2*radians(ANGLES[v])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--decks', type=Path)
    action.add_argument('--collect', type=Path)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.decks:
        write(args.decks)
        return
    if args.collect:
        data = collect(args.collect)
        args.data.write_text(json.dumps(data, separators=(',', ':'))+'\n')
    else:
        data = json.loads(args.data.read_text())
    for name, x in data.items():
        print(name, x['roots'], 'skip', x['skip'], x.get('iter_energy'),
              x['energy'], x['gradient'])
    replay(data, 'gpu' if args.gpu else 'cpu')


if __name__ == '__main__':
    main()
