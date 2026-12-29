"""Audit the SmartSCF comparison without an ORCA installation.

python -m benchmarks.smartscf_orca
python -m benchmarks.smartscf_orca --run /path/to/orca --directory EMPTY_DIR
python -m benchmarks.smartscf_orca --directory EXISTING_DIR --save new.json

The external mode needs ORCA 7 and its companion orca_2json. The usual replay
re-evaluates the saved occupied orbitals with PySCF on a common dense grid.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import dft
from scipy.linalg import expm

from benchmarks.cas_xray import molecule, orbitals
from benchmarks.smartscf import MOLECULES, ROUTES, WATER

DATA = Path(__file__).with_name('data') / 'smartscf_orca7.json'


def decks():
    xyz = WATER.replace('; ', '\n')
    for route in ROUTES:
        for kind in MOLECULES:
            q = int(kind.startswith('U'))
            method = 'HF' if kind.endswith('HF') else 'PBE0'
            yield kind.lower()+'-'+route, f"""! {method} def2-SVP VeryTightSCF NoRI NoCOSX DefGrid3 NoAutoStart SmartSCF({route.upper()})
%scf
 MaxIter 100
 TolE 1e-12
 TolG 1e-8
end
* xyz {q} {q+1}
{xyz}
*
"""
    base = '! PBE0 def2-SVP VeryTightSCF NoRI NoCOSX DefGrid3 NoAutoStart '
    rest = '\n%scf\n\n MaxIter 100\n TolE 1e-12\n TolG 1e-8\nend\n* xyz 0 1\n'+xyz+'\n*\n'
    nr = base+'SmartSCF(NR)'+rest
    yield 'rks-repeat', nr
    for name, line in [('reset', 'SmartDirectResetFreq 1'), ('no-start', 'SmartSOStart 1e-12'),
                       ('no-model', 'SmartSubMatrixSO false'), ('ao', 'SmartMODIIS false')]:
        yield 'rks-'+name, nr.replace('%scf\n', '%scf\n '+line)
    lean = 'NoSmartSCF NoTrah NoSOSCF'
    yield 'rks-lean', base+lean+rest
    for route in ('nr', 'ah'):
        deck = nr.replace('(NR)', f'({route.upper()})')
        yield 'rks-grid-'+route, deck.replace('DefGrid3', 'DefGrid2')
        yield 'rks-b3lyp-'+route, deck.replace('PBE0', 'B3LYP')
        yield 'rks-read-'+route, base+'Moread '+lean+'\n%moinp "seed.gbw"'+rest


def run(executable, directory):
    executable = executable.resolve(strict=True)
    convert = executable.with_name('orca_2json')
    for name, deck in decks():
        folder = directory/name
        folder.mkdir(exist_ok=False, parents=True)
        if name.startswith('rks-read-'):
            shutil.copyfile(directory/('rks-'+name[-2:])/'calc.gbw', folder/'seed.gbw')
        (folder/'calc.inp').write_text(deck)
        with (folder/'calc.out').open('w') as out:
            subprocess.run([executable, 'calc.inp'], cwd=folder, stdout=out, check=True)
        if name in ('rks-ah', 'rks-nr'):
            with (folder/'conversion.log').open('w') as log:
                subprocess.run([convert, 'calc.gbw'], cwd=folder, stdout=log, check=True)


def collect(directory):
    rows, trace, occupied = {}, {}, {}
    version = None
    for name, deck in decks():
        folder = directory/name
        text = (folder/'calc.out').read_text()
        inp = (folder/'calc.inp').read_text()
        if inp.lower().split() != deck.lower().split():
            raise ValueError(f'unexpected input for {name}')
        if 'ORCA TERMINATED NORMALLY' not in text or 'SCF CONVERGED AFTER' not in text:
            raise ValueError(f'run failed for {name}')
        energy = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[1])
        info = re.search(r'SMARTSCF CONVERGED AFTER\s+(\d+) MACROITERATIONS', text)
        row = dict(energy=energy)
        if info:
            row.update(macro=int(info[1]), nr_rejected=text.count('NR step rejected:'))
            for key, term in [('gradient', 'Orbital Gradient'), ('diis', 'DIIS Error')]:
                match = re.search(r'Last '+term+r'\s+\.\.\.\s+(\S+)', text)
                if match:
                    row[key] = float(match[1])
        if name.startswith('rks-read-'):
            row['initial'] = float(re.search(r'^\s*1\s+(-76\.\d+)\s+0\.00e\+00', text, re.M)[1])
        if name in ('rks-nr', 'rks-ah', 'rks-ao'):
            steps = []
            for line in text.splitlines():
                words = line.split()
                if len(words) >= 10 and words[0].isdigit() and words[1].startswith('-'):
                    if re.fullmatch(r'-\d+\.\d{10}', words[1]):
                        steps.append([int(words[0]), float(words[1]), float(words[2]), words[6]])
            trace[name] = steps
        if name in ('rks-nr', 'rks-ah'):
            for key, field in [('one', 'One Electron Energy'), ('two', 'Two Electron Energy'),
                               ('xc', 'E(XC)')]:
                match = re.search(r'^'+re.escape(field)+r'\s*:\s+(\S+) Eh', text, re.M)
                row[key] = float(match[1])
            data = json.loads((folder/'calc.json').read_text())
            header = data['ORCA Header']
            if version is not None and header != version:
                raise ValueError('inconsistent ORCA versions')
            version = header
            c = orbitals(molecule(deck, 'def2-svp'), data)
            occupied[name] = c[:, :5].tolist()
        rows[name] = row
    return dict(orca=version, decks=dict(decks()), results=rows, trace=trace, occupied=occupied)


def directional_test(mol, frame, grid):
    """Double-step energy slopes down the physical orbital gradient."""
    mf = dft.RKS(mol, xc='pbe0')
    mf.grids.atom_grid = grid
    mf.grids.prune = None
    mf.small_rho_cutoff = 0
    co, cv = frame[:, :5], frame[:, 5:]
    d = 2*co @ co.T
    v = mf.get_veff(mol, d)
    e = mf.energy_tot(dm=d, vhf=v)
    g = 4*cv.T @ (mf.get_hcore()+v) @ co
    norm = np.linalg.norm(g)
    if norm < 1.e-12:
        raise ValueError('cannot define a downhill direction for a stationary determinant')
    k = np.zeros((mol.nao, mol.nao))
    k[5:, :5] = -g/norm

    def energy(t):
        occ = frame @ expm(t*(k-k.T))[:, :5]
        return mf.energy_tot(dm=2*occ @ occ.T)

    slopes = []
    for step in (1.e-4, 5.e-5):
        plus = energy(step)
        slopes.append(float((plus-energy(-step))/(2*step)))
    return dict(slope=float(-norm), fd=slopes, extrapolated=(4*slopes[1]-slopes[0])/3,
                decrease=float(e-plus))


def audit(archive, directions=False):
    """Replay independent frozen determinants in one PySCF quadrature."""
    mol = molecule(archive['decks']['rks-nr'], 'def2-svp')
    mf = dft.RKS(mol, xc='pbe0')
    mf.grids.level = 4
    mf.small_rho_cutoff = 0
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('PySCF control did not converge')
    s = mf.get_ovlp()
    chol = np.linalg.cholesky(s)
    out = {}
    for name, block in archive['occupied'].items():
        c = np.asarray(block)
        defect = float(abs(c.T @ s @ c - np.eye(5)).max())
        if defect > 1.e-7:
            raise ValueError(f'failed overlap check for {name}')
        # Correct text rounding and complete the virtual complement. No
        # occupied-virtual reoptimization is allowed in this evaluation.
        q = np.linalg.qr(chol.T @ c, mode='complete')[0]
        frame = np.linalg.solve(chol.T, q)
        c = frame[:, :5]
        d = 2*c @ c.T
        v = mf.get_veff(mol, d)
        e = mf.energy_tot(dm=d, vhf=v)
        g = 2*frame[:, 5:].T @ (mf.get_hcore()+v) @ c
        # PBE0 contains 25% exact exchange. D is spin-summed, hence
        # the closed-shell exchange coefficient in the Fock is -1/8.
        j, k = mf.get_jk(mol, d)
        one = float(np.trace(d @ mf.get_hcore()))
        jk = .5*float(np.trace(d @ (j-.125*k)))
        row = archive['results'][name]
        out[name] = dict(defect=defect, energy=float(e), delta=float(e-mf.e_tot),
                         gradient=float(np.linalg.norm(g)), one=one, jk=jk,
                         one_error=row['one']-one, jk_error=row['two']-row['xc']-jk)
        if directions:
            out[name]['directions'] = [directional_test(mol, frame, grid)
                                       for grid in ((60, 302), (100, 590))]
    return out


def report(archive):
    print(archive['orca'])
    rows = archive['results']
    for name, row in rows.items():
        print(f"{name:16} {row['energy']:19.12f}", row.get('initial', ''))
    replay = audit(archive, directions=True)
    print('PySCF level 4, J/K and unpruned energy slopes', json.dumps(replay, indent=2))
    for key in ('energy', 'initial', 'replay'):
        values = [rows['rks-'+m]['energy'] if key == 'energy' else
                  rows['rks-read-'+m]['initial'] if key == 'initial' else
                  replay['rks-'+m]['energy'] for m in ('nr', 'ah')]
        print(f'{key:10} NR minus AH {values[0]-values[1]:+.12e} Eh')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, help='ORCA executable')
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    if args.run and not args.directory:
        parser.error('--run needs --directory for new runs')
    if args.run:
        run(args.run, args.directory)
    data = collect(args.directory) if args.directory else json.loads(DATA.read_text())
    if args.save:
        args.save.write_text(json.dumps(data, indent=2)+'\n')
    report(data)
