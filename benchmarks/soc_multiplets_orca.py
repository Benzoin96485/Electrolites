"""Replay ORCA 7.0.0 methylene UHF and spin-flip TDA controls.

python -m benchmarks.soc_multiplets_orca --run NEW_DIRECTORY
python -m benchmarks.soc_multiplets_orca --collect NEW_DIRECTORY
python -m benchmarks.soc_multiplets_orca
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import dft, scf

from benchmarks.cas_xray import molecule
from benchmarks.stda_solvent import _read_orbitals
from electrolites import _soc_multiplets as sm
from electrolites import soc_response


DATA = Path(__file__).with_name('data')/'soc_multiplets_orca7.npz'
CORE = ('ch2-hf', 'ch2-pbe0', 'ch2-sc')
TIGHT = tuple(name+'-tight' for name in CORE)
EXPORTS = (*CORE, 'ch2-rhf')
NORMS = dict(max='Maximum', eucl='Euclidean', taxi='Taxicab', cismax='Maximum')
ERRORS = {'ch2-sf-soc': 'SpinFlip is not compatible with DOSOC=TRUE!',
          'ch2-soc': 'Spin-orbit coupling only implemented for Mult 1 reference'}


def _base_inputs():
    for name in (*EXPORTS, *ERRORS, 'auto', 'explicit', 'nofrozen'):
        rhf = name == 'ch2-rhf'
        model = 'PBE0' if name == 'ch2-pbe0' else 'HF'
        sf = name not in ('ch2-sc', 'ch2-soc', 'ch2-rhf')
        option = ' NoFrozenCore NoAutoStart' if name.startswith('ch2-') else ''
        if name == 'nofrozen':
            option = ' NoFrozenCore'
        first, second = '0,4,5,23', '0,2,3,23'
        if name in ('auto', 'nofrozen'):
            first = second = '-1,-1,-1,-1'
        window = f'  OrbWin[0] = {first}\n  OrbWin[1] = {second}'
        if rhf:
            window = '  OrbWin[0] = 0,3,4,23'
        yield name, f"""! {model} def2-SVP VeryTightSCF NoRI{option} NoSym DefGrid3
%tddft
  SF {str(sf).lower()}
  TDA true
  DoSOC {str(name in ERRORS).lower()}
  NRoots 6
{window}
end
* xyz 0 {1 if rhf else 3}
C 0  0       0.1058
H 0  0.9910 -0.3174
H 0 -0.9910 -0.3174
*
"""


def inputs():
    for name, deck in _base_inputs():
        yield name, deck
        if name in CORE:
            extra = '  ETol 1e-12\n  RTol 1e-9\n  MaxDim 16\n'
            yield name+'-tight', deck.replace('  OrbWin[0]', extra+'  OrbWin[0]')
        if name == 'ch2-hf':
            yield name+'-nocis', deck.replace('%tddft', '%cis')
            for mode, norm in NORMS.items():
                control = deck.replace('  OrbWin[0]', f'  NormType {norm}\n  OrbWin[0]')
                if mode == 'cismax':
                    control = control.replace('%tddft', '%cis')
                yield name+'-'+mode, control


def _norm_error(name):
    return name.removeprefix('ch2-hf-') in NORMS


def run(path):
    """Generate controls in fresh folders using a local ORCA installation."""
    base = Path(os.environ['ORCA_PATH']).resolve()
    path.mkdir(parents=True)
    for name, deck in inputs():
        case = path/name
        case.mkdir()
        (case/'calc.inp').write_text(deck)
        with (case/'calc.out').open('w') as log:
            result = subprocess.run([base/'orca', 'calc.inp'], cwd=case, stdout=log,
                                    stderr=subprocess.STDOUT)
        if (result.returncode != 0) != (name in ERRORS or _norm_error(name)):
            raise RuntimeError(f'{name} unexpected exit {result.returncode}')
        if name not in (*EXPORTS, *TIGHT):
            continue
        modes = ('bare',) if name in TIGHT else ('native', 'bare', 'restored')
        for mode in modes:
            directory = case
            if mode != 'native':
                directory = case/mode
                directory.mkdir()
                shutil.copyfile(case/'calc.gbw', directory/'calc.gbw')
                if mode == 'restored':
                    shutil.copyfile(case/'calc.cis', directory/'calc.cis')
            with (directory/'export.log').open('w') as log:
                result = subprocess.run([base/'orca_2json', 'calc.gbw'], cwd=directory,
                                        stdout=log, stderr=subprocess.STDOUT)
            (directory/'status').write_text(f'{result.returncode}\n')


def _exports(case):
    records = {}
    for mode in ('native', 'bare', 'restored'):
        folder = case if mode == 'native' else case/mode
        files = {ext: hashlib.sha256((folder/f'calc.{ext}').read_bytes()).hexdigest()
                 for ext in ('gbw', 'cis') if (folder/f'calc.{ext}').exists()}
        text = (folder/'export.log').read_text()
        assertion = next((line.strip() for line in text.splitlines() if 'Vector elements:' in line), '')
        status = int((folder/'status').read_text())
        if status == 0 and not (folder/'calc.json').exists():
            raise ValueError('missing export')
        records[mode] = dict(sha256=files, status=status, first_size_error=assertion)
    if (records['native']['sha256'] != records['restored']['sha256']
            or records['bare']['sha256'] != {'gbw': records['native']['sha256']['gbw']}):
        raise ValueError('GBW or CIS inputs differ in the three export controls')
    return records


def _cis(case, count, shift):
    """Signed energies and normalized columns in the six-root CIS files."""
    data = (case/'calc.cis').read_bytes()
    layout = np.dtype([('tag', '<i4', 6), ('values', '<f8', 2), ('x', '<f8', count)])
    if (len(data) != 36+6*layout.itemsize or
            np.frombuffer(data, '<i4', 9).tolist() != [6, shift, 4, 5, 23, shift, 2, 3, 23]):
        raise ValueError('unexpected ORCA 7 CIS header')
    rows = np.frombuffer(data, layout, offset=36)
    x = rows['x'].copy()
    if (not np.all(rows['tag'][:, 0] == count) or not np.array_equal(rows['tag'][:, 4], np.arange(6))
            or not np.allclose(x @ x.T, np.eye(6), atol=1.e-8, rtol=0.)):
        raise ValueError('unexpected ORCA 7 CIS vector layout')
    return rows['values'][:, 0], x


def collect(path, output):
    controls, values = {}, {}
    for name, deck in inputs():
        case = path/name
        text = (case/'calc.out').read_text()
        if 'Program Version 7.0.0' not in text or (case/'calc.inp').read_text() != deck:
            raise ValueError(f'{name}: unexpected version or deck')
        rec = controls[name] = dict(version='7.0.0', input=deck)
        if _norm_error(name):
            rec['rejection'] = [line.strip() for line in text.splitlines()
                                if 'Unknown identifier in CIS block' in line or 'Last token' in line][:2]
            if len(rec['rejection']) != 2 or not rec['rejection'][1].endswith('NORMTYPE'):
                raise ValueError('unexpected parser result')
            continue
        if name in ERRORS:
            rec['rejection'] = next(line.strip() for line in text.splitlines() if ERRORS[name] in line)
            if 'ORCA TERMINATED NORMALLY' in text:
                raise ValueError('expected an unsupported DoSOC combination')
            continue
        if 'ORCA TERMINATED NORMALLY' not in text:
            raise ValueError(f'{name}: abnormal termination')
        if name in EXPORTS:
            rec['export'] = _exports(case)
        if name == 'ch2-rhf':
            continue
        rec['scf'] = float(re.search(r'Total Energy +: +(-?\d+\.\d+) Eh', text)[1])
        rec['dimension'] = int(re.search(r'Dimension of the eigenvalue problem +\.\.\. +(\d+)', text)[1])
        rec['windows'] = [line.strip() for line in text.splitlines()
                          if re.search(r'Operator [01]: +Orbitals +[01]\.\.\.', line)]
        rows = re.findall(r'^STATE +\d+: +E= +([-.\d]+) au.*?<S\*\*2> = +([-.\d]+)', text, re.M)
        energy, x = _cis(case, rec['dimension'], int(name == 'auto'))
        if len(rows) != 6 or not np.allclose(energy, np.asarray(rows, float)[:, 0], atol=5.01e-7, rtol=0.):
            raise ValueError('CIS energies and printed spectrum differ')
        rec.update(energy=energy.tolist(), s2=[float(r[1]) for r in rows])
        if name in (*CORE, *TIGHT):
            rec['printed_residual'] = float(re.findall(r'Maximum residual norm  : +([.\d]+)', text)[-1])
            rec['tolerances'] = [line.strip() for line in text.splitlines()
                                 if 'Convergence tolerance for the' in line or 'Norm type for' in line]
            mol = molecule(deck, 'def2-svp')
            values[name+'_c'], values[name+'_e'] = _read_orbitals(case/'bare', mol)
            values[name+'_x'] = x
    np.savez_compressed(output, records=json.dumps(controls, sort_keys=True), **values)


def _direct(mol, coeff, eps, change, exchange):
    """Full four-index integrals, independent of both response actions."""
    eri = mol.intor('int2e')
    groups, gaps = [], []
    for spin in ((0, 1) if not change else (0,)):
        target = spin-change
        i, a = mol.nelec[spin], mol.nelec[target]
        groups.append((coeff[spin][:, :i], coeff[target][:, a:]))
        gaps.append((eps[target][a:]-eps[spin][:i, None]).ravel())
    matrix = np.diag(np.concatenate(gaps))
    start = 0
    for (ci, ca), gap in zip(groups, gaps):
        win = slice(start, start+len(gap))
        start = win.stop
        k = np.einsum('pi,qj,ra,sb,pqrs->iajb', ci, ci, ca, ca, eri, optimize=True)
        matrix[win, win] -= exchange*k.reshape(len(gap), len(gap))
        if change:
            continue
        right = 0
        for (cj, cb), g in zip(groups, gaps):
            j = np.einsum('pi,qa,rj,sb,pqrs->iajb', ci, ca, cj, cb, eri, optimize=True)
            matrix[win, right:right+len(g)] += j.reshape(len(gap), len(g))
            right += len(g)
    return matrix


def replay(path=DATA):
    """Independent SCF and four-index action on exported MOs."""
    summary, spectra = {}, {}
    with np.load(path) as data:
        records = json.loads(str(data['records']))
        for name in (*CORE, *TIGHT):
            base = name.removesuffix('-tight')
            rec = records[name]
            mol = molecule(rec['input'], 'def2-svp')
            ks = base == 'ch2-pbe0'
            k = 0 if base == 'ch2-sc' else -1
            if base not in spectra:
                mf = dft.UKS(mol, xc='pbe0') if ks else scf.UHF(mol)
                if ks:
                    mf.grids.level = 4
                mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=120)
                spectra[base] = mf.e_tot, soc_response.multiplet_space(mf, [k]).sectors[k]
            scf_energy, sec = spectra[base]
            stats = summary[name] = dict(scf_Eh=abs(rec['scf']-scf_energy),
                                         energy_Eh=abs(sec.energy[:6]-rec['energy']).max(),
                                         s2=abs(sec.s2[:6]-rec['s2']).max())
            coeff, eps = data[name+'_c'], data[name+'_e']
            x = data[name+'_x']
            mat = _direct(mol, coeff, eps, k, .25 if ks else 1.)
            u = coeff[0].T @ mol.intor_symmetric('int1e_ovlp') @ coeff[1]
            plus = sm._operator(None, None, u[None], mol.nelec)
            raw = sm._pack(x, k, mol.nelec, mol.nao)
            ss = sec.spin*(sec.spin+1)+sm._ladder(raw, np.zeros(len(x)), plus, True)
            stats['matched_s2'] = abs(ss-rec['s2']).max()
            energy, vectors = np.linalg.eigh(mat)
            residual = x @ mat-np.array(rec['energy'])[:, None]*x
            r2 = (residual**2).sum(axis=1).max()
            stats.update(matched_Eh=abs(energy[:6]-rec['energy']).max(),
                         overlap_defect=1.-abs((x @ vectors[:, :6]).diagonal()).min(),
                         max_component_Eh=abs(residual).max(), residual_Eh=np.sqrt(r2),
                         printed=rec['printed_residual'], squared_residual=r2,
                         print_error=abs(rec['printed_residual']-r2))
            if not ks and k:
                stats['frozen_Eh'] = abs(np.linalg.eigvalsh(mat[21:, 21:])[:6]-records['auto']['energy']).max()
    return summary


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', type=Path)
    mode.add_argument('--collect', type=Path)
    parser.add_argument('--archive', type=Path, default=DATA)
    args = parser.parse_args()
    if args.run:
        run(args.run)
        return
    if args.collect:
        collect(args.collect, args.archive)
    print(json.dumps(replay(args.archive), indent=2))


if __name__ == '__main__':
    main()
