"""Reproduce and audit the ORCA 7.0.0 pressure/TD input boundary.

python -m benchmarks.pressure_td_orca /scratch/new-td-pressure --execute
python -m benchmarks.pressure_td_orca /scratch/new-td-pressure --write records.json

Only exact decks are replayed. A changed version or an unexpected success
is reported for review rather than counted as a known input rejection.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from .pressure_hessian import CASES

DATA = Path(__file__).parent/'data'/'pressure_td_orca7.json'
CONTROL = ('water_vacuum', 'water_pbe_vacuum', 'nh2_pbe0_vacuum')
MOIST = ('water_rhf', 'water_rhf_pv', 'water_pv_only', 'nh2_uhf', 'water_pbe',
         'nh2_pbe0', 'water_cpcm', 'water_cpcm_only', 'water_negative')
KEYWORDS = {'p': 'PV(1GPa)', 'g': 'GOSTSHYP(1GPa)', 'c': 'CPCM(water)',
            'gc': 'CPCM(water) GOSTSHYP(1GPa)', 'pg': 'PV(1GPa) GOSTSHYP(1GPa)'}
REJECTION = ('moist_input.cpp, line 1235]: Error (ORCA/MOIST): '
             'CIS/TDDFT and ROCIS are not available with moist yet')


def displaced(atoms):
    """Two central steps in angstrom along each of the nine Cartesian axes."""
    lines = atoms.splitlines(keepends=True)
    for i in range(9):
        a, j = divmod(i, 3)
        row = lines[1+a].split()
        for k in (-2, -1, 1, 2):
            pos = row.copy()
            pos[1+j] = f'{float(row[1+j])+k*.0001:.8f}'
            text = lines.copy()
            text[1+a] = ' '.join(pos)+'\n'
            yield f'axis{i}_{k:+}', ''.join(text)


def inputs():
    """Yield unique label, expected response and exact input."""
    for case in (*MOIST, *CONTROL):
        text = CASES[case]['input'].replace('! ', '! NoFrozenCore NoSym ')
        if case in MOIST:
            yield case+'-scf', 'scf', text
        for driver in ('tda', 'full'):
            for request in ('sp', 'grad'):
                header, atoms = text.split('* xyz')
                if request == 'sp':
                    header = header.replace('EnGrad ', '')
                label = f'-{driver}-{request}'
                flag = 'true' if driver == 'tda' else 'false'
                block = (f'%tddft\n NRoots 5\n TDA {flag}\n IRoot 1\n ETol 1.e-11\n'
                         ' RTol 1.e-9\n MaxDim 30\nend\n')
                deck = header+block+'* xyz'+atoms
                yield case+label, 'reject-moist' if case in MOIST else 'vacuum', deck
                if case == 'water_vacuum':
                    if request == 'grad':
                        for exp in (8, 10, 12):
                            method = f'%method Z_Tol 1e-{exp} end\n'
                            tight = deck.replace('%scf', method+'%scf')
                            yield f'z{exp}'+label, 'vacuum-z', tight
                        for resid in (7, 10, 11, 12, 13, 14, 15, 16):
                            tuned = tight.replace('RTol 1.e-9', f'RTol 1.e-{resid}')
                            yield f'r{resid}'+label, 'vacuum-rtol', tuned
                        yield 'tight'+label, 'vacuum-rtol', tuned.replace('ETol 1.e-11', 'ETol 1.e-14')
                        for exp in (12, 13, 14, 15, 16):
                            yield f'e{exp}'+label, 'vacuum-etol', tight.replace('ETol 1.e-11', f'ETol 1.e-{exp}')
                            if exp != 14:
                                task = 'nonconvergence' if exp == 16 and driver == 'tda' else 'vacuum-etol'
                                yield f'er{exp}'+label, task, tuned.replace('ETol 1.e-11', f'ETol 1.e-{exp}')
                    else:
                        for tag, off in displaced(atoms):
                            yield tag+label, 'vacuum-displaced', header+block+'* xyz'+off
                    for key, kw in KEYWORDS.items():
                        prefix = 'plain_'+key
                        bare = deck.replace('! ', f'! {kw} ')
                        if label == '-tda-sp':
                            yield prefix+'-scf', 'scf', bare.replace(block, '')
                        yield prefix+label, 'cpcm' if key == 'c' else 'reject-keyword', bare
                        if key == 'c':
                            for flag in ('True', 'False'):
                                control = bare.replace('%tddft\n', f'%tddft\n LRCPCM 1\n CPCMEq {flag}\n')
                                yield prefix+'_'+flag+label, 'cpcm-matched', control
                        if key in ('p', 'g', 'gc'):
                            disabled = bare.replace('%tddft\n', '%tddft\n LRCPCM 0\n')
                            yield prefix+'_off'+label, 'reject-disabled', disabled


def run(folder, deck):
    folder.mkdir(exist_ok=False, parents=True)
    (folder/'calc.inp').write_text(deck)
    exe = Path(os.environ['ORCA_PATH']).resolve()/'orca'
    with (folder/'calc.out').open('w') as log:
        proc = subprocess.run([exe, 'calc.inp'], cwd=folder, timeout=600, stdout=log,
                              stderr=subprocess.STDOUT, check=False)
    (folder/'rc').write_text(str(proc.returncode))


def _replay(path, deck, output, record):
    """Rebuild A and B for ORCA's exported RHF orbitals and evaluate all five residuals."""
    from pyscf import scf
    from . import cas_xray

    data = json.loads((path/'calc.json').read_text())
    mol = cas_xray.molecule(deck, 'def2-svp')
    mf = scf.RHF(mol)
    mf.mo_coeff = c = cas_xray.orbitals(mol, data)
    mos = data['Molecule']['MolecularOrbitals']['MOs']
    mf.mo_energy = np.array([m['OrbitalEnergy'] for m in mos])
    mf.mo_occ = np.array([m['Occupancy'] for m in mos])
    fock = abs(c.T @ mf.get_fock() @ c-np.diag(mf.mo_energy)).max()
    if not fock < 2.e-8:
        raise ValueError('inconsistent ORCA orbital export')

    tda = record['mode'] == 'CIS'
    no, count = mol.nelectron//2, 5 if tda else 10
    nv = mol.nao-no
    size = no*nv
    dtype = np.dtype([('labels', '<6i4'), ('energy', '<2f8'), ('a', '<f8', (size,))])
    raw = (path/'calc.cis').read_bytes()
    header = [count, 0, no-1, no, mol.nao-1, -1, -1, -1, -1]
    if len(raw) != 36+count*dtype.itemsize or list(np.frombuffer(raw, '<i4', 9)) != header:
        raise ValueError(f'{path}: unsupported orbital window or layout')
    rows = np.frombuffer(raw, dtype, offset=36)
    e = np.array(record['excitation'])
    if not np.all(rows['labels'][:, 2] == 1) or max(abs(rows['energy'][:5, 0]-e)) > 1.e-10:
        raise ValueError('spin or excitation energy mismatch')
    p = rows['a'] if tda else rows['a'][::2]
    m = p if tda else rows['a'][1::2]
    np.testing.assert_allclose(p @ m.T, np.eye(5), rtol=0., atol=1.e-7)
    a, b = mf.TDHF().get_ab()
    a, b = a.reshape(size, size), b.reshape(size, size)
    x, y = (p+m)*.5, (p-m)*.5
    residual = x @ a+y @ b-e[:, None]*x
    if not tda:
        residual = np.hstack([residual, y @ a+x @ b+e[:, None]*y])
    norms = np.linalg.norm(residual, axis=1)
    reported = re.findall(r'Maximum residual norm\s*:\s*([.\d]+)', output)
    return dict(fock_error=float(fock), reported=float(reported[-1]),
                residual=norms.tolist(), iterations=len(reported))


def read(folder, name, category, deck):
    if (folder/'calc.inp').read_bytes() != deck.encode():
        raise ValueError(f'input mismatch in {name}')
    output = (folder/'calc.out').read_text()
    if not re.search(r'Program Version\s+7\.0\.0\s', output):
        raise ValueError(f'expected ORCA 7.0.0 for {name}')
    rc = int((folder/'rc').read_text())
    complete = 'ORCA TERMINATED NORMALLY' in output
    record = dict(category=category, sha256=sha256(deck.encode()).hexdigest(), rc=rc)
    if category.startswith('reject'):
        if (complete or rc != 55 or REJECTION not in output or 'TOTAL SCF ENERGY' in output
                or 'FINAL SINGLE POINT ENERGY' in output):
            raise ValueError(f'unexpected pressure TD behavior in {name}, inspect raw output')
        return record
    if category == 'nonconvergence':
        if (complete or rc != 0 or 'ORCA finished by error termination in CIS' not in output
                or 'CIS/TDA-DFT did not converge!' not in output):
            raise ValueError(f'changed convergence behavior for {name}')
        return record
    if rc or not complete or REJECTION in output:
        raise ValueError(f'failed control {name}')
    record['total'] = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-.\d]+)', output)[-1])
    if category == 'scf':
        return record
    prop = (folder/'calc.property.txt').read_text().split('$CIS_Energies')[1]
    e0 = float(re.search(r'&e0\s+\[.*?\]\s+(\S+)', prop)[1])
    mode = re.search(r'&mode\s+\[.*?\]\s+"([^"]+)"', prop)[1]
    if mode not in (('RPA', 'TD-DFT') if '-full-' in name else ('CIS', 'TDA')):
        raise ValueError(f'wrong solver in {name}')
    block = prop.split('&totalEnergy')[1].split('&Mult')[0]
    roots = re.findall(r'^\s*(\d+)\s+(-?\d\.\d+e[+-]\d+)\s*$', block, re.M)
    if [int(i) for i, _ in roots] != list(range(5)):
        raise ValueError(f'incomplete spectrum for {name}')
    energies = np.array([float(e) for _, e in roots])
    if (not np.isfinite(energies).all() or min(energies) <= e0
            or abs(energies[0]-record['total']) > 1.e-8):
        raise ValueError(f'inconsistent spectrum in {name}')
    record.update(mode=mode, ground=e0, excitation=(energies-e0).tolist())
    if category.startswith('cpcm'):
        eq = (name.endswith('-grad') if category == 'cpcm' else '_True-' in name)
        tag = 'equilibrium' if eq else 'non-equilibrium'
        if f'LR-CPCM ({tag})' not in output:
            raise ValueError(f'unexpected response regime for {name}')
        record['regime'] = tag
    if name.endswith('-grad'):
        if 'CARTESIAN GRADIENT' not in output:
            raise ValueError(f'missing gradient in {name}')
        rows = [s for s in (folder/'calc.engrad').read_text().splitlines() if not s.startswith('#')]
        if int(rows[0]) != 3 or abs(float(rows[1])-record['total']) > 1.e-8:
            raise ValueError(f'gradient energy mismatch in {name}')
        record['gradient'] = np.array(rows[2:11], dtype=float).reshape(3, 3).tolist()
        if category.startswith('vacuum-') or name.startswith('water_vacuum-'):
            record.update(_replay(folder, deck, output, record))
    return record


def audit(folder, execute=False):
    cases = {}
    for name, category, deck in inputs():
        path = folder/name
        if execute:
            run(path, deck)
            if name.endswith('-grad') and (category.startswith('vacuum-') or name.startswith('water_vacuum-')):
                config = {'MOCoefficients': True, 'BasisSet': True}
                (path/'calc.json.conf').write_text(json.dumps(config)+'\n')
                exe = Path(os.environ['ORCA_PATH']).resolve()/'orca_2json'
                with (path/'json.log').open('w') as out:
                    subprocess.run([exe, 'calc.gbw'], cwd=path, stdout=out, stderr=subprocess.STDOUT,
                                   check=True)
        cases[name] = read(path, name, category, deck)
    return dict(version='7.0.0', rejection=REJECTION, cases=cases)


def force(data, driver):
    """Differentiate ORCA total state energies without its Z-vector solver."""
    from .ormas import BOHR
    cases = data['cases']
    rows = []
    for i in range(9):
        def energy(k):
            return cases[f'axis{i}_{k:+}-{driver}-sp']['total']
        rows.append([(energy(k)-energy(-k))/(2*k*.0001)*BOHR for k in (2, 1)])
    a, b = np.array(rows).T.reshape(2, 3, 3)
    return (4*b-a)/3.


def validate(data):
    records = data['cases']
    counts = Counter()
    for name, category, deck in inputs():
        r = records[name]
        counts[category] += 1
        if (r['sha256'] != sha256(deck.encode()).hexdigest() or r['category'] != category
                or r['rc'] != (55 if category.startswith('reject') else 0)):
            raise ValueError(f'archived deck mismatch for {name}')
        if 'excitation' in r and name.endswith('-grad'):
            key = name.removesuffix('-grad')+'-sp'
            if category in ('vacuum-z', 'vacuum-rtol', 'vacuum-etol'):
                key = 'water_vacuum-'+key.split('-', 1)[1]
            ref = records[key]
            if category == 'cpcm':
                if (r['regime'], ref['regime']) != ('equilibrium', 'non-equilibrium'):
                    raise ValueError(f'wrong default dielectric regime for {name}')
                ref = records[name.replace('plain_c-', 'plain_c_True-')]
            np.testing.assert_allclose(r['excitation'], ref['excitation'], atol=2.e-8, rtol=0.)
        if category == 'cpcm' and name.endswith('-sp'):
            ref = records[name.replace('plain_c-', 'plain_c_False-')]
            np.testing.assert_allclose(r['excitation'], ref['excitation'], atol=2.e-8, rtol=0.)
    if (len(records) != sum(counts.values()) or data['version'] != '7.0.0'
            or data['rejection'] != REJECTION):
        raise ValueError('inconsistent metadata')
    return counts


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--write', type=Path)
    args = p.parse_args()
    data = audit(args.folder, args.execute)
    print(validate(data))
    if args.write:
        args.write.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+'\n')
