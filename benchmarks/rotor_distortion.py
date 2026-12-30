"""Centrifugal distortion from a single equilibrium Hessian.

python -m benchmarks.rotor_distortion
python -m benchmarks.rotor_distortion --scf [--gpu] [--driver]
python -m benchmarks.rotor_distortion --run /scratch/fresh --orca /path/to/orca
python -m benchmarks.rotor_distortion --extract /scratch/fresh --save file.json
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf.data import nist

from benchmarks.vpt2 import DATA, molecule, reference
from benchmarks.vpt2_zpe import _field, _read_job
from electrolites import anharmonic as an

ARCHIVE = DATA.with_name('rotor_distortion_orca7.json')


def rows():
    data = json.loads(DATA.read_text())
    return {k: data['cases'][k] for k in ('h2o', 'nh2', 'h2co')} | {
        'hcn': data['pyvpt2']['cases']['hcn']}


def decks():
    for name, row in rows().items():
        mol = molecule(row)
        method = 'UHF' if mol.spin else 'RHF'
        xyz = '\n'.join(mol.atom_symbol(a)+' '+' '.join(f'{c:.14f}' for c in x)
                        for a, x in enumerate(mol.atom_coords(unit='Angstrom')))
        yield name, (f"! {method} {row['basis']} NORI ExtremeSCF NoAutoStart VPT2\n"
                     "%vpt2\n AnharmDisp 0.05\n FermiThreshold 10\n PrintLevel 2\nend\n"
                     f"%scf MaxIter 220 end\n* xyz 0 {mol.spin+1}\n{xyz}\n*\n")


def run(root, exe, inputs=None):
    root.mkdir(parents=True, exist_ok=True)
    for name, deck in (decks() if inputs is None else inputs):
        folder = root/name
        folder.mkdir()
        (folder/'calc.inp').write_text(deck)
        print('running', name, flush=True)
        with (folder/'calc.out').open('w') as stream:
            subprocess.run([str(exe), 'calc.inp'], cwd=folder, check=True,
                           stdout=stream, stderr=subprocess.STDOUT)


def extract(root, inputs=None):
    """Require the echoed deck and normal termination and preserve all 81 slots."""
    records = {}
    for name, deck in (decks() if inputs is None else inputs):
        folder = root/name
        out = _read_job(folder, deck)
        text = (folder/'calc.vpt2').read_text()
        field = _field(text)
        rows = out.split('Tau [cm-1]')[1].splitlines()[1:82]
        raw = np.array([line.split() for line in rows], float)
        if raw.shape != (81, 5) or not np.array_equal(
                raw[:, :-1], np.indices((3,)*4).reshape(4, -1).T):
            raise ValueError(f'incomplete tensor in {folder}')
        tau = raw[:, -1]
        if name != 'hcn' and not np.isfinite(tau).all():
            raise ValueError(f'nonfinite distortion tensor in {folder}')
        records[name] = dict(input=deck, tau_cm=[float(t) if np.isfinite(t) else None for t in tau],
                             mass_amu_xyz_angstrom=field['mass_amu_xyz_angstrom'],
                             hessian_Eh_bohr2=field['hessian_Eh_bohr2'])
        if name != 'hcn':
            for key in ('R5', 'R6', 'sigma'):
                records[name][key] = float(re.search(
                    rf'^\s*{key}\s+([-+\d.]+e[-+]\d+)\s*$', out, re.M).group(1))
            for key in ('B_e', 'B_0'):
                line = re.search(rf'^{key}\s+([\d. \-]+)$', out, re.M)
                records[name][key] = list(map(float, line.group(1).split()))
            table = out.split('Fundamental transitions [1/cm]')[1].split('Zero-point')[0]
            freq = re.findall(r'^\s*\d+\s+[\d.]+\s+([-\d.]+)\s+[-\d.]+\s*$', table, re.M)
            if len(freq) != field['nmode']:
                raise ValueError(f'incomplete fundamentals in {folder}')
            records[name]['fundamentals'] = list(map(float, freq))
            inertia = text.split('# Inertia tensor')[1].split('#')[0].splitlines()[1:]
            a = np.array([line.split() for line in inertia if len(line.split()) == 3], float)
            records[name]['inertia1_sqrt_amu_A'] = a.reshape(field['nmode'], 3, 3).tolist()
            for choice in 'sa':
                text = out.split(choice+'-reduced')[1].split('a-reduced')[0]
                records[name][choice+'_cm'] = {
                    key: float(v) for key, v in re.findall(
                        r'^\s*([Dd]\w+)\s+([-+\d.]+e[-+]\d+)\s*$', text.split('...')[0], re.M)}
                if len(records[name][choice+'_cm']) != (8 if choice == 'a' else 5):
                    raise ValueError(f'incomplete {choice}-reduction in {folder}')
    return dict(version='ORCA 7.0.0', cases=records)


def decode(row):
    mass_xyz = np.asarray(row['mass_amu_xyz_angstrom'])
    n = len(mass_xyz)*3
    h = np.zeros((n, n))
    upper = np.triu_indices(n)
    h[upper] = h.T[upper] = row['hessian_Eh_bohr2']
    return mass_xyz[:, 1:]/nist.BOHR, mass_xyz[:, 0], h


def inertia_check(row):
    """Reconstruct native off-diagonal asymmetry without any fitted factors."""
    x, m, h = decode(row)
    reported = np.array(row['inertia1_sqrt_amu_A'])
    x = (x-m @ x/m.sum())*nist.BOHR
    mass = np.sqrt(m*nist.AMU2AU).repeat(3)
    # Retain small rigid-body admixtures from the unprojected Hessian.
    _, u = np.linalg.eigh(h/mass[:, None]/mass)
    u = u.T[-len(reported):].reshape(-1, len(m), 3)
    raw = np.einsum('a,iax,ay->ixy', np.sqrt(m), u, x)
    # In an exact Eckart frame raw equals its transpose. Compare both
    # the full derivative and the expression simplified with that identity.
    trace = np.einsum('ixx->i', raw)[:, None, None]*np.eye(3)
    reduced = 2*(trace-raw)
    sign = np.sign(np.einsum('iab,iab->i', reported, reduced))
    reduced *= sign[:, None, None]
    symmetric = .5*(reduced+reduced.swapaxes(1, 2))
    return (abs(reported-reduced).max(), abs(reported-symmetric).max(),
            abs(reported-reported.swapaxes(1, 2)).max())


def compare(data, scf=False, gpu=False, driver=False):
    from electrolites import rotor_distortion as rd

    for name, case in rows().items():
        row = data['cases'][name]
        x, m, h = decode(row)
        terms = rd.from_hessian(x, m, h)
        tau = np.array(row['tau_cm'], float).reshape((3,)*4)
        if name == 'hcn':
            print('hcn nonfinite entries on unsupported native linear path', (~np.isfinite(tau)).sum())
            tau = tau[1:, 1:, 1:, 1:]
        error = abs(tau-terms['tau']*an.CM).max()
        delta = abs(tau-tau.transpose(1, 0, 2, 3)).max()
        print(name, 'native Hessian, max difference and within-pair asymmetry (cm^-1)', error, delta)
        if 'DJ' in terms:
            print(name, 'linear DJ (cm^-1)', terms['DJ']*an.CM)
        else:
            print(name, 'inertia derivative differences, simplified vs full and asymmetry',
                  inertia_check(row))
        if scf:
            mf = reference(case, gpu=gpu)
            if gpu:
                import cupy as cp
                assert isinstance(mf.mo_coeff, cp.ndarray)
            kwargs = dict(gradient_tol=1.e-3 if name == 'hcn' else 1.e-5)
            result = rd.from_scf(mf, **kwargs)
            print(name, 'independent SCF, max difference (cm^-1)',
                  abs(tau-result['tau']*an.CM).max(),
                  'response residual', result['response_residual'], flush=True)
            if gpu:
                cpu = rd.from_scf(reference(case), **kwargs)
                print(name, 'CPU/GPU difference (cm^-1)',
                      abs(cpu['tau']-result['tau']).max()*an.CM, flush=True)
            if driver:
                raw = rd.from_hessian(mf.mol.atom_coords(), an._mass(mf.mol, None),
                                      mf.Hessian().kernel())
                print(name, 'default driver vs ORCA and checked response (cm^-1)',
                      abs(tau-raw['tau']*an.CM).max(),
                      abs(raw['tau']-result['tau']).max()*an.CM, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--run', type=Path)
    group.add_argument('--extract', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--scf', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--driver', action='store_true',
                        help='also compare the backend default Hessian solver')
    args = parser.parse_args()
    if args.run:
        if not args.orca:
            parser.error('--run requires an absolute path to ORCA using --orca')
        run(args.run, args.orca.resolve())
    root = args.run or args.extract
    data = extract(root) if root else json.loads(ARCHIVE.read_text())
    if args.save:
        args.save.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    compare(data, args.scf or args.gpu or args.driver, args.gpu, args.driver)


if __name__ == '__main__':
    main()
