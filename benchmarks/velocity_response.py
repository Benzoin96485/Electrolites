"""Verify momentum and length responses by complete ORCA 7 RPA sums.

    python -m benchmarks.velocity_response
    python -m benchmarks.velocity_response --run-orca DIR
    python -m benchmarks.velocity_response --collect DIR --write /tmp/spectra.json

All inputs, root counts and transition vectors are stored in the archive.
ORCA's dynamic PolarVelocity keyword is not required.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import dft, scf

from benchmarks._orca_property import read_array
from benchmarks.cas_xray import molecule
from electrolites import multipole


DATA = Path(__file__).parent/'data/velocity_orca7.json'


def run_orca(root, cases):
    for name, entry in cases.items():
        folder = root/name
        folder.mkdir(parents=True, exist_ok=False)
        (folder/'s.inp').write_text(entry['input'])
        with (folder/'s.out').open('w') as f:
            subprocess.run([Path(os.environ['ORCA_PATH']).resolve()/'orca', 's.inp'],
                           check=True, cwd=folder, stdout=f, stderr=subprocess.STDOUT)


def collect(folder):
    """Read complete singlet or spin-conserving spectra, including core excitations."""
    inp = (folder/'s.inp').read_text()
    out = (folder/'s.out').read_text()
    if not all(t in out for t in ('Program Version 7.0.0', 'SCF CONVERGED AFTER',
                                  'DAVIDSON DONE', 'ORCA TERMINATED NORMALLY')):
        raise ValueError(f'incomplete ORCA 7 RPA output {folder}')
    n = int(re.search(r'Dimension of the \(A\+B\)\(A-B\) eigenvalue problem\s+\.\.\.\s+(\d+)',
                      out)[1])
    mol = molecule(inp, inp.split()[2])
    expected = sum(k*(mol.nao-k) for k in mol.nelec[:2 if mol.spin else 1])
    if n != expected or n != int(re.search(r'NRoots\s+(\d+)', inp)[1]):
        raise ValueError(f'incomplete orbital or root space in {folder}')
    prop = (folder/'s.property.txt').read_text()
    cis = prop.split('$CIS_Energies')[1].split('$End')[0]
    e0 = float(re.search(r'&e0 .*?\]\s*(\S+)', cis)[1])
    energy = read_array(cis, 'totalEnergy', n, 1)-e0
    if np.any(energy < 1.e-8) or np.any(np.diff(energy) < -1.e-9):
        raise ValueError(f'check RPA stability or state ordering in {folder}')
    data = {}
    for panel in prop.split('$RPA_Absorption_Spectrum')[1:]:
        panel = panel.split('$End')[0]
        gauge = re.search(r'&Representation .+?\] "(\w+)"', panel)[1].lower()
        if gauge not in ('length', 'velocity') or gauge in data:
            raise ValueError(f'unexpected or duplicate absorption table in {folder}')
        states = read_array(panel, 'States', n, 4)
        if not np.array_equal(states[:, 2], np.arange(1, n+1)):
            raise ValueError('unexpected state labels')
        entries = read_array(panel, 'ExcitationEnergies', n, 11)
        vec = entries[:, 5::2]
        norm = np.sum(vec*vec, axis=1)
        strength = 2/3*norm*(energy if gauge == 'length' else 1/energy)
        if (np.any(entries[:, 6::2]) or not np.allclose(norm, entries[:, 4], atol=1.e-11)
                or not np.allclose(strength, entries[:, 3], atol=1.e-10)
                or not np.allclose(energy*27.2114, entries[:, 0], atol=2.e-6)):
            raise ValueError(f'check {gauge} transition moments in {folder}')
        data[gauge] = vec.tolist()
    if set(data) != {'length', 'velocity'}:
        raise ValueError(f'both absorption tables are required in {folder}')
    return dict(input=inp, energy=energy.tolist(), length=data['length'], momentum=data['velocity'])


def sos(case, freq, nroots=None):
    """Tensor sum over positive excitation energies, with optional explicit truncation."""
    e, r, p = [np.array(case[k])[:nroots] for k in ('energy', 'length', 'momentum')]
    weight = 2*e/(e**2-(freq*freq).real)
    # ORCA reports electronic dipoles (-r) and momentum with opposite
    # relative sign to our r and the real coefficient of <a|p|i>/i.
    v = -p/e[:, None]
    return dict(dipole_dipole=(r.T*weight) @ r, velocity=(p.T*weight) @ p,
                modified_velocity=(v.T*weight) @ v, length_velocity=(r.T*weight) @ v,
                velocity_static=(p.T*(2/e)) @ p)


def reference(case, level=4, gpu=False):
    inp = case['input']
    method, basis = inp.split()[1:3]
    mol = molecule(inp, basis)
    if method == 'HF':
        mf = scf.HF(mol)
    else:
        mf = dft.KS(mol, xc=method)
        mf.grids.level, mf.small_rho_cutoff = level, 0
    if gpu:
        mf = mf.to_gpu()
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=160)
    if not mf.converged:
        raise RuntimeError(f'unconverged SCF for {method} {basis}')
    return mf


def compare(case, gpu=False, level=4, freqs=(0., .04, .13j)):
    mf = reference(case, level, gpu)
    for freq in freqs:
        direct = multipole.polarizability(mf, freq, velocity=True)
        expected = sos(case, freq)
        errors = {key: float(abs(direct[key]-value).max()) for key, value in expected.items()}
        yield freq, errors, direct['sum_rule_error'], direct['velocity_residual']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-orca', type=Path)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=4)
    parser.add_argument('--cases', nargs='+')
    args = parser.parse_args()
    cases = json.loads(DATA.read_text())
    if args.cases:
        cases = {k: cases[k] for k in args.cases}
    if args.run_orca:
        run_orca(args.run_orca, cases)
    root = args.collect or args.run_orca
    if root:
        records = {name: collect(root/name) for name in cases}
        if any(v['input'] != cases[k]['input'] for k, v in records.items()):
            raise ValueError('collected RPA input differs from the requested case')
        cases = records
    if args.write:
        args.write.write_text(json.dumps(cases, indent=2)+'\n')
        return
    if args.gpu:
        import electrolites
        electrolites.enable('multipole')
    for name, case in cases.items():
        for z, errors, deviation, residual in compare(case, args.gpu, args.level):
            print(name, z, errors, 'sum rule', deviation, 'residual', residual, flush=True)


if __name__ == '__main__':
    main()
