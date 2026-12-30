"""ORCA 7.0.0 displacement restart control on H₂O.

python -m benchmarks.vpt2_restart_orca /scratch/new-directory --orca /path/to/orca
python -m benchmarks.vpt2_restart_orca /scratch/new-directory --extract
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from benchmarks.vpt2 import DATA, molecule
from benchmarks.vpt2_zpe import _field, _read_hessian, _read_job, _tensor
from electrolites.anharmonic import CM

CASES = {'initial': .05, 'resume': .05, 'changed': .1, 'fresh': .1,
         'centre': .1, 'paired': .1, 'single': .1, 'both': .1}
REUSE = dict(resume=[1, 2, 3], changed=[1, 2, 3], centre=[], paired=[1, 2],
             single=[3], both=[1, 2, 3, 4])


def deck(step):
    row = json.loads(DATA.read_text())['cases']['h2o']
    mol = molecule(row)
    xyz = '\n'.join(mol.atom_symbol(a)+' '+' '.join(f'{c:.14f}' for c in x)
                    for a, x in enumerate(mol.atom_coords(unit='Angstrom')))
    return (f"! RHF {row['basis']} NORI ExtremeSCF NoAutoStart VPT2\n"
            f"%vpt2\n AnharmDisp {step}\n FermiThreshold 10\n PrintLevel 2\nend\n"
            f"%scf MaxIter 220 end\n* xyz 0 1\n{xyz}\n*\n")


def run(root, exe):
    root.mkdir(parents=True, exist_ok=True)
    for key in CASES:
        folder = root/key
        folder.mkdir()
        (folder/'calc.inp').write_text(deck(CASES[key]))
        if key in REUSE:
            for suffix in ['']+[f'_D{i:03d}' for i in REUSE[key]]:
                filename = 'calc'+suffix+'.hess'
                shutil.copyfile(root/'initial'/filename, folder/filename)
        print('running', key, flush=True)
        with (folder/'calc.out').open('w') as stream:
            subprocess.run([str(exe), 'calc.inp'], cwd=folder, check=True,
                           stdout=stream, stderr=subprocess.STDOUT)


def _displacements(folder):
    files = [_read_hessian(folder/f'calc_D{i:03d}.hess') for i in range(1, 7)]
    return tuple(map(np.array, zip(*files)))


def reconstruct(folder, step, d, text):
    """Use only the sampled Cartesian coordinates and Hessians for the projection."""
    x0, h0 = _read_hessian(folder/'calc.hess')
    x, h = _displacements(folder)
    directions = np.repeat(d, 2, axis=0)
    delta = (x-x0).reshape(6, 9)
    actual = (directions*delta).sum(axis=1)/(directions**2).sum(axis=1)
    np.testing.assert_allclose(delta, actual[:, None]*directions, atol=5.e-11, rtol=0.)
    # Form the central stencils at the nominal input step, including
    # samples whose recorded geometries reveal a different displacement.
    cubic = d @ ((h[::2]-h[1::2])/(2*step)) @ d.T*CM
    cubic = (cubic+cubic.transpose(1, 0, 2)+cubic.transpose(2, 1, 0))/3
    q = d @ ((h[::2]+h[1::2]-2*h0)/step**2) @ d.T*CM
    semi = np.einsum('ijj->ij', q)
    semi = .5*(semi+semi.T)
    reported = np.einsum('iij->ij', _tensor(text, 'Semi-quartic'))
    print('  measured steps', actual, 'cubic 222', cubic[1, 1, 1],
          'quartic 2222', reported[1, 1])
    print('  max cubic and semidiagonal reconstruction errors',
          abs(cubic-_tensor(text, 'Cubic')).max(), abs(semi-reported).max())


def extract(root):
    records = {}
    coords, _ = _displacements(root/'fresh')
    d = (coords[::2]-coords[1::2]).reshape(3, 9)/(2*CASES['fresh'])
    for key, step in CASES.items():
        folder = root/key
        out = _read_job(folder, deck(step))
        text = (folder/'calc.vpt2').read_text()
        record = _field(text)
        table = out.split('Fundamental transitions [1/cm]')[1].split('Zero-point')[0]
        entries = re.findall(r'^\s*\d+\s+[\d.]+\s+([\d.]+)\s+[-\d.]+\s*$', table, re.M)
        assert len(entries) == 3
        record['fundamentals'] = list(map(float, entries))
        records[key] = record
        count = out.count('Calculating Hessian on displaced geometry')
        print(key, 'h', step, 'new displacements', count, 'fundamentals', record['fundamentals'])
        reconstruct(folder, step, d, text)
    for b in CASES:
        if b == 'fresh':
            continue
        a = 'initial' if b == 'resume' else 'fresh'
        for k in ('cubic_cm', 'quartic_iijj_cm', 'fundamentals'):
            delta = np.subtract(records[a][k], records[b][k])
            print(a, b, k, 'max absolute difference', abs(delta).max())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--orca', type=Path)
    group.add_argument('--extract', action='store_true')
    args = p.parse_args()
    if args.orca:
        run(args.directory, args.orca.resolve())
    extract(args.directory)


if __name__ == '__main__':
    main()
