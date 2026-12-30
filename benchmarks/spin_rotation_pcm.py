"""C-PCM spin-rotation and rotational g controls from ORCA 7.0.0.

    python -m benchmarks.spin_rotation_pcm --write-inputs DIR
    python -m benchmarks.spin_rotation_pcm --collect DIR
    python -m benchmarks.spin_rotation_pcm --tensors h2o_hf ho2_hf
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data import nist

from benchmarks import magnetizability as vacuum, magnetizability_pcm as pcm
from electrolites import magnetizability as mag

DATA = Path(__file__).with_name('data')/'spin_rotation_pcm_orca7.json'
MASS = {'H': 1.00782503223, 'O': 15.99491461957}  # ORCA Mass2016


def inputs():
    for name, row in json.loads(vacuum.DATA.read_text())['cases'].items():
        deck = row['input'].replace(' Mass2016', ' Mass2016 CPCM(Water) NoAutoStart')
        extra = '%cpcm num_leb 110 end\n%elprop Quadrupole true end\n'
        yield name, deck.replace('%scf ', extra+'%scf ')


def collect(work):
    cases = {}
    for name, deck in inputs():
        folder = work/name
        row = vacuum.parse(folder)
        out = (folder/'calc.out').read_text()
        cavity = (folder/'calc.cpcm').read_text()
        points = int(re.search(r'(\d+)\s+# Number of surface points', cavity)[1])
        n = int(re.search(r'(\d+)\s+# Number of Leb. points', cavity)[1])
        if row['input'] != deck or n != 110 or points <= 0:
            raise ValueError(f'unexpected input or cavity for {name}')
        if not re.search(r'Choice of electric origin\s+\.\.\. Center of mass', out):
            raise ValueError(f'unexpected quadrupole origin for {name}')
        constants = re.search(r'Rotational constants in MHz\s*:\s*(.+)', out)[1]
        prop = (folder/'calc.property.txt').read_text().splitlines()
        start = next(i for i, s in enumerate(prop) if '&quadTotal ' in s)
        if 'XX, YY, ZZ, XY, XZ, YZ' not in prop[start]:
            raise ValueError('unexpected Cartesian order')
        q = [float(line.split()[1]) for line in prop[start+3:start+9]]
        cases[name] = dict(row, points=points, num_leb=n, quadrupole=q,
                           rotational_constants=[float(x) for x in constants.split()])
    return dict(version='ORCA 7.0.0', cases=cases)


def reference_g(row, inertia):
    """Reconstruct g from the native total raw quadrupole and magnetizability."""
    xx, yy, zz, xy, xz, yz = row['quadrupole']
    q = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    t = np.eye(3)*q.trace()-q-4*np.array(row['magnetizability'])
    return nist.PROTON_MASS/nist.E_MASS*np.linalg.solve(inertia, t.T).T


def compare(row, *, gpu=False, tensors=False):
    mf = pcm.solve(row, gpu=gpu)
    if len(mf.with_solvent.surface['grid_coords']) != row['points']:
        raise ValueError('C-PCM surface grid differs from the reference')
    mol = mf.mol
    mass = np.array([MASS[mol.atom_symbol(i)] for i in range(mol.natm)])
    x = mol.atom_coords()
    r = x-np.average(x, weights=mass, axis=0)
    rr = r.T @ (mass[:, None]*r)
    inertia = nist.AMU2AU*(np.eye(3)*rr.trace()-rr)
    s, g = mag.spin_rotation(mf, mass=mass), mag.rotational_g(mf, mass=mass)
    gref = reference_g(row, inertia)
    ref = {key: np.array([row[key][str(i)] for i in s['atoms']])
           for key in ('nuclear', 'electronic', 'shielding')}
    # Undo the right contraction, interchange moment and field, then
    # contract again to diagnose the electronic index order in ORCA.
    swapped = (s['electronic'] @ inertia).swapaxes(1, 2) @ np.linalg.inv(inertia)
    delta = s['electronic']+ref['electronic']  # ORCA reports M = -C
    result = dict(energy=float(mf.e_tot)-row['energy'],
                  constants=abs(s['rotational_constants']-row['rotational_constants']).max(),
                  shielding=abs(s['shielding'].swapaxes(1, 2)-ref['shielding']).max(),
                  nuclear=abs(s['nuclear']+ref['nuclear']).max(),
                  electronic=abs(delta).max(),
                  electronic_isotropic=abs(delta.trace(axis1=1, axis2=2)).max()/3,
                  electronic_swapped=abs(swapped+ref['electronic']).max(),
                  rotational_g=abs(g['total']-gref).max())
    if tensors:
        result.update(spin=s['total'].tolist(), g=g['total'].tolist(), gref=gref.tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write-inputs', type=Path)
    group.add_argument('--collect', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--tensors', action='store_true')
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.write_inputs:
        for name, deck in inputs():
            folder = args.write_inputs/name
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'calc.inp').write_text(deck)
        return
    if args.collect:
        DATA.write_text(json.dumps(collect(args.collect), indent=1)+'\n')
        return
    cases = json.loads(DATA.read_text())['cases']
    for name in args.cases or cases:
        result = compare(cases[name], gpu=args.gpu, tensors=args.tensors)
        print(name, json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
