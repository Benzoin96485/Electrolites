"""Check CoF2 orbital orientation effects without rerunning SCF.

    python -m benchmarks.smartscf_axis
    python -m benchmarks.smartscf_axis --recompute [--save OUTPUT.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import scf
from pyscf.dft import gen_grid
from pyscf.gto.mole import ao_rotation_matrix
from scipy.spatial.transform import Rotation

from benchmarks.smartscf_hard import CASES, build

DATA = Path(__file__).with_name('data')/'smartscf_axis.json'
SPEC = CASES['cof2_uks']


def scan(occupied, levels=(3, 5, 7), angles=(0., 11.25, 45., 90.)):
    """Rigidly rotate the two occupied orbital sets around the molecular axis."""
    mol = build(SPEC, False).mol
    hf = scf.UHF(mol)
    s = hf.get_ovlp()
    blocks = [np.asarray(c, dtype=float) for c in occupied]
    if len(blocks) != 2 or any(c.shape != (mol.nao, n) for c, n in zip(blocks, mol.nelec)):
        raise ValueError('expected occupied alpha and beta orbitals of quartet CoF2')
    densities = []
    for angle in angles:
        u = ao_rotation_matrix(mol, Rotation.from_euler('z', angle, degrees=True).as_matrix())
        c = [u@block for block in blocks]
        ortho = max(float(np.max(abs(b.T@s@b-np.eye(b.shape[1])))) for b in c)
        if not np.isfinite(ortho) or ortho > 1.e-8:
            raise ValueError('occupied orbitals must be orthonormal in the AO metric')
        dm = np.stack([b@b.T for b in c])
        # Full HF exchange provides a separate, grid-free invariant.
        densities.append((angle, dm, ortho, float(hf.energy_tot(dm=dm))))

    rows = []
    for level in levels:
        for prune in (True, False):
            mf = build(SPEC, False)
            mf.grids.level = level
            mf.grids.prune = gen_grid.nwchem_prune if prune else None
            mf.small_rho_cutoff = 0.
            for angle, dm, ortho, hf_energy in densities:
                v = mf.get_veff(dm=dm)
                energy = mf.energy_tot(dm=dm, vhf=v)
                rows.append(dict(level=level, prune=prune, grid=len(mf.grids.weights), angle=angle,
                                 energy=float(energy), exc=float(v.exc), hf_energy=hf_energy,
                                 ortho=ortho))
    return rows


def report(rows):
    zero = {(r['level'], r['prune']): r for r in rows if r['angle'] == 0.}
    print('  Level   Prune    Points    Angle    ΔE (µEh)   ΔEXC (µEh)    ΔEHF (µEh)')
    for r in rows:
        level, prune = r['level'], r['prune']
        ref = zero[level, prune]
        changes = [1.e6*(r[k]-ref[k]) for k in ('energy', 'exc', 'hf_energy')]
        print(f"{level:7d} {str(prune):>7s} {r['grid']:9d} {r['angle']:8.2f} "
              + ' '.join(f'{x:+12.6f}' for x in changes))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, default=DATA)
    cli.add_argument('--recompute', action='store_true')
    cli.add_argument('--save', type=Path)
    opts = cli.parse_args()
    data = json.loads(opts.data.read_text())
    if opts.recompute:
        data = dict(basis='def2-svp', spec=SPEC, units='Eh', occupied=data['occupied'],
                    rows=scan(data['occupied']))
    if opts.save:
        opts.save.write_text(json.dumps(data, allow_nan=False, indent=1)+'\n')
    report(data['rows'])
