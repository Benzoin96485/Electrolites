"""Triplet-carbon orientation controls for the Skala Hessian benchmark."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from scipy.linalg import eigh

from electrolites import skala


def _orbitals(mol):
    """Prepare rotationally equivalent 1s, 2s and three 2p seeds."""
    s = mol.intor_symmetric('int1e_ovlp')
    # Use the most populated MINAO radial orbitals of each symmetry.
    h = -s @ scf.hf.init_guess_by_minao(mol) @ s

    def subspace(shell, axis, count):
        indices = [i for i, (_, _, label, m) in enumerate(mol.ao_labels(fmt=False))
                   if label.endswith(shell) and m == axis]
        mask = np.ix_(indices, indices)
        c = np.zeros((mol.nao, count))
        c[indices] = eigh(h[mask], s[mask])[1][:, :count]
        return c

    core = subspace('s', '', 2)
    p = np.hstack([subspace('p', a, 1) for a in 'xyz'])
    np.testing.assert_allclose(p.T @ s @ p, np.eye(3), atol=1.e-13)
    return core @ core.T, p, s @ p


def _measure(mf, dm, sp):
    energy = mf.kernel(dm0=dm)
    if not mf.converged:
        return dict(converged=False, energy=None, axis=None, cycles=mf.cycles)
    # The weakest principal component is normal to the occupied p plane.
    alpha, beta = mf.make_rdm1()
    occ, axes = np.linalg.eigh(sp.T @ (alpha-beta) @ sp)
    if occ[1] - occ[0] < .2:
        raise RuntimeError('ambiguous carbon spin-density axis')
    gaps = [e[o == 0].min()-e[o > 0].max() for e, o in zip(mf.mo_energy, mf.mo_occ)]
    return dict(converged=True, cycles=mf.cycles, energy=energy, gap=min(gaps), spin_populations=occ.tolist(),
                axis=axes[:, 0].tolist(), s2=float(mf.spin_square()[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--levels', type=int, nargs='+', default=[0, 1, 3])
    opts = parser.parse_args()
    mol = gto.M(atom='C 0 0 0', basis='def2-svp', spin=2, verbose=0)
    core, p, sp = _orbitals(mol)
    data = dict(basis='def2-svp', atom=mol.atom, spin=mol.spin, device=opts.device,
                versions={k: version(k) for k in ('torch', 'pyscf')}, cases={})
    mf = skala.ks(mol, opts.checkpoint, device=opts.device, level=0, with_d3=False)
    mf.conv_tol, mf.conv_tol_grad = 1.e-8, 1.e-7
    for level in opts.levels:
        mf.reset(mol)
        mf.grids.level = level
        records = {}
        for name, axis in (('default', None), ('100', [1, 0, 0]),
                           ('110', [1, 1, 0]), ('111', [1, 1, 1])):
            if axis is None:
                row = _measure(mf, mf.get_init_guess(), sp)
            else:
                normal = axis/np.linalg.norm(axis)
                alpha = core + p @ (np.eye(3)-np.outer(normal, normal)) @ p.T
                dm = np.stack((alpha, core))
                v = mf.get_veff(dm=dm)
                row = _measure(mf, dm, sp)
                row.update(seed_xc=v.exc, seed_non_xc=float(
                    np.sum(mf.get_hcore()*dm.sum(0)) + v.ecoul))
            print(level, name, row['energy'], row['axis'], row.get('seed_xc'), flush=True)
            records[name] = row
        data['cases'][level] = records
        opts.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
