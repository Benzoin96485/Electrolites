"""DMRG convergence on a localized open chain of hydrogen atoms.

    python -m benchmarks.dmrg --bonds 16 32 64 128 --threads 2

Each point starts from a separately generated MPS. No determinant space is
formed. See docs/M4_DMRG.md for small exact controls and interpretation.
"""
import argparse
import json
from math import comb
import time

import numpy as np
from pyscf import ao2mo, gto, scf

from electrolites.dmrg import DMRGCI


def chain(n=16, distance=1.15):
    """Orthogonalized atomic 1s orbitals in chain order, with distances in Å."""
    mol = gto.M(atom=[('H', (0., 0., distance*i)) for i in range(n)],
                basis='sto-3g', spin=n % 2, verbose=0)
    s = mol.intor_symmetric('int1e_ovlp')
    w, u = np.linalg.eigh(s)
    c = (u / np.sqrt(w)) @ u.T
    h = c.T @ scf.hf.get_hcore(mol) @ c
    g = ao2mo.full(mol, c, compact=False).reshape((n,)*4)
    return mol, h, g, mol.energy_nuc()


def benchmark(bonds, n=16, threads=2, cutoff=1e-18, **kwargs):
    mol, h, g, core = chain(n)
    for bond in bonds:
        start = time.perf_counter()
        solver = DMRGCI(mol, n_threads=threads, bond_dim=bond, max_cycle=14, one_site=5,
                        cutoff=cutoff, conv_tol=1e-9, strict=False, **kwargs)
        energy, root = solver.kernel(h, g, n, mol.nelec, ecore=core)
        d, pair = solver.make_rdm12(root, n, mol.nelec)
        series = solver.history
        t = series.two_site_sweeps
        yield dict(orbitals=n, determinants=comb(n, n//2)**2, threads=threads,
                   bond_dim=bond, cutoff=cutoff, energy=energy, spin_square=root.spin_square,
                   electrons=float(d.trace()), pairs=float(np.einsum('pprr', pair)),
                   energy_rdm=float((h*d).sum()+.5*(g*pair).sum()+core),
                   last_two_site=float(series.energies[t-1, 0]),
                   last_error=float(series.errors[0]), discarded=series.discarded_weight,
                   converged=solver.converged, seconds=time.perf_counter()-start)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bonds', nargs='+', type=int, default=[16, 32, 64, 128])
    p.add_argument('--n', type=int, default=16)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--cutoff', type=float, default=1e-18)
    for row in benchmark(**vars(p.parse_args())):
        print(json.dumps(row), flush=True)
