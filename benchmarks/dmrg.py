"""DMRG convergence on a localized open chain of hydrogen atoms.

    python -m benchmarks.dmrg --bonds 16 32 64 128 --threads 2

Each point starts from a separately generated MPS. No determinant space is
formed. See docs/M4_DMRG.md for small exact controls and interpretation.
"""
import argparse
import json
from math import comb
import os
from tempfile import TemporaryDirectory
import time

import numpy as np
from pyscf import ao2mo, gto, scf

from electrolites.dmrg import DMRGCI, fiedler_order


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


def check_fiedler(n=16):
    """Independent block2 ordering control in this standalone process."""
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    mol, h, g, _ = chain(n)
    with TemporaryDirectory(dir=os.environ.get('PYSCF_TMPDIR')) as td:
        driver = DMRGDriver(stack_mem=180000000, scratch=td, n_threads=1,
                            n_mkl_threads=1, mpi=None, symm_type=SymmetryTypes.SU2)
        driver.initialize_system(n_sites=n, n_elec=n, spin=mol.spin)
        for seed in range(10):
            u = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, n)))[0]
            hr = u.T @ h @ u
            gr = np.einsum('pqrs,pi,qj,rk,sl->ijkl', g, u, u, u, u, optimize=True)
            actual = fiedler_order(hr, gr)
            ref = np.asarray(driver.orbital_reordering(hr, gr))
            if not (np.array_equal(actual, ref) or np.array_equal(actual, ref[::-1])):
                raise AssertionError(f'ordering differs at seed {seed}')
            print(json.dumps(dict(seed=seed, sites=actual.tolist(), block2=ref.tolist())))


def benchmark(bonds, n=16, threads=2, cutoff=1e-18, ordering='chain', **kwargs):
    mol, h, g, core = chain(n)
    index = np.arange(n)
    if ordering in ('scrambled', 'fiedler'):
        index = np.r_[index[::2], index[1::2]]
        if ordering == 'fiedler':
            index = index[fiedler_order(h[np.ix_(index, index)], g[np.ix_(*([index]*4))])]
        h, g = h[np.ix_(index, index)], g[np.ix_(*([index]*4))]
    for bond in bonds:
        start = time.perf_counter()
        solver = DMRGCI(mol, n_threads=threads, bond_dim=bond, max_cycle=14, one_site=5,
                        cutoff=cutoff, conv_tol=1e-9, strict=False, **kwargs)
        energy, root = solver.kernel(h, g, n, mol.nelec, ecore=core)
        d, pair = solver.make_rdm12(root, n, mol.nelec)
        series = solver.history
        t = series.two_site_sweeps
        yield dict(orbitals=n, determinants=comb(n, n//2)**2, threads=threads,
                   ordering=ordering, sites=index.tolist(),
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
    p.add_argument('--ordering', choices=['chain', 'scrambled', 'fiedler'], default='chain')
    p.add_argument('--check-fiedler', action='store_true')
    options = vars(p.parse_args())
    if options.pop('check_fiedler'):
        check_fiedler(options['n'])
    else:
        for row in benchmark(**options):
            print(json.dumps(row), flush=True)
