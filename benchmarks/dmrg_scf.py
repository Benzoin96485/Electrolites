"""DMRG-CASSCF(16,16) for eight hydrogen pairs with a terminal p shell.

    python -m benchmarks.dmrg_scf [--gpu]

The orbital frame starts in symmetric-orthogonalized AO order. Report
a larger-M single point independently at the final geometry and orbitals.
"""
import argparse
import json
import time

import numpy as np
from pyscf import gto, mcscf, scf

from electrolites.dmrg import DMRGCI


def optimize(gpu=False, threads=2, bond=16, n=16):
    """Return the reference metrics and orbitals for subsequent fixed-CAS runs."""
    basis = {'H': 'sto-3g', 'H1': gto.basis.load('sto-3g', 'H') + [[1, [.6, 1.]]]}
    atom = [('H' if i < n-1 else 'H1', (0., 0., 3.1*(i//2) + .80*(i % 2))) for i in range(n)]
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError('RHF did not converge')
    s = mf.get_ovlp()
    w, u = np.linalg.eigh(s)
    mo = (u / np.sqrt(w)) @ u.T
    if gpu:
        from electrolites import casscf_gpu
        mc = casscf_gpu.CASSCF(mf, n, n, density_fit=False)
        eris = casscf_gpu.STATS['eris']
    else:
        mc = mcscf.CASSCF(mf, n, n)
    mc.fcisolver = DMRGCI(mol, bond_dim=bond, max_cycle=7, one_site=2, conv_tol=2e-7,
                           n_threads=threads, max_memory=512)
    mc.conv_tol = 1e-7
    mc.conv_tol_grad = 2e-4
    mc.max_cycle_macro = 12
    mc.max_cycle_micro = 5
    mc.canonicalization = False
    start = time.perf_counter()
    iterations = {}

    def record(env):
        if 'de' in env and 'norm_gorb0' in env:
            iterations.setdefault(int(env['imacro']), float(env['e_tot']))

    mc.callback = record
    mc.mc2step(mo)
    dt = time.perf_counter() - start
    if not mc.converged or not mc.fcisolver.converged:
        raise RuntimeError('incomplete orbital or MPS convergence')
    changes = np.linalg.norm(mo[:, n:].T @ s @ mc.mo_coeff[:, :n])
    row = dict(gpu=gpu, bond=bond, seconds=dt, energy=mc.e_tot, initial=iterations[1],
               macro=max(iterations), gradient=np.linalg.norm(mc.get_grad()),
               mixing=changes, discarded=mc.fcisolver.history.discarded_weight,
               last_error=float(mc.fcisolver.history.errors[0]), spin_square=mc.ci.spin_square,
               electrons=float(np.einsum('pq,qp', mc.make_rdm1(), s)))
    if gpu:
        row['gpu_integral_builds'] = casscf_gpu.STATS['eris']-eris
        if not row['gpu_integral_builds']:
            raise RuntimeError('GPU integral builder unused')
    return row, mc


def benchmark(gpu=False, threads=2, bond=16, check_bond=32):
    row, mc = optimize(gpu, threads, bond)
    yield row
    mol, n = mc.mol, mc.ncas
    check = mcscf.CASCI(mc._scf, n, n)
    check.fcisolver = DMRGCI(mol, bond_dim=check_bond, n_threads=threads)
    check.canonicalization = False
    check.kernel(mc.mo_coeff)
    yield dict(bond=check_bond, fixed_orbitals=True, energy=check.e_tot,
               discarded=check.fcisolver.history.discarded_weight,
               last_error=float(check.fcisolver.history.errors[0]),
               delta=check.e_tot - mc.e_tot)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--bond', type=int, default=16)
    p.add_argument('--check-bond', type=int, default=32)
    for result in benchmark(**vars(p.parse_args())):
        print(json.dumps(result), flush=True)
