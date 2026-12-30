"""Eight H2 molecules, CAS(16,16), terminal p functions and sparse PT2.

    python -m benchmarks.dmrg_csf --gpu --cutoffs .003 .0003 .0001 .00003 .00001

The orbital optimization is run once. Each bond dimension has a fresh
MPS solve in a pair-adapted frame within that optimized space. The two
totals include the projected reference energy at the indicated threshold.
"""
import argparse
import json
import time

import numpy as np
from pyscf import mcscf
from scipy.linalg import polar

from benchmarks.dmrg_scf import optimize
from electrolites._population import host
from electrolites.dmrg import DMRGCI
from electrolites.dmrg_csf import DMRGCSFNEVPT2


def frame(mc, projected=True):
    """Pair the active orbitals, leaving the external space and order fixed."""
    n = mc.ncas
    mo = host(mc.mo_coeff).copy()
    if n % 2 or mc.ncore or sum(mc.nelecas) != n:
        raise ValueError('the benchmark requires neutral hydrogen pairs')
    a = mo[:, :n] @ np.kron(np.eye(n//2), np.array([[1., 1.], [1., -1.]])/np.sqrt(2))
    if projected:
        # Polar factors align the projected RHF occupied span and its
        # complement to the trial bonding and antibonding orbitals.
        s = mc.mol.intor_symmetric('int1e_ovlp')
        q = polar(a.T @ s @ host(mc._scf.mo_coeff)[:, :n//2])[0]
        u = polar(q @ q[::2].T)[0]
        v = polar(np.eye(n)[:, 1::2] - u @ u[1::2].T)[0]
        a = a @ np.stack([u, v], axis=2).reshape(n, n)
    mo[:, :n] = a
    return mo


def benchmark(gpu=False, threads=2, sites=16, bond=16, check_bonds=(32,),
              cutoffs=(.001, .0001), max_discarded=.005, max_det=200000,
              projected=True, metric_backend='auto'):
    if not 4 <= sites <= 16 or sites % 2:
        raise ValueError('sites must be even, between 4 and 16')
    row, mc = optimize(gpu, threads, bond, sites)
    yield dict(step='orbitals', sites=sites, **row)
    mo = frame(mc, projected)
    for dim in check_bonds:
        ref = mcscf.CASCI(mc._scf, sites, sites)
        ref.fcisolver = DMRGCI(mc.mol, bond_dim=dim, n_threads=threads, conv_tol=1.e-8)
        ref.canonicalization = False
        ref.kernel(mo)
        if not ref.converged:
            raise RuntimeError('incomplete fixed-orbital sweep')
        yield dict(step='mps', projected=projected, bond=dim, energy=ref.e_tot,
                   discarded=ref.fcisolver.history.discarded_weight)
        for cut in cutoffs:
            pt = DMRGCSFNEVPT2(ref, backend='gpu' if gpu else 'cpu', cutoff=cut,
                              max_det=max_det, max_discarded=max_discarded)
            pt.metric_backend = metric_backend
            t = time.perf_counter()
            pt.kernel()
            p = pt.projection
            if not pt.converged:
                raise RuntimeError('nonfinite perturbation energy')
            yield dict(step='pt', seconds=time.perf_counter()-t, bond=dim, cutoff=cut,
                       csfs=p.ncsf, configurations=p.nconfig, determinants=p.ndet,
                       interacting=pt.n_interacting, discarded=p.discarded_weight,
                       dm1=p.dm1_error, dm2=p.dm2_error, shift=p.energy_shift,
                       reference=pt.e_ref, fic=pt.e_corr, sc=pt.e_corr_sc,
                       total=pt.e_tot, total_sc=pt.e_tot_sc, timing=pt.timing,
                       metric_blocks=pt.metric_blocks,
                       classes=pt.e_class, classes_sc=pt.e_class_sc)
            del pt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--sites', type=int, default=16)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--bond', type=int, default=16)
    p.add_argument('--check-bonds', nargs='+', type=int, default=[32])
    p.add_argument('--cutoffs', nargs='+', type=float, default=[.001, .0001])
    p.add_argument('--max-discarded', type=float, default=.005)
    p.add_argument('--max-det', type=int, default=200000)
    p.add_argument('--metric-backend', choices=['auto', 'cpu', 'gpu'], default='auto')
    p.add_argument('--pair-only', dest='projected', action='store_false')
    for result in benchmark(**vars(p.parse_args())):
        print(json.dumps(result), flush=True)
