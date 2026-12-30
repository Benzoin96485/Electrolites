"""Check DLPNO DIIS on a rotated, half-filled triply degenerate shell.

The previous largest-error policy can be replayed without a second checkout.
The failing subset varies with eigensolver phases and threading. All roots
must agree with canonical density-fitted UCCSD at the same geometry.
"""
import argparse
from unittest.mock import patch

import numpy as np
from pyscf import gto, scf
from pyscf.cc import dfuccsd

from electrolites.dlpno import ref_rhf
from electrolites.dlpno.reference_cpu import CPUUDLPNO


AUX = 'cc-pvdz-ri'
FULL = dict(T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PAIRS=0., T_CUT_DO_IJ=-1., T_CUT_PRE=0.,
            T_CUT_PAIRS_MP2=0., T_CUT_DO_UV=-1., T_CUT_PNO=0., T_CUT_PNO_MP2=0.,
            T_CUT_TRACE=0., T_CUT_ENERGY=0., T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0.,
            MIN_PNOS=1, T_CUT_PNO_DIAG_SCALE=1., E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-9,
            S_CUT=1e-11)
CASES = [(1.08, 220, 8), (1.267, 220, 8), (1.003, 240, 8), (1.212, 240, 8),
         (1.212, 230, 4), (.71, 220, 8)]


def solve(mf, c, size):
    s = CPUUDLPNO(mf, pno='tight', triples=None, auxbasis=AUX, reference='rohf',
                  frozen_core=False, c_lmo=c, MAXITER=50, DIIS_MAX_VECS=size, **FULL)
    s.kernel()
    return s.e['ccsd'], s.ccsd_iterations


def check(radius, seed, size, replay):
    atom = [('H', x) for x in radius*np.vstack([np.eye(3), -np.eye(3)])]
    mol = gto.M(atom=atom, spin=3, charge=1, basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=150)
    assert mf.converged
    na, nb = mol.nelec
    rng = np.random.default_rng(seed)
    c = np.hstack([mf.mo_coeff[:, u] @ np.linalg.qr(rng.normal(size=(len(u), len(u))))[0]
                   for u in (range(nb), range(nb, na))])
    old = None
    if replay:
        with patch.object(ref_rhf, '_diis_evict', np.argmax):
            try:
                _, old = solve(mf, c, size)
            except RuntimeError as exc:
                if str(exc) != 'LCCSD did not converge':
                    raise
                old = 'stalled'
    e, steps = solve(mf, c, size)
    ref = dfuccsd.UCCSD(mf.to_uhf())
    ref.with_df.auxbasis = AUX
    ref.run(conv_tol=1.e-12, conv_tol_normt=1.e-10, max_cycle=150)
    print(radius, seed, size, old, steps, e, e-ref.e_corr, flush=True)
    assert ref.converged and abs(e-ref.e_corr) < 1.e-9


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay', action='store_true')
    p.add_argument('--series', type=int, choices=range(6))
    args = p.parse_args()
    cases = CASES
    if args.series is not None:
        n = args.series
        cases = [(round(.42+.011*i, 3) if i < 78 else .71,
                  220+(n % 3)*10, (8, 8, 8, 3, 4, 5)[n]) for i in range(80)]
    for case in cases:
        check(*case, replay=args.replay)
