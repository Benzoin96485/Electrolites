"""Compare standalone MP2 with the same LMP2 solve after full CC integral setup."""
import argparse
import gc
import json
from pathlib import Path
import resource
from time import perf_counter

import cupy as cp
import numpy as np
from pyscf import gto, lib, scf

from electrolites.dlpno_mp2 import DLPNO_MP2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=['alanine_dipeptide', 'tmc_cucl2', 'glycine'])
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--rohf', action='store_true', help='use ROHF instead of UHF/QRO for CuCl2')
    args = parser.parse_args()
    if args.reps < 1:
        parser.error('reps must be positive')
    geom = Path(__file__).parent / 'molecules' / (args.system + '.xyz')
    t = perf_counter()
    mol = gto.M(atom=str(geom), basis='def2-svp', spin=int(args.system == 'tmc_cucl2'), verbose=0)
    factory = scf.RHF if not mol.spin else (scf.ROHF if args.rohf else scf.UHF)
    mf = factory(mol).density_fit(auxbasis='def2-universal-jkfit').run(conv_tol=1e-11)
    assert mf.converged
    print('SCF', args.system, mf.e_tot, mol.nao, perf_counter()-t, 's', lib.num_threads(),
          'threads', cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), flush=True)
    # Fix the occupied subspaces and their rotation. Degenerate orbitals
    # can give different Boys solutions even for identical canonical MOs.
    from electrolites.dlpno import setup as su
    nc = su.count_frozen_core(mol)
    if mf.mo_occ.ndim == 2:
        from electrolites.dlpno.ref_uhf import qro
        C, nd, ns = qro(mf)
    else:
        C, nd, ns = mf.mo_coeff, mol.nelec[1], mol.spin
    lm = su.localize(mol, C[:, nc:nd], 'boys', 1e-12, mf)
    lm = np.column_stack((lm, C[:, nd:nd+ns]))
    ref = None
    for i in range(args.reps):
        for full in ((True, False) if i % 2 == 0 else (False, True)):
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            d = DLPNO_MP2(mf, auxbasis='def2-svp-ri', verbose=0, c_lmo=lm)
            if full:
                # Enable the CC integral set during setup only. Both paths
                # still return immediately after solving the MP2 equations.
                build = d.build_solver

                def build_full():
                    solver = build()
                    setup = solver.setup

                    def full_setup():
                        solver.stop_after = None
                        try:
                            setup()
                        finally:
                            solver.stop_after = 'mp2'
                    solver.setup = full_setup
                    return solver
                d.build_solver = build_full
            cp.cuda.Device().synchronize()
            t = perf_counter()
            d.kernel()
            cp.cuda.Device().synchronize()
            elapsed = perf_counter()-t
            s = d.solver
            if ref is None:
                ref = dict(d.e)
            for k in ref:
                np.testing.assert_allclose(d.e[k], ref[k], rtol=0, atol=1e-9)
            if not full:
                assert s.doi_uv is None and s.dfi.nbytes['ab'] == 0
                assert (s.dfi.qij is None) == (mol.spin == 0)
            print('RESULT', json.dumps(dict(system=args.system, full=full, rep=i, wall=elapsed,
                  energy=d.e_corr, error=abs(d.e_corr-ref['corr']), stages=s.timings,
                  rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  mib={k: v/2**20 for k, v in s.dfi.nbytes.items()})), flush=True)
            if full:
                del d.build_solver, s.setup, build_full, build
            del s, d


if __name__ == '__main__':
    main()
