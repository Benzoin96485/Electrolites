"""Matched-orbital, ground-state multi-level DLPNO checks on a single GPU."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
from pyscf import gto, lib, mp, scf

from electrolites.dlpno import setup as su
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
from electrolites.dlpno_mp2 import DLPNO_MP2

GEOMS = Path(__file__).parent / 'molecules'
WATER = 'O 0 0 0; H 0 0 .96; H .93 0 -.24; O 0 0 2.9; H .8 .4 3.3; H -.8 .4 3.3'
# The anion uses the neutral CuCl2 coordinates (a vertical test).
SYSTEMS = {
    'water': (WATER, 0, 0, [0, 1, 2]),
    'water_oh': (WATER.rsplit(';', 1)[0], 0, 1, [0, 1, 2]),
    'cucl2': ('tmc_cucl2.xyz', 0, 1, [0]),
    'cucl2_minus': ('tmc_cucl2.xyz', -1, 0, [0]),
    'ferrocene': ('tmc_ferrocene.xyz', 0, 0, [0]),
    'alanine': ('alanine_dipeptide.xyz', 0, 0, [0, 1, 2, 10, 11, 12]),
}
AUX = 'def2-svp-ri'


def run(system, method):
    t = perf_counter()
    geom, charge, spin, first = SYSTEMS[system]
    if geom.endswith('.xyz'):
        geom = str(GEOMS / geom)
    mol = gto.M(atom=geom, charge=charge, spin=spin, basis='def2-svp', verbose=0)
    fragments = [first, sorted(set(range(mol.natm)) - set(first))]
    mf = (scf.ROHF if spin else scf.RHF)(mol).density_fit(auxbasis='def2-universal-jkfit')
    mf.max_cycle = 150
    mf.run(conv_tol=1e-11)
    if not mf.converged:
        raise RuntimeError(f'{system} SCF did not converge')
    t1 = perf_counter()
    nc, nd = su.count_frozen_core(mol), mol.nelec[1]
    lm = su.localize(mol, mf.mo_coeff[:, nc:nd], 'boys', 1e-12, mf)
    lm = np.column_stack((lm, mf.mo_coeff[:, nd:nd+spin]))
    t2 = perf_counter()
    canonical = None
    if not spin and method == 'mp2':
        ref = mp.dfmp2.DFMP2(mf, frozen=nc)
        ref.with_df.auxbasis = AUX
        canonical = float(ref.kernel(with_t2=False)[0])
        del ref
    driver = DLPNO_MP2 if method == 'mp2' else DLPNO_CCSD_T
    kw = dict(auxbasis=AUX, verbose=0, c_lmo=lm)
    if method != 'mp2':
        kw['triples'] = None if method == 'ccsd' else method
    print('REFERENCE', system, method, mol.nao, mf.e_tot, canonical,
          'SCF/LMO/reference s', t1-t, t2-t1, perf_counter()-t2, flush=True)
    both = {(0, 0): 'tight', (1, 0): 'tight', (1, 1): 'tight'}
    mixed = {(0, 0): 'tight', (1, 0): 'normal'}
    for name, opt in (
        ('plain_tight', dict(pno='tight')),
        ('loose', dict(pno='loose', fragments=fragments)),
        ('mixed', dict(pno='loose', fragments=fragments, pair_levels=mixed)),
        ('tight', dict(pno='loose', fragments=fragments, pair_levels=both)),
    ):
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        cp.cuda.Device().synchronize()
        t0 = perf_counter()
        d = driver(mf, **kw, **opt)
        d.kernel()
        cp.cuda.Device().synchronize()
        wall = perf_counter()-t0
        s = d.solver
        ledger = d.fragment_energies
        if name == 'plain_tight':
            tight = dict(d.e)
        if name == 'tight':
            for key in tight:
                np.testing.assert_allclose(d.e[key], tight[key], rtol=0., atol=1e-8, err_msg=key)
        err = None
        if ledger is not None:
            err = ledger.e_corr-d.e_corr
            assert abs(err) < 1e-10
            for key, mat in ledger.pair_terms.items():
                assert abs(mat.sum()-d.e[key]) < 1e-10, key
        ranks = [x.shape[1] for x in (s.Xpno if spin else s.X)]
        print('RESULT', json.dumps(dict(system=system, method=method, name=name, wall=wall,
              stages=s.timings, energy=d.e_corr, delta_tight=d.e_corr-tight['corr'],
              delta_canonical=None if canonical is None else d.e_corr-canonical,
              reconstruction=err, nordered=len(ranks), nstrong=int(sum(s.strong)), rank=sum(ranks),
              lmos=None if ledger is None else np.bincount(ledger.lmo_fragments, minlength=2).tolist(),
              fragment_pairs=None if ledger is None else ledger.pairs.tolist())), flush=True)
        del d, s


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=SYSTEMS)
    parser.add_argument('--method', default='mp2', choices=['mp2', 'ccsd', 't0', 't1'])
    args = parser.parse_args()
    print(cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), lib.num_threads(), 'threads')
    run(args.system, args.method)
