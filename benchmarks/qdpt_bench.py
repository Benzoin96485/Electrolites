"""Time CASCI, SOMF, state interaction and magnetic operators.

Example (Linux, with external process-memory sampling):

  python benchmarks/dlpno_resource_monitor.py --interval .2 --output fe.json \
      -- python benchmarks/qdpt_bench.py fecl4 --backend gpu --reps 2
"""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from pyscf import gto, lib, scf

from electrolites import qdpt


def reference(system):
    root = Path(__file__).resolve().parent
    if system == 'fecl4':
        atom = str(root / 'molecules/tmc_fecl4.xyz')
        mol = gto.M(atom=atom, charge=-1, spin=5, basis='def2-svp', verbose=0)
        uhf = scf.UHF(mol).run(conv_tol=1e-10)
        if not uhf.converged:
            raise RuntimeError('UHF seed did not converge')
        dm0, roots = uhf.make_rdm1(), {2.5: 1, 1.5: 4, .5: 3}
    else:
        data = json.loads((root / 'data/qdpt_orca7.json').read_text())[system]
        n = data['spin']
        mol = gto.M(atom=data['atom_bohr'], unit='Bohr', spin=n, basis='def2-tzvp', verbose=0)
        dm0, roots = None, {n/2: 1, n/2-1: 3}
    mf = scf.ROHF(mol).run(dm0=dm0, conv_tol=1e-11)
    if not mf.converged:
        mf = mf.newton().run(mf.mo_coeff, mf.mo_occ)
    if not mf.converged:
        raise RuntimeError('ROHF did not converge')
    return mf, roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=['ch2', 'h2cn', 'fecl4'])
    parser.add_argument('--backend', choices=['gpu', 'cpu'], default='cpu')
    parser.add_argument('--spin-spin', choices=['same_spin', 'full'])
    parser.add_argument('--reps', type=int, default=2)
    args = parser.parse_args()
    if args.reps <= 0:
        parser.error('reps must be positive')
    t0 = perf_counter()
    mf, roots = reference(args.system)
    scf_s = perf_counter() - t0
    n = mf.mol.spin
    first = None
    for run in range(args.reps):
        start = perf_counter()
        r = qdpt.casci(mf, n, n, roots, backend=args.backend, somf_device=args.backend)
        if args.spin_spin:
            r = r.with_spin_spin(backend=args.backend, coupling=args.spin_spin)
        t1 = perf_counter()
        props = {}
        if args.spin_spin:
            direct = r.spin_spin_zfs()
            props.update(D_ss_cm=direct.D_cm, E_ss_cm=direct.E_cm)
        if args.system in ('ch2', 'fecl4'):
            d = r.zfs()
            props.update(D_cm=d.D_cm, E_cm=d.E_cm, residual_cm=d.residual_cm,
                         min_weight=d.min_weight)
        if n % 2:
            props['g'] = r.kramers_g()[0].tolist()
        props['dipole_au'] = r.dipole()[:, 0, 0].real.tolist()
        gpu = None
        if args.backend == 'gpu':
            import cupy as cp
            cp.cuda.Stream.null.synchronize()
            gpu = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
        t2 = perf_counter()
        result = dict(system=args.system, nao=mf.mol.nao, basis=mf.mol.basis,
                      ncas=n, roots=roots, components=len(r.labels), gpu=gpu,
                      threads=lib.num_threads(), run=run+1,
                      scf_s=scf_s if run == 0 else 0., rohf_e=mf.e_tot,
                      post_s=t2-start, properties_s=t2-t1, **r.metadata, **props,
                      levels_cm=r.levels_cm.tolist(),
                      process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if run:
            np.testing.assert_allclose(r.energies, first, atol=1e-8, rtol=0)
        else:
            first = r.energies
        print('RESULT ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
