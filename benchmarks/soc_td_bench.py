"""Time restricted SOC-TDA or SOC-TDHF from the same host SCF reference."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from pyscf import gto, lib, scf

from electrolites import soc_td


def reference(name):
    data = json.loads((Path(__file__).parent / 'data/soc_td_orca7.json').read_text())
    atom = data[name]['tda']['input'].split('xyz 0 1')[1].split('*')[0]
    mol = gto.M(atom=atom, basis='def2-svp', verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-8, 150
    mf.kernel()
    if not mf.converged:
        second = mf.newton().run(mf.mo_coeff, mf.mo_occ)
        if not second.converged:
            raise RuntimeError('RHF did not converge')
        mf.mo_coeff, mf.mo_occ = second.mo_coeff, second.mo_occ
        mf.e_tot, mf.converged = second.e_tot, second.converged
    # Use the Fock matrix of the *final* density for each channel.
    fock = mf.get_fock(dm=mf.make_rdm1())
    mf.mo_energy, mf.mo_coeff = mf.canonicalize(mf.mo_coeff, mf.mo_occ, fock=fock)
    if np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock=fock)) > 1e-7:
        raise RuntimeError('RHF gradient too large')
    return mf, data[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=['h2o', 'h2co', 'tiocl2'])
    parser.add_argument('--backend', choices=['gpu', 'cpu'], default='cpu')
    parser.add_argument('--somf-device', choices=['cpu', 'gpu', 'auto'], default='auto')
    parser.add_argument('--solver', choices=['dense', 'iterative', 'auto'], default='dense')
    parser.add_argument('--reps', type=int, default=2)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error('reps must be positive')
    t0 = perf_counter()
    mf, refs = reference(args.system)
    scf_s = perf_counter()-t0
    gpu = None
    if args.backend == 'gpu':
        import cupy as cp
        mf = mf.to_gpu()
        gpu = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    for tag, ref in refs.items():
        baseline = None
        for i in range(args.reps):
            start = perf_counter()
            r = soc_td.run(mf, nroots=4, tda=tag == 'tda', solver=args.solver,
                           somf_device=args.somf_device)
            wall = perf_counter()-start
            if i:
                np.testing.assert_allclose(r.energies, baseline.energies, rtol=0, atol=1e-8)
                np.testing.assert_allclose(r.oscillator_strengths, baseline.oscillator_strengths,
                                           rtol=0, atol=1e-8)
            else:
                baseline = r
            report = dict(system=args.system, nao=mf.mol.nao, model=tag, gpu=gpu,
                          threads=lib.num_threads(), run=i+1, scf_s=scf_s, rhf_e=mf.e_tot,
                          post_s=wall, **r.metadata, levels_cm=r.levels_cm.tolist(),
                          dlevel_cm=max(abs(r.levels_cm - ref['levels_cm'])),
                          df=max(abs(r.oscillator_strengths - ref['strengths'])),
                          process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            print('RESULT ' + json.dumps(report), flush=True)
            scf_s = 0.


if __name__ == '__main__':
    main()
