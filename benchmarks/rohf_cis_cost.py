"""Time scalar ROHF response or ROCIS with synchronized stage boundaries."""
import argparse
from contextlib import ExitStack
import json
import os
import resource
from time import perf_counter
from unittest.mock import patch

from pyscf import gto, lib

from electrolites import rocis, rocis_soc, rohf_cis

SYSTEMS = {
    'nh2': ('N 0 0 0; H 0 .802 .614; H 0 -.803 .617', 1, 'def2-svp'),
    'ch2': ('C 0 0 0; H 0 .96 .56; H 0 -.96 .56', 2, 'def2-tzvp'),
    'ph2': ('P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962', 1, 'def2-svp'),
}


def measure(system, gpu, tda, fit, *, use_rocis=False, soc=False):
    if sum((use_rocis, tda, soc)) > 1:
        raise ValueError('choose only one of ROCIS, SOC or scalar TDA')
    driver = rocis_soc if soc else rocis if use_rocis else rohf_cis
    keys = (('_prepare', '_solve', 'transition_densities', '_properties') if use_rocis
            else ('_build', '_solve', '_sticks'))
    atom, spin, basis = SYSTEMS[system]
    mol = gto.M(atom=atom, spin=spin, basis=basis, verbose=0)
    if gpu:
        import cupy
        from gpu4pyscf import scf
        sync = cupy.cuda.runtime.deviceSynchronize
    else:
        from pyscf import scf

        def sync():
            pass

    def timed(module, name):
        func = getattr(module, name)

        def call(*args, **kwargs):
            sync()
            before = perf_counter()
            result = func(*args, **kwargs)
            sync()
            stages[name] = perf_counter()-before
            return result

        return patch.object(module, name, call)

    with ExitStack() as stack:
        if soc:
            stack.enter_context(timed(rocis, '_prepare'))
            keys = ('_roots', '_integrals', '_mix', 'core_holes', '_sticks')
        for key in keys:
            stack.enter_context(timed(driver, key))
        for run in range(2):
            stages = {}
            sync()
            start = perf_counter()
            mf = scf.ROHF(mol)
            if fit:
                mf = mf.density_fit(auxbasis='def2-universal-jkfit')
            mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)
            sync()
            ground = perf_counter()
            if soc and system == 'ph2':
                result = driver.l_edge(mf, (2, 4), nroots=11, higher=12)
            elif soc:
                result = driver.analyze(mf, nroots=6, higher=6, lower=6 if spin > 1 else 0,
                                        lower_space='complete')
            else:
                result = driver.analyze(mf, nroots=6, **({} if use_rocis else dict(tda=tda)))
            sync()
            end = perf_counter()
            if soc:
                size = dict(soc=True, csfs=[s['dimension'] for s in result['sectors'].values()],
                            levels=len(result['energies']), somf_device=result['somf_device'],
                            total_f=result['f_length'].sum())
            else:
                size = (dict(rocis=True, csfs=result['dimension'], dets=result['determinant_count'])
                        if use_rocis else dict(tda=tda, pairs=len(result['pairs'])))
                size['f_velocity'] = result['f_velocity'].tolist()
            yield dict(system=system, basis=basis, **size, fit=fit, run=run, pid=os.getpid(),
                       backend=result['backend'], threads=lib.num_threads(), nao=mol.nao,
                       scf=ground-start, stages=stages,
                       total=end-start, response=end-ground, workspace_mb=result['workspace_mb'],
                       peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                       pool_mib=cupy.get_default_memory_pool().total_bytes()/2**20 if gpu else 0,
                       scf_energy=float(mf.e_tot), energy=result['energy'].tolist(),
                       f_length=result['f_length'].tolist(),
                       residual=float(max(result['root_residual'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=SYSTEMS)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--tda', action='store_true')
    parser.add_argument('--rocis', action='store_true')
    parser.add_argument('--soc', action='store_true', help='ROCIS with SOC (2p absorption for ph2)')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--fast', action='store_true', help='enable Electrolites GPU J/K patches')
    args = parser.parse_args()
    if args.fast:
        if not args.gpu or args.fit:
            parser.error('--fast requires a conventional GPU run')
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    for row in measure(args.system, args.gpu, args.tda, args.fit, use_rocis=args.rocis,
                       soc=args.soc):
        row['fast'] = args.fast
        print(json.dumps(row, allow_nan=False), flush=True)
