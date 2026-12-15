"""Compare APC-N and DMET-CAS to PySCF on the same converged SCF orbitals."""
import argparse
import json
import resource
from time import perf_counter

import numpy as np
from pyscf import gto, scf
from pyscf.mcscf import apc as cpu_apc, dmet_cas as cpu_dmet

from benchmarks.population_analysis import reference, system
from electrolites.active_select import apc, dmet_cas

NAMES = ('water', 'rohf', 'uhf', 'cucl2', 'cucl2_minus', 'fecl4')


def case(name):
    if name in ('rohf', 'uhf'):
        mol = gto.M(atom='O 0 0 0; H .1 0 .97', basis='def2-svp', spin=1, verbose=0)
        mf = (scf.UHF if name == 'uhf' else scf.ROHF)(mol).run(conv_tol=1e-11)
    elif name == 'cucl2_minus':
        mol = system('cucl2')[0]
        mol.charge, mol.spin = -1, 0
        mol.build(False, False)
        mf = scf.RHF(mol).run(conv_tol=1e-11)
    else:
        mf, _ = reference(name)
    if not mf.converged:
        raise RuntimeError(f'failed to converge {name}')
    labels = ['Cu 3d'] if name.startswith('cucl2') else ['Fe 3d'] if name == 'fecl4' else ['O 2p']
    size = {'water': (4, 5), 'cucl2': (9, 9), 'cucl2_minus': (10, 8),
            'fecl4': (11, 10)}.get(name, (5, 5))
    return mf, labels, size


def compare(mf, x, no, ne, mo):
    if x['ncas'] != no or x['nelecas'] != ne:
        raise AssertionError('active-space dimensions differ')
    c = x['mo'].get() if x['backend'] == 'gpu' else x['mo']
    overlap = mo.T @ mf.get_ovlp() @ c
    nc = x['ncore']
    edges = (0, nc, nc+no, len(overlap))
    return [float(np.max(abs(1-np.linalg.svd(overlap[a:b, a:b], compute_uv=False)), initial=0))
            for a, b in zip(edges, edges[1:])]


def run(name, gpu, repeats):
    start = perf_counter()
    cpu, impurity, size = case(name)
    scf_time = perf_counter()-start
    target = cpu.to_gpu() if gpu else cpu
    if gpu:
        import cupy as cp
    for method in ('dmet', 'apc'):
        start = perf_counter()
        if method == 'dmet':
            ref = cpu_dmet.kernel(cpu, cpu.make_rdm1(), impurity)
        else:
            solver = cpu_apc.APC(cpu, max_size=size, n=2, fixed=True, verbose=0)
            no, (a, b), mo = solver.kernel()
            ref = no, a+b, mo
        reference_time = perf_counter()-start
        for rep in range(repeats):
            if gpu:
                cp.cuda.Device().synchronize()
            start = perf_counter()
            if method == 'dmet':
                x = dmet_cas(target, impurity)
            else:
                x = apc(target, size, fixed=True)
            if gpu:
                cp.cuda.Device().synchronize()
            elapsed = perf_counter()-start
            spans = compare(cpu, x, *ref)
            stats = dict(name=name, method=method, backend=x['backend'], rep=rep,
                         scf_cpu_s=scf_time, pyscf_s=reference_time, selection_s=elapsed,
                         nao=cpu.mol.nao, ncas=x['ncas'], nelecas=x['nelecas'],
                         span_errors=spans, boundary=x['boundary'],
                         peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            if method == 'apc':
                stats['entropy_error'] = float(abs(x['entropies']-solver.entropies).max())
            if gpu:
                stats['device_pool_MiB'] = cp.get_default_memory_pool().total_bytes() / 2**20
            print('RESULT', json.dumps(stats, allow_nan=False), flush=True)
            if max(spans) > 2e-9 or stats.get('entropy_error', 0) > 2e-8:
                raise AssertionError('different orbitals or APC scores')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('systems', nargs='*')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or set(args.systems) - set(NAMES):
        parser.error('choose positive repeats and cases from ' + ', '.join(NAMES))
    for name in args.systems or NAMES:
        run(name, args.gpu, args.repeats)
