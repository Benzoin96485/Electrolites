"""Active-space scaling probes, with an actual CASCI reference.

    python -m benchmarks.ac0_large --case n2 --backend gpu cpu --algorithm direct dense
    python -m benchmarks.ac0_large --case lih --backend gpu cpu
    python -m benchmarks.ac0_large --case f2 --backend gpu
    python -m benchmarks.ac0_large --case dimer --backend gpu --repeat 1 --workspace-mb 2048

The LiH case alone requires 116 GiB for one dense three-particle matrix.
Use the direct algorithm for this case. --cache-dir stores the CI vectors
and orbitals in an explicit local scratch directory for repeat runs.
"""
import argparse
import gc
import json
import resource
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from pyscf import fci, gto, lib, mcscf, scf

from electrolites import ac0


CASES = {
    # Geometry in angstrom, basis, active orbitals, active electrons, roots
    'lih': ('Li 0 0 0; H 0 0 1.6', 'cc-pvqz', 50, 2, 2),
    'lih16': ('Li 0 0 0; H 0 0 1.6', 'cc-pvdz', 16, 2, 2),
    'n2': ('N 0 0 0; N 0 0 1.097', 'cc-pvdz', 12, 12, 1),
    'f2': ('F 0 0 0; F 0 0 1.41', 'cc-pvdz', 14, 14, 1),
    'dimer': ('O 0 0 0; H 0 0 .96; H .93 0 -.24; '
              'O 0 0 2.9; H 0 .76 3.49; H 0 -.76 3.49', 'cc-pvdz', 16, 16, 1),
}
GIB = 2**30


def _reference(case, gpu, directory):
    geom, basis, n, ne, roots = CASES[case]
    mol = gto.M(atom=geom, basis=basis, verbose=0)
    mf = scf.RHF(mol)
    path = directory / (case + '.npz') if directory else None
    if path and path.exists():
        mc = mcscf.CASCI(mf, n, ne)
        with np.load(path, allow_pickle=False) as data:
            mc.mo_coeff = data['mo']
            mc.e_tot = data['e']
            mc.ci = list(data['ci']) if roots > 1 else data['ci']
        mc.converged = True
        return mc, 'cached'
    mf.run(conv_tol=1.e-12)
    if not mf.converged:
        raise RuntimeError('RHF did not converge')
    mc = mcscf.CASCI(mf, n, ne)
    mc.canonicalization = False
    if roots > 1:
        mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    elif gpu:
        from electrolites.fci_gpu import FCISolver
        mc.fcisolver = FCISolver(mol)
    mc.fcisolver.nroots = roots
    mc.fcisolver.max_cycle = 150
    mc.fcisolver.max_space = 9 if case == 'dimer' else 16
    mc.fcisolver.conv_tol = 1.e-11
    mc.kernel()
    if not np.all(mc.converged):
        raise RuntimeError('CASCI did not converge')
    if path:
        directory.mkdir(exist_ok=True, parents=True)
        np.savez(path, mo=mc.mo_coeff, ci=np.asarray(mc.ci), e=mc.e_tot)
    return mc, type(mc.fcisolver).__module__


def _device_peak():
    """Peak newly live CuPy pool allocations in this thread, in bytes."""
    from cupy.cuda.memory_hook import MemoryHook

    class Peak(MemoryHook):
        name = 'AC0Peak'
        peak = current = 0

        def __init__(self):
            self.sizes = {}

        def malloc_postprocess(self, **kw):
            if kw['mem_ptr']:
                self.sizes[kw['pmem_id']] = kw['mem_size']
                self.current += kw['mem_size']
                self.peak = max(self.peak, self.current)

        def free_postprocess(self, **kw):
            self.current -= self.sizes.pop(kw['pmem_id'], 0)

    return Peak()


def _run(mc, method, backend, algorithm, args):
    gpu = backend == 'gpu'
    if gpu:
        import cupy as cp
        stream = cp.cuda.get_current_stream()
        stream.synchronize()
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        peak = _device_peak()
    times = []
    for run in range(args.repeat):
        # GPU4PySCF can divert large allocations around the default pool.
        # Restore that pool locally for comparable energy measurements.
        pool = cp.cuda.using_allocator(cp.get_default_memory_pool().malloc) if gpu else nullcontext()
        with pool, peak if gpu and run == 0 else nullcontext():
            t0 = time.perf_counter()
            r = ac0.analyze(mc, method, root=int(method == 'AC0D'), backend=backend,
                            density_fit=args.fit, active_algorithm=algorithm,
                            workspace_mb=args.workspace_mb)
            if gpu:
                stream.synchronize()
            times.append(time.perf_counter() - t0)
    return dict(method=method, backend=backend, algorithm=r['active_algorithm'],
                root=r['root'], fitted=r['density_fit'], seconds=times,
                host_highwater_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                cupy_live_GiB=peak.peak / GIB if gpu else None,
                columns=r.get('active_tile_columns'), workspace_mb=args.workspace_mb,
                reference=r['reference'], correlation=r['correlation'], total=r['total'],
                components=r['components'], transitions=r.get('transitions'),
                active_modes=len(r['active_excitations']), unstable=r['unstable_excitations'],
                min_abs_denominator=r['min_abs_denominator'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=CASES, default='n2')
    p.add_argument('--backend', nargs='+', choices=('gpu', 'cpu'), default=['cpu'])
    p.add_argument('--algorithm', nargs='+', choices=('direct', 'dense'), default=['direct'])
    p.add_argument('--methods', nargs='+', choices=('AC0', 'AC0D', 'NEVPTS'))
    p.add_argument('--workspace-mb', type=float, default=400.)
    p.add_argument('--fit', action='store_true')
    p.add_argument('--repeat', type=int, default=2)
    p.add_argument('--cache-dir', type=Path)
    args = p.parse_args()
    geom, basis, n, ne, roots = CASES[args.case]
    methods = args.methods or (['AC0', 'NEVPTS'] + (['AC0D'] if roots > 1 else []))
    if 'AC0D' in methods and roots < 2:
        p.error('AC0D requires a two-root benchmark')
    if args.repeat < 1:
        p.error('repeat must be positive')
    if args.case == 'lih' and 'dense' in args.algorithm and 'NEVPTS' in methods:
        p.error('one dense LiH rank-six array exceeds 116 GiB, use lih16 for a comparison')
    if args.case == 'dimer' and 'dense' in args.algorithm and 'NEVPTS' in methods:
        p.error('the dense GPU excitation array exceeds 315 GiB, use f2 for a comparison')
    gpu = 'gpu' in args.backend
    device = None
    if gpu:
        import cupy as cp
        device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode()
    t0 = time.perf_counter()
    mc, solver = _reference(args.case, gpu, args.cache_dir)
    ndet = np.prod([fci.cistring.num_strings(n, k) for k in mc.nelecas]).item()
    print(json.dumps(dict(case=args.case, geometry=geom, basis=basis, ncas=n, nelecas=ne,
                          ndet=ndet, solver=solver, reference_seconds=time.perf_counter()-t0,
                          threads=lib.num_threads(), device=device,
                          one_P3_GiB=8*n**6/GIB, one_D_GiB=8*n**2*ndet/GIB)), flush=True)
    for method in methods:
        ref = None
        for backend in args.backend:
            for algorithm in args.algorithm:
                row = _run(mc, method, backend, algorithm, args)
                if ref is None:
                    ref = row['components']
                row['max_component_delta'] = max(abs(row['components'][k]-ref[k]) for k in ref)
                print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
