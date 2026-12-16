"""Profile local open-shell gradients on a connected alkyl series.

Use a single GPU, one BLAS thread and a dedicated Python process. Timers
for individual methods nest inside the driver phases. The process memory
samples and CCSD plan sizes have different meanings. See the gradient guide.
For c3-dz this benchmark sets the triples source budget to 1024 MiB unless
DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB is already set.
"""
import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import tempfile
import time
from unittest.mock import patch

import numpy as np
from pyscf import gto

from benchmarks.dlpno_open_local import signature
from benchmarks.dlpno_open_spatial import displacement
from benchmarks.dlpno_open_triples import ETHYL, _local, _rohf, _solve, native

GEOMETRIES = Path(__file__).parent / 'data' / 'open_alkyl'
CASES = {'c2': (2, 'sto-3g'), 'c3': (3, 'sto-3g'), 'c4': (4, 'sto-3g'),
         'c3-dz': (3, '6-31g')}


def parent(case, min_tnos=1):
    n, basis = CASES[case]
    geom = ETHYL if n == 2 else str(GEOMETRIES / f'c{n}.xyz')
    start = time.perf_counter()
    mol = gto.M(atom=geom, basis=basis, spin=1, verbose=0)
    d = _local(_rohf(mol), ensure_minimum=True, MIN_TNOS=min_tnos)
    _solve(d)
    return d, dict(wall=time.perf_counter()-start, timings=d.timings, energy=d.e, basis=basis,
                   iterations=d.ccsd_iterations, job=os.environ.get('SLURM_JOB_ID'))


def check_derivative(gradient, direction, plus, minus, step):
    fd = (plus-minus)/(2*step)
    analytical = float(np.vdot(gradient, direction))
    error = analytical-fd
    if not np.isfinite(error) or abs(error) > 2.e-8:
        raise RuntimeError(f'Total derivative failed by {error:.3e} Hartree/bohr')
    return dict(direction=direction, step=step, plus=plus, minus=minus,
                analytical=analytical, finite_difference=fd, error=error)


def finite_difference(d, gradient):
    h = 1.e-4
    direction = displacement(d.mol.natm, seed=472)
    energies, overlaps = [], []
    for delta in (h, -h):
        mol = d.mol.copy()
        mol.set_geom_(d.mol.atom_coords()+delta*direction, unit='Bohr')
        shifted = _local(_rohf(mol), ensure_minimum=True, MIN_TNOS=d.opt['MIN_TNOS'])
        _solve(shifted)
        if signature(shifted) != signature(d) or shifted._benchmark_passes != d._benchmark_passes:
            raise RuntimeError('A discrete selection changed in the central difference')
        cross = gto.intor_cross('int1e_ovlp', d.mol, shifted.mol)
        overlaps.append(float(np.min(abs(np.diag(d.orb.C_lmo.T @ cross @ shifted.orb.C_lmo)))))
        energies.append(shifted.e['tot'])
        del shifted
    result = check_derivative(gradient, direction, *energies, h)
    result.update(min_lmo_overlap=min(overlaps), unchanged_passes=len(d._benchmark_passes))
    return result


@contextmanager
def _device_memory():
    """Sample only the benchmark process's GPU memory, separately from CuPy."""
    report = {'interval_ms': 200, 'samples': 0, 'max_MiB': None}
    if not shutil.which('nvidia-smi'):
        yield report
        return
    with tempfile.TemporaryFile(mode='w+') as stream:
        monitor = subprocess.Popen(
            ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory',
             '--format=csv,noheader,nounits', '-lms', str(report['interval_ms'])],
            stdout=stream, stderr=subprocess.DEVNULL)
        try:
            yield report
        finally:
            monitor.terminate()
            monitor.wait()
            stream.seek(0)
            peaks = {}
            for line in stream:
                pid, _, fields = line.partition(',')
                uuid, _, value = fields.partition(',')
                if pid.strip() == str(os.getpid()) and value.strip().isdigit():
                    report['samples'] += 1
                    peaks[uuid.strip()] = max(peaks.get(uuid.strip(), 0), int(value))
            report.update(max_MiB=max(peaks.values(), default=None), per_gpu_MiB=peaks)


def _host_peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.


@contextmanager
def _instrument(report):
    """Instrument the existing code without forcing extra GPU synchronizations."""
    import cupy as cp
    from electrolites.dlpno import open_adjoint as oa, open_ccsd_sources, open_triples_sources
    from electrolites.dlpno.open_ccsd_batch import BatchPlan
    from electrolites.dlpno.open_transpose import OverlapTranspose
    from electrolites.dlpno.open_triples_parallel import SpinTriples
    from electrolites.dlpno.local_integrals import LocalRIBlocks
    from electrolites.dlpno.reverse import IndexedCotangent

    clock = time.perf_counter
    methods = report['inclusive_seconds'] = Counter()
    events = report['events'] = []
    pauses = [0., 0.]
    start = clock()
    tick = oa.OpenAdjoint._tick
    batches = open_triples_sources._batches
    passes = report['source_passes'] = []

    def count_domains(state, limit):
        # A large budget can merge several domains into one tile. Only
        # individual domains too large to fit alone need scalar fallback.
        stats = dict(spin_triples=0, over_128_MiB=0, largest_domain_bytes=0)
        passes.append(stats)
        for batch in batches(state, limit):
            for domain in batch:
                size = open_triples_sources._estimate([domain])
                stats['largest_domain_bytes'] = max(stats['largest_domain_bytes'], size)
                stats['spin_triples'] += len(domain.keys)
                if size > (128 << 20):
                    stats['over_128_MiB'] += len(domain.keys)
            yield batch

    def phase(state, key, t0):
        result = tick(state, key, t0)
        events.append(dict(phase=key, elapsed=clock()-start, gc_seconds=pauses[1],
                           host_peak_MiB=_host_peak(),
                           pool_bytes=cp.get_default_memory_pool().total_bytes()))
        print(key, round(state.timings[key], 3), 'host peak MiB', round(_host_peak()), flush=True)
        return result

    def collect(stage, info):
        if stage == 'start':
            pauses[0] = clock()
        else:
            pauses[1] += clock()-pauses[0]

    def timer(owner, method, key):
        original = getattr(owner, method)

        def timed(*args, **kwargs):
            t = clock()
            try:
                return original(*args, **kwargs)
            finally:
                methods[key] += clock()-t
        return patch.object(owner, method, timed)

    with ExitStack() as stack:
        gc.callbacks.append(collect)
        stack.callback(gc.callbacks.remove, collect)
        stack.enter_context(patch.object(open_triples_sources, '_batches', count_domains))
        stack.enter_context(patch.object(oa.OpenAdjoint, '_tick', phase))
        for method in ('cc_integrals', '_cc_rows', 'tno_transform', 'lccsd_t0',
                       'lccsd_t_iterations'):
            stack.enter_context(timer(oa.OpenAdjoint, method, method))
        stack.enter_context(timer(open_ccsd_sources, 'prepare', 'ccsd_sources'))
        stack.enter_context(timer(BatchPlan, '_trace', 'ccsd_trace'))
        stack.enter_context(timer(BatchPlan, '_pack', 'ccsd_pack'))
        stack.enter_context(timer(OverlapTranspose, 'solve_triples', 'triples_solve'))
        stack.enter_context(timer(SpinTriples, 'solve_triples', 'triples_solve'))
        stack.enter_context(timer(oa, 'triples_residual', 'triples_residual'))
        stack.enter_context(timer(LocalRIBlocks, 'pullback', 'ri_pullback'))
        stack.enter_context(timer(IndexedCotangent, 'add_to', 'indexed_add'))
        yield
    # Sum CPU task durations. With pipelining the next trace can run
    # during packing and device setup, so this is not elapsed wall time.
    methods['ccsd_host_plan'] = methods['ccsd_trace']+methods['ccsd_pack']
    report['gc_seconds'] = pauses[1]


def measure(d):
    import cupy as cp
    gc.collect()
    report = {}
    with _device_memory() as memory, _instrument(report):
        cp.cuda.get_current_stream().synchronize()
        start = time.perf_counter()
        method = d.nuc_grad_method(level='t1', backend='cupy', ri_backend='gpu')
        gradient = method.kernel()
        cp.cuda.get_current_stream().synchronize()
        elapsed = time.perf_counter()-start
    info = method.diagnostics
    t = method.profile['timings']
    groups = ('ccsd', 'triples', 'lmp2')
    solves = {key: sum(info[key][k] for k in ('operator_setup_seconds', 'krylov_seconds',
                                              'verification_seconds')) for key in groups}
    plan = info['ccsd']['operator']
    plan_bytes = sum(plan[k] for k in ('workspace_bytes', 'fixed_bytes', 'scatter_bytes'))
    forward = t['t0_prescreen']+t['triples']
    reverse = t['correlation_reverse']
    ri = t['reverse']-reverse-t['orbital_reverse']
    stages = dict(ccsd_forward=t['lccsd'], triples_forward=forward,
                  ccsd_adjoint=solves['ccsd'], triples_adjoint=solves['triples'],
                  other_correlation_reverse=reverse-solves['ccsd']-solves['triples'],
                  ri_and_cleanup=ri, remaining=elapsed-t['lccsd']-forward-reverse-ri)
    residuals = [info[k][field] for k in groups for field in ('primal_residual', 'adjoint_residual')]
    translation = float(np.max(abs(gradient.sum(axis=0))))
    if (not np.isfinite(gradient).all() or not np.isfinite(residuals).all()
            or max(residuals) > 1e-8 or translation > 1e-8
            or plan['kind'] != 'batched_ccsd_transpose'):
        raise RuntimeError(f'Check the solver or gradient. Residuals {residuals}, net {translation}')
    report.update(seconds=elapsed, gradient=gradient, translation=translation,
                  seconds_by_stage=stages, timings=t, plan_bytes=plan_bytes,
                  host_peak_MiB=_host_peak(), device_memory=memory,
                  diagnostics={k: info[k] for k in (*groups, 'ccsd_blocks', 'ccsd_sources',
                               'correlation_graph', 'triples_links', 'triples_sources',
                               'fitted_blocks', 'energy_error')},
                  integrals=method.profile['ri']['integral_blocks'])
    return report


def _sample(solver, defer):
    # Confine the process-wide change to this single-process benchmark.
    import cupy as cp
    enabled = gc.isenabled()
    try:
        if defer:
            gc.disable()
        row = measure(solver)
        start = time.perf_counter()
        gc.collect()
        row['final_gc_seconds'] = time.perf_counter()-start
        row['including_cleanup'] = row['seconds']+row['final_gc_seconds']
        row['live_pool_bytes_after_cleanup'] = cp.get_default_memory_pool().used_bytes()
        row['defer_gc'] = defer
        return row
    finally:
        if enabled and defer:
            gc.enable()


def run(case, solver, energy, repeat, output=None, *, probe_gc=False, defer_gc=False):
    import cupy as cp
    if probe_gc and (defer_gc or not gc.isenabled()):
        raise RuntimeError('Enable automatic cyclic collection for the reference run')
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    data = dict(case=case, job=os.environ.get('SLURM_JOB_ID'),
                gpu=device['name'].decode(), gpu_bytes=device['totalGlobalMem'],
                atoms=solver.mol.natm, nao=solver.mol.nao, aux=solver.auxmol.nao,
                spatial=solver.n, pairs=len(solver.pl), strong=int(solver.strong.sum()),
                spin_pairs=len(solver.sop), triples=len(solver.trip),
                spin_triples=len(solver.sot), energy=energy, min_tnos=solver.opt['MIN_TNOS'],
                ri_envelopes=len(solver.local_integrals.column_envelopes),
                pno_sizes=[solver.nv(p) for p in range(len(solver.pl))],
                tno_sizes=[solver.nv(q) for q in solver.tp], runs=[])
    print(case, data['gpu'], data['spin_triples'], flush=True)
    for i in range(repeat+int(probe_gc)):
        row = _sample(solver, defer_gc or i == repeat)
        shared = sum(row['integrals'].get(f'shared_{key}_reads', 0) for key in ('qij', 'qia', 'qab'))
        if data['ri_envelopes'] and not shared:
            raise RuntimeError('No parent RI columns were shared during replay')
        if i:
            delta = np.max(abs(row['gradient']-data['runs'][0]['gradient']))
            if delta > 2e-9:
                raise RuntimeError(f'Gradient changed on repeat by {delta}')
            row['max_change'] = delta
        data['runs'].append(row)
        print(case, i, row['seconds'], row['seconds_by_stage'], row['device_memory'], flush=True)
        if output:
            output.write_text(json.dumps(data, default=native, allow_nan=False, indent=2)+'\n')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=['c2', 'c3', 'c4'])
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--min-tnos', type=int, default=1)
    parser.add_argument('--fd', action='store_true', help='Check one normalized displacement per molecule')
    parser.add_argument('--probe-gc', action='store_true',
                        help='Append one run with cyclic collection deferred until after the gradient')
    parser.add_argument('--unshared-ri', action='store_true',
                        help='Omit the parent RI column envelopes for a separate control')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or args.min_tnos < 1:
        parser.error('Use positive repeat and min-tnos values')
    args.output.mkdir(exist_ok=True, parents=True)
    import cupy as cp

    with patch.dict(os.environ, DLPNO_ADJOINT_CUDA_GRAPH='1'):
        for case in args.cases:
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            d, energy = parent(case, args.min_tnos)
            path = args.output/f'{case}.json'
            if not d.local_integrals.column_envelopes:
                raise RuntimeError('Expected column envelopes from a local CPU energy')
            with ExitStack() as stack:
                # Keep the library default for the STO-3G series. The
                # larger virtual space needs up to 971 MiB per domain.
                budget = 'DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB'
                if case == 'c3-dz' and budget not in os.environ:
                    stack.enter_context(patch.dict(os.environ, {budget: '1024'}))
                if args.unshared_ri:
                    stack.enter_context(patch.object(d.local_integrals, 'column_envelopes', {}))
                data = run(case, d, energy, args.repeat, path, probe_gc=args.probe_gc)
            if args.fd:
                data['fd'] = finite_difference(d, data['runs'][args.repeat-1]['gradient'])
                path.write_text(json.dumps(data, default=native, allow_nan=False, indent=2)+'\n')
            del d, data


if __name__ == '__main__':
    main()
