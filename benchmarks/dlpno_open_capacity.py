"""Connected doublet radicals and six-coordinate ROHF capacity probes.

Run with python -m benchmarks.dlpno_open_capacity c8 --mode gradient --devices 0,1.
Use --triples-devices 0,1 to partition T1 separately. The plan mode needs no GPU.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from pyscf import gto, lib


def _unit(x):
    return x / np.linalg.norm(x)


def alkyl(n):
    """Extended zigzag C_n H_(2n+1), terminal CH2 radical, in angstrom."""
    if n < 2:
        raise ValueError('At least two carbons are required')
    a = np.deg2rad(34.)
    z = np.array([0., 0., 1.])
    bonds = np.array([[np.cos(a), (-1)**i*np.sin(a), .018*np.sin(i+.2)]
                      for i in range(n-1)])
    carbons = np.vstack([np.zeros(3), 1.53*np.cumsum([_unit(v) for v in bonds], axis=0)])
    atoms = [('C', p) for p in carbons]
    for k, origin in enumerate(carbons):
        if k == 0:
            x = _unit(-bonds[0])
            y = _unit(np.cross(z, x))
            directions = [.5*x + sign*np.sqrt(.75)*y for sign in (-1, 1)]
        elif k == n-1:
            x = _unit(bonds[-1])
            y = _unit(np.cross(z, x))
            directions = [x/3 + np.sqrt(8)/3*(np.cos(phi)*y+np.sin(phi)*np.cross(x, y))
                          for phi in np.arange(3)*2*np.pi/3]
        else:
            x = _unit(_unit(bonds[k-1])-_unit(bonds[k]))
            y = _unit(np.cross(bonds[k-1], bonds[k]))
            directions = [x/np.sqrt(3) + sign*np.sqrt(2/3)*y for sign in (-1, 1)]
        atoms.extend(('H', origin+1.09*v) for v in directions)
    return atoms


def octahedral(metal, ligand):
    """Slightly distorted six-coordinate water or ammonia test geometry."""
    axes = np.array([[1, .025, .032], [-1, .04, -.02], [.036, 1, -.054],
                     [.02, -1, .013], [-.033, .014, 1], [.027, -.048, -1]])
    atoms = [(metal, np.zeros(3))]
    for i, axis in enumerate(axes):
        x = _unit(axis)
        y = _unit(np.cross(x, np.eye(3)[(i//2+1)%3]))
        length = (2.18 if metal == 'Mn' else (1.99 if i < 4 else 2.32))
        origin = (length + .032*np.cos(i*2.4) + .05*(ligand == 'N'))*x
        atoms.append((ligand, origin))
        for j in range(2 if ligand == 'O' else 3):
            angle = .31 + .74*i + j*2*np.pi/(2 if ligand == 'O' else 3)
            radial = np.cos(angle)*y + np.sin(angle)*np.cross(x, y)
            v = .586*x + .757*radial if ligand == 'O' else .38*x + .94*radial
            atoms.append(('H', origin+v))
    return atoms


def molecule(case, basis='sto-3g'):
    if case.startswith('c') and case[1:].isdigit():
        atoms, charge, spin = alkyl(int(case[1:])), 0, 1
    elif case in ('mn6', 'mn6n', 'cu6', 'cu6n'):
        metal = 'Mn' if case.startswith('mn') else 'Cu'
        atoms = octahedral(metal, 'N' if case.endswith('n') else 'O')
        charge, spin = 2, 5 if metal == 'Mn' else 1
    else:
        raise ValueError(f'Unknown capacity case {case}')
    return gto.M(atom=atoms, basis=basis, charge=charge, spin=spin, verbose=0)


def parent(case, basis='sto-3g', *, screen=False, ccsd_only=False, ri_cache_mib=64,
           scf_threads=None, scf_memory_mb=None):
    from benchmarks.dlpno_open_metals import reference
    from benchmarks.dlpno_open_triples import _local, _solve
    start = time.perf_counter()
    mol = molecule(case, basis)
    cu, mn = case.startswith('cu'), case.startswith('mn')
    guess = '1e' if case == 'cu6' else 'minao'
    if scf_memory_mb is not None:
        mol.max_memory = scf_memory_mb
    with lib.with_omp_threads(scf_threads):
        mf = reference(mol, guess=guess, second_order=cu or mn)
        scf_norm = np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ))
        actual_threads = lib.num_threads()
    scf_seconds = time.perf_counter()-start
    if scf_memory_mb is not None:
        # Release in-core AO integrals before building local RI blocks.
        mf._eri = None
    d = _local(mf, ensure_minimum=True, MIN_TNOS=1, cache_bytes=ri_cache_mib << 20,
               DIIS_MAX_VECS=48 if cu else 24 if mn else 6,
               coupled_singles=cu or mn, singles_floor=.05 if cu else 0.)
    if screen:
        d.stop_after = 'mp2'
    if ccsd_only:
        d.triples = None
    _solve(d)
    return d, dict(case=case, basis=basis, atoms=mol.natm, nao=mol.nao,
                   charge=mol.charge, spin=mol.spin, reference=mf.e_tot, guess=guess,
                   scf_norm=scf_norm, scf_threads=actual_threads, scf_seconds=scf_seconds,
                   scf_memory_mb=mf.max_memory,
                   wall=time.perf_counter()-start, timings=d.timings, energy=d.e,
                   ri_cache_mib=ri_cache_mib, ri_counts=dict(d.local_integrals.counts),
                   spatial=d.n, pairs=len(d.pl), strong=int(d.strong.sum()),
                   spin_triples=len(getattr(d, 'sot', ())), aux=d.auxmol.nao)


def probe(solver, count, *, execute=False):
    """Trace the CCSD root on CPU or check its resident GPU transpose."""
    from electrolites.dlpno import open_adjoint as oa, reverse as ad
    from electrolites.dlpno.open_ccsd_batch import BatchPlan, partition_rows, row_shards

    class Done(Exception):
        pass

    rows, implicit = oa.OpenAdjoint._cc_rows, oa.implicit
    owners, plans = [], []

    def partition(state, g, singles, doubles, **kwargs):
        # _pair_root fills this dictionary after evaluating the rows and
        # before passing a verified root to implicit(). A numerical retry
        # invokes this function again with check=None.
        check = kwargs.get('check')
        result['reused_root'] = check is not None
        if check is not None:
            result['root_check'] = check
        if count > 1 and not execute:
            state._cc_owners, owners[:] = partition_rows(state, singles, doubles, count)
        return rows(state, g, singles, doubles, **kwargs)

    def trace(name, x, residual, *args, **kwargs):
        if name != 'ccsd':
            return implicit(name, x, residual, *args, **kwargs)
        error = float(np.max(abs(residual.v), initial=0.))
        if not np.isfinite(error) or error > 1.e-8:
            raise RuntimeError(f'CCSD residual {error} exceeds tolerance')
        result.update(variables=x.size, primal_residual=error)
        linear = ad.Linearization([residual], [x])
        if execute:
            start = time.perf_counter()
            action = kwargs['transpose'](linear)
            try:
                result.update(operator=action.statistics, setup_seconds=time.perf_counter()-start)
                if len(action.statistics.get('shards', [action.statistics])) != count:
                    raise RuntimeError('CCSD transpose device count differs from requested probe')
                rng = np.random.default_rng(617)
                for _ in range(2):
                    seed = rng.normal(size=x.size)
                    start = time.perf_counter()
                    actual = action(seed)
                    elapsed = time.perf_counter()-start
                    delta = float(np.max(abs(actual-linear([seed])[0])))
                    if not np.isfinite(delta) or delta > 1.e-9:
                        raise RuntimeError(f'GPU amplitude transpose disagrees with host by {delta}')
                    result['checks'].append(dict(seconds=elapsed, max_error=delta))
            finally:
                action.close()
            raise Done
        views = row_shards(linear, owners) if count > 1 else [(None, linear)]
        for _, view in views:
            plans.append(BatchPlan(view, estimate=True).statistics)
        raise Done

    result = dict(checks=[])
    with patch.object(oa, 'implicit', trace), patch.object(oa.OpenAdjoint, '_cc_rows', partition):
        method = (solver.nuc_grad_method(level='ccsd', backend='cupy', ri_backend='gpu')
                  if execute else solver.nuc_grad_method(level='ccsd', backend='numpy'))
        try:
            method._response(solver, 'ccsd').total_energy()
        except Done:
            if not execute:
                result.update(shards=plans, peak_device_plan_bytes=max(p['device_bytes'] for p in plans),
                              single_window=all(p['workspace_windows'] <= 1 for p in plans),
                              addressable=all(p['workspace_bytes'] <= np.iinfo(np.intp).max for p in plans))
            return result
    raise RuntimeError('No CCSD root found')


def compare_fused(case, solver, energy, output):
    """Time a warm ABBA sequence with identical CPU and device inputs."""
    import cloudpickle
    import cupy as cp
    from benchmarks.dlpno_open_alkyl import run
    from benchmarks.dlpno_open_triples import native

    # Only serialize the parent we just solved, within this process. A
    # gradient may update cached values on the solver or its RI provider.
    snapshot = cloudpickle.dumps(solver)
    flags = ('CCSD_FUSED_VJP', 'CCSD_FUSED_RING', 'CCSD_SOURCE_CHECK',
             'SPIN_RI_PULLBACK', 'OVERLAP_GROUPS')
    runs = {}
    result = dict(case=case, parent=energy, runs=runs, devices={
        k: os.environ.get('DLPNO_OPEN_'+k+'_DEVICES')
        for k in ('CCSD', 'TRIPLES', 'TRIPLES_SOURCE', 'RING')})
    for name in ('warmup', 'control', 'fused', 'fused2', 'control2'):
        active = not name.startswith('control')
        options = {'DLPNO_OPEN_'+k: str(int(active)) for k in flags}
        options['DLPNO_OPEN_LINK_RESIDENT_MIB'] = '64' if active else '0'
        gc.collect()
        for i in range(cp.cuda.runtime.getDeviceCount()):
            with cp.cuda.Device(i):
                cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        with patch.dict(os.environ, options):
            current = cloudpickle.loads(snapshot)
            current._S = {}
            print(case, name, flush=True)
            record = run(case, current, energy, 1, defer_gc=True)
            del current
        row, = record['runs']
        result.update(job=record['job'], gpu=record['gpu'], gpu_bytes=record['gpu_bytes'])
        diag = row['diagnostics']
        if (diag['ccsd_blocks']['fused_vjp'] != active or diag['ccsd_blocks']['fused_ring'] != active
                or diag['ccsd'].get('verification_in_source_sweep', False) != active):
            raise RuntimeError('Expected the local block CCSD gradient and requested pullbacks')
        runs[name] = row
        delta = float(np.max(abs(row['gradient']-runs['warmup']['gradient'])))
        if not (delta <= 2.e-9 and abs(diag['energy_error']) < 2.e-8):
            raise RuntimeError(f'Check the replay energy and gradient in {name}, gradient change {delta:.3e}')
        row['max_change'] = delta
        if name == 'control2':
            means = {key: .5*(runs[key]['seconds']+runs[key+'2']['seconds'])
                     for key in ('control', 'fused')}
            result.update(mean_seconds=means, speedup=means['control']/means['fused'])
            print(case, means, 'response speedup', result['speedup'], flush=True)
        output.write_text(json.dumps(result, default=native, allow_nan=False, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', help='cN for a terminal radical, mn6/cu6 for water, mn6n/cu6n for ammonia')
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--ri-cache-mib', type=int, default=64, help='Host local RI cache budget')
    parser.add_argument('--scf-threads', type=int, help='OpenMP threads during ROHF and stability checks')
    parser.add_argument('--scf-memory-mb', type=int, help='PySCF max_memory for the reference (MB)')
    parser.add_argument('--mode', choices=('mp2', 'energy', 'plan', 'operator', 'gradient'),
                        default='mp2')
    parser.add_argument('--devices', default='0', help='CUDA-visible ordinals for the CCSD transpose')
    parser.add_argument('--triples-devices', help='CUDA-visible ordinals for (T1) spin sectors')
    parser.add_argument('--ring-devices', help='CUDA-visible ordinals for mixed CCSD ring sources')
    parser.add_argument('--triples-source-devices', help='CUDA-visible ordinals for TNO projections and W/V')
    parser.add_argument('--compare-fused', action='store_true',
                        help='Warm up, then compare control and fused gradient responses in ABBA order')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.compare_fused and args.mode != 'gradient':
        parser.error('--compare-fused requires --mode gradient')
    if args.compare_fused:
        from importlib.util import find_spec
        if find_spec('cloudpickle') is None:
            parser.error('--compare-fused requires cloudpickle for in-memory copies of the parent')
    if any(x is not None and x < 1 for x in (args.scf_threads, args.scf_memory_mb)):
        parser.error('SCF thread count and memory budget must be positive')
    devices = tuple(int(x) for x in args.devices.split(','))
    if args.triples_devices is not None:
        if args.mode != 'gradient':
            parser.error('--triples-devices requires --mode gradient')
        os.environ['DLPNO_OPEN_TRIPLES_DEVICES'] = args.triples_devices
    if args.ring_devices is not None:
        if args.mode != 'gradient':
            parser.error('--ring-devices requires --mode gradient')
        os.environ['DLPNO_OPEN_RING_DEVICES'] = args.ring_devices
    if args.triples_source_devices is not None:
        if args.mode != 'gradient':
            parser.error('--triples-source-devices requires --mode gradient')
        os.environ['DLPNO_OPEN_TRIPLES_SOURCE_DEVICES'] = args.triples_source_devices
    if min(devices) < 0 or len(devices) != len(set(devices)):
        parser.error('Expected distinct, non-negative GPU ordinals')
    if args.mode in ('gradient', 'operator'):
        from pyscf import __config__
        __config__.num_devices = 1
        os.environ['DLPNO_NGPU'] = '1'
        if args.mode == 'gradient' and os.environ.get('DLPNO_OPEN_TRIPLES_DEVICES'):
            from electrolites.dlpno.open_triples_parallel import triples_devices
            triples_devices()  # Validate the visible devices before the CPU parent solve.
        if args.mode == 'gradient' and os.environ.get('DLPNO_OPEN_RING_DEVICES'):
            from electrolites.dlpno.open_ring_parallel import ring_devices
            ring_devices()
        if args.mode == 'gradient' and os.environ.get('DLPNO_OPEN_TRIPLES_SOURCE_DEVICES'):
            from electrolites.dlpno.open_source_devices import source_devices
            source_devices('DLPNO_OPEN_TRIPLES_SOURCE_DEVICES')
        os.environ['DLPNO_OPEN_CCSD_DEVICES'] = args.devices
        os.environ.setdefault('DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB', '1024')
        os.environ.setdefault('DLPNO_ADJOINT_CUDA_GRAPH', '1')
    from benchmarks.dlpno_open_triples import native
    d, info = parent(args.case, args.basis, screen=args.mode == 'mp2',
                     ccsd_only=args.mode in ('plan', 'operator'), ri_cache_mib=args.ri_cache_mib,
                     scf_threads=args.scf_threads, scf_memory_mb=args.scf_memory_mb)
    print(args.case, 'parent', info['wall'], 's', info['strong'], 'strong pairs', flush=True)
    if args.mode == 'gradient':
        if args.compare_fused:
            compare_fused(args.case, d, info, args.output)
            return
        from benchmarks.dlpno_open_alkyl import run
        run(args.case, d, info, 1, args.output, defer_gc=True)
        return
    report = dict(mode=args.mode, job=os.getenv('SLURM_JOB_ID'), parent=info)
    if args.mode in ('plan', 'operator'):
        from benchmarks.dlpno_open_alkyl import _device_memory, _host_peak
        enabled = gc.isenabled()
        try:
            gc.disable()
            start = time.perf_counter()
            if args.mode == 'operator':
                import cupy as cp
                with _device_memory() as memory:
                    report['ccsd'] = probe(d, len(devices), execute=True)
                report.update(device_memory=memory, gpu_bytes=[
                    cp.cuda.runtime.getDeviceProperties(i)['totalGlobalMem'] for i in devices])
            else:
                report['ccsd'] = probe(d, len(devices))
            report.update(devices=devices, seconds=time.perf_counter()-start, host_peak_MiB=_host_peak())
        finally:
            gc.collect()
            if enabled:
                gc.enable()
    args.output.write_text(json.dumps(report, indent=2, default=native, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
