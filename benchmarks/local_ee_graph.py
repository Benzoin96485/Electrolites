"""Fresh-process CPU, CuPy and optional torch CUDA graph neutral-action timings.

Run on one GPU node with two CPU threads. Each backend builds the same
CPU references. Measurements include initial module and device startup
separately from link construction and the first pair of applications.
"""
import argparse
import gc
import json
from math import ceil
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from pyscf import gto, lib, scf

from electrolites import local_ee_pair as ree, local_eom_pair as rp
from electrolites import local_uee_pair as uee, local_ueom_pair as up
from .local_eom import ATOM as WATER
from .local_eom_pair import _ground, _max
from .local_uee_pair import ATOM, CUTS
from .local_ueom_pair import _solver

DATA = Path(__file__).parent / 'data' / 'local_ee_graph.json'
BACKENDS = ('cpu', 'cupy', 'eager', 'graph')
BUDGET = 768.


def _runtime(which):
    start = perf_counter()
    if which == 'cpu':
        meta = dict(package=np.__version__, device='cpu')
        def sync():
            pass
        opt = dict(backend='cpu')
    elif which == 'cupy':
        import cupy
        cupy.zeros(1).get()
        sync = cupy.cuda.Device().synchronize
        meta = dict(package=cupy.__version__,
                    device=cupy.cuda.runtime.getDeviceProperties(0)['name'].decode())
        opt = dict(backend='gpu')
    else:
        import torch
        torch.zeros(1, device='cuda').cpu()
        sync = torch.cuda.synchronize
        meta = dict(package=torch.__version__, cuda=torch.version.cuda,
                    device=torch.cuda.get_device_name())
        opt = dict(backend='torch', graph_mb=BUDGET if which == 'graph' else 0.)
    sync()
    meta['runtime_s'] = round(perf_counter()-start, 6)
    meta['threads'] = lib.num_threads()
    return opt, meta, sync


def _systems():
    mf = scf.UHF(gto.M(atom=ATOM, basis='def2-svp', spin=1, verbose=0)).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('UHF failed')
    u = up.from_dlpno(_solver(mf, 'qro', tight=True, ensure_minimum=True, **CUTS))
    for full in (False, True):
        name = 'uhf_full' if full else 'uhf'
        yield name, uee, u, uee.Space.from_reference(u, full=full), {}
    r = rp.from_dlpno(_ground(WATER, 1))
    for triplet in (False, True):
        sp = ree.Space(r.local_space('IP'), triplet)
        yield 'triplet' if triplet else 'singlet', ree, r, sp, dict(triplet=triplet)


def _measure(which, mod, ref, space, opts, sync, n):
    """One fresh setup, first pair of calls and five warm pairs on new inputs."""
    gc.collect()
    sync()
    start = perf_counter()
    p = mod.Problem(ref, mode='projected', **opts).prepare(space)
    sync()
    setup = perf_counter()-start
    host = mod.Problem(ref, mode='projected', triplet=space.triplet) if mod is ree else (
        mod.Problem(ref, mode='projected'))
    rng = np.random.default_rng(781)
    times, errors = [], []
    for _ in range(6):
        x = rng.normal(size=(n, space.size))
        start = perf_counter()
        y, z = p.action(space, x), p.action(space, x, left=True)
        sync()
        times.append(perf_counter()-start)
        errors.extend((_max(y-host.action(space, x)), _max(z-host.action(space, x, left=True))))
    info = dict(payload_bytes=p.cache_bytes, setup_s=round(setup, 6), first_s=round(times[0], 6),
                median_s=round(float(np.median(times[1:])), 6), max_error=max(errors))
    if info['max_error'] > 1e-10:
        raise RuntimeError('inconsistent projected action')
    if which == 'graph':
        g = p.graph_info
        if g.replays != 10 or g.fallback:
            raise RuntimeError('graph cache was ineffective')
        info.update(retained_bytes=g.retained_bytes, replays=g.replays)
    return info


def _solve(mod, ref, space, opts, sync):
    gc.collect()
    sync()
    start = perf_counter()
    p = mod.Problem(ref, mode='projected', **opts)
    roots = p.solve(space, 2, left=True, tol=1e-8, max_cycle=160)
    sync()
    stats = dict(seconds=round(perf_counter()-start, 5),
                 energy=roots.energies.round(10).tolist(),
                 residual=_max(roots.projected_residual))
    if p.graph_info is not None:
        info = p.graph_info
        stats.update(eager=info.eager, replays=info.replays,
                     retained_bytes=info.retained_bytes, fallback=list(info.fallback))
    return stats


def _worker(which):
    options, meta, sync = _runtime(which)
    rows = {}
    for name, mod, ref, sp, sector in _systems():
        opts = dict(options, **sector)
        row = dict(dim=sp.size, batches={})
        for n in (2, 8):
            data = _measure(which, mod, ref, sp, opts, sync, n)
            row['batches'][str(n)] = data
            print(which, name, n, data, flush=True)
        row['solve'] = _solve(mod, ref, sp, opts, sync)
        print(which, name, row['solve'], flush=True)
        rows[name] = row
    return dict(meta=meta, rows=rows)


def payback(data, name, n, baseline, *, include_runtime):
    """First repeat count from which the graph timing model stays competitive."""
    def terms(which):
        r = data[which]
        x = r['rows'][name]['batches'][str(n)]
        cold = x['setup_s']+x['first_s']
        if include_runtime:
            cold += r['meta']['runtime_s']
        return cold, x['median_s']

    a, b = terms('graph')
    c, d = terms(baseline)
    if d == b:
        return 1 if a <= c else None
    if d < b:
        return None
    return max(1, 1+ceil((a-c)/(d-b)))


def run():
    data = {}
    for which in BACKENDS:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'run.json')
            subprocess.run([sys.executable, '-u', '-m', 'benchmarks.local_ee_graph',
                            '--worker', which, '--out', path], check=True)
            data[which] = json.loads(path.read_text())
    for name, row in data['graph']['rows'].items():
        for n, x in row['batches'].items():
            x['payback'] = {
                base: [payback(data, name, n, base, include_runtime=b) for b in (False, True)]
                for base in BACKENDS[:-1]}
        for base in BACKENDS[:-1]:
            b = data[base]['rows'][name]
            np.testing.assert_allclose(row['solve']['energy'], b['solve']['energy'],
                                       atol=1e-8, rtol=0.)
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=BACKENDS)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = _worker(args.worker) if args.worker else run()
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
