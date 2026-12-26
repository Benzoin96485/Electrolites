"""Throughput and allocator peaks for the optional neutral link batches.

Each backend runs in a fresh process. A separate pass measures live
allocation peaks across preparation and a pair of eight-row actions.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import gc
import json
from math import ceil
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from electrolites import local_ee_pair as ree
from .local_ee_graph import BACKENDS, _runtime, _systems, _measure, _solve

DATA = Path(__file__).parent / 'data' / 'local_ee_pair_links.json'
BATCH_MB = 512.


@contextmanager
def _cupy_memory():
    import cupy
    from cupy.cuda.memory_hook import MemoryHook

    class Probe(MemoryHook):
        name = 'ee_links'
        live = peak = 0

        def malloc_postprocess(self, **kw):
            if kw['mem_ptr']:
                self.live += kw['mem_size']
                self.peak = max(self.peak, self.live)

        def free_postprocess(self, **kw):
            if kw['mem_ptr']:
                self.live -= kw['mem_size']

    pool, watch = cupy.cuda.MemoryPool(), Probe()

    def read():
        if watch.live != pool.used_bytes():
            raise RuntimeError(('inconsistent CuPy pool sample', watch.live, pool.used_bytes()))
        return watch.live, watch.peak, pool.total_bytes()

    with cupy.cuda.using_allocator(pool.malloc), watch:
        yield read


@contextmanager
def _torch_memory():
    from torch import cuda
    cuda.empty_cache()
    initial = cuda.memory_allocated()
    reserved = cuda.memory_reserved()
    cuda.reset_peak_memory_stats()

    def read():
        return (cuda.memory_allocated()-initial, cuda.max_memory_allocated()-initial,
                cuda.max_memory_reserved()-reserved)

    yield read


def _memory(which, mod, ref, sp, opts, sync):
    gc.collect()
    sync()
    x = np.random.default_rng(61).normal(size=(8, sp.size))
    probe = _cupy_memory if which == 'cupy' else _torch_memory
    with probe() as read:
        p = mod.Problem(ref, mode='projected', **opts).prepare(sp)
        sync()
        setup, setup_peak, _ = read()
        for left in (False, True):
            p.action(sp, x, left=left)
        sync()
        held, peak, reserved = read()
        if not (0 < setup <= setup_peak <= peak <= reserved and setup <= held <= peak):
            raise RuntimeError(('inconsistent memory statistics', setup, setup_peak,
                                held, peak, reserved))
        out = dict(setup=setup, setup_peak=setup_peak, after_pair=held, peak=peak,
                   reserved=reserved)
        if p.batch_info is not None:
            out['plan'] = asdict(p.batch_info)
            if p.batch_info.max_rows < 8 or p.batch_info.failures:
                raise RuntimeError('insufficient link batch budget')
        if which == 'graph' and p.graph_info.fallback:
            raise RuntimeError('insufficient graph budget')
        p.clear_cache()
    return out


def _cases():
    for name, mod, ref, sp, sector in _systems():
        yield name, mod, ref, sp, sector
        if mod is ree:
            full = ree.Space(ref.full_space('IP'), sp.triplet)
            yield name+'_full', mod, ref, full, sector


def _worker(which, path):
    runtime, meta, sync = _runtime(which)
    data = dict(meta=meta, rows={})
    for name, mod, ref, sp, sector in _cases():
        system = dict(dim=sp.size)
        for label, budget in [('separate', 0.), ('batched', BATCH_MB)]:
            opts = dict(runtime, batch_mb=budget, **sector)
            actions = {str(n): _measure(which, mod, ref, sp, opts, sync, n) for n in (2, 8)}
            print(which, name, label, [r['median_s'] for r in actions.values()], flush=True)
            memory = None if which == 'cpu' else _memory(which, mod, ref, sp, opts, sync)
            solve = _solve(mod, ref, sp, opts, sync)
            system[label] = dict(actions=actions, memory=memory, solve=solve)
            print(which, name, label, 'memory', memory, 'solve', solve, flush=True)
        data['rows'][name] = system
        path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def payback(series, control):
    """Crossover count within one already initialized backend."""
    slope = control['median_s']-series['median_s']
    start = series['setup_s']+series['first_s']-control['setup_s']-control['first_s']
    if slope == 0:
        return 1 if start <= 0 else None
    return max(1, 1+ceil(start/slope)) if slope > 0 else None


def combine(data):
    for backend in data.values():
        for name, series in backend['rows'].items():
            ref = data['cpu']['rows'][name]['separate']['solve']['energy']
            for label in ('separate', 'batched'):
                np.testing.assert_allclose(series[label]['solve']['energy'], ref,
                                           atol=1e-8, rtol=0.)
            for n, entry in series['batched']['actions'].items():
                entry['payback'] = payback(entry, series['separate']['actions'][n])
    return data


def run():
    data = {}
    for which in BACKENDS:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'links.json')
            subprocess.run([sys.executable, '-u', '-m', 'benchmarks.local_ee_pair_links',
                            '--worker', which, '--out', path], check=True)
            data[which] = json.loads(path.read_text())
    return combine(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=BACKENDS)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.worker:
        _worker(args.worker, args.out)
    else:
        args.out.write_text(json.dumps(run(), indent=2, allow_nan=False)+'\n')
