"""Overlap independent host RI pullbacks with the serial correlation sweep.

Only explicitly registered large NumPy operations run in the pool. The
caller owns all graph mutation and all additions, including RI scatters.
Futures are merged in submission order before the first parent is visited.
"""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import os
import time


def _default_workers(backend):
    # The pool runs BLAS operations concurrently with the main sweep. Do
    # not multiply an unknown number of BLAS threads or exceed a small
    # per-task CPU allocation. Explicit worker settings take precedence.
    limits = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
    if backend != 'cupy' or any(os.environ.get(k) != '1' for k in limits):
        return 0
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    allocation = os.environ.get('SLURM_CPUS_PER_TASK', '')
    if allocation.isdigit():
        cpus = min(cpus or 1, int(allocation))
    return 3 if (cpus or 1) >= 4 else 0


def source_window(diagnostics, backend=None):
    setting = os.environ.get('DLPNO_OPEN_SOURCE_WORKERS')
    workers = int(setting) if setting is not None else _default_workers(backend)
    if not workers:
        return None
    window = int(os.environ.get('DLPNO_OPEN_SOURCE_WINDOW', '16'))
    budget = int(os.environ.get('DLPNO_OPEN_SOURCE_MIB', '256')) << 20
    return HostSources(workers, window, budget, diagnostics)


class HostSources:
    def __init__(self, workers, window, budget, diagnostics):
        if min(workers, window, budget) < 1:
            raise ValueError('Host source worker count, window and memory budget must be positive')
        self.workers, self.window, self.budget = workers, window, budget
        self.costs = {}
        self.stats = diagnostics['source_window'] = dict(
            workers=workers, window=window, budget_bytes=budget, peak_bytes=0,
            submitted=0, max_pending=0, wait_seconds=0., oversized=0)

    def register(self, block, cost):
        # Store IDs, never records. Unreachable trial roots must remain
        # collectible and the consumed graph must release its primals.
        if cost > self.budget:
            self.stats['oversized'] += 1
        else:
            self.costs[block._record.id] = cost
        return block

    def __enter__(self):
        self.pool = ThreadPoolExecutor(max_workers=self.workers)
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.costs.clear()

    def visit(self, records, graph, bars, accumulate, stats):
        pending, readers = deque(), Counter()
        active, counts = graph.active, self.stats
        reserved = 0

        def merge():
            nonlocal reserved
            future, parents, owned, size = pending.popleft()
            start = time.perf_counter()
            contributions = future.result()
            counts['wait_seconds'] += time.perf_counter()-start
            for p, value in zip(parents, contributions):
                if p in active:
                    accumulate(p, value, owned)
                    readers[p] -= 1
                    if not readers[p]:
                        del readers[p]
            reserved -= size

        for r in records:
            # A worker holds its own primal arrays and seed. It may read
            # shapes of its active parents until it has been joined here.
            while r in readers:
                merge()
            if r.id in self.costs and r not in graph.stops and r in bars:
                size = self.costs[r.id]
                while len(pending) >= self.window or reserved+size > self.budget:
                    merge()
                seed = bars.pop(r)
                parents = r.parents
                if r.selected_pullback is not None:
                    need = [p in active for p in parents]
                    stats['skipped_parent_pullbacks'] += need.count(False)
                    future = self.pool.submit(r.selected_pullback, seed, need)
                else:
                    future = self.pool.submit(r.pullback, seed)
                readers.update(p for p in parents if p in active)
                pending.append((future, parents, r.owns_cotangents, size))
                reserved += size
                counts['submitted'] += 1
                counts['max_pending'] = max(counts['max_pending'], len(pending))
                counts['peak_bytes'] = max(counts['peak_bytes'], reserved)
                del seed, future, parents
            # A popped seed skips the ordinary evaluation. Its record
            # can still be released immediately by the consuming sweep.
            yield r
        while pending:
            merge()
