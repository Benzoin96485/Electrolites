"""GPU execution of independent T3 sectors, including the S and Fock VJP."""
from contextlib import contextmanager
from pathlib import Path

import cupy as cp
import numpy as np


_source = (Path(__file__).parents[1] / 'kernels/open_triples_spin.cu').read_text()
_links = cp.RawKernel(_source, 'spin_links')
_norms = cp.RawKernel(_source, 'block_norms')


class _Part:
    """One device and stream. Every edge uses two rectangular intermediates."""

    def __init__(self, plan, shard):
        self.shard = shard
        self.device = shard.device
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.batches = []
        with self.stream:
            self.s = cp.asarray(shard.matrices)
            self.f = cp.asarray(plan.factors)
            e = shard.edges
            size = e[:, 5]*e[:, 10]*(e[:, 9]+e[:, 6])
            if size.max(initial=0) >= 2**31 or e[:, 5:11].max(initial=0)**3 >= 2**31:
                raise ValueError('T3 tile exceeds kernel indexing range')
            # Large domains use a bounded global scratch tile. The common
            # case needs no global intermediates or index arrays per element.
            lower = 0
            for width in (512, 1024, 2048, 3072, 4096, 5888):
                rows = e[(size > lower) & (size <= width)]
                if len(rows):
                    self.batches.append((cp.asarray(rows), width*8, 0))
                lower = width
            large = e[size > lower]
            work = 0
            if len(large):
                width = int(size.max())
                count = max(1, (64 << 20)//(width*8))
                work = width*min(count, len(large))
                for i in range(0, len(large), count):
                    self.batches.append((cp.asarray(large[i:i+count]), 0, width))
            self.scratch = cp.empty(work)
        self.stats = dict(device=self.device, sectors=shard.sectors,
                          variables=len(shard.indices), cost=shard.cost, links=len(e),
                          scratch_bytes=self.scratch.nbytes, global_links=len(large),
                          batches=len(self.batches), matrix_elements=len(shard.matrices))

    @contextmanager
    def active(self):
        with cp.cuda.Device(self.device), self.stream:
            yield

    def run(self, x, out, mode, z=None, df=None):
        for edges, shared, stride in self.batches:
            args = (edges, self.s, self.f, x, out, x if z is None else z, out if df is None else df,
                    self.scratch, np.int64(stride), np.int32(mode))
            _links((len(edges),), (128,), args, shared_mem=shared)

    def sync(self):
        with cp.cuda.Device(self.device):
            self.stream.synchronize()


@contextmanager
def _parts(plan):
    parts = []
    try:
        for shard in plan.shards:
            with cp.cuda.Device(shard.device):
                parts.append(_Part(plan, shard))
        yield parts
    finally:
        for part in parts:
            part.sync()
        parts.clear()


def source_bars(plan, t, z, stats):
    """A single S and f reduction per participating device, in device-list order."""
    with _parts(plan) as parts:
        stats['source_shards'] = [p.stats for p in parts]
        stats['tiles'] = sum(len(p.batches) for p in parts)
        stats['estimated_peak_bytes'] = max(p.scratch.nbytes for p in parts)
        for p in parts:
            with p.active():
                p.t = cp.asarray(t[p.shard.indices])
                p.z = cp.asarray(z[p.shard.indices])
                p.ds = cp.zeros_like(p.s)
                p.df = cp.zeros_like(p.f)
        for p in parts:
            with p.active():
                p.run(p.t, p.ds, 2, p.z, p.df)
        for p in parts:
            with p.active():
                s, f = p.ds.get(), p.df.get()
            yield p.shard, s, f


class SpinAction:
    """Device-resident simultaneous iterations with a host GMRES fallback."""

    def __init__(self, plan, forward):
        self.plan = plan
        self._owner = _parts(plan)
        self.parts = self._owner.__enter__()
        self.mode = int(not forward)
        self.statistics = dict(backend='cupy', kind='overlap_forward' if forward else 'overlap_transpose',
                               order=3, calls=0, links=len(plan.rows), partition='virtual_spin',
                               devices=plan.devices, shards=[p.stats for p in self.parts],
                               batches=sum(len(p.batches) for p in self.parts))
        try:
            for p in self.parts:
                with p.active():
                    p.diag = cp.asarray(plan.diagonal[p.shard.indices])
                    p.x = cp.empty_like(p.diag)
                    p.y = cp.empty_like(p.diag)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._owner is not None:
            self._owner.__exit__(None, None, None)
            self._owner = None

    def _apply(self):
        self.statistics['calls'] += 1
        for p in self.parts:
            with p.active():
                cp.multiply(p.diag, p.x, out=p.y)
                p.run(p.x, p.y, self.mode)

    def _result(self, attr):
        out = np.empty_like(self.plan.diagonal)
        for p in self.parts:
            with p.active():
                out[p.shard.indices] = getattr(p, attr).get()
        return out

    def __call__(self, vector):
        for p in self.parts:
            with p.active():
                p.x.set(vector[p.shard.indices])
        self._apply()
        return self._result('y')

    def forward(self, state, masks):
        def pack(blocks):
            return np.concatenate([blocks[k][m] for k, m in masks.items()])

        x, w = pack(state.T3), pack(state.W3)
        weights = (w+pack(state.V3))/6.
        sizes = np.array([m.size for m in masks.values()])
        for p in self.parts:
            ix = p.shard.indices
            with p.active():
                p.x.set(x[ix])
                p.w = cp.asarray(w[ix])
                p.weights = cp.asarray(weights[ix])
                p.blocks = cp.asarray(p.shard.blocks)
                p.summary = cp.empty(len(masks)+1)
        previous = 0.
        for _ in range(state.opt['MAXITER']):
            self._apply()
            for p in self.parts:
                with p.active():
                    p.y += p.w
                    p.x -= p.y/p.diag
                    p.summary.fill(0.)
                    _norms((len(p.blocks),), (128,), (p.blocks, p.y, p.summary))
                    p.summary[-1] = p.x @ p.weights
            # Preserve the original maximum over *triples*. An occupied
            # triple can have its three spin permutations on different GPUs.
            totals = np.zeros(len(masks)+1)
            for p in self.parts:
                with p.active():
                    totals += p.summary.get()
            rms = float(np.sqrt(np.max(totals[:-1]/sizes)))
            change = float(totals[-1]-previous)
            if rms < state.opt['R_CONVERGENCE'] and abs(change) < state.opt['E_CONVERGENCE']:
                self.statistics.update(rms=rms, energy_change=change)
                return self._result('x')
            if not np.isfinite(rms+change):
                break
            previous = totals[-1]
        return None

    def solve_adjoint(self, rhs, atol, rtol):
        # A^T is not assumed symmetric. The same disjoint sectors hold in
        # reverse. Check the unpreconditioned residual before returning x.
        threshold = max(atol, rtol*np.linalg.norm(rhs))
        for p in self.parts:
            with p.active():
                p.rhs = cp.asarray(rhs[p.shard.indices])
                p.x.fill(0.)
        for step in range(60):
            self._apply()
            for p in self.parts:
                with p.active():
                    p.y -= p.rhs
                    p.norm = p.y @ p.y
            norm2 = 0.
            for p in self.parts:
                with p.active():
                    norm2 += float(p.norm)
            if norm2 <= threshold**2:
                self.statistics.update(solver='jacobi', residual_norm=float(np.sqrt(norm2)))
                return self._result('x'), step
            if not np.isfinite(norm2):
                break
            for p in self.parts:
                with p.active():
                    p.x -= p.y/p.diag
        self.statistics['solver'] = 'gmres_fallback'
        return None
