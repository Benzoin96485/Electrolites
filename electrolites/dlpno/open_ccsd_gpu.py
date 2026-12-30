"""CCSD amplitude transpose for high-spin DLPNO on one or more GPUs.

Only the independent amplitudes require cotangents here. The host graph
still propagates derivatives into weak pairs, orbitals and RI primitives
in the final sweep. No Jacobian is materialized.
"""
from contextlib import ExitStack
import os
from types import SimpleNamespace

import cupy as cp
import numpy as np

from . import reverse as ad
from .cuda_graph_blas import CaptureBLAS
from .open_adjoint import OpenAdjoint
from .reference_cpu import rebind
from .ref_uhf2 import RefUDLPNO2


def ccsd_devices():
    """Return explicit CUDA-visible device ordinals, or use the current device."""
    raw = os.environ.get('DLPNO_OPEN_CCSD_DEVICES', '').strip()
    if not raw:
        return ()
    devices = tuple(int(x) for x in raw.split(','))
    if (len(set(devices)) != len(devices) or min(devices) < 0
            or max(devices) >= cp.cuda.runtime.getDeviceCount()):
        raise ValueError('DLPNO_OPEN_CCSD_DEVICES must list distinct visible CUDA devices')
    return () if devices == (cp.cuda.Device().id,) else devices


class _SpinBLAS(CaptureBLAS):
    """Avoid a failing native strided GEMM on long, narrow exchange reductions."""

    def matmul(self, a, b):
        # Reproduced on A100 for (1,5,1848) @ (1,1848,17) in the
        # QRO/6-31G CCSD transpose. Keep all partial sums in FP64 on GPU.
        if (a.ndim >= 2 and b.ndim >= 2 and a.shape[-1] > 1024
                and min(a.shape[-2], b.shape[-1]) <= 32):
            result = None
            for start in range(0, a.shape[-1], 768):
                tile = slice(start, start+768)
                partial = super().matmul(a[..., tile], b[..., tile, :])
                if result is None:
                    result = partial
                else:
                    result += partial
            return result
        return super().matmul(a, b)


class _DeviceEquations(RefUDLPNO2):
    xp = cp
    _assign_pairs = OpenAdjoint._assign_pairs
    _cc_rows = OpenAdjoint._cc_rows

    def S(self, p, q):
        return self._S[p, q]

    def _ring_np(self, p, K, J, q):
        return self._np[p, K, J, q]


for _name in ('_dress', '_R1', '_R2', '_Fp_oo', '_ring_X', '_ring_Z'):
    setattr(_DeviceEquations, _name, rebind(getattr(RefUDLPNO2, _name),
            np=ad.Numpy(cp), lib=SimpleNamespace(einsum=ad.einsum)))


class CCSDPlan:
    """Keep only the local tensors read by the converged CCSD residual."""
    def __init__(self, state, x, residual, singles, doubles):
        self.topology = {k: getattr(state, k) for k in (
            'pl', 'so', 'so_index', 'spin_neighbors', 'lmos', 'pairs_for_lmo',
            'Xa', 'Xb', 'sop', '_group_spin_blocks')}
        self.blocks = state.cc
        self.overlaps, self.ring = state._S, state._np
        self.weak = {k: v for k, v in state.T2.items()
                     if not state.strong[state._sp(k)]}
        self.x, self.residual = x, residual
        self.singles, self.doubles = singles, doubles

    def build(self):
        return _CCSDAction(self)


def _constant(value):
    return ad.Variable(cp.asarray(value), tracked=False)


class _CCSDAction:
    def __init__(self, plan):
        from . import cuda_graph_replay
        self.graph = None
        self.stream = cp.cuda.Stream(non_blocking=True)
        with self.stream:
            view = object.__new__(_DeviceEquations)
            view.__dict__.update(plan.topology)
            view._S = {k: _constant(v) for k, v in plan.overlaps.items()}
            view._np = {k: _constant(v) for k, v in plan.ring.items()}
            view.T2 = {k: _constant(v) for k, v in plan.weak.items()}
            view.cc = [None] * len(view.pl)
            for p, (i, j) in enumerate(view.pl.pairs):
                if i <= j:
                    block = plan.blocks[p]
                    b = _constant(block['B'])
                    o = block['o']
                    view.cc[p] = view.cc[view.pl.ji[p]] = dict(
                        block, B=b, f=_constant(block['f']), Bov=b[:, :o, o:])
            g = {k: view._G_cc(k) for k in view.sop}
            doubles = {k: tuple(cp.asarray(a) for a in ix) for k, ix in plan.doubles.items()}
            vector = ad.Variable(cp.asarray(plan.x))
            view._assign_pairs(vector, plan.singles, doubles)
            rows = view._cc_rows(g, plan.singles, doubles)
            err = float(cp.max(abs(rows.v-cp.asarray(plan.residual))))
            if not np.isfinite(err) or err > 1e-9:
                raise RuntimeError(f'GPU CCSD residual differs from host by {err:.3e}')
            self.linear = ad.Linearization([rows], [vector])
            self.statistics = dict(backend='cupy', kind='ccsd_transpose',
                                   residual_replay_error=err, calls=0, **self.linear.statistics)
            if cuda_graph_replay.enabled():
                self.graph = cuda_graph_replay.Replay(self.linear, [cp.zeros_like(vector.v)],
                                                       blas_factory=_SpinBLAS)
                self.statistics['graph'] = self.graph.statistics
            self.stream.synchronize()

    def __call__(self, vector):
        self.statistics['calls'] += 1
        with self.stream:
            apply = self.linear if self.graph is None else self.graph
            return apply([cp.asarray(vector)])[0].get()

    def close(self):
        with self.stream:
            if self.graph is not None:
                self.graph.release()
            self.linear = None


_SCATTER = cp.RawKernel(r"""
extern "C" __global__ void weighted_scatter(const double *input, double *output, const unsigned int *src,
        const unsigned int *dst, const double *weights, const long long size,
        const long long positive, const long long units) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        const double w = i < positive ? 1. : (i < units ? -1. : weights[i-units]);
        atomicAdd(output + dst[i], w * input[src[i]]);
    }
}
""", 'weighted_scatter')


_TABLE_TILE_BYTES = 32 << 20


def _upload_table(blocks, size, tile, stream):
    """Transfer a CCSD table in its original C-order offset layout.

    A large single-device plan has no packed host array for constants.
    Put consecutive blocks into one pinned tile, including noncontiguous
    slices. Wait for the stream before reusing the tile for other entries
    or scatter indices. Large blocks need no full contiguous copy.
    """
    target = cp.empty(size, dtype=tile.dtype)
    count = tile.size

    def upload(start, size):
        try:
            target[start:start+size].set(tile[:size], stream=stream)
        finally:
            # Keep both buffers live until the copy has stopped, even
            # if an asynchronous error surfaces during submission.
            stream.synchronize()
        return start+size

    offset = used = 0
    for block in blocks:
        if used and block.size > count-used:
            offset = upload(offset, used)
            used = 0
        if block.size <= count:
            tile[used:used+block.size].reshape(block.shape)[...] = block
            used += block.size
        else:
            flat = block.reshape(-1) if block.flags.c_contiguous else block.flat
            for lo in range(0, block.size, count):
                n = min(count, block.size-lo)
                tile[:n] = flat[lo:lo+n]
                offset = upload(offset, n)
    if used:
        offset = upload(offset, used)
    if offset != size:
        raise RuntimeError('Inconsistent CCSD table')
    return target


class BatchedTranspose:
    """One device allocation per table, one schedule reused by every GMRES step."""

    def __init__(self, linear, *, plan=None):
        from .open_ccsd_batch import BatchPlan

        build = plan is None
        if build:
            plan = BatchPlan(linear, defer_pack=True)
        self.statistics = dict(backend='cupy', kind='batched_ccsd_transpose',
                               device=cp.cuda.Device().id, calls=0,
                               **linear.statistics, **plan.statistics)
        if plan.statistics['device_bytes'] > cp.cuda.runtime.memGetInfo()[1]:
            raise MemoryError('CCSD transpose tables exceed device capacity. '
                              'Split the residual with DLPNO_OPEN_CCSD_DEVICES.')
        if build:
            if max(plan.statistics['fixed_bytes'], plan.statistics['scatter_bytes']) > _TABLE_TILE_BYTES:
                plan._pack_scatters()
                self.statistics['table_tile_bytes'] = _TABLE_TILE_BYTES
            else:
                plan._pack()
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.graph = None
        self.steps = []
        try:
            self._install(plan)
        except BaseException:
            self.close()
            raise

    def _install(self, plan):
        from . import cuda_graph_replay, vbatch
        tile = (_pinned(_TABLE_TILE_BYTES//8) if 'table_tile_bytes' in self.statistics else None)

        def upload(a):
            if tile is None or a.nbytes <= tile.nbytes:
                return cp.asarray(a)
            return _upload_table([a], a.size, tile.view(a.dtype), self.stream)

        with self.stream:
            self.work = cp.empty(plan.size)
            self.fixed = (cp.asarray(plan.constants) if tile is None else
                          _upload_table(plan.constants, plan.fixed_size, tile, self.stream))
            self.seed = self.work[int(plan.seed[0]):int(plan.seed[-1])+1]
            self.result = self.work[int(plan.result[0]):int(plan.result[-1])+1]
            gemm = vbatch._kern('vgemm')
            for level in range(plan.depth):
                for s, d, src, dst, w, pos, neg in plan.scatter_groups(level):
                    args = (self.work[s:], self.work[d:], upload(src), upload(dst), upload(w),
                            np.int64(src.size), np.int64(pos), np.int64(pos+neg))
                    self.steps.append((_SCATTER, ((src.size+255)//256,), (256,), args))
                for tm, tn, group in plan.product_groups(level):
                    left, v, c, out, m, n, k = group.T
                    a = self.work.data.ptr+8*v
                    b = self.fixed.data.ptr+8*c
                    args = (cp.asarray(np.where(left, a, b)), cp.asarray(np.where(left, b, a)),
                            cp.asarray(self.work.data.ptr+8*out))
                    dims = cp.asarray(np.column_stack((m, n, k, k, n, n)).astype(np.int32))
                    # Each temporary product owns its output. The next
                    # scatter sums contributions to shared pair blocks.
                    args += (dims, cp.ones(len(group)), np.int32(tn),
                             np.int32(0), np.int32(0), np.int32(0))
                    self.steps.append((gemm, (len(group), tm*tn), (16, 16), args))
            self.statistics['kernel_launches'] = len(self.steps)
            self.work.fill(0.)
            self._run()
            self.stream.synchronize()
            if cuda_graph_replay.enabled():
                self.stream.begin_capture()
                try:
                    self._run()
                finally:
                    self.graph = self.stream.end_capture()
                self.statistics['graph'] = dict(released=False, calls=0)

    def _run(self):
        for kernel, grid, block, args in self.steps:
            kernel(grid, block, args)

    def _enqueue(self, vector):
        self.statistics['calls'] += 1
        with self.stream:
            self.work.fill(0.)
            self.seed.set(vector)
            if self.graph is None:
                self._run()
            else:
                self.graph.launch(self.stream)
                self.statistics['graph']['calls'] += 1

    def __call__(self, vector):
        vector = np.ascontiguousarray(vector)
        self._enqueue(vector)
        return self.result.get(stream=self.stream)

    def close(self):
        try:
            self.stream.synchronize()
        finally:
            if self.graph is not None:
                self.graph = None
                if 'graph' in self.statistics:
                    self.statistics['graph']['released'] = True
            self.steps.clear()
            self.seed = self.result = self.work = self.fixed = None


def _pinned(size):
    return np.frombuffer(cp.cuda.alloc_pinned_memory(8*size), dtype=np.float64, count=size)


class ShardedTranspose:
    """Apply the sum of row-block VJPs during a single host Krylov solve."""

    def __init__(self, linear, devices, owners):
        from .open_ccsd_batch import build_shards
        if set(owners) != set(range(len(devices))):
            raise ValueError('Each CCSD device needs its own residual rows')
        self.parts = []
        stats = []

        def install(i, ix, view, plan):
            device = devices[i]
            with cp.cuda.Device(device):
                seed = _pinned(ix.size)
                result = _pinned(linear.inputs[0].value.size)
                action = BatchedTranspose(view, plan=plan)
                self.parts.append((device, ix, action, seed, result))
                action.statistics['seed_elements'] = ix.size
                stats.append(action.statistics)

        try:
            pipeline = os.environ.get('DLPNO_OPEN_CCSD_PIPELINE', '0') == '1'
            build = build_shards(linear, owners, install, pipeline=pipeline)
        except BaseException:
            self.close()
            raise
        totals = {k: sum(s[k] for s in stats) for k in (
            'workspace_bytes', 'fixed_bytes', 'scatter_bytes', 'gemms', 'scatter_elements',
            'unit_scatter_elements',
            'table_bytes', 'device_bytes', 'kernel_launches')}
        self.statistics = dict(backend='cupy', kind='batched_ccsd_transpose', calls=0,
                               partition='spatial_pairs', devices=devices, shards=stats, build=build,
                               peak_device_plan_bytes=max(s['device_bytes'] for s in stats),
                               **linear.statistics, **totals)

    def __call__(self, vector):
        self.statistics['calls'] += 1
        # Reuse pinned buffers. Enqueue all graphs and transfers before the
        # first wait, then sum in fixed device order. No peer access required.
        for device, ix, action, seed, result in self.parts:
            with cp.cuda.Device(device):
                np.take(vector, ix, out=seed)
                action._enqueue(seed)
                action.result.get(stream=action.stream, out=result, blocking=False)
        total = np.zeros_like(vector)
        for device, _, action, _, result in self.parts:
            with cp.cuda.Device(device):
                action.stream.synchronize()
            total += result
        return total

    def close(self):
        def release(device, action):
            with cp.cuda.Device(device):
                action.close()

        # A stream error on one device must not strand another shard.
        # Retain all pinned vectors until each stream has been drained.
        with ExitStack() as cleanup:
            cleanup.callback(self.parts.clear)
            for device, _, action, _, _ in reversed(self.parts):
                cleanup.callback(release, device, action)
