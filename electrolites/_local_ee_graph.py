"""Optional PyTorch CUDA graphs for host-driven projected pair EE actions.

The graph owns static input and output tensors for one batch shape and
direction in one prepared projection. No graph shares a private capture
pool with another graph. Standard CPU and CuPy actions are independent.
"""
from dataclasses import dataclass
from numbers import Real
from threading import Lock
import warnings

import numpy as np


@dataclass(frozen=True)
class GraphInfo:
    """Retained GPU cache estimate and application counters for the active space."""
    limit_bytes: int
    retained_bytes: int
    shapes: tuple
    fallback: tuple
    eager: int
    replays: int


class Torch:
    """Small float64 array interface for the two existing projected actions."""
    def __init__(self, graph_mb):
        try:
            import torch
        except ImportError as exc:
            raise ImportError("backend='torch' requires the optional CUDA build of PyTorch") from exc
        if not torch.cuda.is_available() or not getattr(torch.version, 'cuda', None):
            raise RuntimeError("backend='torch' requires a CUDA-enabled PyTorch installation "
                               "and a visible NVIDIA GPU")
        self.torch = torch
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.einsum = torch.einsum
        self.zeros_like, self.empty_like = torch.zeros_like, torch.empty_like
        self.limit = int(graph_mb*1e6)
        if self.limit and not hasattr(torch.cuda, 'CUDAGraph'):
            warnings.warn('PyTorch has no CUDA graph support, using eager GPU actions',
                          RuntimeWarning, stacklevel=3)
            self.limit = 0

    def asarray(self, a):
        if isinstance(a, np.ndarray) and (min(a.strides, default=0) < 0 or not a.flags.writeable):
            a = a.copy()
        return self.torch.as_tensor(a, device=self.device)

    def zeros(self, shape):
        return self.torch.zeros(shape, dtype=self.torch.float64, device=self.device)


def optional_backend(mode, backend, graph_mb):
    """Do not import torch until the explicit backend is requested."""
    if backend != 'torch':
        if graph_mb is not None:
            raise ValueError("graph_mb is only used with backend='torch'")
        return None
    if mode != 'projected':
        raise ValueError("backend='torch' needs mode='projected'")
    if graph_mb is None:
        graph_mb = 128.
    if (isinstance(graph_mb, bool) or not isinstance(graph_mb, Real)
            or not np.isfinite(graph_mb) or graph_mb < 0):
        raise ValueError('graph_mb must be finite and nonnegative')
    return Torch(graph_mb)


class GraphControls:
    @property
    def batch_info(self):
        """Batched link payload and row limit of this projection, if requested."""
        op = self._op.op if isinstance(self._op, Runner) else self._op
        batch = getattr(op, 'batch', None)
        return batch.info if batch is not None else None

    @property
    def graph_info(self):
        """Statistics for the current projected torch action, or None."""
        return self._op.info if isinstance(self._op, Runner) else None

    def clear_graphs(self):
        """Drop captured graphs while keeping projected Hamiltonian links."""
        if isinstance(self._op, Runner):
            self._op.clear()


def wrap(op, xp):
    return Runner(op, xp) if isinstance(xp, Torch) else op


@dataclass
class _Slot:
    graph: object
    source: object
    image: object
    nbytes: int


class Runner:
    """Retain graphs by batch length and transpose flag, with eager fallback."""
    def __init__(self, op, xp):
        self.op, self.xp, self.nbytes = op, xp, op.nbytes
        self.stream = xp.torch.cuda.Stream(device=xp.device)
        self.stream.wait_stream(xp.torch.cuda.current_stream(xp.device))
        self.lock = Lock()
        self.clear()

    def clear(self):
        with self.lock:
            self.slots = {}
            self.skipped = set()
            self.eager = self.replays = self.held = 0

    @property
    def info(self):
        with self.lock:
            return GraphInfo(self.xp.limit, self.held, tuple(sorted(self.slots)),
                             tuple(sorted(self.skipped)), self.eager, self.replays)

    def _capture(self, key, x, result):
        """Validate replay against the eager host row before retaining a graph."""
        _, left = key
        cuda, device = self.xp.torch.cuda, self.xp.device
        free, reserved = cuda.mem_get_info(device)[0], cuda.memory_reserved(device)
        graph = cuda.CUDAGraph()
        # Capture on the same nondefault stream as the completed warmup.
        # Calling the explicit methods avoids flushing unrelated allocator caches.
        graph.capture_begin(capture_error_mode='thread_local')
        try:
            y = self.op._contract(x, left)
        finally:
            graph.capture_end()
        graph.replay()
        check = y.cpu().numpy()
        if not np.allclose(check, result, rtol=5e-12, atol=5e-13):
            raise RuntimeError('captured and eager actions disagree')
        try:
            segments = cuda.memory_snapshot(mempool_id=graph.pool(), include_traces=False)
            pool = sum(block['total_size'] for block in segments)
        except (TypeError, AttributeError, NotImplementedError):
            # Older allocators have no per-pool query. Keep the global deltas.
            pool = 0
        size = x.nbytes+max(pool, y.nbytes, free-cuda.mem_get_info(device)[0],
                            cuda.memory_reserved(device)-reserved)
        return _Slot(graph, x, y, size)

    def _fallback(self, key, exc):
        slot = self.slots.pop(key, None)
        if slot is not None:
            self.held -= slot.nbytes
        self.skipped.add(key)
        warnings.warn(f'CUDA graph unavailable for batch {key}, keeping eager GPU actions '
                      f'({type(exc).__name__}: {exc})', RuntimeWarning, stacklevel=4)

    def _save(self, key, x, result):
        remaining = self.xp.limit-self.held
        if remaining < 2*x.nbytes:
            self.skipped.add(key)
            return
        try:
            slot = self._capture(key, x, result)
        except (RuntimeError, MemoryError, NotImplementedError, TypeError) as exc:
            self._fallback(key, exc)
            return
        if slot.nbytes > remaining:
            self.skipped.add(key)
            return
        self.slots[key] = slot
        self.held += slot.nbytes

    def apply(self, rows, left):
        key = len(rows), bool(left)
        t, device = self.xp.torch, self.xp.device
        data = np.require(rows, dtype=np.float64, requirements=['C', 'W'])
        if min(data.strides) < 0:  # reversed singleton rows can still be C contiguous
            data = data.copy()
        with self.lock, t.no_grad(), t.cuda.device(device), t.cuda.stream(self.stream):
            host = t.from_numpy(data)
            if key in self.slots:
                slot = self.slots[key]
                try:
                    slot.source.copy_(host)
                    slot.graph.replay()
                    result = slot.image.cpu().numpy()
                except (RuntimeError, MemoryError, NotImplementedError) as exc:
                    self._fallback(key, exc)
                    del slot
                else:
                    self.replays += 1
                    return result
            self.eager += 1
            x = host.to(device)
            result = self.op._contract(x, left).cpu().numpy()
            if self.xp.limit and key not in self.skipped:
                self._save(key, x, result)
            return result
