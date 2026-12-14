"""Single-device CCSD amplitude transpose for high-spin DLPNO.

Only the independent amplitudes require cotangents here. The host graph
still propagates derivatives into weak pairs, orbitals and RI primitives
in the final sweep. No Jacobian is materialized.
"""
from types import SimpleNamespace

import cupy as cp
import numpy as np

from . import reverse as ad
from .cuda_graph_blas import CaptureBLAS
from .open_adjoint import OpenAdjoint
from .reference_cpu import rebind
from .ref_uhf2 import RefUDLPNO2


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
            'Xa', 'Xb', 'sop')}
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
