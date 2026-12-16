"""Local open-shell RI selections with one record per read or half fit.

The auxiliary-atom leaves are the same ones used in the nuclear pullback.
Only the fitted array and compact selection maps survive a fitted read.
"""
from functools import partial
import os

import numpy as np
from scipy.linalg import solve_triangular

from . import reverse as ad
from .deferred_reads import DeferredRead, capture_reads
from .local_blocks import SelectionTensor
from .local_read_plans import tracked_ri_read


def _add_columns(target, values, q, i, j):
    # Rows and columns need not be unique. Preserve contributions from
    # duplicate labels, including repeated SOMO columns.
    for a in range(q.size):
        for b in range(i.size):
            for c in range(j.size):
                target[q[a], i[b], j[c]] += values[a, b, c]


_add = None
_SINGLE_PLANE = np.zeros(1, dtype=np.intp)


def _compiled_add():
    global _add
    if _add is None:
        try:
            from numba import njit
        except ImportError:
            _add = False
        else:
            _add = njit(boundscheck=True)(_add_columns)
    return _add


class CartesianBar(ad.IndexedCotangent):
    """Duplicate-safe scatter for a PAO metric or a three-index RI block."""

    def add_to(self, target):
        if (type(target) is np.ndarray and type(self.values) is np.ndarray
                and target.dtype == self.values.dtype == np.float64
                and not np.may_share_memory(target, self.values) and _compiled_add()):
            if target.ndim == 2:
                # Reuse the RI kernel and its compiled signature.
                i, j = self.key
                _add(target[None], self.values[None], _SINGLE_PLANE, i.ravel(), j.ravel())
            else:
                _add(target, self.values, *(axis.ravel() for axis in self.key))
        else:
            super().add_to(target)


def _project(read, factor=None, *, compiled=True):
    """Compute X = L^-1 B and propagate Y = L^-T bar(X) to B's atom leaves."""
    parts, shape = read.parts, read.cartesian_shape
    inputs = read.sources
    raw = np.empty(shape, dtype=np.float64)
    for source, (local, rows) in zip(inputs, parts):
        raw[rows] = source.v if local is None else source.v[local]
    shapes = tuple(x.shape for x in inputs)
    fitted = factor is not None
    if fitted:
        l = ad.primal(factor)
        x = solve_triangular(l, raw.reshape(len(l), -1), lower=True)
        value = np.ascontiguousarray(x).reshape(read.shape)
        x = value.reshape(len(l), -1)
        inputs = (factor, *inputs)
    else:
        value = raw.reshape(read.shape)
    bar_type = CartesianBar if compiled else ad.IndexedCotangent

    def reverse(seed, needed):
        prefix = ()
        if fitted:
            y = solve_triangular(l, seed.reshape(len(l), -1), lower=True, trans='T')
            prefix = (-(y @ x.T) if needed[0] else None,)
            needed = needed[1:]
            # LAPACK returns Fortran order. A single contiguous copy makes
            # the innermost orbital index unit-stride for all atom scatters.
            seed = np.ascontiguousarray(y) if compiled else y
        seed = seed.reshape(shape)
        return prefix + tuple(
            (seed[rows] if local is None else bar_type(source_shape, local, seed[rows]))
            if need else None
            for (local, rows), source_shape, need in zip(parts, shapes, needed))

    return ad.operation(value, inputs, None, reverse)


class OpenRISelection(SelectionTensor):
    """Keep the numerical primal reader independent of the derivative graph."""

    def __init__(self, blocks, name, *, window=None):
        self.blocks, self.name = blocks, name
        self.window = window
        self.compiled = os.environ.get('DLPNO_OPEN_RI_SCATTER', '1') == '1'
        super().__init__(blocks.shapes[name], partial(blocks.read, name))

    def __getitem__(self, key):
        return self.read(key)

    def read(self, key, factor=None):
        with capture_reads():
            read = tracked_ri_read(self.blocks, self.name, key)
        if not isinstance(read, DeferredRead):
            if factor is None:
                return read
            from .open_adjoint import _half_solve
            return _half_solve(factor, read.reshape(len(factor), -1),
                               lower=True).reshape(read.shape)
        counts = self.blocks.counts
        label = 'shared_'+self.name+'_reads'
        counts[label] = counts.get(label, 0)+1
        if factor is not None:
            counts['fused_half_reads'] = counts.get('fused_half_reads', 0)+1
            counts['fused_half_input_bytes'] = counts.get('fused_half_input_bytes', 0)+read.nbytes
        block = _project(read, factor, compiled=self.compiled)
        if self.window is not None and factor is not None and read.nbytes >= 65536:
            self.window.register(block, 4*read.nbytes+2*ad.primal(factor).nbytes)
        return block
