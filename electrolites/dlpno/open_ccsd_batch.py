"""Variable-size batched transpose of the high-spin CCSD residual.

Each primitive in the host amplitude VJP acts linearly on a single
incoming cotangent. Trace it once with symbolic cotangent addresses.
The result is a sequence of independent GEMMs and weighted scatters,
without traversing the pair equations again or forming a Jacobian.
"""
from collections import Counter, defaultdict
from itertools import combinations
from math import prod

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

from .reverse import IndexedCotangent


class _Bar(NDArrayOperatorsMixin):
    """A view of a cotangent buffer, optionally weighted element by element."""

    def __init__(self, plan, index, ready, weight=1.):
        self.plan, self.index, self.ready = plan, np.asarray(index), ready
        self.shape, self.ndim = self.index.shape, self.index.ndim
        self.weight = weight

    def _view(self, fn):
        return _Bar(self.plan, fn(self.index), self.ready,
                    fn(self.weight) if np.ndim(self.weight) else self.weight)

    def __getitem__(self, key):
        return self._view(lambda a: a[key])

    def copy(self):
        return self._view(np.copy)

    def __setitem__(self, key, value):
        # Pullback of a tracked assignment clears the overwritten entries.
        if value != 0.:
            raise NotImplementedError('Only zeroing a cotangent is linear')
        self.index[key] = -1

    def reshape(self, *shape):
        return self if shape == (self.shape,) else self._view(lambda a: a.reshape(*shape))

    def transpose(self, *axes):
        return self._view(lambda a: a.transpose(*axes))

    def sum(self, axis, keepdims=False):
        shape = list(self.shape)
        shape[axis] = 1
        out = self.plan.alloc(tuple(shape))
        self.plan.scatter(self, np.broadcast_to(out, self.shape))
        return _Bar(self.plan, out if keepdims else out.squeeze(axis), self.ready+1)

    def __array_ufunc__(self, fn, method, *args, **kwargs):
        if method != '__call__' or kwargs:
            return NotImplemented
        if fn is np.negative:
            return _Bar(self.plan, self.index, self.ready, -self.weight)
        if fn is np.multiply:
            factor = args[1] if args[0] is self else args[0]
            if isinstance(factor, _Bar):
                raise ValueError('Nonlinear operation in amplitude transpose')
            weight = self.weight*factor
            ix = np.broadcast_to(self.index, np.broadcast_shapes(self.shape, np.shape(weight)))
            if np.ndim(weight):
                weight = np.broadcast_to(weight, ix.shape)
            return _Bar(self.plan, ix, self.ready, weight)
        if fn is np.matmul:
            return self.plan.gemm(*args)
        return NotImplemented

    def __array_function__(self, fn, types, args, kwargs):
        if fn is np.einsum:
            return _contract(*args)
        if fn in (np.expand_dims, np.squeeze, np.broadcast_to):
            return self._view(lambda a: fn(a, *args[1:], **kwargs))
        return NotImplemented


def _contract(spec, *operands):
    """Lower the explicit CCSD einsums to pairwise, possibly batched GEMMs."""
    terms, target = spec.split('->')
    terms, operands = terms.split(','), list(operands)
    dims = {k: size for term, a in zip(terms, operands) for k, size in zip(term, a.shape)}
    while len(terms) > 1:
        # Minimize temporary size first. For the four-external DF term
        # this favors keeping Q when the virtual rank is large.
        choices = []
        for i, j in combinations(range(len(terms)), 2):
            x, y = terms[i], terms[j]
            keep = set(target + ''.join(t for k, t in enumerate(terms) if k not in (i, j)))
            common = ''.join(k for k in x if k in y and k in keep)
            reduce = ''.join(k for k in x if k in y and k not in keep)
            free_x = ''.join(k for k in x if k not in y)
            free_y = ''.join(k for k in y if k not in x)
            size = prod(dims[k] for k in common+free_x+free_y)
            choices.append((size, i, j, common, reduce, free_x, free_y))
        _, i, j, batch, inner, left, right = min(choices)
        x, y = terms[i], terms[j]
        a, b = operands[i], operands[j]
        out = batch+left+right
        if not isinstance(a, _Bar) and not isinstance(b, _Bar):
            c = np.einsum(f'{x},{y}->{out}', a, b, optimize=True)
        else:
            sizes = [prod(dims[k] for k in keys) for keys in (batch, left, inner, right)]
            count, m, k, n = sizes
            a = a.transpose(tuple(x.index(ch) for ch in batch+left+inner)).reshape(count, m, k)
            b = b.transpose(tuple(y.index(ch) for ch in batch+inner+right)).reshape(count, k, n)
            c = (a @ b).reshape(tuple(dims[ch] for ch in out))
        terms[i], operands[i] = out, c
        del terms[j], operands[j]
    return operands[0].transpose(tuple(terms[0].index(k) for k in target))


class BatchPlan:
    """Schedule the already selected host pullbacks in reverse dependency order."""

    def __init__(self, linear):
        self.size = 0
        self.scatters = defaultdict(list)
        self.products = defaultdict(list)
        self.constants = []
        self.fixed_size = 0
        self._fixed = {}
        source, = linear.outputs
        target, = linear.inputs
        self.seed = self.alloc(source.value.shape)
        self.result = self.alloc(target.value.shape)
        bars = {source: _Bar(self, self.seed, 0), target: _Bar(self, self.result, 0)}
        uses = Counter(p for r in linear.records if r not in linear.stops
                       for p in r.parents if p in linear.active)
        for r in reversed(linear.records):
            if r in linear.stops:
                continue
            bar = bars.pop(r)
            needed = [p in linear.active for p in r.parents]
            parts = (r.selected_pullback(bar, needed) if r.selected_pullback is not None
                     else r.pullback(bar))
            for p, part, take in zip(r.parents, parts, needed):
                if not take:
                    continue
                # A single dense contribution can pass its view directly
                # to the next pullback, including a sign or permutation.
                if uses[p] == 1 and p is not target and isinstance(part, _Bar):
                    bars[p] = part
                    continue
                if p not in bars:
                    bars[p] = _Bar(self, self.alloc(p.value.shape), 0)
                dest = bars[p].index
                if isinstance(part, IndexedCotangent):
                    dest, part = dest[part.key], part.values
                self.scatter(part, dest)
                bars[p].ready = max(bars[p].ready, part.ready+1)
        self.depth = bars[target].ready
        del self._fixed
        self.constants = np.concatenate(self.constants, dtype=np.float64) if self.constants else np.empty(0)
        self.scatters = {level: tuple(np.concatenate(parts, dtype=dtype)
                                      for parts, dtype in zip(zip(*items), (np.int32, np.int32, np.float64)))
                         for level, items in self.scatters.items()}
        self.statistics = dict(layers=self.depth, workspace_bytes=8*self.size,
                               fixed_bytes=self.constants.nbytes,
                               scatter_bytes=sum(a.nbytes for s in self.scatters.values() for a in s),
                               gemms=sum(len(group) for group in self.products.values()),
                               scatter_elements=sum(s[0].size for s in self.scatters.values()))

    def alloc(self, shape):
        start = self.size
        self.size += prod(shape)
        if self.size > np.iinfo(np.int32).max:
            raise MemoryError('Open CCSD batch exceeds 32-bit cotangent address space')
        return np.arange(start, self.size, dtype=np.int32).reshape(shape)

    def scatter(self, bar, dest):
        src, dst = bar.index.ravel(), np.asarray(dest).ravel()
        if src.size != dst.size:
            raise ValueError('Inconsistent CCSD cotangent map')
        w = np.broadcast_to(bar.weight, bar.shape).ravel()
        keep = src >= 0
        if not keep.all():
            src, dst, w = src[keep], dst[keep], w[keep]
        if src.size:
            self.scatters[bar.ready].append((src, dst, w))

    def gemm(self, a, b):
        left = isinstance(a, _Bar)
        bar, fixed = (a, b) if left else (b, a)
        m, k = a.shape[-2:]
        n = b.shape[-1]
        shape = a.shape[:-2]+(m, n)
        if a.shape[:-2] != b.shape[:-2] or b.shape[-2] != k or isinstance(fixed, _Bar):
            raise ValueError('Expected one fixed operand and equal batch dimensions')
        out = self.alloc(shape)
        if not out.size or not k:
            return _Bar(self, out, bar.ready)
        src, level = bar.index.ravel(), bar.ready
        start = int(src[0])
        if (np.ndim(bar.weight) or bar.weight != 1. or start < 0
                or not np.array_equal(src, np.arange(start, start+src.size, dtype=np.int32))):
            tmp = self.alloc(bar.shape)
            self.scatter(bar, tmp)
            start, level = int(tmp.flat[0]), level+1
        # Multiple ring and ladder terms read the same overlap or DF block.
        # Keep the views alive until packing, so addresses cannot be recycled.
        key = (fixed.ctypes.data, fixed.shape, fixed.strides, fixed.dtype)
        if key not in self._fixed:
            self._fixed[key] = (self.fixed_size, fixed)
            self.constants.append(fixed.ravel())
            self.fixed_size += fixed.size
        offset = self._fixed[key][0]
        for slot in range(prod(shape[:-2])):
            self.products[level].append((left, start+slot*prod(bar.shape[-2:]),
                offset+slot*prod(fixed.shape[-2:]), int(out.flat[0])+slot*m*n, m, n, k))
        return _Bar(self, out, level+1)

    def apply_numpy(self, vector):
        """Reference execution of the same address tables for CPU regression tests."""
        work = np.zeros(self.size)
        work[self.seed] = vector
        for level in range(self.depth):
            if level in self.scatters:
                src, dst, weights = self.scatters[level]
                np.add.at(work, dst, work[src]*weights)
            for left, v, c, out, m, n, k in self.products.get(level, ()):
                a, b = (work[v:], self.constants[c:]) if left else (self.constants[c:], work[v:])
                work[out:out+m*n] += (a[:m*k].reshape(m, k) @ b[:k*n].reshape(k, n)).ravel()
        return work[self.result]
