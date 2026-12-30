"""Variable-size batched transpose of the high-spin CCSD residual.

Each primitive in the host amplitude VJP acts linearly on a single
incoming cotangent. Trace it once with symbolic cotangent addresses.
The result is a sequence of independent GEMMs and weighted scatters,
without traversing the pair equations again or forming a Jacobian.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import combinations
from math import prod
import os
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

from .reverse import IndexedCotangent


def pair_owners(state, doubles, count):
    """Keep spin orientations together and divide the spatial pair list by work."""
    pairs = defaultdict(list)
    for key in doubles:
        p = state._sp(key)
        pairs[min(p, state.pl.ji[p])].append(key)
    if count < 1 or count > len(pairs):
        raise ValueError('Need at least one strong spatial pair per CCSD device')
    # DF ladder and occupied contractions both act on the full pair space.
    # Contiguous groups preserve locality in the shared ring intermediates.
    weights = []
    for p, keys in pairs.items():
        d = state.cc[p]
        weights.append(len(keys)*state.nv(p)**2*(d['B'].shape[0]+d['o']**2))
    owners = {}
    remaining, group, load = sum(weights), 0, 0
    for i, (keys, weight) in enumerate(zip(pairs.values(), weights)):
        left = count-group
        if left > 1 and i > group and (len(pairs)-i == left-1 or
                                       load+weight/2 >= remaining/left):
            remaining -= load
            group += 1
            load = 0
        owners.update((key, group) for key in keys)
        load += weight
    return owners


def partition_rows(state, singles, doubles, count):
    """Choose the grouping for both residual construction and its transpose.

    The singles depend on occupied rows from almost every spatial pair.
    Keeping them together avoids duplicating those paths across shards.
    On four devices their footprint can approach that of a third of
    the doubles, so give them their own device in that case.
    """
    dedicated = (count == 4 and len(singles) > 0
                 and os.environ.get('DLPNO_OPEN_CCSD_SEPARATE_SINGLES', '1') == '1')
    owners = pair_owners(state, doubles, count-int(dedicated))
    if dedicated:
        owners = {k: d+1 for k, d in owners.items()}
    return owners, [0]*len(singles)+[owners[k] for k in doubles]


def row_shards(linear, owners):
    """Restrict the concatenated CC residual to one row set at a time.

    Each shard has all input amplitudes but only its own output seeds.
    Summing their transposes includes shared intermediates exactly once
    per incoming path, including couplings across device boundaries.
    """
    from . import reverse as ad
    source, = linear.outputs
    if len(owners) != len(source.parents) or source.value.ndim != 1:
        raise ValueError('Expected one owner per tracked CCSD residual row')
    indices = source.pullback(np.arange(source.value.size))
    if not np.array_equal(np.concatenate(indices), np.arange(source.value.size)):
        raise ValueError('CCSD row partition requires a flat concatenation')
    for device in range(max(owners)+1):
        rows = [i for i, owner in enumerate(owners) if owner == device]
        if not rows:
            raise ValueError('Empty CCSD residual shard')
        ix = np.concatenate([indices[i] for i in rows])
        root = ad.concatenate([ad.Variable._from_record(source.parents[i]) for i in rows])._record
        # Walk only the already active amplitude paths. Rebuilding from
        # scratch would revisit the complete orbital and integral graph.
        active = {root}
        todo = [root]
        while todo:
            node = todo.pop()
            if node not in linear.stops:
                for parent in node.parents:
                    if parent in linear.active and parent not in active:
                        active.add(parent)
                        todo.append(parent)
        records = [r for r in linear.records if r in active] + [root]
        if not ix.size or not all(r in active for r in linear.inputs):
            raise ValueError('CCSD residual shard has no active amplitudes')
        stats = dict(records=len(records), value_elements=sum(r.value.size for r in records),
                     value_bytes=sum(r.value.nbytes for r in records))
        yield ix, SimpleNamespace(outputs=[root], inputs=linear.inputs, stops=linear.stops,
                                  active=active, records=records, statistics=stats)


def build_shards(linear, owners, install, *, pipeline):
    """Overlap the next symbolic trace with packing and installing this shard.

    Only one thread walks the read-only host graph at a time. The caller
    owns every device operation, including graph capture. Stop at one
    lookahead so the number of live host plans stays bounded on four GPUs.
    """
    views = row_shards(linear, owners)
    count = max(owners)+1

    def trace():
        start = perf_counter()
        ix, view = next(views)
        plan = BatchPlan(view, defer_pack=True)
        return ix, view, plan, start, perf_counter()

    enabled = pipeline and count > 1
    timings = dict(pipeline=enabled, trace_seconds=0., pack_seconds=0.,
                   install_seconds=0., overlap_seconds=0., install_overlap_seconds=0.)
    start = upload = previous_end = perf_counter()
    executor = ThreadPoolExecutor(1, thread_name_prefix='ccsd-plan') if enabled else nullcontext()
    with executor as pool:
        future = None
        for i in range(count):
            ix, view, plan, begin, end = trace() if future is None else future.result()
            future = pool.submit(trace) if enabled and i+1 < count else None
            timings['trace_seconds'] += end-begin
            timings['overlap_seconds'] += max(0., min(end, previous_end)-begin)
            timings['install_overlap_seconds'] += max(0., min(end, previous_end)-max(begin, upload))
            pack = perf_counter()
            plan._pack()
            upload = perf_counter()
            install(i, ix, view, plan)
            del plan, view
            previous_end = perf_counter()
            timings['pack_seconds'] += upload-pack
            timings['install_seconds'] += previous_end-upload
    timings['wall_seconds'] = perf_counter()-start
    return timings


class _Bar(NDArrayOperatorsMixin):
    """A view of a cotangent buffer, optionally weighted element by element."""

    __slots__ = ('plan', 'index', 'ready', 'shape', 'ndim', 'weight')

    def __init__(self, plan, index, ready, weight=1.):
        self.plan, self.index, self.ready = plan, np.asarray(index), ready
        self.shape, self.ndim = self.index.shape, self.index.ndim
        self.weight = weight

    def _view(self, fn):
        return _Bar(self.plan, fn(self.index), self.ready,
                    fn(self.weight) if getattr(self.weight, 'ndim', 0) else self.weight)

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
            if getattr(weight, 'ndim', 0):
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

    # A GPU scatter uses one source and one destination base pointer. Only
    # offsets within their respective windows are stored for each update.
    WINDOW = 2**32

    def __init__(self, linear, *, estimate=False, defer_pack=False):
        self._trace(linear, estimate)
        if not estimate and not defer_pack:
            self._pack()

    def _trace(self, linear, estimate):
        # A dry trace includes the same contractions, masks and constant
        # deduplication but never packs tables or allocates a device workspace.
        self.estimate = estimate
        self.scatter_elements = self.gemms = 0
        self.unit_scatter = os.environ.get('DLPNO_OPEN_CCSD_UNIT_SCATTER', '1') == '1'
        self.unit_counts = defaultdict(lambda: [0, 0])
        self._unit_elements = 0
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
        units = self._unit_elements
        self.statistics = dict(layers=self.depth, workspace_bytes=8*self.size,
                               workspace_windows=(self.size+self.WINDOW-1)//self.WINDOW,
                               fixed_bytes=8*self.fixed_size, unit_scatter_elements=units,
                               scatter_bytes=16*self.scatter_elements-8*units,
                               gemms=self.gemms, scatter_elements=self.scatter_elements,
                               table_bytes=56*self.gemms)
        # Per GEMM, vbatch stores three pointers, six int32 dimensions
        # and one FP64 coefficient. Exclude allocator and driver overhead.
        self.statistics['device_bytes'] = sum(self.statistics[k] for k in
            ('workspace_bytes', 'fixed_bytes', 'scatter_bytes', 'table_bytes'))

    def _pack(self):
        # A reshaped destination accepts a strided source directly.
        # Avoid a separate ravel copy of every transposed DF block.
        flat = np.empty(self.fixed_size, dtype=np.float64)
        offset = 0
        for block in self.constants:
            end = offset+block.size
            flat[offset:end].reshape(block.shape)[...] = block
            offset = end
        self.constants = flat
        self._pack_scatters()

    def _pack_scatters(self):
        # Pack one level at a time so packed and unpacked tables do not
        # coexist for the entire schedule. All negative sentinels are gone.
        for key, items in self.scatters.items():
            # All updates in a level are independent atomic additions.
            # Put +1, then -1 contributions first. Only the remaining
            # address pairs need a coefficient in the FP64 weight array.
            items.sort(key=lambda x: x[2] if isinstance(x[2], int) else 2)
            src, dst = (np.concatenate([row[k] for row in items], dtype=np.uint32,
                                        casting='unsafe') for k in (0, 1))
            weights = [row[2] for row in items if not isinstance(row[2], int)]
            self.scatters[key] = (src, dst, np.concatenate(weights, dtype=np.float64)
                                  if weights else np.empty(0, dtype=np.float64))

    def alloc(self, shape):
        start = self.size
        self.size += prod(shape)
        # Symbolic indices include -1 for overwritten values. Promote only
        # the part above the signed range before packing unsigned addresses.
        dtype = np.int32 if self.size <= 2**31 else np.int64
        return np.arange(start, self.size, dtype=dtype).reshape(shape)

    def scatter(self, bar, dest):
        src, dst = bar.index.ravel(), np.asarray(dest).ravel()
        if src.size != dst.size:
            raise ValueError('Inconsistent CCSD cotangent map')
        keep = src >= 0
        count = int(np.count_nonzero(keep))
        self.scatter_elements += count
        unit = (self.unit_scatter and not getattr(bar.weight, 'ndim', 0)
                and bar.weight in (1., -1.))
        if unit:
            sign = int(bar.weight == -1.)
            self._unit_elements += count
        if self.estimate:
            return
        w = sign if unit else np.broadcast_to(bar.weight, bar.shape).ravel()
        if count != src.size:
            src, dst = src[keep], dst[keep]
            if not unit:
                w = w[keep]
        if not src.size:
            return
        if self.size <= self.WINDOW:
            self._append(bar.ready, 0, 0, src, dst, w)
            return
        # Most arrays fit a single window, even beyond 32 GiB. Only split
        # a selection when it actually straddles a boundary.
        span = self.WINDOW
        s, d = int(src.min())//span, int(dst.min())//span
        if int(src.max())//span == s and int(dst.max())//span == d:
            self._append(bar.ready, s*span, d*span, src, dst, w)
            return
        banks = np.column_stack((src.astype(np.int64)//span, dst.astype(np.int64)//span))
        for i, j in np.unique(banks, axis=0):
            mask = (banks[:, 0] == i) & (banks[:, 1] == j)
            self._append(bar.ready, int(i)*span, int(j)*span,
                         src[mask], dst[mask], w if unit else w[mask])

    def _append(self, level, s, d, src, dst, weight):
        key = level, s, d
        if isinstance(weight, int):
            self.unit_counts[key][weight] += src.size
        if s:
            src = (src-s).astype(np.uint32)
        if d:
            dst = (dst-d).astype(np.uint32)
        self.scatters[key].append((src, dst, weight))

    def scatter_groups(self, level):
        for key, (src, dst, weights) in self.scatters.items():
            if key[0] == level:
                yield key[1], key[2], src, dst, weights, *self.unit_counts[key]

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
        if (getattr(bar.weight, 'ndim', 0) or bar.weight != 1. or start < 0
                or not np.array_equal(src, np.arange(start, start+src.size, dtype=src.dtype))):
            tmp = self.alloc(bar.shape)
            self.scatter(bar, tmp)
            start, level = int(tmp.flat[0]), level+1
        # Multiple ring and ladder terms read the same overlap or DF block.
        # Keep the views alive until packing, so addresses cannot be recycled.
        key = (fixed.ctypes.data, fixed.shape, fixed.strides, fixed.dtype)
        if key not in self._fixed:
            self._fixed[key] = (self.fixed_size, fixed)
            if not self.estimate:
                self.constants.append(fixed)
            self.fixed_size += fixed.size
        count = prod(shape[:-2])
        self.gemms += count
        if self.estimate:
            return _Bar(self, out, level+1)
        # Keep entire strided products together. In particular a DF batch
        # needs just one Python record, independent of the auxiliary rank.
        tiles = (level, (m+31)//32, (n+31)//32)
        self.products[tiles].append((left, start, self._fixed[key][0], int(out.flat[0]),
                                     m, n, k, count))
        return _Bar(self, out, level+1)

    def product_groups(self, level):
        """Expand one launch at a time into 64-bit element offsets."""
        for (stage, tm, tn), group in self.products.items():
            if stage != level:
                continue
            table = np.asarray(group, dtype=np.int64)
            counts = table[:, -1]
            if counts.max() > 1:
                # The first element of each batch has slot zero. Keep the
                # original product order within each tile group.
                starts = counts.cumsum()-counts
                table = np.repeat(table, counts, axis=0)
                slot = np.arange(len(table), dtype=np.int64)-np.repeat(starts, counts)
                left, v, c, out, m, n, k, _ = table.T
                v += slot*k*np.where(left, m, n)
                c += slot*k*np.where(left, n, m)
                out += slot*m*n
            yield tm, tn, table[:, :7]

    def apply_numpy(self, vector):
        """Reference execution of the same address tables for CPU regression tests."""
        if self.estimate:
            raise RuntimeError('Cannot execute an estimated CCSD plan')
        work = np.zeros(self.size)
        work[self.seed] = vector
        for level in range(self.depth):
            for s, d, src, dst, weights, pos, neg in self.scatter_groups(level):
                split = pos+neg
                np.add.at(work[d:], dst[:pos], work[s:][src[:pos]])
                np.add.at(work[d:], dst[pos:split], -work[s:][src[pos:split]])
                np.add.at(work[d:], dst[split:], work[s:][src[split:]]*weights)
            for _, _, table in self.product_groups(level):
                for left, v, c, out, m, n, k in table:
                    a, b = (work[v:], self.constants[c:]) if left else (self.constants[c:], work[v:])
                    work[out:out+m*n] += (a[:m*k].reshape(m, k) @ b[:k*n].reshape(k, n)).ravel()
        return work[self.result]
