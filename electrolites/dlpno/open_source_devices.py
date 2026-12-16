"""Bounded asynchronous launches for the open-shell correlation sweep."""
import os
import time

import numpy as np

from . import reverse as ad


def source_devices(option):
    value = os.environ.get(option, '').strip()
    if not value:
        return ()
    import cupy as cp
    ids = tuple(int(i) for i in value.split(','))
    if min(ids) < 0 or max(ids) >= cp.cuda.runtime.getDeviceCount() or len(set(ids)) != len(ids):
        raise ValueError(f'{option} requires distinct visible CUDA devices')
    return ids


def _execute(tiles, values, seeds, devices, resident=None):
    """Issue every device's work before the first host result is consumed."""
    if not devices:
        return [tile.evaluate(np, tile.pack(x), z) for tile, x, z in zip(tiles, values, seeds)]
    import cupy as cp
    if len(tiles) > len(devices):
        raise ValueError('Each tile in a source wave needs its own device')
    # Packing a TNO panel can take longer than its contractions. Finish
    # the host gathers before issuing work to any of the devices.
    packed = [None if resident is not None and resident[i] is not None else t.pack(x)
              for i, (t, x) in enumerate(zip(tiles, values, strict=True))]
    streams, outputs = [], []
    try:
        for i, (device, tile, x, z) in enumerate(zip(devices, tiles, packed, seeds)):
            with cp.cuda.Device(device):
                # CuPy keeps separate free lists for each stream. Reuse the
                # caller's stream on this device across all local domains and
                # both sweeps, so each tile can reuse the previous scratch.
                stream = cp.cuda.get_current_stream()
                streams.append((device, stream))
                with stream:
                    data = resident[i] if x is None else cp.asarray(x)
                    if resident is not None and z is None:
                        resident[i] = data
                    seed = None if z is None else cp.asarray(z)
                    out = tile.evaluate(cp, data, seed)
                    buf = np.frombuffer(cp.cuda.alloc_pinned_memory(out.nbytes),
                                        dtype=np.float64, count=out.size)
                    out.get(out=buf, blocking=False)
                    outputs.append(buf)
                    del data, seed, out
    finally:
        for device, stream in streams:
            with cp.cuda.Device(device):
                stream.synchronize()
    return outputs


def _record(inputs, outputs, tiles, values, devices, stats, shards, resident=None):
    offsets = np.cumsum([0]+[t.size for t in tiles])

    def reverse(seed):
        start = time.perf_counter()
        seeds = [seed[lo:hi] for lo, hi in zip(offsets, offsets[1:])]
        outs = _execute(tiles, values, seeds, devices, resident)
        # Release pinned host transfer storage before returning to the graph.
        bars = tuple(bar for t, y, x in zip(tiles, outs, values) for bar in t.unpack(y.copy(), x))
        stats['reverse_seconds'] += time.perf_counter()-start
        for shard, tile in zip(shards, tiles):
            shard['reverse_tiles'] += 1
            shard['reverse_rows'] += tile.rows
        if 'reverse_spin_triples' in stats:
            stats['reverse_tiles'] += len(tiles)
            stats['reverse_spin_triples'] += sum(t.rows for t in tiles)
        return bars

    return ad.operation(np.concatenate(outputs), inputs, reverse, owns_cotangents=True)


def source_wave(tiles, operands, devices, stats, *, separate=False, retain=False):
    """Expose a group of disjoint calculations as local host records.

    Each tile returns disjoint writable operand bars. Keep independent
    outputs when screening can disconnect a whole tile from the energy.
    """
    start = time.perf_counter()
    values = [tuple(map(ad.primal, row)) for row in operands]
    shards = stats['shards']
    # Only callers with a bounded device budget opt in. The record owns
    # these inputs until the consuming source sweep releases its pullback.
    resident = [None]*len(tiles) if retain and devices else None
    outputs = _execute(tiles, values, [None]*len(tiles), devices, resident)
    stats['forward_seconds'] += time.perf_counter()-start
    for shard, tile in zip(shards, tiles):
        shard['forward_tiles'] += 1
        shard['forward_rows'] += tile.rows
    if separate:
        return [_record(row, [outputs[i]], [tiles[i]], [values[i]], devices[i:i+1],
                        stats, [shards[i]], None if resident is None else resident[i:i+1])
                for i, row in enumerate(operands)]
    return _record([x for row in operands for x in row], outputs, tiles, values, devices,
                   stats, shards, resident)
