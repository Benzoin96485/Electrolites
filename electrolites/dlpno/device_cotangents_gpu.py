"""Bounded owned FP64 source cotangents accumulated before host transfer."""
import numpy as np
import cupy as cp


class DeviceCotangents:
    """One reverse sweep's owned device bars and independent host result.

    ``add`` transfers ownership of its input buffer. CheckpointStore supplies
    fresh, disjoint direct bars. The retained buffers total at most ``limit``;
    flushing uses at most one additional equally bounded packed device array.
    Arrays larger than the cache are copied directly without a staging pack.
    """
    def __init__(self, limit, statistics):
        if limit <= 0:
            raise ValueError('A positive device cotangent cache limit is required')
        self.limit = int(limit)
        self.statistics = statistics
        self.device = {}
        self.host = {}
        self.live = 0
        for name in ('hits', 'flushes', 'oversized_transfers', 'memory_retries'):
            statistics.setdefault('device_cotangent_' + name, 0)
        statistics.setdefault('device_cotangent_peak_bytes', 0)
        self._record_live()

    def _record_live(self):
        self.statistics['device_cotangent_live_bytes'] = self.live
        self.statistics['device_cotangent_peak_bytes'] = max(
            self.statistics['device_cotangent_peak_bytes'], self.live)

    def _host_add(self, key, value):
        if key in self.host:
            self.host[key] += value
        else:
            # Keep independent results, including after packed staging dies.
            self.host[key] = value.copy()

    def add(self, key, value):
        if value.dtype != cp.float64:
            raise ValueError('Device cotangent accumulation requires FP64')
        if key in self.device:
            if self.device[key].shape != value.shape:
                raise ValueError('A source cotangent changed shape')
            self.device[key] += value
            self.statistics['device_cotangent_hits'] += 1
            return
        if self.live + value.nbytes > self.limit:
            self.flush()
        if value.nbytes > self.limit:
            self._host_add(key, cp.asnumpy(value))
            self.statistics['reverse_host_bytes'] += value.nbytes
            self.statistics['reverse_transfers'] += 1
            self.statistics['device_cotangent_oversized_transfers'] += 1
            return
        self.device[key] = value
        self.live += value.nbytes
        self._record_live()

    def flush(self):
        if not self.device:
            return
        keys = sorted(self.device)
        offsets = np.cumsum([0] + [self.device[k].size for k in keys])
        # The pack is bounded by the cache budget and dies before return.
        packed = None
        try:
            packed = cp.asnumpy(cp.concatenate([self.device[k].ravel() for k in keys]))
        except cp.cuda.memory.OutOfMemoryError:
            # Flush must remain possible after a workspace allocation fails.
            # Individual copies require no additional device staging array.
            pass
        if packed is None:
            for key in keys:
                self._host_add(key, cp.asnumpy(self.device[key]))
                self.statistics['reverse_host_bytes'] += self.device[key].nbytes
                self.statistics['reverse_transfers'] += 1
            self.statistics['device_cotangent_unpacked_flushes'] = (
                self.statistics.get('device_cotangent_unpacked_flushes', 0) + 1)
        else:
            for key, a, b in zip(keys, offsets[:-1], offsets[1:]):
                self._host_add(key, packed[a:b].reshape(self.device[key].shape))
            self.statistics['reverse_host_bytes'] += packed.nbytes
            self.statistics['reverse_transfers'] += 1
        self.statistics['device_cotangent_flushes'] += 1
        self.discard()

    def discard(self):
        self.device.clear()
        self.live = 0
        self._record_live()
