"""Bounded FP64 indexing for unique-row common-left overlap batches.

The metadata occupies at most one local coefficient volume. A fused gather
replaces the separate advanced-index temporary and copy for each coefficient.
The existing overlap workspace envelope therefore remains conservative.
"""
import numpy as np
import cupy as cp

_SOURCE = r"""
extern "C" __global__ void fused_overlap_embed(
    const long long* plan, double* out, long long os0, long long os1) {
    const long long* m = plan + 8 * (long long)blockIdx.y;
    const double* x = (const double*)(unsigned long long)m[0];
    const long long* pos = plan + m[5];
    long long size = m[1] * m[2];
    for (long long i = (long long)blockIdx.x*blockDim.x + threadIdx.x;
         i < size; i += (long long)gridDim.x*blockDim.x) {
        long long row = i / m[2], col = i - row*m[2];
        out[pos[row]*os0 + (m[6]+col)*os1] = x[row*m[3] + col*m[4]];
    }
}
extern "C" __global__ void fused_overlap_gather(
    const long long* plan, const double* bar, double* out,
    long long bs0, long long bs1) {
    const long long* m = plan + 8 * (long long)blockIdx.y;
    const long long* pos = plan + m[5];
    long long size = m[1] * m[2];
    for (long long i = (long long)blockIdx.x*blockDim.x + threadIdx.x;
         i < size; i += (long long)gridDim.x*blockDim.x) {
        long long row = i / m[2], col = i - row*m[2];
        out[m[7]+i] = bar[pos[row]*bs0 + (m[6]+col)*bs1];
    }
}
"""
_EMBED = cp.RawKernel(_SOURCE, 'fused_overlap_embed', options=('--std=c++11',))
_GATHER = cp.RawKernel(_SOURCE, 'fused_overlap_gather', options=('--std=c++11',))


class IndexPlan:
    def __init__(self, values, positions, offsets):
        self.shapes = tuple(x.shape for x in values)
        sizes = [x.size for x in values]
        self.output_offsets = tuple(int(x) for x in np.cumsum([0]+sizes))
        count = len(values)
        metadata = np.empty(8*count+sum(len(p) for p in positions), dtype=np.int64)
        cursor = 8*count
        for i, (x, pos, first, out) in enumerate(zip(values, positions, offsets,
                                                     self.output_offsets)):
            ptr = int(x.data.ptr)
            if ptr >= 1 << 63:ptr -= 1 << 64
            metadata[8*i:8*i+8] = (ptr, x.shape[0], x.shape[1],
                x.strides[0]//8, x.strides[1]//8, cursor, int(first), out)
            metadata[cursor:cursor+len(pos)] = pos
            cursor += len(pos)
        self.metadata = cp.asarray(metadata)
        self.metadata_bytes = metadata.nbytes
        self.local_bytes = 8*sum(sizes)
        assert self.metadata_bytes <= self.local_bytes
        self.grid = (min(65535, (max(sizes)+255)//256), count)

    def embedded(self, rows, columns):
        result = cp.zeros((rows, columns), dtype=cp.float64)
        _EMBED(self.grid, (256,), (self.metadata, result,
            np.int64(result.strides[0]//8), np.int64(result.strides[1]//8)))
        return result

    def gather(self, bar):
        packed = cp.empty(self.output_offsets[-1], dtype=cp.float64)
        _GATHER(self.grid, (256,), (self.metadata, bar, packed,
            np.int64(bar.strides[0]//8), np.int64(bar.strides[1]//8)))
        return tuple(packed[first:last].reshape(shape)
            for first,last,shape in zip(self.output_offsets[:-1],
                self.output_offsets[1:],self.shapes))


def make_plan(values, positions, offsets, unique):
    # Keep the established path for repeated rows and small/degenerate cases.
    if not values or len(values)>65535 or not all(unique):return None
    if not all(isinstance(x,cp.ndarray) and x.dtype==cp.float64 and x.size
               for x in values):return None
    current=cp.cuda.runtime.getDevice()
    if any(x.device.id!=current for x in values):return None
    metadata_elements=8*len(values)+sum(len(p) for p in positions)
    if metadata_elements>sum(x.size for x in values):return None
    return IndexPlan(values,positions,offsets)
