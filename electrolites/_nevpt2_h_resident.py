"""Resident GPU action for a packed NEVPT2 H graph with ragged PNO ranks.

One thread block per link forms W = f S X, with normalized weights and
exchange signs in f. One thread block per target sums W S^T in link
order. This needs no atomics, rank padding or per-step overlap transfer.
"""

import numpy as np


_SOURCE = r"""
using Index = long long;

extern "C" __global__
void project_left(const Index *links, const double *f, const double *s,
                  const double *x, double *work, Index channels) {
    const Index l = blockIdx.x;
    const Index rows = links[4*l], cols = links[4*l+1];
    const Index src = links[4*l+2], offset = links[4*l+3];
    for (Index m=threadIdx.x; m<channels*rows*cols; m+=blockDim.x) {
        const Index channel = m/(rows*cols);
        const Index a = (m/cols)%rows, b = m%cols;
        double z = 0.0;
        for (Index k=0; k<cols; ++k)
            z += s[offset+a*cols+k]*x[src+(channel*cols+k)*cols+b];
        work[channels*offset+m] = f[l*channels+channel]*z;
    }
}

extern "C" __global__
void project_right(const Index *pairs, const Index *links, const double *s,
                   const double *diag, const double *x, const double *work,
                   double *y, Index channels) {
    const Index pair = blockIdx.x;
    const Index dst = pairs[3*pair], rows = pairs[3*pair+1];
    const Index begin = pairs[3*pair+2], end = pairs[3*pair+5];
    for (Index m=threadIdx.x; m<channels*rows*rows; m+=blockDim.x) {
        const Index ca = m/rows, b = m%rows;
        double z = diag[dst+m]*x[dst+m];
        for (Index l=begin; l<end; ++l) {
            const Index cols = links[4*l+1], offset = links[4*l+3];
            const Index t = channels*offset + ca*cols;
            double term = 0.0;
            for (Index k=0; k<cols; ++k)
                term += work[t+k]*s[offset+b*cols+k];
            z += term;
        }
        y[dst+m] = z;
    }
}
"""


def resident_action(equation, sections, links, diag, words):
    """Return an action and array sizes, or None if the graph cannot fit."""
    import cupy as cp

    parity = equation.model.parity
    channels = len(parity)
    space = {k: block.domain.u for k, block in equation.blocks.items()}
    entries = sum(space[i].shape[1] * space[j].shape[1] for i, j, _, _ in links)
    table = 3 * (len(space) + 1) + (4 + channels) * len(links) + entries
    total = table + channels * entries + 3 * len(diag)
    if total > words:
        return None

    # Pack in row order. The sentinel gives the end of the last row.
    rows = {k: [] for k in sections}
    for target, source, value, exchange in links:
        rows[target].append((source, value, exchange))
    pairs = np.empty((len(rows) + 1, 3), dtype=np.int64)
    edges = np.empty((len(links), 4), dtype=np.int64)
    overlap = np.empty(entries)
    coefficients = np.empty((len(links), channels))
    pos = 0
    edge = 0
    for index, (key, neighbors) in enumerate(rows.items()):
        u = space[key]
        r = u.shape[1]
        pairs[index] = sections[key].start, r, edge
        for other, value, exchange in neighbors:
            v = space[other]
            s = v.shape[1]
            edges[edge] = r, s, sections[other].start, pos
            dest = overlap[pos : pos + r * s].reshape(r, s)
            if u is v:
                dest.fill(0.0)
                np.fill_diagonal(dest, 1.0)
            else:
                np.matmul(u.T, v, out=dest)
            coefficients[edge] = value * parity if exchange else value
            edge += 1
            pos += r * s
    pairs[-1] = len(diag), 0, edge
    pair_table = cp.asarray(pairs)
    link_table = cp.asarray(edges)
    coeff = cp.asarray(coefficients)
    basis = cp.asarray(overlap)
    d = cp.asarray(diag, dtype=cp.float64)
    work = cp.empty(channels * entries)
    x, y = cp.empty_like(d), cp.empty_like(d)
    kernels = cp.RawModule(code=_SOURCE)
    left = kernels.get_function("project_left")
    right = kernels.get_function("project_right")
    count = np.int64(channels)
    cp.cuda.get_current_stream().synchronize()

    def action(host):
        x.set(np.ascontiguousarray(host, dtype=np.float64))
        left((len(link_table),), (128,), (link_table, coeff, basis, x, work, count))
        right(
            (len(pair_table) - 1,),
            (128,),
            (pair_table, link_table, basis, d, x, work, y, count),
        )
        return y.get()

    return action, total, entries, table
