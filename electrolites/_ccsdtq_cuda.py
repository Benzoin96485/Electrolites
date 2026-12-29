"""CUDA gathers for the CCSDTQ projected determinant equations.

A warp owns one output determinant. All summands are gathered from
read-only one-spin tables. No determinant-sized array crosses the
host-device boundary during a solve.
"""

import cupy as cp
import numpy as np

_SOURCE = r"""
__device__ __forceinline__ int address(const long long *offset, const int *width,
                                       int span, int a, int b, int ka, int kb) {
    return (int)(offset[ka * span + kb] + (long long)a * width[kb] + b);
}

__device__ __forceinline__ double reduce_warp(double v) {
    for (int step=16;step;step>>=1)
        v+=__shfl_down_sync(0xffffffff,v,step);
    return v;
}

extern "C" __global__ void hamiltonian(
    int count, int base, int first_a, int first_b, int cols,
    const long long *offset, const int *width, int span,
    const int *ra, const int *rb,
    const int *ca, const double *va, const int *ea, const int2 *la, int na,
    const int *cb, const double *vb, const int *eb, const int2 *lb, int nb,
    const double *ab, int mab, const double *ket, double *out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row>=count) return;
    const int a = first_a + row / cols, b = first_b + row % cols;
    const int ka = ra[a], kb = rb[b];
    double sum = 0.;
    for (int j=lane; j<na; j+=32) {
        int p=a*na+j, c=ca[p];
        sum+=va[p]*ket[address(offset,width,span,c,b,ra[c],kb)];
    }
    for (int j=lane; j<nb; j+=32) {
        int p=b*nb+j, c=cb[p];
        sum+=vb[p]*ket[address(offset,width,span,a,c,ka,rb[c])];
    }
    const int start_a=ea[a], start_b=eb[b], n=eb[b+1]-start_b;
    const int size=(ea[a+1]-start_a)*n;
    for (int j=lane; j<size; j+=32) {
        int2 u=la[start_a+j/n], w=lb[start_b+j%n];
        int index=address(offset,width,span,u.y,w.y,ra[u.y],rb[w.y]);
        double v=ab[(abs(u.x)-1)*mab+abs(w.x)-1]*ket[index];
        sum += (u.x ^ w.x)<0 ? -v : v;
    }
    sum=reduce_warp(sum);
    if (lane==0) out[base+row]=sum;
}

extern "C" __global__ void product(
    int count, int base, int first_a, int first_b, int cols,
    const long long *offset, const int *width, int span,
    const int *ra, const int *rb,
    const int *ta, const int2 *la, const int *tb, const int2 *lb,
    int order, int mode, const double *x, const double *y, double *out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row>=count) return;
    const int a = first_a + row / cols, b = first_b + row % cols;
    const int start_a=ta[a], start_b=tb[b], n=tb[b+1]-start_b;
    const int size=(ta[a+1]-start_a)*n;
    double sum=0.;
    for (int j=lane; j<size; j+=32) {
        int2 u=la[start_a+j/n], w=lb[start_b+j%n];
        int p=abs(u.x)-1, q=abs(w.x)-1;
        int kp=ra[p], kq=rb[q], rank=kp+kq;
        if (rank==0 || rank>order) continue;
        int op=address(offset,width,span,p,q,kp,kq);
        int src=address(offset,width,span,u.y,w.y,ra[u.y],rb[w.y]);
        double v=x[op]*y[src];
        if (mode==0) v*=rank;
        sum += (u.x ^ w.x)<0 ? -v : v;
    }
    sum=reduce_warp(sum);
    if (lane==0) {
        if (mode==0) out[base+row]=sum/(ra[a]+rb[b]);
        else if (mode==1) out[base+row]-=sum;
        else out[base+row]=sum;
    }
}
"""


class Action:
    """Arguments shared by all rank blocks of one projection."""

    def __init__(self, op):
        code = cp.RawModule(code=_SOURCE)
        self.h = code.get_function('hamiltonian')
        self.t = code.get_function('product')
        a, b = op.tables
        self.common = (op.offset, op.width, np.int32(len(op.width)), a[0], b[0])
        self.hargs = (
            *a[1:5],
            np.int32(a[1].shape[1]),
            *b[1:5],
            np.int32(b[1].shape[1]),
            op.ab,
            np.int32(op.ab.shape[1]),
        )
        self.targs = (*a[5:], *b[5:], np.int32(op.layout.order))

    def _launch(self, b, fn, *args):
        header = tuple(map(np.int32, (b.size, b.start, b.first_a, b.first_b, b.width)))
        fn(((b.size + 7) // 8,), (256,), (*header, *self.common, *args))

    def hamiltonian(self, b, ket, out):
        self._launch(b, self.h, *self.hargs, ket, out)

    def product(self, b, mode, x, y, out):
        self._launch(b, self.t, *self.targs, np.int32(mode), x, y, out)
