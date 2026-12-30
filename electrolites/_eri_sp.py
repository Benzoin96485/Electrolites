"""Device evaluation of (ss|ss) and (ps|ss) Coulomb blocks for fastmp2.

Use the segmented, sorted basis and screened shell pairs of the GPU
integral optimizer. Cache Gaussian product data only for s and p pairs.
This is local to Electrolites' transform and leaves libgint unchanged.
"""
from functools import lru_cache

import cupy as cp
import numpy as np
from pyscf import gto


_SOURCE = r"""
struct Product {
    double exponent, scale, center[3], displacement[3];
};

extern "C" __global__ void products(
        const int *left, const int *right, int count, int nprim,
        const int *shells, const double *env, const double *coords,
        double normalization, Product *out) {
    const long long t = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= (long long)count*nprim) return;
    const int ij = t/nprim;
    const int i = left[ij], j = right[ij];
    const int *u = shells+4*i, *v = shells+4*j;
    const int a = (t%nprim)/v[0], b = t%v[0];
    const double alpha = env[u[1]+a], beta = env[v[1]+b];
    const double p = alpha+beta;
    Product pair;
    double d2 = 0.;
    #pragma unroll
    for (int k=0; k<3; k++) {
        const double d = coords[j*3+k]-coords[i*3+k];
        d2 += d*d;
        pair.center[k] = coords[i*3+k]+(beta/p)*d;
        pair.displacement[k] = (u[3] == 1 ? beta/p : -alpha/p)*d;
    }
    pair.exponent = p;
    pair.scale = ((i == j) ? 0.5 : 1.) * normalization
               * env[u[2]+a]*env[v[2]+b]*exp(-(alpha/p)*beta*d2);
    out[t] = pair;
}

__device__ __forceinline__ void boys01(double x, double &f0, double &f1) {
    if (x < .125) {
        // Evaluate the integrated exponential series from high order down.
        f0 = 1./23.;
        f1 = 1./25.;
        #pragma unroll
        for (int n=10; n>=0; n--) {
            f0 = 1./(2*n+1)-x*f0/(n+1);
            f1 = 1./(2*n+3)-x*f1/(n+1);
        }
    } else {
        const double t = sqrt(x);
        f0 = .88622692545275801365 * erf(t) / t;
        f1 = .5*(f0-exp(-x))/x;
    }
}

extern "C" __global__ void coulomb(
        const Product *left, const Product *right, const int *aos1, const int *aos2,
        int count1, int count2, int n1, int n2, long long plane,
        long long stride, int angular, double prefactor, double *data) {
    const long long t = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= (long long)count1*count2) return;
    const int ij = t%count1, kl = t/count1;
    double sum[3] = {0.,0.,0.};
    for (int a=0; a<n1; a++) {
        const Product A = left[(long long)ij*n1+a];
        for (int b=0; b<n2; b++) {
            const Product B = right[(long long)kl*n2+b];
            const double p = A.exponent, q = B.exponent;
            double r[3], r2 = 0.;
            #pragma unroll
            for (int k=0; k<3; k++) {
                r[k] = A.center[k]-B.center[k];
                r2 += r[k]*r[k];
            }
            double f0, f1;
            boys01((p*q/(p+q))*r2, f0, f1);
            const double w = (A.scale*B.scale)/(p*q*sqrt(p+q));
            if (angular == 0) {
                sum[0] += w*f0;
            } else {
                const double shift = (angular == 1 ? -q : p) * f1/(p+q);
                #pragma unroll
                for (int k=0; k<3; k++) {
                    double d = angular == 1 ? A.displacement[k] : B.displacement[k];
                    sum[k] += w*(d*f0+shift*r[k]);
                }
            }
        }
    }
    const long long base = aos1[ij]+plane*aos2[kl];
    data[base] = prefactor*sum[0];
    if (angular) {
        data[base+stride] = prefactor*sum[1];
        data[base+2*stride] = prefactor*sum[2];
    }
}
"""


@lru_cache(None)
def _kernel(name):
    return cp.RawKernel(_SOURCE, name)


class Coulomb:
    """Replace one-root contributions before the occupied half transform."""

    def __init__(self, opt):
        self.opt = opt
        self.cache = {}
        mol = opt.mol
        group = opt.l_ctr_offsets
        self.loc = mol.ao_loc_nr(cart=True)
        self.index = {int(loc): i for i, loc in enumerate(self.loc[group])}
        self.angular = mol._bas[group[:-1], gto.ANG_OF].tolist()
        self.shells = cp.asarray(mol._bas[:, [gto.NPRIM_OF, gto.PTR_EXP, gto.PTR_COEFF,
                                              gto.ANG_OF]], dtype=cp.int32, order='C')
        self.coords = cp.asarray(mol.atom_coords()[mol._bas[:, gto.ATOM_OF]], order='C')
        self.env = cp.asarray(mol._env)

    def _pairs(self, a, b):
        key = a*(a+1)//2+b
        if key in self.cache:
            return self.cache[key]
        opt = self.opt
        i, j = opt.pair2bra[key], opt.pair2ket[key]
        if not len(i):
            return None
        na = opt.mol.bas_nprim(i[0])
        nb = opt.mol.bas_nprim(j[0])
        nprim = int(na*nb)
        n = len(i)*nprim
        x, y = self.loc[opt.l_ctr_offsets[[a, b]]]
        width = int(self.loc[opt.l_ctr_offsets[a+1]]-x)
        start = cp.asarray(self.loc[i]-x+(self.loc[j]-y)*width, dtype=cp.int32)
        table = cp.empty((n, 8))
        la, lb = self.angular[a], self.angular[b]
        factor = np.sqrt((2*la+1)*(2*lb+1))/(4*np.pi)
        _kernel('products')(((n+127)//128,), (128,),
                            (cp.asarray(i, cp.int32), cp.asarray(j, cp.int32),
                             np.int32(len(i)), np.int32(nprim), self.shells, self.env,
                             self.coords, np.float64(factor), table))
        self.cache[key] = table, start, nprim, (1 if la else width)
        return self.cache[key]

    def fill(self, data, i0, j0, k0, l0):
        i, j, k, last = [self.index[s] for s in (i0, j0, k0, l0)]
        li, lj, lk, ll = [self.angular[a] for a in (i, j, k, last)]
        if li+lj+lk+ll > 1:
            return
        ab, cd = self._pairs(i, j), self._pairs(k, last)
        if ab is None or cd is None:
            return
        left, ix, n1, sx = ab
        right, iy, n2, sy = cd
        n = len(ix)*len(iy)
        plane = data.shape[-1]*data.shape[-2]
        a = 1 if li+lj else 2 if lk+ll else 0
        scale = np.pi**2.5 * (1. if (i, j) == (k, last) else 2.)
        _kernel('coulomb')(((n+127)//128,), (128,),
                            (left, right, ix, iy, np.int32(len(ix)), np.int32(len(iy)),
                             np.int32(n1), np.int32(n2), np.int64(plane),
                             np.int64(sx if a == 1 else sy*plane), np.int32(a),
                             np.float64(scale), data))
