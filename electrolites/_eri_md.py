"""Bounded-memory Hermite Coulomb blocks in a Cartesian GPU half transform.

The optimizer supplies segmented shell pairs. Flatten the primitive
and Hermite indices together to contract all primitives in two GEMMs.
"""
from functools import lru_cache
from math import comb

import cupy as cp
import numpy as np

from . import _eri_md_layout as layout


_SOURCE = r"""
struct Pair {
    double p, factor, center[3], a[3], b[3];
};

extern "C" __global__ void products(
        int count, int nprim, const int *left, const int *right,
        const int *shells, const double *coords, const double *env,
        double norm, Pair *output) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    int x = left[i/nprim], y = right[i/nprim];
    const int *sx = shells+4*x, *sy = shells+4*y;
    int ix = (i%nprim)/sy[0], iy = i%sy[0];
    double a = env[sx[1]+ix], b = env[sy[1]+iy];
    double p = a+b, rr = 0.;
    Pair u;
    #pragma unroll
    for (int j=0; j<3; ++j) {
        double r = coords[3*y+j]-coords[3*x+j];
        u.a[j] = r*(b/p);
        u.b[j] = -r*(a/p);
        u.center[j] = coords[3*x+j]+u.a[j];
        rr += r*r;
    }
    u.p = p;
    u.factor = (x == y ? .5 : 1.) * norm * env[sx[2]+ix]*env[sy[2]+iy]
               * exp(-a*(b/p)*rr)/p;
    output[i] = u;
}

// One block per Gaussian pair. Build each one-dimensional row once.
// Angular momenta up to g require at most nine coefficients per row.
extern "C" __global__ void expand(
        int la, int lb, int np, int nc, int nh,
        const Pair *input, const int *address, double *out) {
    extern __shared__ double e[];
    int t = threadIdx.x, n = la+lb+1;
    const Pair& p = input[blockIdx.x];
    if (t < 3*(la+1)*(lb+1)) {
        int b = t%(lb+1), a = (t/(lb+1))%(la+1), k = t/((la+1)*(lb+1));
        double *row = e+t*n;
        row[0] = 1.;
        for (int i=1; i<n; ++i) row[i] = 0.;
        for (int i=0; i<a+b; ++i) {
            double shift = i<a ? p.a[k] : p.b[k], last = 0.;
            for (int j=0; j<=i+1; ++j) {
                double v = row[j];
                row[j] = last*(.5/p.p) + shift*v + (j<i ? (j+1)*row[j+1] : 0.);
                last = v;
            }
        }
    }
    __syncthreads();
    int pair = blockIdx.x/np, primitive = blockIdx.x%np;
    for (int i=t; i<nc*nh; i+=blockDim.x) {
        const int *j = address+3*i;
        long long row = (long long)pair*nc+i/nh;
        out[(row*np+primitive)*nh+i%nh] = e[j[0]]*e[j[1]]*e[j[2]];
    }
}

// For moderate arguments evaluate the highest order with a positive
// series at the upper endpoint and recurse down. At large x recurse up.
__device__ inline void boys(double x, int n, double *f) {
    double e = exp(-x);
    if (x > 32.) {
        f[0] = .88622692545275801365*erf(sqrt(x))/sqrt(x);
        for (int i=1; i<=n; ++i) f[i] = ((2*i-1)*f[i-1]-e)*(.5/x);
    } else {
        double term = 1./(2*n+1), sum = term;
        for (int i=1; i<=160; ++i) {
            term *= (2*x)/(2*n+1+2*i);
            sum += term;
            if (term <= 1.e-17*sum) break;
        }
        f[n] = sum*e;
        for (int i=n; i>0; --i) f[i-1] = (2*x*f[i]+e)/(2*i-1);
    }
}

extern "C" __global__ void coulomb(
        int n, int size, int lh, int rh, int cols,
        const Pair *left, const Pair *right, const int4 *rule,
        const int *gather, double prefactor, double *output) {
    extern __shared__ double work[];
    int t = threadIdx.x, a = blockIdx.x/cols, b = blockIdx.x%cols;
    const Pair& p = left[a];
    const Pair& q = right[b];
    double *prev = work, *next = work+size, *f = work+2*size;
    double *r = f+n+1;
    if (t == 0) {
        double d = p.p+q.p, rho = p.p*(q.p/d), rr = 0.;
        for (int i=0; i<3; ++i) {
            r[i] = p.center[i]-q.center[i];
            rr += r[i]*r[i];
        }
        boys(rho*rr, n, f);
        double factor = prefactor*p.factor*q.factor/sqrt(d);
        for (int i=0; i<=n; ++i) {
            f[i] *= factor;
            factor *= -2*rho;
        }
        prev[0] = f[n];
    }
    __syncthreads();
    for (int i=1; i<=n; ++i) {
        int count = (i+1)*(i+2)*(i+3)/6;
        if (t == 0) next[0] = f[n-i];
        for (int j=t+1; j<count; j+=blockDim.x) {
            int4 u = rule[j];
            next[j] = r[u.z]*prev[u.x]+u.w*prev[u.y];
        }
        __syncthreads();
        double *v = prev; prev = next; next = v;
    }
    for (int i=t; i<lh*rh; i+=blockDim.x) {
        int j = gather[i];
        long long row = (long long)a*lh+i/rh;
        output[(row*cols+b)*rh+i%rh] = j > 0 ? prev[j-1] : -prev[-j-1];
    }
}

// Distinct screened shell pairs occupy disjoint subblocks.
extern "C" __global__ void scatter(
        int nl, int nr, int lc, int rc, int li, int ri, int iw, int kw,
        const int *left, const int *right, long long plane,
        const double *values, double *output) {
    long long idx = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (idx >= (long long)nl*nr*lc*rc) return;
    int v = idx%rc, u = (idx/rc)%lc;
    int x = (idx/(rc*lc))%nl, y = idx/((long long)rc*lc*nl);
    int ab = left[x]+u%li+(u/li)*iw;
    int cd = right[y]+v%ri+(v/ri)*kw;
    output[ab+plane*cd] += values[idx];
}
"""


@lru_cache(maxsize=4)
def _kernel(name):
    return cp.RawKernel(_SOURCE, name)


def _launch(name, count, *args, shared=0):
    _kernel(name)((count,), (128,), tuple(np.int32(v) if type(v) is int else v for v in args),
                  shared_mem=shared)


def _norm(l):
    return np.sqrt((2*l+1)/(4*np.pi)) if l < 2 else 1.


class _Pair:
    def __init__(self, sp, i, j, tables):
        self.left, self.right = la, lb = sp.angular[i], sp.angular[j]
        self.degree = la+lb
        if max(la, lb) > 4:
            raise NotImplementedError('the GPU Hermite expansion supports s through g')
        k = i*(i+1)//2+j
        opt = sp.opt
        a, b = opt.pair2bra[k], opt.pair2ket[k]
        self.bins = opt.bins[k], opt.bins_floor[k]
        self.count = len(a)
        if not self.count:
            return
        width, start, last = sp.loc[opt.l_ctr_offsets[[i+1, i, j]]]
        offset = sp.loc[a]-start+(sp.loc[b]-last)*(width-start)
        self.offset = cp.asarray(offset, dtype=cp.int32)
        self.nprim = int(opt.mol.bas_nprim(a[0])*opt.mol.bas_nprim(b[0]))
        self.ncart = len(layout.powers(la))*len(layout.powers(lb))
        self.nherm = len(layout.hermite(la+lb))
        self.shape = self.count, self.nprim, self.nherm, self.ncart
        self.cart_i = len(layout.powers(la))
        self.address = tables(layout.expansion, la, lb)
        n = self.count*self.nprim
        self.data = cp.empty((n, 11))
        _launch('products', (n+127)//128, n, self.nprim, cp.asarray(a, dtype=cp.int32),
                cp.asarray(b, dtype=cp.int32), sp.shells, sp.coords, sp.env,
                np.float64(_norm(la)*_norm(lb)), self.data)

    def sections(self, start, end, block, npair):
        for i in range(start, end, block):
            sl = slice(i, min(end, i+block))
            data = self.data[sl.start*self.nprim:sl.stop*self.nprim]
            for j in range(0, self.nprim, npair):
                n = min(self.nprim-j, npair)
                p = data.reshape(-1, self.nprim, 11)[:, j:j+n].reshape(-1, 11)
                p = cp.ascontiguousarray(p)
                out = cp.empty((sl.stop-sl.start, self.ncart, n*self.nherm))
                size = 3*(self.left+1)*(self.right+1)*(self.degree+1)
                _launch('expand', len(p), self.left, self.right, n, self.ncart,
                        self.nherm, p, self.address, out, shared=8*size)
                yield p, out, self.offset[sl]
                del p, out


class Coulomb:
    """Device data live for a single half transformation, including its batches."""

    def __init__(self, sp, tol=1.e-13, limit=96 << 20, threshold=6):
        self.sp = sp
        self.pairs = {}
        self.tables = {}
        self.limit = limit
        self.log_cutoff = np.log(tol)
        self.threshold = threshold

    def _table(self, func, *args):
        key = (func, *args)
        if key not in self.tables:
            self.tables[key] = cp.asarray(func(*args))
        return self.tables[key]

    def _pair(self, i, j):
        if (i, j) not in self.pairs:
            self.pairs[i, j] = _Pair(self.sp, i, j, self._table)
        return self.pairs[i, j]

    def fill(self, out, i, j, k, l):
        a, b = self._pair(i, j), self._pair(k, l)
        if not a.count or not b.count:
            return
        row, col, pl, pr = layout.tiles((a.shape, b.shape), self.limit)
        degree = a.degree+b.degree
        rule = self._table(layout.recurrence, degree)
        indices = self._table(layout.coupling, a.degree, b.degree)
        # Equal shell pairs are already halved per side. Equal pair
        # classes also get a half because the caller adds both orders.
        factor = np.float64(np.pi**2.5 * (1. if a is b else 2.))
        size = comb(degree+3, 3)
        for end, lo, hi in layout.screened(a.bins, b.bins, self.log_cutoff):
            for p, ep, ix in a.sections(0, end, row, pl):
                for q, eq, iy in b.sections(lo, hi, col, pr):
                    left = len(p)*a.nherm
                    right = len(q)*b.nherm
                    r = cp.empty((left, right))
                    _launch('coulomb', len(p)*len(q), degree, size, a.nherm, b.nherm, len(q),
                            p, q, rule, indices, factor, r, shared=8*(2*size+degree+4))
                    temp = ep @ r.reshape(len(ix), -1, right)
                    del r
                    v = temp.reshape(-1, len(iy), eq.shape[-1]).transpose(1, 0, 2)
                    v = cp.ascontiguousarray(v)
                    del temp
                    g = v @ eq.swapaxes(1, 2)
                    del v
                    _launch('scatter', (g.size+127)//128, len(ix), len(iy), a.ncart, b.ncart,
                            a.cart_i, b.cart_i, out.shape[3], out.shape[1], ix, iy,
                            np.int64(out.shape[3]*out.shape[2]), g, out)
                    del g, eq, q
                del ep, p


def _rys(lib, opt, tol, a, b, offsets, out):
    """Launch libgint for just one low-order pair of shell classes.

    The public GPU4PySCF loop launches all angular classes, including
    ones with very large CUDA stack requirements. Use its optimizer,
    stream, screening metadata and Cartesian convention unchanged.
    """
    from ctypes import c_int, c_double, c_void_p
    stride = np.cumprod((1, *out.shape[:0:-1]), dtype=np.int32)
    origin = np.array(offsets[::2], dtype=np.int32)
    bins, bounds = opt.bins, opt.bins_floor
    args = [array.ctypes.data_as(c_void_p)
            for array in (stride, origin, bins[a], bins[b], bounds[a], bounds[b])]
    status = lib.GINTfill_int2e(
        c_void_p(cp.cuda.get_current_stream().ptr), opt.bpcache, c_void_p(out.data.ptr),
        c_int(opt.mol.nao), *args, c_int(len(bins[a])-1), c_int(len(bins[b])-1), c_int(a), c_int(b),
        c_double(np.log(tol)), c_double(0.))
    if status:
        raise RuntimeError(f'GINT Coulomb block {a}, {b} returned {status}')
    if a == b:
        out *= .5


def integrals(int4c2e, sp, md, tol):
    """Yield lower-triangular class pairs in the half-transform convention."""
    opt = sp.opt
    edges = sp.loc[opt.l_ctr_offsets].tolist()
    pairs = [(i, j) for i in range(len(sp.angular)) for j in range(i+1)]
    degree = [sp.angular[i]+sp.angular[j] for i, j in pairs]
    for a in range(len(opt.log_qs)):
        i, j = pairs[a]
        for b in range(a+1):
            k, l = pairs[b]
            offsets = tuple(t for s in (i, j, k, l) for t in edges[s:s+2])
            dims = [edges[t+1]-edges[t] for t in (l, k, j, i)]
            block = cp.zeros(dims)
            if degree[a]+degree[b] >= md.threshold:
                md.fill(block, i, j, k, l)
            else:
                _rys(int4c2e.libgint, opt, tol, a, b, offsets, block)
            yield (*offsets, block[None])
            del block
