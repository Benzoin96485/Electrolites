"""The (T) part of the closed-shell CCSD(T) Lagrangian on the GPU: the (T)
source terms of the Λ equations and the (T) parts of the response
densities (roadmap M2, correlation track item 6;
`docs/M2_DFCCSD_T_GRAD.md`).

This is the spin-free RHF formulation of PySCF's ``cc.ccsd_t_lambda_slow``
and ``cc.ccsd_t_rdm_slow`` (JCP 147, 044104 (2017)). Write p6 for the sum
over the six simultaneous permutations of (i,a), (j,b), (k,c), and
r6 / as_r6 for the spin-adaptation operators on (a,b,c):

    r6(w)    = 4 w_abc + w_bca + w_cab - 2 (w_cba + w_acb + w_bac),
    as_r6(m) = 2 m_abc - m_cba - m_acb.

The pieces are

    w = p6[ sum_f (ia|fb) t_kj^cf - sum_m (ia|jm) t_mk^bc ] / D3,
    v = p6[ (ia|jb) t_k^c + f_ck t_ij^ab ] / D3,
    D3 = e_i + e_j + e_k - e_a - e_b - e_c.

The (T) energy is ``E_T = sum w r6(w + v/2) D3 / 3``. From the same
pieces come the Λ source terms (l1_t D1 and l2_t D2) and the density
increments (doo, dvv, dvo, dovov, dooov, dovvv).

Layout
------
PySCF forms o^3 v^3 arrays. Here a slab holds fixed (a, b), every
(i, j, k) and every c: shape [n_b, i, j, k, c], for a fixed a and a block
of n_b values of b. Two properties keep every contraction local to one
slab:

- w and v are p6-symmetric, so a permutation of (a, b, c) equals the
  inverse permutation of (i, j, k). r6 and as_r6 act on the occupied
  indices of the slab (kernels ``t_c1``, ``t_c2``).
- The sums over (i, j, k) and both slab virtuals run over all slabs. The
  oo block (one occupied index free) and the vv block (with c the free
  index) are both complete within a slab.

The slab for (b, a) is the (i <-> j) transpose of the one for (a, b). So
w is built only for b <= a, and the kernels read the transposed slab
through swapped indices, without a copy.

- **Energy, gvv and dvo** of the transposed slab equal those of (a, b).
- **Each of the 12 terms of W** is one strided-batched GEMM. It writes
  straight into the slab, or into a second buffer in (i <-> j) order that
  the finalising kernel adds. Two terms need a short loop of such GEMMs.
  The finalising kernel also forms v and divides by D3.
- **Cost:** the W GEMMs take 6 o^3 v^4 flops in all, and the
  contractions about 6 o^3 v^4 more.
- **Memory:** each slab array is o^3 v. The full ovvv sits on the device,
  as in the (T) energy kernel (``ccsd_t``).
- **dovvv:** dovvv[:, a, :, b] is complete within the slab. It is
  contracted with the fitted coefficients there (``h_ov``, ``u`` of
  ``dfccsd._gamma_P``) and never stored.
"""
import time

import numpy as np
import cupy as cp
import cupyx

STATS = {}

_SRC = r"""
#define DECODE \
    long c = idx % nv; long t = idx / nv; \
    long k = t % o; t /= o; long j = t % o; t /= o; \
    long i = t % o; long n = t / o;

// w = (W + R^(ij)) / D3 and v = p6[(ia|jb) t_kc + f_kc t_ijab] / D3 for
// the slab (a, b0 + n); R holds its terms in [n, j, i, k, c] order
extern "C" __global__
void t_fin(double* __restrict__ W, const double* __restrict__ R,
           double* __restrict__ V, const double* __restrict__ t1,
           const double* __restrict__ t2, const double* __restrict__ ovov,
           const double* __restrict__ fov, const double* __restrict__ eo,
           const double* __restrict__ ev, int a, int b0, long ntot, int o,
           int nv)
{
    const long ov = (long)o * nv, o2v = ov * o, o3v = o2v * o;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < ntot; idx += (long)gridDim.x * blockDim.x) {
        DECODE
        const long b = b0 + n;
#define OVOV(p, q, r, s) ovov[(((long)(p) * nv + (q)) * o + (r)) * nv + (s)]
#define T2(p, q, r, s) t2[(((long)(p) * o + (q)) * nv + (r)) * nv + (s)]
        double w = W[idx] + R[n * o3v + j * o2v + i * ov + k * nv + c];
        double h = OVOV(i, a, j, b) * t1[k * nv + c]
                 + T2(i, j, a, b) * fov[k * nv + c]
                 + OVOV(i, a, k, c) * t1[j * nv + b]
                 + T2(i, k, a, c) * fov[j * nv + b]
                 + OVOV(j, b, k, c) * t1[i * nv + a]
                 + T2(j, k, b, c) * fov[i * nv + a];
#undef OVOV
#undef T2
        double d = eo[i] + eo[j] + eo[k] - ev[a] - ev[b] - ev[c];
        W[idx] = w / d;
        V[idx] = 2. * h / d;
    }
}

// For a canonical triple i >= j >= k a thread loads w, v at the six
// orders P_s of (i, j, k), from the slab or with swap its (i <-> j)
// transpose, and writes the products at all six: every slab element is
// read once. The orders are (ijk, kij, jki, kji, ikj, jik); at order P_s
// the operator term with order index t reads order P_CMP[s][t], with
// CMP = [[0,1,2,3,4,5],[1,2,0,5,3,4],[2,0,1,4,5,3],[3,4,5,0,1,2],
// [4,5,3,2,0,1],[5,3,4,1,2,0]] (generated, register-only).
#define CUBE_DECODE \
        const long c = idx % nv; const long tt = idx / nv; \
        const long tr = tt % ntrip; const long n = tt / ntrip; \
        const long i = TI[tr], j = TJ[tr], k = TK[tr]; \
        const long nb = n * o3v + c;

// rw = r6(w), M = w + v/2, aw = as_r6(w); with eflag also
// E += wt_n w D3 r6(w + v/2), wt_n = 2 for n < m (b < a), else 1
extern "C" __global__
void t_c1(const double* __restrict__ w, const double* __restrict__ v,
          double* __restrict__ rw, double* __restrict__ M,
          double* __restrict__ aw, const int* __restrict__ TI,
          const int* __restrict__ TJ, const int* __restrict__ TK,
          long ntrip, long ntot, int o, int nv, int swap, int eflag,
          const double* __restrict__ eo, const double* __restrict__ ev,
          int a, int b0, int m, double* eout)
{
    const long ov = (long)o * nv, o2v = ov * o, o3v = o2v * o;
    double acc = 0.;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < ntot; idx += (long)gridDim.x * blockDim.x) {
        CUBE_DECODE
        const long o0 = nb + i * o2v + j * ov + k * nv;
        const long s0 = swap ? nb + j * o2v + i * ov + k * nv : o0;
        const double W0 = w[s0], V0 = v[s0];
        const long o1 = nb + k * o2v + i * ov + j * nv;
        const long s1 = swap ? nb + i * o2v + k * ov + j * nv : o1;
        const double W1 = w[s1], V1 = v[s1];
        const long o2 = nb + j * o2v + k * ov + i * nv;
        const long s2 = swap ? nb + k * o2v + j * ov + i * nv : o2;
        const double W2 = w[s2], V2 = v[s2];
        const long o3 = nb + k * o2v + j * ov + i * nv;
        const long s3 = swap ? nb + j * o2v + k * ov + i * nv : o3;
        const double W3 = w[s3], V3 = v[s3];
        const long o4 = nb + i * o2v + k * ov + j * nv;
        const long s4 = swap ? nb + k * o2v + i * ov + j * nv : o4;
        const double W4 = w[s4], V4 = v[s4];
        const long o5 = nb + j * o2v + i * ov + k * nv;
        const long s5 = swap ? nb + i * o2v + j * ov + k * nv : o5;
        const double W5 = w[s5], V5 = v[s5];
        double es = 0.;
        { const double r = (4. * W0 + W1 + W2 - 2. * (W3 + W4 + W5));
          rw[o0] = r; M[o0] = W0 + .5 * V0;
          aw[o0] = (2. * W0 - W3 - W4);
          if (eflag) es += W0 * (r + .5 * (4. * V0 + V1 + V2 - 2. * (V3 + V4 + V5))); }
        { const double r = (4. * W1 + W2 + W0 - 2. * (W5 + W3 + W4));
          rw[o1] = r; M[o1] = W1 + .5 * V1;
          aw[o1] = (2. * W1 - W5 - W3);
          if (eflag) es += W1 * (r + .5 * (4. * V1 + V2 + V0 - 2. * (V5 + V3 + V4))); }
        { const double r = (4. * W2 + W0 + W1 - 2. * (W4 + W5 + W3));
          rw[o2] = r; M[o2] = W2 + .5 * V2;
          aw[o2] = (2. * W2 - W4 - W5);
          if (eflag) es += W2 * (r + .5 * (4. * V2 + V0 + V1 - 2. * (V4 + V5 + V3))); }
        { const double r = (4. * W3 + W4 + W5 - 2. * (W0 + W1 + W2));
          rw[o3] = r; M[o3] = W3 + .5 * V3;
          aw[o3] = (2. * W3 - W0 - W1);
          if (eflag) es += W3 * (r + .5 * (4. * V3 + V4 + V5 - 2. * (V0 + V1 + V2))); }
        { const double r = (4. * W4 + W5 + W3 - 2. * (W2 + W0 + W1));
          rw[o4] = r; M[o4] = W4 + .5 * V4;
          aw[o4] = (2. * W4 - W2 - W0);
          if (eflag) es += W4 * (r + .5 * (4. * V4 + V5 + V3 - 2. * (V2 + V0 + V1))); }
        { const double r = (4. * W5 + W3 + W4 - 2. * (W1 + W2 + W0));
          rw[o5] = r; M[o5] = W5 + .5 * V5;
          aw[o5] = (2. * W5 - W1 - W2);
          if (eflag) es += W5 * (r + .5 * (4. * V5 + V3 + V4 - 2. * (V1 + V2 + V0))); }
        if (eflag) {
            double mult = (i == j && j == k) ? (1. / 6)
                        : ((i == j || j == k) ? .5 : 1.);
            double d = eo[i] + eo[j] + eo[k] - ev[a] - ev[b0 + n] - ev[c];
            acc += (n < m ? 2. : 1.) * mult * d * es;
        }
    }
    if (!eflag) return;
    __shared__ double sh[256];
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(eout, sh[0]);
}

// mm = as_r6(2w + v/2), rwv = r6(2w + v/2)
extern "C" __global__
void t_c2(const double* __restrict__ w, const double* __restrict__ v,
          double* __restrict__ mm, double* __restrict__ rwv,
          const int* __restrict__ TI, const int* __restrict__ TJ,
          const int* __restrict__ TK, long ntrip, long ntot, int o, int nv,
          int swap)
{
    const long ov = (long)o * nv, o2v = ov * o, o3v = o2v * o;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < ntot; idx += (long)gridDim.x * blockDim.x) {
        CUBE_DECODE
        const long o0 = nb + i * o2v + j * ov + k * nv;
        const long s0 = swap ? nb + j * o2v + i * ov + k * nv : o0;
        const double W0 = w[s0], V0 = v[s0];
        const long o1 = nb + k * o2v + i * ov + j * nv;
        const long s1 = swap ? nb + i * o2v + k * ov + j * nv : o1;
        const double W1 = w[s1], V1 = v[s1];
        const long o2 = nb + j * o2v + k * ov + i * nv;
        const long s2 = swap ? nb + k * o2v + j * ov + i * nv : o2;
        const double W2 = w[s2], V2 = v[s2];
        const long o3 = nb + k * o2v + j * ov + i * nv;
        const long s3 = swap ? nb + j * o2v + k * ov + i * nv : o3;
        const double W3 = w[s3], V3 = v[s3];
        const long o4 = nb + i * o2v + k * ov + j * nv;
        const long s4 = swap ? nb + k * o2v + i * ov + j * nv : o4;
        const double W4 = w[s4], V4 = v[s4];
        const long o5 = nb + j * o2v + i * ov + k * nv;
        const long s5 = swap ? nb + i * o2v + j * ov + k * nv : o5;
        const double W5 = w[s5], V5 = v[s5];
        const double Y0 = 2. * W0 + .5 * V0;
        const double Y1 = 2. * W1 + .5 * V1;
        const double Y2 = 2. * W2 + .5 * V2;
        const double Y3 = 2. * W3 + .5 * V3;
        const double Y4 = 2. * W4 + .5 * V4;
        const double Y5 = 2. * W5 + .5 * V5;
        rwv[o0] = (4. * Y0 + Y1 + Y2 - 2. * (Y3 + Y4 + Y5)); mm[o0] = (2. * Y0 - Y3 - Y4);
        rwv[o1] = (4. * Y1 + Y2 + Y0 - 2. * (Y5 + Y3 + Y4)); mm[o1] = (2. * Y1 - Y5 - Y3);
        rwv[o2] = (4. * Y2 + Y0 + Y1 - 2. * (Y4 + Y5 + Y3)); mm[o2] = (2. * Y2 - Y4 - Y5);
        rwv[o3] = (4. * Y3 + Y4 + Y5 - 2. * (Y0 + Y1 + Y2)); mm[o3] = (2. * Y3 - Y0 - Y1);
        rwv[o4] = (4. * Y4 + Y5 + Y3 - 2. * (Y2 + Y0 + Y1)); mm[o4] = (2. * Y4 - Y2 - Y0);
        rwv[o5] = (4. * Y5 + Y3 + Y4 - 2. * (Y1 + Y2 + Y0)); mm[o5] = (2. * Y5 - Y1 - Y2);
    }
}
"""
_mod = None
_NT = 256


def _k(name):
    global _mod
    if _mod is None:
        _mod = cp.RawModule(code=_SRC)
    return _mod.get_function(name)


def _grid(ntot):
    return (int(min(65535 * 8, (ntot + _NT - 1) // _NT)),), (_NT,)


def _gemm(ta, tb, m, n, k, A, oa, lda, B, ob, ldb, C, oc, ldc, alpha=1.,
          beta=1., batch=1, sA=0, sB=0, sC=0):
    """Row-major C[m, n] = alpha op(A) op(B) + beta C, ``batch`` times with
    element strides; op(A) = A^T for A stored k x m with ``ta``, op(B) =
    B^T for B stored n x k with ``tb``; oa, ob, oc element offsets."""
    from cupy_backends.cuda.libs import cublas
    handle = cp.cuda.device.get_cublas_handle()
    al = np.array([alpha])
    be = np.array([beta])
    T, N = cublas.CUBLAS_OP_T, cublas.CUBLAS_OP_N
    cublas.dgemmStridedBatched(
        handle, T if tb else N, T if ta else N, n, m, k, al.ctypes.data,
        B.data.ptr + 8 * ob, ldb, sB, A.data.ptr + 8 * oa, lda, sA,
        be.ctypes.data, C.data.ptr + 8 * oc, ldc, sC, batch)


def _wv(P, a, b0, b1):
    """w and v (divided by D3) for fixed a, b in [b0, b1): [n, i, j, k, c].

    T denotes the raw term sum_f (ia|fb) t2[k,j,c,f] - sum_m (ia|jm)
    t2[m,k,b,c]. Its six simultaneous permutations, a and b fixed, give
    twelve GEMMs. Concatenating their contraction indices (f over the
    virtuals, m over the occupieds) gives five passes:
    W ([n, i, j, k, c]) takes W-A..W-C and R ([n, j, i, k, c]) takes
    R-A, R-B; ``t_fin`` adds them."""
    o, nv = P.o, P.v
    n = b1 - b0
    B = slice(b0, b1)
    t2, ovvv, ovoo = P.t2, P.ovvv, P.ovoo
    ov, o2, o2v = o * nv, o * o, o * o * nv
    S = o2v * o
    W = cp.empty((n, o, o, o, nv))
    R = cp.empty((n, o, o, o, nv))
    t2a = t2[:, :, a]                             # [i, j, f] = t2[i,j,a,f]
    t2Bv = t2[:, :, B]                            # [j, k, n, f]
    ova = ovoo[:, a].reshape(o2, o)               # [(i j), m] = (ia|jm)
    # W-A, batch j: (ia|bf) t2[k,j,c,f] [T(ijk abc)] - (kc|jm) t2[m,i,b,a]
    #   [T(kji cba)]; Bcat[j] = [t2[k,j,c,f] | (kc|jm)]
    K1 = nv + o
    A = cp.empty((n, o, K1))
    A[:, :, :nv] = ovvv[:, a, B].transpose(1, 0, 2)
    A[:, :, nv:] = -t2[:, :, B, a].transpose(2, 1, 0)
    _gemm(False, True, n * o, ov, K1, A, 0, K1, P.Bcat, 0, K1, W, 0, o2v,
          beta=0., batch=o, sB=ov * K1, sC=ov)
    # W-B, batch n, rows (i j), cols (k c):
    #   - (ia|jm) t2[m,k,b,c] [T(ijk abc)] - (jb|im) t2[m,k,a,c] [T(jik bac)]
    #   + t2[i,j,a,f] (kc|bf) [T(kji cba)] + t2[j,i,b,f] (kc|af) [T(kij cab)]
    K2 = 2 * (o + nv)
    A = cp.empty((n, o2, K2))
    A[:, :, :o] = -ova
    A[:, :, o:2 * o] = -ovoo[:, B].transpose(1, 2, 0, 3).reshape(n, o2, o)
    A[:, :, 2 * o:2 * o + nv] = t2a.reshape(o2, nv)
    A[:, :, 2 * o + nv:] = t2Bv.transpose(2, 1, 0, 3).reshape(n, o2, nv)
    Bm = cp.empty((n, K2, ov))
    Bm[:, :o] = t2Bv.transpose(2, 0, 1, 3).reshape(n, o, ov)
    Bm[:, o:2 * o] = t2a.reshape(o, ov)
    Bm[:, 2 * o:2 * o + nv] = ovvv[:, :, B].transpose(2, 3, 0, 1).reshape(
        n, nv, ov)
    Bm[:, 2 * o + nv:] = ovvv[:, :, a].transpose(2, 0, 1).reshape(nv, ov)
    _gemm(False, False, o2, ov, K2, A, 0, K2, Bm, 0, ov, W, 0, ov,
          batch=n, sA=o2 * K2, sB=K2 * ov, sC=S)
    Bm = None
    # W-C, rows (j k), cols c: t2[j,k,b,f] (ia|cf) [T(ikj acb)]
    #   - (jb|km) t2[i,m,a,c] [T(jki bca)]; loop over the shorter of i, n
    A = cp.empty((n, o2, K1))
    A[:, :, :nv] = t2Bv.transpose(2, 0, 1, 3).reshape(n, o2, nv)
    A[:, :, nv:] = -ovoo[:, B].transpose(1, 0, 2, 3).reshape(n, o2, o)
    Bm = cp.empty((o, nv, K1))
    Bm[:, :, :nv] = ovvv[:, a]
    Bm[:, :, nv:] = t2a.transpose(0, 2, 1)
    if o <= n:
        for i in range(o):
            _gemm(False, True, o2, nv, K1, A, 0, K1, Bm, i * nv * K1, K1,
                  W, i * o2v, nv, batch=n, sA=o2 * K1, sC=S)
    else:
        for q in range(n):
            _gemm(False, True, o2, nv, K1, A, q * o2 * K1, K1, Bm, 0, K1,
                  W, q * S, nv, batch=o, sB=nv * K1, sC=o2v)
    # R-A, batch i, rows (n j): (jb|af) t2[k,i,c,f] [T(jik bac)]
    #   - (kc|im) t2[m,j,a,b] [T(kij cab)]
    A = cp.empty((n, o, K1))
    A[:, :, :nv] = ovvv[:, B, a].transpose(1, 0, 2)
    A[:, :, nv:] = -t2[:, :, a, B].transpose(2, 1, 0)
    _gemm(False, True, n * o, ov, K1, A, 0, K1, P.Bcat, 0, K1, R, 0, o2v,
          beta=0., batch=o, sB=ov * K1, sC=ov)
    # R-B, batch (n j), rows (i k), cols c: - (ia|km) t2[j,m,b,c]
    #   [T(ikj acb)] + t2[i,k,a,f] (jb|cf) [T(jki bca)]
    A = cp.empty((o2, K1))
    A[:, :o] = -ova
    A[:, o:] = t2a.reshape(o2, nv)
    Bm = cp.empty((n, o, nv, K1))
    Bm[..., :o] = t2Bv.transpose(2, 0, 3, 1)
    Bm[..., o:] = ovvv[:, B].transpose(1, 0, 2, 3)
    _gemm(False, True, o2, nv, K1, A, 0, K1, Bm, 0, K1, R, 0, nv,
          batch=n * o, sB=nv * K1, sC=o2v)
    A = Bm = None
    V = cp.empty_like(W)
    ntot = W.size
    _k('t_fin')(*_grid(ntot),
                (W, R, V, P.t1, t2, P.ovov, P.fov, P.eo, P.ev,
                 cp.int32(a), cp.int32(b0), cp.int64(ntot), cp.int32(o),
                 cp.int32(nv)))
    return W, V


def _contract(P, x, y, w, v, nn, head, swap, eargs=None):
    """Accumulate the first nn entries of a slab with virtuals
    (x_n, y_n, c); ``swap``: the transposed slab of (w, v). ``head``: for
    a b <= a slab, the number of leading entries with b < a. Their gvv
    and dvo count twice, because the transposed slab does not repeat
    them. None for a transposed slab. ``eargs`` = (a, b0, m, eacc) adds
    the energy."""
    o, nv = P.o, P.v
    n = nn
    sl = slice(None)
    shp = (n, o, o, o, nv)
    rw, M, aw = cp.empty(shp), cp.empty(shp), cp.empty(shp)
    ntot = n * P.ntrip * nv
    ef = eargs is not None
    a, b0, m, eacc = eargs if ef else (0, 0, 0, P.edummy)
    _k('t_c1')(*_grid(ntot),
               (w, v, rw, M, aw, P.TI, P.TJ, P.TK, cp.int64(P.ntrip),
                cp.int64(ntot), cp.int32(o), cp.int32(nv), cp.int32(swap),
                cp.int32(ef), P.eo, P.ev, cp.int32(a), cp.int32(b0),
                cp.int32(m), eacc))
    P.goo += cp.matmul(M.reshape(n, o, -1),
                       rw.reshape(n, o, -1).transpose(0, 2, 1)).sum(0)
    if head is not None:
        T2xy = P.t2[:, :, x, y].transpose(2, 0, 1)            # [n, i, j]
        for s, wt in ((slice(0, head), 2.), (slice(head, n), 1.)):
            if s.stop > s.start:
                P.gvv += wt * (M[s].reshape(-1, nv).T
                               @ rw[s].reshape(-1, nv))
                P.dvo += (.5 * wt) * (
                    T2xy[s].reshape(1, -1)
                    @ rw[s].reshape(-1, o * nv)).reshape(o, nv).T
    M = None
    # dovov[i,x,j,y] += 1/2 sum_kc t1[k,c] rw[n,i,j,k,c]
    R = (rw.reshape(n * o * o, o * nv) @ P.t1.reshape(-1)).reshape(n, o, o)
    cupyx.scatter_add(P.dovov, (sl, x, sl, y), .5 * R)
    # l1_t D1: X1[i,x] += 1/2 sum_jkc (jy|kc) rw[n,i,j,k,c]
    G = cp.ascontiguousarray(P.ovov[:, y].transpose(1, 0, 2, 3))
    R = cp.matmul(rw.reshape(n, o, -1), G.reshape(n, -1, 1))[..., 0]
    cupyx.scatter_add(P.X1, (sl, x), .5 * R.T)
    rw = G = None
    # l2_t D2 (before its (ij, ab) symmetrisation): the f_ov term, halved
    R = (aw.reshape(n * o * o, o * nv) @ P.fov.reshape(-1)).reshape(n, o, o)
    aw = None
    cupyx.scatter_add(P.J, (sl, sl, x, y), .5 * R.transpose(1, 2, 0))
    mm, rwv = cp.empty(shp), cp.empty(shp)
    _k('t_c2')(*_grid(ntot),
               (w, v, mm, rwv, P.TI, P.TJ, P.TK, cp.int64(P.ntrip),
                cp.int64(ntot), cp.int32(o), cp.int32(nv), cp.int32(swap)))
    # + sum_kfe (kf|be) m[i,j,k,a,e,f], (a, e) = (x, y)
    G = cp.ascontiguousarray(P.ovvv[:, :, y].transpose(2, 0, 1, 3))
    R = cp.matmul(mm.reshape(n, o * o, o * nv), G.reshape(n, o * nv, nv))
    G = None
    cupyx.scatter_add(P.J, (sl, sl, x, sl),
                      R.reshape(n, o, o, nv).transpose(1, 2, 0, 3))
    # - sum_mnc (nc|mj) m[i,m,n,a,b,c]
    R = (mm.reshape(n * o, -1) @ P.OO).reshape(n, o, o)
    cupyx.scatter_add(P.J, (sl, sl, x, y), -R.transpose(1, 2, 0))
    mm = R = None
    # dooov[j,m,i,x] -= sum_kc t2[m,k,y,c] rwv[n,i,j,k,c]
    G = cp.ascontiguousarray(P.t2[:, :, y].transpose(2, 0, 1, 3))
    R = cp.matmul(rwv.reshape(n, o * o, o * nv),
                  G.reshape(n, o, o * nv).transpose(0, 2, 1))
    G = None
    cupyx.scatter_add(P.dooov, (sl, sl, sl, x),
                      -R.reshape(n, o, o, o).transpose(2, 3, 1, 0))
    # dovvv[i,x,f,y] = sum_jkc t2[k,j,c,f] rwv[n,i,j,k,c]: complete here
    D = (rwv.reshape(n * o, -1) @ P.t2T.reshape(-1, nv)).reshape(n, o, nv)
    rwv = R = None
    if P.dovvv is not None:
        cupyx.scatter_add(P.dovvv, (sl, x, sl, y), D)
    if P.c_vv is not None:
        Cy = cp.ascontiguousarray(P.c_vv[:, y].transpose(1, 0, 2))
        cupyx.scatter_add(P.h_ov, (sl, x),
                          cp.matmul(D, Cy).transpose(1, 0, 2))
        Cx = cp.ascontiguousarray(P.c_ov[:, x].transpose(1, 0, 2))
        cupyx.scatter_add(P.u, (sl, y),
                          cp.matmul(D.transpose(0, 2, 1), Cx)
                          .transpose(1, 0, 2))


class _P:
    pass


def lagrangian(t1, t2, ovvv, ovoo, ovov, fock, c_ov=None, c_vv=None,
               keep_dovvv=False, log=None, nb=None):
    """The (T) Lagrangian pieces over the active MOs (device arrays; only
    diag(fock) enters D3, as in PySCF).

    Returns a dict:

    - ``e_t``: the (T) energy;
    - ``l1_src``, ``l2_src``: the Λ source terms (PySCF's l1_t D1 and
      l2_t D2);
    - ``goo``, ``gvv``, ``dvo``, ``dovov``, ``dooov``: density increments
      in the conventions of PySCF's ``ccsd_t_rdm_slow`` (doo -= goo/2,
      dvv += gvv/2);
    - ``h_ov``, ``u``: dovvv contracted with c (``dfccsd._gamma_P``'s
      dovvv terms), when ``c_ov``/``c_vv`` are given;
    - ``dovvv``: with ``keep_dovvv``.

    The f_ov term of l2_t is symmetrised in (ij, ab), because the GPU Λ
    solver keeps λ2 pair-symmetric. f_ov is zero for a converged SCF.
    ``nb`` caps the b block (tests)."""
    from electrolites.fastccsd import _avail
    t0 = time.perf_counter()
    o, nv = t1.shape
    P = _P()
    P.o, P.v = o, nv
    P.t1 = cp.ascontiguousarray(cp.asarray(t1))
    P.t2 = cp.ascontiguousarray(cp.asarray(t2))
    P.t2T = cp.ascontiguousarray(P.t2.transpose(1, 0, 2, 3))
    fock = cp.asarray(fock)
    e = cp.ascontiguousarray(cp.diag(fock))
    P.eo, P.ev = e[:o].copy(), e[o:].copy()
    P.fov = cp.ascontiguousarray(fock[:o, o:])
    P.ovvv = cp.ascontiguousarray(cp.asarray(ovvv))
    P.ovoo = cp.ascontiguousarray(cp.asarray(ovoo))
    P.ovov = cp.ascontiguousarray(cp.asarray(ovov))
    ovvv = ovoo = ovov = None
    # [(m n c), j] = (nc|mj)
    P.OO = cp.ascontiguousarray(P.ovoo.transpose(2, 0, 1, 3)).reshape(-1, o)
    # Bcat[i, (k c)] = [t2[k,i,c,f] (f) | (kc|im) (m)]
    P.Bcat = cp.empty((o, o * nv, nv + o))
    P.Bcat[:, :, :nv] = P.t2T.reshape(o, o * nv, nv)
    P.Bcat[:, :, nv:] = P.ovoo.transpose(2, 0, 1, 3).reshape(o, o * nv, o)
    tri = np.array([(i, j, k) for i in range(o) for j in range(i + 1)
                    for k in range(j + 1)], dtype=np.int32).reshape(-1, 3)
    P.TI, P.TJ, P.TK = (cp.asarray(np.ascontiguousarray(tri[:, q]))
                        for q in range(3))
    P.ntrip = len(tri)
    P.edummy = cp.zeros(1)
    P.X1 = cp.zeros((o, nv))
    P.J = cp.zeros((o, o, nv, nv))
    P.goo = cp.zeros((o, o))
    P.gvv = cp.zeros((nv, nv))
    P.dvo = cp.zeros((nv, o))
    P.dovov = cp.zeros((o, nv, o, nv))
    P.dooov = cp.zeros((o, o, o, nv))
    P.c_vv = P.c_ov = None
    naux = 0
    if c_vv is not None:
        P.c_ov, P.c_vv = c_ov, c_vv
        naux = c_vv.shape[-1]
        P.h_ov = cp.zeros((o, nv, naux))
        P.u = cp.zeros((nv, nv, naux))
    P.dovvv = cp.zeros((o, nv, nv, nv)) if keep_dovvv else None
    # at most five slab arrays (w, v and three products, or W, R, V and
    # the GEMM operands) and the gathered o v^2 / v naux operands at once
    per_b = 8 * (5 * o ** 3 * nv + 2 * (o + nv) * o * (o + nv)
                 + 4 * o * nv * nv + 2 * nv * naux)
    room = .7 * _avail()
    if room < per_b:
        raise MemoryError(f'CCSD(T) Lagrangian: one (a, b) slab needs '
                          f'{per_b / 1e9:.1f} GB, {room / 1e9:.1f} GB free')
    # slab arrays of about 1 GB: much larger ones (and their changing
    # sizes along the triangle) ran 2x slower on an A100
    nb = int(max(1, min(nv, room // per_b, nb or nv,
                        1e9 // (8 * o ** 3 * nv))))
    STATS.update(nb=nb)
    eacc = cp.zeros(1)
    for a in range(nv):
        for b0 in range(0, a + 1, nb):
            b1 = min(a + 1, b0 + nb)
            n = b1 - b0
            W, V = _wv(P, a, b0, b1)
            m = n - 1 if b1 == a + 1 else n          # entries with b < a
            x = cp.full(n, a, dtype=cp.int64)
            y = cp.arange(b0, b1, dtype=cp.int64)
            _contract(P, x, y, W, V, n, m, 0, (a, b0, m, eacc))
            if m:
                _contract(P, y[:m], x[:m], W, V, m, None, 1)
            W = V = None
    J = P.J + P.J.transpose(1, 0, 3, 2)
    out = dict(e_t=float(eacc[0]) / 3, l1_src=P.X1, l2_src=J, goo=P.goo,
               gvv=P.gvv, dvo=P.dvo, dovov=P.dovov, dooov=P.dooov)
    if P.c_vv is not None:
        out.update(h_ov=P.h_ov, u=P.u)
    if keep_dovvv:
        out['dovvv'] = P.dovvv
    cp.cuda.Stream.null.synchronize()
    STATS['triples_s'] = time.perf_counter() - t0
    if log is not None:
        log.info('CCSD(T) Lagrangian: E(T) = %.12f  (%d b per slab, %.1f s)',
                 out['e_t'], nb, STATS['triples_s'])
    return out
