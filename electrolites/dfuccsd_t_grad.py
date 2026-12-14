"""The (T) part of the UCCSD(T) Lagrangian on the GPU (roadmap M2,
correlation track item 9; `docs/M2_DFUCCSD_T_GRAD.md`).

The energy is PySCF's UCCSD(T) (``cc/uccsd_t_slow.py``, item 7's
``uccsd_t_gpu``). The pieces are PySCF's ``uccsd_t_lambda
.make_intermediates`` (Λ sources) and ``uccsd_t_rdm`` (density
increments, ``for_grad=True``). Autodiff of the energy reproduces them to
1e-17. PySCF's ``grad.uccsd_t`` does not agree with finite differences
(it is off by 3e-4 on triplet water/6-31G and by 4e-4 from its own
RHF CCSD(T) gradient in the closed-shell limit), so only those densities
are taken from it, not its assembly.

Notation: R = rw, Z = PySCF's 2-RDM wvd and X1 = its 1-RDM wvd.

**Same spin** (aaa, bbb). W = p6(w)/D3 and V = p6(v)/D3 are item 6's
``dfccsd_t._wv`` slabs (fixed a, a block of b <= a, every i, j, k, c):
p6 of the UHF same-spin w equals p6 of the RHF raw term with t2aa and
the same-spin integrals. The f_ov part of v carries half the RHF weight.
With A the occupied antisymmetriser, PySCF's pieces are

    R = A W,  Z = A (2W + V),  X1 = W + V,
    E_aaa = 1/6 sum d3 (W + V) A W.

Each is p6-covariant, so the slab (b, a) is the (i <-> j) transpose of
(a, b), as in item 6. The oo and vv blocks are complete in a slab, and
so is dovvv[:, a, :, b], which is contracted with the fitted
coefficients at once.

**Mixed spin** (baa: lone beta (I, A), pair alpha (j, k, b, c); abb with
the spins exchanged). With S the simultaneous swap (j, b) <-> (k, c),
r4 = (1 - P_jk)(1 - P_bc) = (1 - P_jk)(1 + S). A slab holds a fixed b,
a block of I, a block of A and every j, k, c, [I, j, k, A, c]. It builds

    W' = (1 + S) w   (twelve cuTENSOR contractions),
    R = (1 - P_jk) W' / d3,  X = r4(w + v) / d3,  Z = R + X.

E_baa = 1/4 sum (W'(1 - P_jk) + r4 v) R. Every block that PySCF builds
from (w + v)/d3 is a contraction of X with R (R is antisymmetric in
(j, k) and in (b, c)). With b fixed, every o v^3 increment is complete in
a slab or in the group of slabs with one b: dovvv[:, :, :, b] (summed
over I), dovVV[:, b, :, :] (from S-symmetry, summed over I) and
dOVvv[I, :, :, b] (antisymmetry in (b, c)). Each is contracted with the
fitted coefficients once complete, so nothing o v^3 is accumulated. The
lone occupied block (gOO for baa) needs every I in the slab. When the
I block cannot hold every I, a second pass over A blocks with every I
builds it.
"""
import time

import numpy as np
import cupy as cp
from cupyx import cutensor as _cut
from cupy_backends.cuda.libs.cutensor import CuTensorError as _CuTensorError

from electrolites.dfccsd_t import _wv

STATS = {}
_NT = 256

_SRC = r"""
#define CUBE_DECODE \
        const long c = idx % nv; const long tt = idx / nv; \
        const long tr = tt % ntrip; const long n = tt / ntrip; \
        const long i = TI[tr], j = TJ[tr], k = TK[tr]; \
        const long nb = n * o3v + c;

// same spin, slab (a, b0 + n) or with swap its (i <-> j) transpose
// (b0 + n, a): R = A W, Z = A (2W + V), X1 = W + V at the six orders of a
// canonical triple i >= j >= k; with eflag E += wt_n d3 aW (aW + aV)
extern "C" __global__
void u_c1(const double* __restrict__ w, const double* __restrict__ v,
          double* __restrict__ R, double* __restrict__ Z,
          double* __restrict__ X1, const int* __restrict__ TI,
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
        // orders ijk, kij, jki (even), kji, ikj, jik (odd)
        const long o0 = nb + i * o2v + j * ov + k * nv;
        const long o1 = nb + k * o2v + i * ov + j * nv;
        const long o2 = nb + j * o2v + k * ov + i * nv;
        const long o3 = nb + k * o2v + j * ov + i * nv;
        const long o4 = nb + i * o2v + k * ov + j * nv;
        const long o5 = nb + j * o2v + i * ov + k * nv;
        const long s0 = swap ? o5 : o0, s1 = swap ? o4 : o1,
                   s2 = swap ? o3 : o2, s3 = swap ? o2 : o3,
                   s4 = swap ? o1 : o4, s5 = swap ? o0 : o5;
        const double W0 = w[s0], W1 = w[s1], W2 = w[s2], W3 = w[s3],
                     W4 = w[s4], W5 = w[s5];
        const double V0 = v[s0], V1 = v[s1], V2 = v[s2], V3 = v[s3],
                     V4 = v[s4], V5 = v[s5];
        const double aw = W0 + W1 + W2 - W3 - W4 - W5;
        const double av = V0 + V1 + V2 - V3 - V4 - V5;
        const double z = 2. * aw + av;
        R[o0] = aw; R[o1] = aw; R[o2] = aw;
        R[o3] = -aw; R[o4] = -aw; R[o5] = -aw;
        Z[o0] = z; Z[o1] = z; Z[o2] = z;
        Z[o3] = -z; Z[o4] = -z; Z[o5] = -z;
        X1[o0] = W0 + V0; X1[o1] = W1 + V1; X1[o2] = W2 + V2;
        X1[o3] = W3 + V3; X1[o4] = W4 + V4; X1[o5] = W5 + V5;
        if (eflag) {
            double d = eo[i] + eo[j] + eo[k] - ev[a] - ev[b0 + n] - ev[c];
            acc += (n < m ? 2. : 1.) * d * aw * (aw + av);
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

// mixed spin, slab [I, j, k, A, c] (I = I0 + ii, A = A0 + aa) at fixed b:
// W' = (1 + S) w in Wp on entry. For each pair j >= k writes R, Z and
// (into Wp) X = r4(w + v)/d3 at (j, k) and, negated, at (k, j); with
// eflag E += (WR + r4 v) WR / d3 over both orders (E_baa = E / 4).
extern "C" __global__
void m_fin(double* __restrict__ Wp, double* __restrict__ R,
           double* __restrict__ Z, const double* __restrict__ ovov,
           const double* __restrict__ vyx, const double* __restrict__ t1x,
           const double* __restrict__ t1y, const double* __restrict__ t2y,
           const double* __restrict__ tm, const double* __restrict__ fx,
           const double* __restrict__ fy, const double* __restrict__ exo,
           const double* __restrict__ exv, const double* __restrict__ eyo,
           const double* __restrict__ eyv, const int* __restrict__ PJ,
           const int* __restrict__ PK, long npair, long ntot, int b,
           int I0, int nI, int A0, int nA, int ox, int oy, int vx, int vy,
           int eflag, double* eout)
{
    const long sA = vy, sk = (long)nA * vy, sj = sk * oy, sI = sj * oy;
    double acc = 0.;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < ntot; idx += (long)gridDim.x * blockDim.x) {
        const int c = idx % vy; long t = idx / vy;
        const int aa = t % nA; t /= nA;
        const long pr = t % npair; const int ii = t / npair;
        const int j = PJ[pr], k = PK[pr];
        const int I = I0 + ii, A = A0 + aa;
        const long pjk = ii * sI + j * sj + k * sk + aa * sA + c;
        const long pkj = ii * sI + k * sj + j * sk + aa * sA + c;
#define OV(p, x, q, y) ovov[(((long)(p) * vy + (x)) * oy + (q)) * vy + (y)]
#define VYX(q, y) vyx[(((long)(q) * vy + (y)) * ox + I) * vx + A]
#define T2(p, q, x, y) t2y[(((long)(p) * oy + (q)) * vy + (x)) * vy + (y)]
#define TM(p, x) tm[(((long)(p) * ox + I) * vy + (x)) * vx + A]
        // y(b, c) = (1 - P_jk) v; r4 v = y(b, c) - y(c, b)
        const double tx = t1x[I * vx + A], fxa = fx[A * ox + I];
        double y1 = tx * (OV(j, b, k, c) - OV(k, b, j, c))
                  + 2. * VYX(k, c) * t1y[j * vy + b]
                  - 2. * VYX(j, c) * t1y[k * vy + b]
                  + T2(j, k, b, c) * fxa
                  + 2. * TM(k, c) * fy[b * oy + j]
                  - 2. * TM(j, c) * fy[b * oy + k];
        double y2 = tx * (OV(j, c, k, b) - OV(k, c, j, b))
                  + 2. * VYX(k, b) * t1y[j * vy + c]
                  - 2. * VYX(j, b) * t1y[k * vy + c]
                  + T2(j, k, c, b) * fxa
                  + 2. * TM(k, b) * fy[c * oy + j]
                  - 2. * TM(j, b) * fy[c * oy + k];
#undef OV
#undef VYX
#undef T2
#undef TM
        const double r4v = y1 - y2;
        const double wr = Wp[pjk] - Wp[pkj];
        const double d = exo[I] + eyo[j] + eyo[k] - exv[A] - eyv[b]
                       - eyv[c];
        const double r = wr / d, x = (wr + r4v) / d;
        R[pjk] = r; R[pkj] = -r;
        Z[pjk] = r + x; Z[pkj] = -(r + x);
        Wp[pjk] = x; Wp[pkj] = -x;
        if (eflag && j != k) acc += 2. * (wr + r4v) * r;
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
"""
_mod = None


def _k(name):
    global _mod
    if _mod is None:
        _mod = cp.RawModule(code=_SRC)
    return _mod.get_function(name)


def _grid(ntot):
    return (int(min(65535 * 8, (ntot + _NT - 1) // _NT)),), (_NT,)


def _avail():
    from electrolites.fastccsd import _avail as a
    return a()


# cuTENSOR 2.6 (cupy 14) refuses some contractions with operands of a few
# GiB (CUTENSOR_STATUS_NOT_SUPPORTED: a 4.4 GB output on an A100-PCIE,
# 3.7 GB on an A100-SXM4); _tc splits every operand above this size
_TC_MAX = 1 << 30


def _tc(alpha, A, ma, B, mb, C, mc, beta=1., _depth=0):
    """C[mc] = alpha A[ma] B[mb] + beta C (cuTENSOR; strided views). An
    operand above ``_TC_MAX`` bytes, or a contraction cuTENSOR refuses, is
    split in halves along the outermost mode of the largest operand (a
    contracted mode accumulates its second half with beta = 1)."""
    if A.size == 0 or B.size == 0 or C.size == 0:
        return
    ops = {'A': (A, ma), 'B': (B, mb), 'C': (C, mc)}
    which = max(ops, key=lambda k: ops[k][0].nbytes)
    if ops[which][0].nbytes <= _TC_MAX:
        try:
            _cut.contraction(alpha, A, ma, B, mb, beta, C, mc)
            return
        except _CuTensorError:
            if _depth > 40 or max(A.size, B.size, C.size) < 2:
                raise
    arr, modes = ops[which]
    cand = [(abs(st), q, n) for q, n, st in zip(modes, arr.shape,
                                                 arr.strides) if n > 1]
    if not cand:
        raise MemoryError('UCCSD(T) Lagrangian: cannot split a contraction')
    _, m, n = max(cand)             # the outermost mode: contiguous halves
    h = n // 2

    def part(X, mx, sl):
        if m not in mx:
            return X
        idx = [slice(None)] * X.ndim
        idx[mx.index(m)] = sl
        return X[tuple(idx)]
    for n, sl in enumerate((slice(0, h), slice(h, None))):
        _tc(alpha, part(A, ma, sl), ma, part(B, mb, sl), mb,
            part(C, mc, sl), mc, beta if (n == 0 or m in mc) else 1.,
            _depth + 1)


def _vw(arr, modes, X, Y):
    """``arr`` viewed with its axes named by ``modes``; the placeholder
    axes 'X' and 'Y' are indexed by X and Y (an int drops the axis, a
    slice becomes the slab axis 'n')."""
    key, out = [], ''
    for ch in modes:
        idx = X if ch == 'X' else (Y if ch == 'Y' else None)
        if idx is None:
            key.append(slice(None))
            out += ch
        elif isinstance(idx, slice):
            key.append(idx)
            out += 'n'
        else:
            key.append(int(idx))
    return arr[tuple(key)], out


# ------------------------------------------------------------ same spin
class _P:
    pass


def _contract_same(P, X, Y, w, v, n, head, swap, eargs):
    """Accumulate the slab with virtuals (X, Y, c) over its n entries:
    the normal slab (a, b0 + n) has X = a, Y = slice(b0, b1); the
    transposed one (``swap``) X = slice(b0, b0 + m), Y = a. ``head``: for
    the normal slab, the number of leading entries with b < a, whose
    energy, gvv and gvo count twice (None for the transposed slab)."""
    o, nv = P.o, P.v
    shp = (n, o, o, o, nv)
    R, Z, X1 = cp.empty(shp), cp.empty(shp), cp.empty(shp)
    ntot = n * P.ntrip * nv
    ef = eargs is not None
    a, b0, m, eacc = eargs if ef else (0, 0, 0, P.edummy)
    _k('u_c1')(*_grid(ntot),
               (w, v, R, Z, X1, P.TI, P.TJ, P.TK, cp.int64(P.ntrip),
                cp.int64(ntot), cp.int32(o), cp.int32(nv), cp.int32(swap),
                cp.int32(ef), P.eo, P.ev, cp.int32(a), cp.int32(b0),
                cp.int32(m), eacc))
    # goo[i,j] += 1/8 sum X1[n,i,k,l,c] R[n,j,k,l,c]
    _tc(.125, X1, 'niklc', R, 'njklc', P.goo, 'ij')
    if head is not None:
        for s, wt in ((slice(0, head), 2.), (slice(head, n), 1.)):
            if s.stop <= s.start:
                continue
            # gvv[c,d] += 1/8 sum X1[n,i,j,k,c] R[n,i,j,k,d]
            _tc(.125 * wt, X1[s], 'nijkc', R[s], 'nijkd', P.gvv, 'cd')
            # gvo[c,k] += 1/8 sum t2[i,j,X,Y] R[n,i,j,k,c]
            Ys = slice(Y.start + s.start, Y.start + s.stop)
            t2v, mt = _vw(P.t2, 'ijXY', X, Ys)
            _tc(.125 * wt, t2v, mt, R[s], 'nijkc', P.gvo, 'ck')
    X1 = None
    # l1[i,X] += 1/4 sum R[n,i,j,k,c] (jY|kc)
    g, mg = _vw(P.ovov, 'jYkc', X, Y)
    out, mo = _vw(P.l1, 'iX', X, Y)
    _tc(.25, R, 'nijkc', g, mg, out, mo)
    # L2[j,k,Y,c] += 1/2 sum_i R[n,i,j,k,c] f[X,i]  (the f_vo term, halved
    # for the final (ij, ab) symmetrisation)
    g, mg = _vw(P.fvo, 'Xi', X, Y)
    out, mo = _vw(P.L2, 'jkYc', X, Y)
    _tc(.5, R, 'nijkc', g, mg, out, mo)
    # dovov[j,Y,k,c] += 1/4 sum_i t1[i,X] R[n,i,j,k,c]
    g, mg = _vw(P.t1, 'iX', X, Y)
    out, mo = _vw(P.dovov, 'jYkc', X, Y)
    _tc(.25, R, 'nijkc', g, mg, out, mo)
    R = None
    # L2[i,j,X,e] += sum_kc Z[n,i,j,k,c] (kc|Ye)
    g, mg = _vw(P.ovvv, 'kcYe', X, Y)
    out, mo = _vw(P.L2, 'ijXe', X, Y)
    _tc(1., Z, 'nijkc', g, mg, out, mo)
    # L2[m,k,Y,c] -= sum_ij Z[n,i,j,k,c] (iX|jm)
    g, mg = _vw(P.ovoo, 'iXjm', X, Y)
    out, mo = _vw(P.L2, 'mkYc', X, Y)
    _tc(-1., Z, 'nijkc', g, mg, out, mo)
    # dooov[j,m,i,X] -= 1/8 sum_kc t2[m,k,Y,c] Z[n,i,j,k,c]
    g, mg = _vw(P.t2, 'mkYc', X, Y)
    out, mo = _vw(P.dooov, 'jmiX', X, Y)
    _tc(-.125, Z, 'nijkc', g, mg, out, mo)
    # dovvv[i,X,f,Y] = 1/8 sum_jkc t2[k,j,c,f] Z[n,i,j,k,c]: complete here
    D = cp.empty((n, o, nv))
    _tc(.125, Z, 'nijkc', P.t2, 'kjcf', D, 'nif', 0.)
    Z = None
    if P.dovvv is not None:
        xi = cp.arange(X.start, X.stop) if isinstance(X, slice) else \
            cp.full(n, X)
        yi = cp.arange(Y.start, Y.stop) if isinstance(Y, slice) else \
            cp.full(n, Y)
        import cupyx
        cupyx.scatter_add(P.dovvv, (slice(None), xi, slice(None), yi), D)
    if P.c is not None:
        cv, mc = _vw(P.c[1], 'fYP', X, Y)          # c_vv
        out, mo = _vw(P.h, 'iXP', X, Y)
        _tc(1., D, 'nif', cv, mc, out, mo)
        cv, mc = _vw(P.c[0], 'iXP', X, Y)          # c_ov
        out, mo = _vw(P.u, 'fYP', X, Y)
        _tc(1., D, 'nif', cv, mc, out, mo)


def _same(ints, s, t1, t2, fock, c, acc, log, nb=None, keep=False):
    """aaa (s = 0) or bbb (s = 1) into ``acc`` (per-spin accumulators)."""
    from electrolites.uccsd_t_gpu import _ovvv_t, _nm
    o, nv = t1.shape
    if o < 3 or nv == 0:
        return 0.
    t0 = time.perf_counter()
    P = _P()
    P.o, P.v = o, nv
    P.t1 = t1
    P.t2 = t2
    P.t2T = cp.ascontiguousarray(t2.transpose(1, 0, 2, 3))
    e = cp.ascontiguousarray(cp.diag(fock))
    P.eo, P.ev = e[:o].copy(), e[o:].copy()
    # _wv's v takes 2 f_ov t2: half of it is the UHF same-spin weight
    P.fov = cp.ascontiguousarray(.5 * fock[:o, o:])
    P.fvo = cp.ascontiguousarray(fock[o:, :o])
    P.ovvv = _ovvv_t(ints, s, s, (0, 1, 2, 3), (o, nv, nv, nv))
    P.ovoo = cp.ascontiguousarray(ints.block(_nm('ovoo', s)))
    P.ovov = cp.ascontiguousarray(ints.block(_nm('ovov', s)))
    P.Bcat = cp.empty((o, o * nv, nv + o))
    P.Bcat[:, :, :nv] = P.t2T.reshape(o, o * nv, nv)
    P.Bcat[:, :, nv:] = P.ovoo.transpose(2, 0, 1, 3).reshape(o, o * nv, o)
    tri = np.array([(i, j, k) for i in range(o) for j in range(i + 1)
                    for k in range(j + 1)], dtype=np.int32).reshape(-1, 3)
    P.TI, P.TJ, P.TK = (cp.asarray(np.ascontiguousarray(tri[:, q]))
                        for q in range(3))
    P.ntrip = len(tri)
    P.edummy = cp.zeros(1)
    P.l1, P.L2 = acc['l1'][s], acc['L2'][s]
    P.goo, P.gvv, P.gvo = acc['goo'][s], acc['gvv'][s], acc['gvo'][s]
    P.dovov, P.dooov = acc['dovov'][s], acc['dooov'][s]
    P.c = None
    naux = 0
    if c is not None:
        P.c = c[s]
        naux = P.c[0].shape[-1]
        P.h, P.u = acc['h'][s], acc['u'][s]
    P.dovvv = acc['dovvv'][s] if keep else None
    per_b = 8 * (5 * o ** 3 * nv + 2 * (o + nv) * o * (o + nv)
                 + 4 * o * nv * nv + 2 * nv * naux)
    room = .7 * _avail()
    if room < per_b:
        raise MemoryError(f'UCCSD(T) Lagrangian: one (a, b) slab needs '
                          f'{per_b / 1e9:.1f} GB, {room / 1e9:.1f} GB free')
    nb = int(max(1, min(nv, room // per_b, nb or nv,
                        1e9 // (8 * o ** 3 * nv))))
    eacc = cp.zeros(1)
    for a in range(nv):
        for b0 in range(0, a + 1, nb):
            b1 = min(a + 1, b0 + nb)
            n = b1 - b0
            W, V = _wv(P, a, b0, b1)
            m = n - 1 if b1 == a + 1 else n          # entries with b < a
            _contract_same(P, a, slice(b0, b1), W, V, n, m, 0,
                           (a, b0, m, eacc))
            if m:
                _contract_same(P, slice(b0, b0 + m), a, W, V, m, None, 1,
                               None)
            W = V = None
    e = float(eacc[0]) / 6
    cp.cuda.Stream.null.synchronize()
    STATS['same%d_s' % s] = time.perf_counter() - t0
    STATS['same%d_nb' % s] = nb
    log.debug('UCCSD(T) Lagrangian same spin %d: %.12f  (%d b per slab, '
              '%.1f s)', s, .25 * e, nb, STATS['same%d_s' % s])
    return e


# ----------------------------------------------------------- mixed spin
class _M:
    pass


def _mixed_slab(M, b, I0, I1, A0, A1, eacc, full_I):
    """One mixed slab (fixed b; I in [I0, I1), A in [A0, A1); every j, k,
    c). ``eacc`` None: only the lone occupied block (second pass)."""
    ox, oy, vx, vy = M.ox, M.oy, M.vx, M.vy
    nI, nA = I1 - I0, A1 - A0
    Is, As = slice(I0, I1), slice(A0, A1)
    tm, t2y = M.tm, M.t2y
    Wp = cp.zeros((nI, oy, oy, nA, vy))
    ob1, ob2 = M.ob1, M.ob2            # (kc|eb) [k,c,e], (jb|ec) [j,e,c]
    # w[I,j,k,A,b,c]
    _tc(2., tm[:, Is, :, As], 'jIeA', ob1, 'kce', Wp, 'IjkAc')
    _tc(2., tm[:, Is, b, :], 'jIE', M.ovVV[:, :, :, As], 'kcEA', Wp,
        'IjkAc')
    _tc(1., t2y[:, :, b, :], 'jke', M.OVvv[Is, As], 'IAec', Wp, 'IjkAc')
    _tc(-2., tm[:, Is, b, As], 'mIA', M.ovoo, 'kcjm', Wp, 'IjkAc')
    _tc(-2., tm[:, :, b, As], 'jMA', M.ovOO[:, :, Is, :], 'kcIM', Wp,
        'IjkAc')
    _tc(-1., t2y[:, :, b, :], 'jmc', M.OVoo[Is, As], 'IAkm', Wp, 'IjkAc')
    # S w = w[I,k,j,A,c,b]
    _tc(2., tm[:, Is, :, As], 'kIeA', ob2, 'jec', Wp, 'IjkAc')
    _tc(2., tm[:, Is, :, :], 'kIcE', M.ovVV[:, b, :, As], 'jEA', Wp,
        'IjkAc')
    _tc(1., t2y, 'kjce', M.OVvv[Is, As, :, b], 'IAe', Wp, 'IjkAc')
    _tc(-2., tm[:, Is, :, As], 'mIcA', M.ovoo[:, b], 'jkm', Wp, 'IjkAc')
    _tc(-2., tm[:, :, :, As], 'kMcA', M.ovOO[:, b, Is, :], 'jIM', Wp,
        'IjkAc')
    _tc(-1., t2y[:, :, :, b], 'kmc', M.OVoo[Is, As], 'IAjm', Wp, 'IjkAc')
    R = cp.empty_like(Wp)
    Z = cp.empty_like(Wp)
    ntot = nI * M.npair * nA * vy
    ef = eacc is not None
    _k('m_fin')(*_grid(ntot),
                (Wp, R, Z, M.ovovy, M.vyx, M.t1x, M.t1y, t2y, tm, M.fx,
                 M.fy, M.exo, M.exv, M.eyo, M.eyv, M.PJ, M.PK,
                 cp.int64(M.npair), cp.int64(ntot), cp.int32(b),
                 cp.int32(I0), cp.int32(nI), cp.int32(A0), cp.int32(nA),
                 cp.int32(ox), cp.int32(oy), cp.int32(vx), cp.int32(vy),
                 cp.int32(ef), eacc if ef else M.edummy))
    Xt = Wp
    if full_I:      # lone occupied block, gOO[I,J] = 1/16 sum X R
        # one cuBLAS GEMM (small output, long contraction: memory-bound;
        # cuTENSOR took 5-10x longer on the split slab)
        M.goox[Is, Is] += (1. / 16) * (Xt.reshape(nI, -1)
                                       @ R.reshape(nI, -1).T)
    if not ef:
        return
    # ---- 1-RDM blocks
    _tc(1. / 16, Xt, 'IjkAc', R, 'IjkBc', M.gvvx[As, As], 'AB')
    _tc(.125, Xt, 'IilAc', R, 'IjlAc', M.gooy, 'ij')
    _tc(.125, Xt, 'IjkAx', R, 'IjkAy', M.gvvy, 'xy')
    Xt = Wp = None
    _tc(.5, tm[:, Is, :, As], 'kIcA', R, 'IjkAc', M.gvoy[b], 'j')
    _tc(.125, t2y[:, :, b, :], 'jkc', R, 'IjkAc', M.gvox[As, Is], 'AI')
    # ---- R terms
    _tc(.5, R, 'IjkAc', M.vyx[:, :, Is, As], 'kcIA', M.l1y[:, b], 'j')
    _tc(.25, R, 'IjkAc', M.ovovy[:, b], 'jkc', M.l1x[Is, As], 'IA')
    _tc(.5, R, 'IjkAc', M.fx[As, Is], 'AI', M.L2y[:, :, b, :], 'jkc')
    _tc(1., R, 'IjkAc', M.fy[b], 'j', M.L2m[:, Is, :, As], 'kIcA')
    _tc(.25, M.t1x[Is, As], 'IA', R, 'IjkAc', M.dovovy[:, b], 'jkc')
    _tc(.25, M.t1y[:, b], 'j', R, 'IjkAc', M.dyx[:, :, Is, As], 'kcIA')
    R = None
    # ---- Z terms
    _tc(1., Z, 'IjkAc', M.OVvv[Is, As], 'IAec', M.L2y[:, :, b, :], 'jke')
    _tc(-1., Z, 'IjkAc', M.OVoo[Is, As], 'IAkm', M.L2y[:, :, b, :], 'jmc')
    _tc(1., Z, 'IjkAc', ob1, 'kce', M.L2m[:, Is, :, As], 'jIeA')
    _tc(1., Z, 'IjkAc', M.ovVV[:, :, :, As], 'kceA', M.L2m[:, Is, b, :],
        'jIe')
    _tc(-1., Z, 'IjkAc', M.ovoo, 'kcjm', M.L2m[:, Is, b, As], 'mIA')
    _tc(-1., Z, 'IjkAc', M.ovOO[:, :, Is, :], 'kcIM', M.L2m[:, :, b, As],
        'jMA')
    _tc(-.25, tm[:, Is, b, As], 'mIA', Z, 'IjkAc', M.dooovy, 'jmkc')
    _tc(-.25, tm[:, :, b, As], 'jmA', Z, 'IjkAc', M.dOOov[Is], 'Imkc')
    _tc(-.125, t2y[:, :, b, :], 'jmc', Z, 'IjkAc', M.dooOV[:, :, Is, As],
        'kmIA')
    # dovvv_y[k,c,e,b] (summed over I): the b buffer
    _tc(.25, tm[:, Is, :, As], 'jIeA', Z, 'IjkAc', M.Dy, 'kce')
    # dovVV-type [k,b,e,A] by S-symmetry, the slab's b as PySCF's c
    _tc(.25, tm[:, Is, :, :], 'jIbe', Z, 'IkjAb', M.DVV[:, :, As], 'keA')
    # dOVvv-type [I,A,e,b] = -1/8 sum t2y[j,k,c,e] Z[I,j,k,A,c]: complete
    D = cp.empty((nI, nA, vy))
    _tc(-.125, t2y, 'jkce', Z, 'IjkAc', D, 'IAe', 0.)
    Z = None
    if M.keep:
        M.dOVvv[Is, As, :, b] += D
    if M.c is not None:
        cx, cy = M.c
        # h_x[I,A,P] += sum_e D[I,A,e] c_y[e,b,P]
        _tc(1., D, 'IAe', cy[1][:, b], 'eP', M.hx[Is, As], 'IAP')
        # u_y[e,b,P] += sum_IA D[I,A,e] c_x[I,A,P]
        _tc(1., D, 'IAe', cx[0][Is, As], 'IAP', M.uy[:, b], 'eP')


def _mixed(ints, x, y, t1, t2, fock, c, acc, log, ni=None, na=None,
           keep=False):
    """Mixed spin with the lone index pair of spin x and the pair of spin
    y (baa: x = 1, y = 0)."""
    from electrolites.uccsd_t_gpu import _ovvv_t, _nm
    t1x, t1y = t1[x], t1[y]
    ox, vx = t1x.shape
    oy, vy = t1y.shape
    if ox == 0 or vx == 0 or oy < 2 or vy == 0:
        return 0.
    t0 = time.perf_counter()
    M = _M()
    M.ox, M.oy, M.vx, M.vy = ox, oy, vx, vy
    M.t1x, M.t1y = t1x, t1y
    M.t2y = t2[2 * y]
    # tm[j, L, b, A]: pair (spin y) first, lone (spin x) second
    M.tm = t2[1] if y == 0 else cp.ascontiguousarray(
        t2[1].transpose(1, 0, 3, 2))
    fx, fy = fock[x], fock[y]
    M.fx = cp.ascontiguousarray(fx[ox:, :ox])
    M.fy = cp.ascontiguousarray(fy[oy:, :oy])
    M.exo = cp.ascontiguousarray(fx.diagonal()[:ox])
    M.exv = cp.ascontiguousarray(fx.diagonal()[ox:])
    M.eyo = cp.ascontiguousarray(fy.diagonal()[:oy])
    M.eyv = cp.ascontiguousarray(fy.diagonal()[oy:])
    M.ovVV = _ovvv_t(ints, y, x, (0, 1, 2, 3), (oy, vy, vx, vx))  # (kc|EA)
    M.OVvv = _ovvv_t(ints, x, y, (0, 1, 2, 3), (ox, vx, vy, vy))  # (IA|ec)
    M.ovoo = cp.ascontiguousarray(ints.block(_nm('ovoo', y)))     # (kc|jm)
    M.ovOO = cp.ascontiguousarray(
        ints.block(_nm('ov', y) + _nm('oo', x)))                  # (kc|IM)
    M.OVoo = cp.ascontiguousarray(
        ints.block(_nm('ov', x) + _nm('oo', y)))                  # (IA|km)
    M.ovovy = cp.ascontiguousarray(ints.block(_nm('ovov', y)))
    M.vyx = cp.ascontiguousarray(
        ints.block(_nm('ov', y) + _nm('ov', x)))                  # (kc|IA)
    pj, pk = np.tril_indices(oy)
    M.PJ = cp.asarray(pj.astype(np.int32))
    M.PK = cp.asarray(pk.astype(np.int32))
    M.npair = len(pj)
    M.edummy = cp.zeros(1)
    M.l1x, M.l1y = acc['l1'][x], acc['l1'][y]
    M.L2y = acc['L2'][y]
    M.L2m = acc['L2ab'] if y == 0 else acc['L2ab'].transpose(1, 0, 3, 2)
    M.goox, M.gooy = acc['goo'][x], acc['goo'][y]
    M.gvvx, M.gvvy = acc['gvv'][x], acc['gvv'][y]
    M.gvox, M.gvoy = acc['gvo'][x], acc['gvo'][y]
    M.dovovy = acc['dovov'][y]
    M.dyx = acc['dovOV'] if y == 0 else acc['dovOV'].transpose(2, 3, 0, 1)
    M.dooovy = acc['dooov'][y]
    # (X oo, Y ov) and (Y oo, X ov)
    M.dOOov = acc['dOOov'] if y == 0 else acc['dooOV']
    M.dooOV = acc['dooOV'] if y == 0 else acc['dOOov']
    M.keep = keep
    if keep:
        M.dOVvv = acc['dOVvv'] if y == 0 else acc['dovVV']
        dVV = acc['dovVV'] if y == 0 else acc['dOVvv']
        dvvv = acc['dovvv'][y]
    M.c = None
    if c is not None:
        M.c = (c[x], c[y])
        M.hx, M.hy = acc['h'][x], acc['h'][y]
        M.ux, M.uy = acc['u'][x], acc['u'][y]
    M.Dy = cp.zeros((oy, vy, vy))
    M.DVV = cp.zeros((oy, vx, vx))
    By = ints.B[y]
    # slab arrays: Wp, R, Z and cuTENSOR's workspace
    per_I = 8 * 4 * oy * oy * vx * vy
    room = .5 * _avail()
    if room < per_I:
        raise MemoryError(f'UCCSD(T) Lagrangian: one mixed slab needs '
                          f'{per_I / 1e9:.1f} GB, {room / 1e9:.1f} GB free')
    nI = int(max(1, min(ox, room // per_I, ni or ox)))
    eacc = cp.zeros(1)
    for b in range(vy):
        # (kc|eb) [k,c,e] and (jb|ec) [j,e,c] for this b
        M.ob1 = (By['ov'].reshape(-1, ints.naux) @ By['vv'][:, b].T
                 ).reshape(oy, vy, vy)
        M.ob2 = (By['ov'][:, b] @ By['vv'].reshape(-1, ints.naux).T
                 ).reshape(oy, vy, vy)
        M.Dy[:] = 0
        M.DVV[:] = 0
        for I0 in range(0, ox, nI):
            I1 = min(ox, I0 + nI)
            _mixed_slab(M, b, I0, I1, 0, vx, eacc, nI == ox)
        if keep:
            dvvv[:, :, :, b] += M.Dy
            dVV[:, b] += M.DVV
        if M.c is not None:
            cx, cy = M.c
            # dovvv_y[k,c,e,b]: h_y[k,c] += D c_y[e,b], u_y[e,b] += D c_y[kc]
            _tc(1., M.Dy, 'kce', cy[1][:, b], 'eP', M.hy, 'kcP')
            _tc(1., M.Dy, 'kce', cy[0], 'kcP', M.uy[:, b], 'eP')
            # dovVV-type [k,b,e,A]: h_y[k,b] += D c_x[e,A], u_x[e,A] += D c_y[k,b]
            _tc(1., M.DVV, 'keA', cx[1], 'eAP', M.hy[:, b], 'kP')
            _tc(1., M.DVV, 'keA', cy[0][:, b], 'kP', M.ux, 'eAP')
    M.ob1 = M.ob2 = None
    npass = 1
    if nI < ox:
        # the lone occupied block: every I, A in blocks
        per_A = 8 * 4 * ox * oy * oy * vy
        nA = int(max(1, min(vx, room // per_A, na or vx)))
        npass = 2
        for b in range(vy):
            M.ob1 = (By['ov'].reshape(-1, ints.naux) @ By['vv'][:, b].T
                     ).reshape(oy, vy, vy)
            M.ob2 = (By['ov'][:, b] @ By['vv'].reshape(-1, ints.naux).T
                     ).reshape(oy, vy, vy)
            for A0 in range(0, vx, nA):
                _mixed_slab(M, b, 0, ox, A0, min(vx, A0 + nA), None, True)
        M.ob1 = M.ob2 = None
    e = float(eacc[0]) * .25
    cp.cuda.Stream.null.synchronize()
    tag = 'mixed%d%d' % (x, y)
    STATS[tag + '_s'] = time.perf_counter() - t0
    STATS[tag + '_nI'] = nI
    STATS[tag + '_passes'] = npass
    log.debug('UCCSD(T) Lagrangian mixed (%d; %d %d): %.12f  (%d I per '
              'slab, %d pass(es), %.1f s)', x, y, y, .25 * e, nI, npass,
              STATS[tag + '_s'])
    return e


# ---------------------------------------------------------------- driver
def lagrangian(eris, t1, t2, c=None, log=None, keep=False, nb=None,
               ni=None, na=None):
    """The (T) Lagrangian pieces of a DF-UCCSD (device arrays over the
    active MOs; ``eris`` the ``DFUCCSD`` eris: fitted integrals and the
    MO Fock matrices, of which only the diagonal enters d3 and f_vo
    enters v, as in PySCF).

    ``c`` = ((c_ov, c_vv) alpha, (c_ov, c_vv) beta), the fitted
    coefficients: the o v^3 increments are contracted with them (``h``,
    ``u``; see ``dfuccsd_grad.gamma_P``). Returns a dict in PySCF's
    conventions (alpha first):

    - ``e_t``, and ``e_parts`` (aaa, bbb, baa, abb, each with its 1/4);
    - ``l1_src`` = (l1a_t eia, l1b_t eIA), ``l2_src`` = (l2aa_t D,
      l2ab_t D, l2bb_t D);
    - ``goo``, ``gvv``, ``gvo`` per spin (doo -= goo, dvv += gvv,
      dvo += gvo of ``uccsd_t_rdm._gamma1_intermediates(for_grad=True)``);
    - ``dovov`` per spin, ``dovOV``, ``dooov`` per spin, ``dooOV``,
      ``dOOov`` (the (T) increments of ``_gamma2_intermediates``);
    - ``h``, ``u`` per spin (with ``c``); ``dovvv`` per spin, ``dovVV``,
      ``dOVvv`` with ``keep`` (tests).

    ``nb``, ``ni``, ``na`` cap the slab blocks (tests)."""
    from pyscf.lib import logger
    if log is None:
        log = logger.Logger(verbose=0)
    t0 = time.perf_counter()
    STATS.clear()
    ints = eris.ints
    t1 = tuple(cp.ascontiguousarray(cp.asarray(x)) for x in t1)
    t2 = tuple(cp.ascontiguousarray(cp.asarray(x)) for x in t2)
    fock = (cp.asarray(eris.focka), cp.asarray(eris.fockb))
    no = [t1[s].shape[0] for s in (0, 1)]
    nv = [t1[s].shape[1] for s in (0, 1)]
    z = cp.zeros
    acc = {'l1': [z((no[s], nv[s])) for s in (0, 1)],
           'L2': [z((no[s], no[s], nv[s], nv[s])) for s in (0, 1)],
           'L2ab': z((no[0], no[1], nv[0], nv[1])),
           'goo': [z((no[s], no[s])) for s in (0, 1)],
           'gvv': [z((nv[s], nv[s])) for s in (0, 1)],
           'gvo': [z((nv[s], no[s])) for s in (0, 1)],
           'dovov': [z((no[s], nv[s], no[s], nv[s])) for s in (0, 1)],
           'dovOV': z((no[0], nv[0], no[1], nv[1])),
           'dooov': [z((no[s], no[s], no[s], nv[s])) for s in (0, 1)],
           'dooOV': z((no[0], no[0], no[1], nv[1])),
           'dOOov': z((no[1], no[1], no[0], nv[0]))}
    cc = None
    if c is not None:
        cc = [(cp.ascontiguousarray(c[s][0]), cp.ascontiguousarray(c[s][1]))
              for s in (0, 1)]
        naux = cc[0][0].shape[-1]
        acc['h'] = [z((no[s], nv[s], naux)) for s in (0, 1)]
        acc['u'] = [z((nv[s], nv[s], naux)) for s in (0, 1)]
    if keep:
        acc['dovvv'] = [z((no[s], nv[s], nv[s], nv[s])) for s in (0, 1)]
        acc['dovVV'] = z((no[0], nv[0], nv[1], nv[1]))
        acc['dOVvv'] = z((no[1], nv[1], nv[0], nv[0]))
    ep = {}
    ep['aaa'] = .25 * _same(ints, 0, t1[0], t2[0], fock[0], cc, acc, log,
                            nb, keep)
    ep['bbb'] = .25 * _same(ints, 1, t1[1], t2[2], fock[1], cc, acc, log,
                            nb, keep)
    ep['baa'] = .25 * _mixed(ints, 1, 0, t1, t2, fock, cc, acc, log, ni, na,
                             keep)
    ep['abb'] = .25 * _mixed(ints, 0, 1, t1, t2, fock, cc, acc, log, ni, na,
                             keep)
    L2 = acc.pop('L2')
    out = {'e_t': sum(ep.values()), 'e_parts': ep,
           'l1_src': tuple(acc.pop('l1')),
           'l2_src': (.5 * (L2[0] + L2[0].transpose(1, 0, 3, 2)),
                      .5 * acc.pop('L2ab'),
                      .5 * (L2[1] + L2[1].transpose(1, 0, 3, 2)))}
    out.update(acc)
    cp.cuda.Stream.null.synchronize()
    STATS['triples_s'] = time.perf_counter() - t0
    log.info('UCCSD(T) Lagrangian: E(T) = %.12f  (%.1f s)', out['e_t'],
             STATS['triples_s'])
    return out
