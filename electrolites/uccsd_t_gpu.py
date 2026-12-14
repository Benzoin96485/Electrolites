"""The open-shell (T) correction on the GPU (roadmap M2 item 7,
`docs/M2_DFUCCSD.md`).

The energy is PySCF's UCCSD(T) (``pyscf/cc/uccsd_t_slow.py``; the C kernel
of ``uccsd_t.py`` gives the same numbers), including the f_ov terms of a
non-HF (semicanonical ROHF) reference:

    E(T) = 1/4 (E_aaa + E_bbb + E_baa + E_abb).

**Same spin.** PySCF's sum over all (i, j, k, a, b, c) of
p6(w + v)/D * r6(w) equals the sum of (w + v) A(w)/D, with A the full
antisymmetriser of both index triples. The occupied part of A is applied
when W is built:

    X(ijk)[abc] = sum_pi sign(pi) w(pi(ijk))[abc]
                = 2 sum_cyc t2[p,q,a,e] (rc|eb)
                  - sum_cyc t2[m,r,b,c] ((pa|qm) - (qa|pm)),

with cyc over (p, q, r) = (i, j, k), (j, k, i), (k, i, j). Y is the same
sum over v. Then

    E_aaa = sum_{i>j>k} sum_abc (X + Y)[abc] A_v(X)[abc] / D[abc],

where A_v is the virtual antisymmetriser, applied by the energy kernel.

**Mixed spin.** Take baa, with the lone index pair (L, A) beta and
(j, k, b, c) alpha; abb is the same with the spins exchanged. PySCF's r is
the antisymmetriser of (j, k) and of (b, c) applied to w, so

    E_baa = sum_{L, j>k} sum_{A,b,c} (X + Y)[A,b,c]
            (X[A,b,c] - X[A,c,b]) / D,

with X = w - w(j<->k) and Y = v - v(j<->k).

**Work.** For each (i, j), or (L, j), and a batch of k < j, X is built
by strided-batched GEMMs (``dfccsd_t._gemm``). Terms that share a varying
operand are concatenated along the contraction index, so a GEMM has
K = v + o or 2(v + o) instead of K = o. With t2[m,r] = -t2[r,m] the
particle and hole terms of one occupied index use one right operand:

    Bcat[k] = [(kc|eb) as [e][(b c)] ; t2[k] as [m][(b c)]],

of shape (v + o) x v^2. The same spin then needs two GEMMs per k batch,
the mixed spin six. The mixed terms land in two layouts, [k][A][b][c] and
[k][b][A][c]; the kernel reads both. The o v^3 integral blocks ((kc|eb),
(kc|EA), (LA|ec)) come from the fitted B in occupied slices and stay on
the device for the spin case that needs them: Bcat, U and W, about
3 o v^3 doubles at the peak.
"""
import time

import numpy as np
import cupy as cp

from pyscf.lib import logger

from electrolites.dfccsd_t import _gemm

STATS = {}

_NT = 256
_SRC = r'''
__device__ void _red(double acc, double* out)
{
    __shared__ double sh[256];
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}

// same spin: E += (X + Y)[abc] A_v(X)[abc] / D for the triples (i, j, k),
// k = k0 + kk; X[kk][a][b][c]
extern "C" __global__
void t_same(const double* __restrict__ X, const double* __restrict__ ovov,
            const double* __restrict__ t1, const double* __restrict__ t2,
            const double* __restrict__ fvo, const double* __restrict__ eo,
            const double* __restrict__ ev, int i, int j, int k0, int nk,
            int no, int nv, double* out)
{
    const long nv3 = (long)nv * nv * nv;
    const long n = (long)nk * nv3;
    double acc = 0.;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (long)gridDim.x * blockDim.x) {
        int c = idx % nv; long t = idx / nv; int b = t % nv; t /= nv;
        int a = t % nv; int kk = t / nv; int k = k0 + kk;
        const double* Xk = X + (long)kk * nv3;
#define XX(p, q, r) Xk[((long)(p) * nv + (q)) * nv + (r)]
#define OV(p, x, q, y) ovov[(((long)(p) * nv + (x)) * no + (q)) * nv + (y)]
#define T2(p, q, x, y) t2[(((long)(p) * no + (q)) * nv + (x)) * nv + (y)]
        double x = XX(a, b, c);
        double ax = x - XX(a, c, b) - XX(b, a, c) + XX(b, c, a)
                  + XX(c, a, b) - XX(c, b, a);
        double y = t1[i * nv + a] * (OV(j, b, k, c) - OV(k, b, j, c))
                 + fvo[a * no + i] * T2(j, k, b, c)
                 + t1[j * nv + a] * (OV(k, b, i, c) - OV(i, b, k, c))
                 + fvo[a * no + j] * T2(k, i, b, c)
                 + t1[k * nv + a] * (OV(i, b, j, c) - OV(j, b, i, c))
                 + fvo[a * no + k] * T2(i, j, b, c);
        double D = eo[i] + eo[j] + eo[k] - ev[a] - ev[b] - ev[c];
        acc += (x + y) * ax / D;
#undef XX
#undef OV
#undef T2
    }
    _red(acc, out);
}

// mixed spin, lone (L, A) of spin x, pair (j, k, b, c) of spin y:
// E += (X + Y)(X - X[A,c,b]) / D, X = Xa[kk][A][b][c] + Xb[kk][b][A][c]
extern "C" __global__
void t_mixed(const double* __restrict__ Xa, const double* __restrict__ Xb,
             const double* __restrict__ ovov, const double* __restrict__ vxy,
             const double* __restrict__ t1x, const double* __restrict__ t1y,
             const double* __restrict__ t2y, const double* __restrict__ tm,
             const double* __restrict__ fx, const double* __restrict__ fy,
             const double* __restrict__ exo, const double* __restrict__ exv,
             const double* __restrict__ eyo, const double* __restrict__ eyv,
             int L, int j, int k0, int nk, int ox, int oy, int vx, int vy,
             double* out)
{
    const long sa = (long)vx * vy * vy;
    const long n = (long)nk * sa;
    double acc = 0.;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (long)gridDim.x * blockDim.x) {
        int c = idx % vy; long t = idx / vy; int b = t % vy; t /= vy;
        int A = t % vx; int kk = t / vx; int k = k0 + kk;
        const double* xa = Xa + (long)kk * sa;
        const double* xb = Xb + (long)kk * sa;
#define XA(p, q, r) xa[((long)(p) * vy + (q)) * vy + (r)]
#define XB(q, p, r) xb[((long)(q) * vx + (p)) * vy + (r)]
#define OV(p, x, q, y) ovov[(((long)(p) * vy + (x)) * oy + (q)) * vy + (y)]
#define VXY(p, x, q, y) vxy[(((long)(p) * vx + (x)) * oy + (q)) * vy + (y)]
#define T2(p, q, x, y) t2y[(((long)(p) * oy + (q)) * vy + (x)) * vy + (y)]
#define TM(p, l, q, m) tm[(((long)(p) * ox + (l)) * vy + (q)) * vx + (m)]
        double x = XA(A, b, c) + XB(b, A, c);
        double xs = XA(A, c, b) + XB(c, A, b);
        double y = t1x[L * vx + A] * (OV(j, b, k, c) - OV(k, b, j, c))
                 + 2. * VXY(L, A, k, c) * t1y[j * vy + b]
                 - 2. * VXY(L, A, j, c) * t1y[k * vy + b]
                 + T2(j, k, b, c) * fx[A * ox + L]
                 + 2. * TM(k, L, c, A) * fy[b * oy + j]
                 - 2. * TM(j, L, c, A) * fy[b * oy + k];
        double D = exo[L] + eyo[j] + eyo[k] - exv[A] - eyv[b] - eyv[c];
        acc += (x + y) * (x - xs) / D;
#undef XA
#undef XB
#undef OV
#undef VXY
#undef T2
#undef TM
    }
    _red(acc, out);
}
'''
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


def _nm(xy, s):
    return xy.upper() if s else xy


def _ovvv_t(ints, s1, s2, perm, shape, out=None):
    """ints.ovvv(s1, s2) = (m e|a f) [m, e, a, f], permuted by ``perm``
    (axis 0 kept), built in occupied slices (into ``out`` if given)."""
    no = ints.nocc[s1]
    if out is None:
        out = cp.empty(shape)
    if no == 0:
        return out
    per = 8 * 2 * int(np.prod(shape[1:]))
    blk = int(max(1, min(no, min(2e9, .1 * _avail()) / max(per, 1))))
    for p0 in range(0, no, blk):
        p1 = min(no, p0 + blk)
        out[p0:p1] = ints.ovvv(s1, s2, p0, p1).transpose(perm)
    return out


def _bcat(ints, s, t2):
    """Bcat[k] = [(kc|eb) as [e][(b c)] ; t2[k] as [m][(b c)]], the
    K-concatenated right operand of the terms whose varying occupied index
    is k: (o, v + o, v^2)."""
    o, v = t2.shape[1], t2.shape[2]
    Bc = cp.empty((o, v + o, v, v))
    _ovvv_t(ints, s, s, (0, 2, 3, 1), (o, v, v, v), out=Bc[:, :v])
    Bc[:, v:] = t2
    return Bc


def _kbatch(j, per):
    """k batches over [0, j), each holding at most ~2 GB of X."""
    nk = int(max(1, min(2e9, .1 * _avail()) // per))
    return [(k0, min(j, k0 + nk)) for k0 in range(0, j, nk)]


def _same(ints, s, t1, t2, fock, Bc, out, log):
    """sum over i > j > k of the same-spin energy, accumulated in out.

    With t2[m,r] = -t2[r,m], X is two GEMMs over K-concatenated operands:
      X  = [2 t2[i,j] | G1] Bcat[k]                     (B strided over k)
         + [2 t2[j,k] | G2_k | 2 t2[k,i] | G3_k] [Bcat[i] ; Bcat[j]],
    G1 = (ia|jm) - (ja|im), G2_k = (ja|km) - (ka|jm),
    G3_k = (ka|im) - (ia|km)."""
    o, v = t1.shape
    if o < 3 or v == 0:
        return
    nmo = o + v
    kc = v + o
    ovoo = ints.block(_nm('ovoo', s))
    ovov = ints.block(_nm('ovov', s))
    fvo = cp.ascontiguousarray(fock[o:nmo, :o])
    eo = cp.ascontiguousarray(fock.diagonal()[:o])
    ev = cp.ascontiguousarray(fock.diagonal()[o:])
    v2, v3 = v * v, v * v * v
    sb = kc * v2
    kern = _k('t_same')
    X = None
    A1 = cp.empty((v, kc))
    for i in range(o):
        for j in range(1, i):
            A1[:, :v] = 2 * t2[i, j]
            A1[:, v:] = ovoo[i, :, j, :] - ovoo[j, :, i, :]
            BB = cp.concatenate([Bc[i], Bc[j]])         # (2 kc, v, v)
            for k0, k1 in _kbatch(j, 8 * v3):
                nk = k1 - k0
                ks = slice(k0, k1)
                if X is None or X.size < nk * v3:
                    X = cp.empty(nk * v3)
                A2 = cp.empty((nk, v, 2 * kc))
                A2[:, :, :v] = 2 * t2[j, ks]
                A2[:, :, v:kc] = (ovoo[j, :, ks, :].transpose(1, 0, 2)
                                  - ovoo[ks, :, j, :])
                A2[:, :, kc:kc + v] = 2 * t2[ks, i]
                A2[:, :, kc + v:] = (ovoo[ks, :, i, :]
                                     - ovoo[i, :, ks, :].transpose(1, 0, 2))
                _gemm(False, False, v, v2, kc, A1, 0, kc, Bc, k0 * sb, v2,
                      X, 0, v2, 1., 0., nk, 0, sb, v3)
                _gemm(False, False, v, v2, 2 * kc, A2, 0, 2 * kc, BB, 0, v2,
                      X, 0, v2, 1., 1., nk, v * 2 * kc, 0, v3)
                A2 = None
                kern(*_grid(nk * v3), (X, ovov, t1, t2, fvo, eo, ev,
                                       np.int32(i), np.int32(j),
                                       np.int32(k0), np.int32(nk),
                                       np.int32(o), np.int32(v), out))
            BB = None
    log.debug1('UCCSD(T) same spin %d done', s)


def _mixed(ints, x, y, t1x, t1y, t2y, tm, fx, fy, Bc, out, log):
    """sum over L (spin x) and j > k (spin y) of the mixed-spin energy.

    Xa [k][A][(b c)], with Bcat_y as in ``_same``:
      [2 T[j,L]^T | Q[:,j]] Bcat[k] - [2 T[k,L]^T | Q[:,k]] Bcat[j],
    Q = (LA|km). Xb [k][b][(A c)]:
      2 T[j,L] U[k] + [-2 T[k,L] | 2 t2y[j,k]] [U[j] ; W[L]]
      - 2 [T[m,L] ; T[j,M]]^T [G_j[k] ; H[k]] + 2 T[k,M]^T H[j],
    U = (kc|EA), W = (LA|ec), G_j[k] = (kc|jm) - (jc|km), H = (kc|LM)."""
    ox, vx = t1x.shape
    oy, vy = t1y.shape
    if ox == 0 or vx == 0 or oy < 2 or vy == 0:
        return
    U = _ovvv_t(ints, y, x, (0, 2, 3, 1), (oy, vx, vx, vy))   # (kc|EA)
    W = _ovvv_t(ints, x, y, (0, 2, 1, 3), (ox, vy, vx, vy))   # (LA|ec)
    ovoo = ints.block(_nm('ovoo', y))                         # (kc|jm)
    ovov = ints.block(_nm('ovov', y))                         # (jb|kc)
    vxy = ints.block(_nm('ov', x) + _nm('ov', y))             # (LA|kc)
    q_all = ints.block(_nm('ov', x) + _nm('oo', y))           # (LA|km)
    h_all = ints.block(_nm('ov', y) + _nm('oo', x))           # (kc|LM)
    nx, ny = ox + vx, oy + vy
    fxv = cp.ascontiguousarray(fx[ox:nx, :ox])
    fyv = cp.ascontiguousarray(fy[oy:ny, :oy])
    exo = cp.ascontiguousarray(fx.diagonal()[:ox])
    exv = cp.ascontiguousarray(fx.diagonal()[ox:])
    eyo = cp.ascontiguousarray(fy.diagonal()[:oy])
    eyv = cp.ascontiguousarray(fy.diagonal()[oy:])
    vy2 = vy * vy
    kc = vy + oy
    sb = kc * vy2
    sa = vx * vy2                       # one k of Xa (= one k of Xb)
    vxy_ = vx * vy
    tms = ox * vy * vx                  # stride of tm over its first index
    ko = oy + ox
    kern = _k('t_mixed')
    Xa = Xb = None
    Aa1 = cp.empty((vx, kc))
    BB = cp.empty((vx + vy, vx, vy))
    Ac = cp.empty((ko, vy, vx))
    for L in range(ox):
        Q = cp.ascontiguousarray(q_all[L])                      # [A, k, m]
        H = cp.ascontiguousarray(h_all[:, :, L, :].transpose(0, 2, 1))
        BB[vx:] = W[L]
        Ac[:oy] = tm[:, L]
        for j in range(1, oy):
            Aa1[:, :vy] = 2 * tm[j, L].T
            Aa1[:, vy:] = Q[:, j]
            BB[:vx] = U[j]
            Ac[oy:] = tm[j]
            G = (ovoo[:, :, j, :].transpose(0, 2, 1)
                 - ovoo[j].transpose(1, 2, 0))                  # [k, m, c]
            for k0, k1 in _kbatch(j, 16 * sa):
                nk = k1 - k0
                ks = slice(k0, k1)
                if Xa is None or Xa.size < nk * sa:
                    Xa = cp.empty(nk * sa)
                    Xb = cp.empty(nk * sa)
                Aa2 = cp.empty((nk, vx, kc))
                Aa2[:, :, :vy] = -2 * tm[ks, L].transpose(0, 2, 1)
                Aa2[:, :, vy:] = -Q[:, ks].transpose(1, 0, 2)
                Ab2 = cp.empty((nk, vy, vx + vy))
                Ab2[:, :, :vx] = -2 * tm[ks, L]
                Ab2[:, :, vx:] = 2 * t2y[j, ks]
                Bb3 = cp.empty((nk, ko, vy))
                Bb3[:, :oy] = G[ks]
                Bb3[:, oy:] = H[ks]
                # Xa
                _gemm(False, False, vx, vy2, kc, Aa1, 0, kc, Bc, k0 * sb,
                      vy2, Xa, 0, vy2, 1., 0., nk, 0, sb, sa)
                _gemm(False, False, vx, vy2, kc, Aa2, 0, kc, Bc, j * sb,
                      vy2, Xa, 0, vy2, 1., 1., nk, vx * kc, 0, sa)
                # Xb
                _gemm(False, False, vy, vxy_, vx, tm, (j * ox + L) * vxy_,
                      vx, U, k0 * vx * vxy_, vxy_, Xb, 0, vxy_, 2., 0., nk,
                      0, vx * vxy_, sa)
                _gemm(False, False, vy, vxy_, vx + vy, Ab2, 0, vx + vy, BB,
                      0, vxy_, Xb, 0, vxy_, 1., 1., nk, vy * (vx + vy), 0,
                      sa)
                _gemm(True, False, vxy_, vy, ko, Ac, 0, vxy_, Bb3, 0, vy,
                      Xb, 0, vy, -2., 1., nk, 0, ko * vy, sa)
                _gemm(True, False, vxy_, vy, ox, tm, k0 * tms, vxy_, H,
                      j * ox * vy, vy, Xb, 0, vy, 2., 1., nk, tms, 0, sa)
                Aa2 = Ab2 = Bb3 = None
                kern(*_grid(nk * sa), (Xa, Xb, ovov, vxy, t1x, t1y, t2y, tm,
                                       fxv, fyv, exo, exv, eyo, eyv,
                                       np.int32(L), np.int32(j),
                                       np.int32(k0), np.int32(nk),
                                       np.int32(ox), np.int32(oy),
                                       np.int32(vx), np.int32(vy), out))
            G = None
    log.debug1('UCCSD(T) mixed spin (%d; %d %d) done', x, y, y)


def kernel(mycc, eris, t1=None, t2=None, verbose=None):
    """E(T) of a ``DFUCCSD`` on its device eris; amplitudes on the host or
    the device."""
    log = logger.new_logger(mycc, verbose)
    t0 = time.perf_counter()
    if t1 is None:
        t1 = mycc.t1
    if t2 is None:
        t2 = mycc.t2
    ints = eris.ints
    t1a, t1b = (cp.ascontiguousarray(cp.asarray(x)) for x in t1)
    t2aa, t2ab, t2bb = (cp.ascontiguousarray(cp.asarray(x)) for x in t2)
    oa, va = t1a.shape
    ob, vb = t1b.shape
    fa, fb = eris.focka, eris.fockb
    out = cp.zeros(1)
    e_parts = {}
    # alpha pair blocks: aaa, then baa (lone beta)
    for s in (0, 1):
        o, v = (oa, va) if s == 0 else (ob, vb)
        t1s, t2s, fs = (t1a, t2aa, fa) if s == 0 else (t1b, t2bb, fb)
        Bc = _bcat(ints, s, t2s)                     # [(kc|eb) ; t2[k]]
        out[:] = 0
        _same(ints, s, t1s, t2s, fs, Bc, out, log)
        e_parts['aaa' if s == 0 else 'bbb'] = float(out[0])
        out[:] = 0
        if s == 0:      # baa: lone beta, pair alpha, tm = t2ab [j, L, b, A]
            _mixed(ints, 1, 0, t1b, t1a, t2aa, t2ab, fb, fa, Bc, out, log)
            e_parts['baa'] = float(out[0])
        else:           # abb: lone alpha, pair beta, tm = t2ab^T [J, l, B, a]
            tm = cp.ascontiguousarray(t2ab.transpose(1, 0, 3, 2))
            _mixed(ints, 0, 1, t1a, t1b, t2bb, tm, fa, fb, Bc, out, log)
            e_parts['abb'] = float(out[0])
            tm = None
        Bc = None
    et = .25 * sum(e_parts.values())
    cp.cuda.Stream.null.synchronize()
    STATS.clear()
    STATS.update({k: .25 * val for k, val in e_parts.items()})
    STATS['t_s'] = time.perf_counter() - t0
    log.note('UCCSD(T) correction = %.15g  (%.2f s)', et, STATS['t_s'])
    return et
