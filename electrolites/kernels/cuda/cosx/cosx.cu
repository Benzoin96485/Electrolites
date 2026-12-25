/* Seminumerical exchange: contraction of A_ij(g) = (i | 1/|r-g| | j) with
 * F_j(g) on the fly, and the matching nuclear derivatives.
 *
 * One block is one tile of NPT neighbouring grid points times one group of
 * NJ ket shells; one thread is one grid point.  F and G of the ket group stay
 * in shared memory, G of the bra shell in registers, so the global arrays are
 * read and updated once per (bra shell, group) and not once per shell pair.
 * Compiled by NVRTC for one class at a time (LI >= LJ, NDM densities).
 *
 * The integrals use Rys quadrature; the root tables are the package's
 * rys_roots_dat.npz (NOTICE), in the layout described in my1e/rys_tables.cuh.
 */
#ifndef LI
#define LI 1
#define LJ 0
#define NDM 1
#define NJ 8
#define TWO_OPS 0
#endif
#define NPT 64
#define DEGREE1 14
#define INTERVALS 40
#define MAXROOT 10

__device__ constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }
constexpr int NFI = ncart(LI), NFJ = ncart(LJ);
constexpr bool DIAG = LI == LJ;

/* cartesian powers in PySCF order: xx xy xz yy yz zz */
__device__ constexpr int cx(int l, int n) { int x = l; while (n > l - x) { n -= l - x + 1; --x; } return x; }
__device__ constexpr int cz(int l, int n) { int x = l; while (n > l - x) { n -= l - x + 1; --x; } return n; }
__device__ constexpr int cy(int l, int n) { return l - cx(l, n) - cz(l, n); }

template <int L> struct Cart {
    int x[ncart(L)], y[ncart(L)], z[ncart(L)];
    __device__ constexpr Cart() : x(), y(), z() {
        for (int n = 0; n < ncart(L); ++n) { x[n] = cx(L, n); y[n] = cy(L, n); z[n] = cz(L, n); }
    }
};

struct Shell { double x, y, z; };
struct Prim { double p, x, y, z, c, bound, ai, pad; };     /* c includes 2 pi / p */
struct Pair { float v0, q; int p0, np; };
struct Tile { double x, y, z, r; };

/* t^2 and weight of the NR-point Rys quadrature of F_m(x) */
template <int NR> __device__ __forceinline__
void rys(const double *tab, double x, double *t2, double *w)
{
    if (NR == 1) {
        if (x > 40.) {
            const double ix = 1. / x;
            t2[0] = .5 * ix;
            w[0] = .88622692545275801365 * sqrt(ix);
        } else if (x < 1e-6) {
            t2[0] = 1./3 - x * (4./45);
            w[0] = 1. - x * (1./3);
        } else {
            const double ix = 1. / x, s = sqrt(x);
            const double f0 = .88622692545275801365 * erf(s) * s * ix;
            t2[0] = .5 * ix * (f0 - exp(-x)) / f0;
            w[0] = f0;
        }
        return;
    }
    constexpr int off = NR * (NR - 1) / 2;
    constexpr int NS = MAXROOT * (MAXROOT + 1) / 2;
    if (x > 35 + NR * 5) {
        const double ix = 1. / x, s = sqrt(.78539816339744830961 * ix);
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            t2[r] = tab[4 * NS + off + r] * ix;
            w[r] = tab[5 * NS + off + r] * s;
        }
        return;
    }
    if (x < 3e-7) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            t2[r] = tab[off + r] + tab[NS + off + r] * x;
            w[r] = tab[2 * NS + off + r] + tab[3 * NS + off + r] * x;
        }
        return;
    }
    const int it = (int)(x * .4);
    const double u = (x - it * 2.5) * .8 - 1., u2 = 2 * u;
    const double *c = tab + 6 * NS + DEGREE1 * INTERVALS * NR * (NR - 1) + it;
#pragma unroll
    for (int k = 0; k < 2 * NR; ++k) {
        double b1 = 0, b2 = 0;                       /* Clenshaw */
#pragma unroll
        for (int n = DEGREE1 - 1; n > 0; --n) {
            const double b = c[(k * DEGREE1 + n) * INTERVALS] + u2 * b1 - b2;
            b2 = b1; b1 = b;
        }
        const double v = c[k * DEGREE1 * INTERVALS] + u * b1 - b2;
        if (k & 1) w[k >> 1] = v; else t2[k >> 1] = v;
    }
}

/* 1-D tables I[i][j], i <= MI, j <= MJ, from I[0][0] */
template <int MI, int MJ> __device__ __forceinline__
void hrr(double c, double b, double ab, double i0, double t[MI + 1][MJ + 1])
{
    double v[MI + MJ + 1];
    v[0] = i0;
    if (MI + MJ > 0) v[1] = c * i0;
#pragma unroll
    for (int n = 1; n < MI + MJ; ++n) v[n + 1] = c * v[n] + n * b * v[n - 1];
#pragma unroll
    for (int j = 0; j <= MJ; ++j) {
#pragma unroll
        for (int i = 0; i <= MI; ++i) t[i][j] = v[i];
#pragma unroll
        for (int i = 0; i < MI + MJ - j; ++i) v[i] = v[i + 1] + ab * v[i];
    }
}

/* smallest distance from the tile to the segment AB on which all P lie */
__device__ __forceinline__
double gap(const Tile &t, const Shell &a, const Shell &b)
{
    const double dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    const double tx = t.x - a.x, ty = t.y - a.y, tz = t.z - a.z;
    const double d2 = dx * dx + dy * dy + dz * dz;
    double s = d2 > 1e-12 ? (tx * dx + ty * dy + tz * dz) / d2 : 0.;
    s = fmin(1., fmax(0., s));
    const double ux = tx - s * dx, uy = ty - s * dy, uz = tz - s * dz;
    return sqrt(ux * ux + uy * uy + uz * uz) - t.r;
}

struct Args {
    const double *tab;
    const double *coords;           /* [3][npts] */
    const Tile *tiles;
    const Shell *si, *sj;
    const Pair *pairs;              /* [nish][njsh] */
    const Prim *prims;
    const float *fmi, *fmj;         /* [nsh][ntile] screening weights of F */
    const double *fi, *fj;          /* [NDM * nsh * nf][npts] */
    double *gi, *gj;
    double *ei, *ej, *eg;           /* gradients: [nsh][3], [nsh][3], [3][npts] */
    const int *nptr, *nbr;          /* bra shells that overlap a ket group */
    double kfull, klr, omega, tol;
    int nish, njsh, npts, ntile, ldi, ldj;
};

constexpr int NR = (LI + LJ) / 2 + 1;

extern "C" __global__
void cosx_k(const Args a)
{
    constexpr Cart<LI> I;
    constexpr Cart<LJ> J;
    __shared__ double Fj[NDM * NJ * NFJ][NPT], Gj[NDM * NJ * NFJ][NPT];
    const int tid = threadIdx.x, it = blockIdx.x, j0 = blockIdx.y * NJ;
    const int g = it * NPT + tid;
    const int nj = min(NJ, a.njsh - j0);
    const Tile tile = a.tiles[it];
    const double gx = a.coords[g], gy = a.coords[a.npts + g], gz = a.coords[2 * a.npts + g];
    bool anyj = false;

    for (int ii = a.nptr[blockIdx.y]; ii < a.nptr[blockIdx.y + 1]; ++ii) {
        const int ish = a.nbr[ii];
        const Shell A = a.si[ish];
        const float fmi = a.fmi[(size_t)ish * a.ntile + it];
        double Fi[NDM * NFI], Gi[NDM * NFI];
        bool anyi = false;
        for (int j = 0; j < nj; ++j) {
            const int jsh = j0 + j;
            if (DIAG && jsh > ish) break;
            const Pair pr = a.pairs[(size_t)ish * a.njsh + jsh];
            if (pr.np == 0) continue;
            const float fm = fmaxf(fmi, a.fmj[(size_t)jsh * a.ntile + it]);
            if (pr.v0 * fm < (float)a.tol) continue;
            const Shell B = a.sj[jsh];
            if (pr.q * fm < (float)(a.tol * gap(tile, A, B))) continue;
            if (!anyj) {
                anyj = true;
#pragma unroll
                for (int n = 0; n < NDM; ++n)
                    for (int k = 0; k < NJ * NFJ; ++k) {
                        Fj[n * NJ * NFJ + k][tid] = k < nj * NFJ ?
                            a.fj[((size_t)n * a.ldj + j0 * NFJ + k) * a.npts + g] : 0.;
                        Gj[n * NJ * NFJ + k][tid] = 0;
                    }
            }
            if (!anyi) {
                anyi = true;
#pragma unroll
                for (int n = 0; n < NDM; ++n)
#pragma unroll
                    for (int k = 0; k < NFI; ++k) {
                        Fi[n * NFI + k] = a.fi[((size_t)n * a.ldi + ish * NFI + k) * a.npts + g];
                        Gi[n * NFI + k] = 0;
                    }
            }
            const double abx = A.x - B.x, aby = A.y - B.y, abz = A.z - B.z;
            double S[NFI][NFJ];
#pragma unroll
            for (int m = 0; m < NFI; ++m)
#pragma unroll
                for (int n = 0; n < NFJ; ++n) S[m][n] = 0;
            for (int ip = pr.p0; ip < pr.p0 + pr.np; ++ip) {
                const Prim P = a.prims[ip];
                if (P.bound * fm < a.tol * .1) break;        /* sorted */
                const double rx = gx - P.x, ry = gy - P.y, rz = gz - P.z;
                const double x = P.p * (rx * rx + ry * ry + rz * rz);
                const double b0 = .5 / P.p;
                const double pax = P.x - A.x, pay = P.y - A.y, paz = P.z - A.z;
                for (int op = 0; op < 1 + TWO_OPS; ++op) {
                    double t2[NR], w[NR], fac = a.kfull * P.c;
                    if (op == 0 && !(TWO_OPS && a.kfull == 0.)) {
                        rys<NR>(a.tab, x, t2, w);
                    } else if (op == 0) {
                        continue;
                    } else {
                        const double th = a.omega * a.omega / (a.omega * a.omega + P.p);
                        rys<NR>(a.tab, x * th, t2, w);
                        fac = a.klr * P.c * sqrt(th);
#pragma unroll
                        for (int r = 0; r < NR; ++r) t2[r] *= th;
                    }
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const double b = b0 * (1. - t2[r]);
                        double X[LI + 1][LJ + 1], Y[LI + 1][LJ + 1], Z[LI + 1][LJ + 1];
                        hrr<LI, LJ>(pax + t2[r] * rx, b, abx, 1., X);
                        hrr<LI, LJ>(pay + t2[r] * ry, b, aby, 1., Y);
                        hrr<LI, LJ>(paz + t2[r] * rz, b, abz, w[r] * fac, Z);
#pragma unroll
                        for (int m = 0; m < NFI; ++m)
#pragma unroll
                            for (int n = 0; n < NFJ; ++n)
                                S[m][n] += X[I.x[m]][J.x[n]] * Y[I.y[m]][J.y[n]] * Z[I.z[m]][J.z[n]];
                    }
                }
            }
#pragma unroll
            for (int d = 0; d < NDM; ++d) {
#pragma unroll
                for (int n = 0; n < NFJ; ++n) {
                    const int k = (d * NJ + j) * NFJ + n;
                    const double f = Fj[k][tid];
                    double s = 0;
#pragma unroll
                    for (int m = 0; m < NFI; ++m) {
                        Gi[d * NFI + m] += S[m][n] * f;
                        s += S[m][n] * Fi[d * NFI + m];
                    }
                    if (!DIAG || ish != jsh) Gj[k][tid] += s;
                }
            }
        }
        if (anyi) {
#pragma unroll
            for (int k = 0; k < NDM * NFI; ++k)
                atomicAdd(a.gi + ((size_t)(k / NFI) * a.ldi + ish * NFI + k % NFI) * a.npts + g, Gi[k]);
        }
    }
    if (anyj)
        for (int d = 0; d < NDM; ++d)
            for (int k = 0; k < nj * NFJ; ++k)
                atomicAdd(a.gj + ((size_t)d * a.ldj + j0 * NFJ + k) * a.npts + g, Gj[d * NJ * NFJ + k][tid]);
}

/* sum_g sum_ij Fi (d A_ij / dR) Fj, Fi and Fj already carrying sqrt(w):
 * forces on the two shell centres and, by translational invariance, on g */
constexpr int NRG = (LI + LJ + 1) / 2 + 1;

extern "C" __global__
void cosx_grad(const Args a)
{
    constexpr Cart<LI> I;
    constexpr Cart<LJ> J;
    __shared__ double Fj[NDM * NJ * NFJ][NPT], sum[3 * (NJ + 1)][NPT];
    const int tid = threadIdx.x, it = blockIdx.x, j0 = blockIdx.y * NJ;
    const int g = it * NPT + tid;
    const int nj = min(NJ, a.njsh - j0);
    const Tile tile = a.tiles[it];
    const double gx = a.coords[g], gy = a.coords[a.npts + g], gz = a.coords[2 * a.npts + g];
    double eg[3] = {0, 0, 0};
    bool anyj = false;

    for (int ii = a.nptr[blockIdx.y]; ii < a.nptr[blockIdx.y + 1]; ++ii) {
        const int ish = a.nbr[ii];
        const Shell A = a.si[ish];
        const float fmi = a.fmi[(size_t)ish * a.ntile + it];
        double Fi[NDM * NFI], ei[3] = {0, 0, 0};
        bool anyi = false;
        for (int j = 0; j < nj; ++j) {
            const int jsh = j0 + j;
            if (DIAG && jsh > ish) break;
            const Pair pr = a.pairs[(size_t)ish * a.njsh + jsh];
            if (pr.np == 0) continue;
            const float fm = fmi * a.fmj[(size_t)jsh * a.ntile + it];
            if (pr.v0 * fm < (float)a.tol) continue;
            const Shell B = a.sj[jsh];
            if (pr.q * fm < (float)(a.tol * gap(tile, A, B))) continue;
            if (!anyj) {
                anyj = true;
                for (int k = 0; k < 3 * NJ; ++k) sum[k][tid] = 0;
                for (int n = 0; n < NDM; ++n)
                    for (int k = 0; k < NJ * NFJ; ++k)
                        Fj[n * NJ * NFJ + k][tid] = k < nj * NFJ ?
                            a.fj[((size_t)n * a.ldj + j0 * NFJ + k) * a.npts + g] : 0.;
            }
            if (!anyi) {
                anyi = true;
#pragma unroll
                for (int k = 0; k < NDM * NFI; ++k)
                    Fi[k] = a.fi[((size_t)(k / NFI) * a.ldi + ish * NFI + k % NFI) * a.npts + g];
            }
            const double sym = DIAG && ish == jsh ? 1. : 2.;
            const double abx = A.x - B.x, aby = A.y - B.y, abz = A.z - B.z;
            double da[3] = {0, 0, 0}, db[3] = {0, 0, 0};
            for (int ip = pr.p0; ip < pr.p0 + pr.np; ++ip) {
                const Prim P = a.prims[ip];
                const double rx = gx - P.x, ry = gy - P.y, rz = gz - P.z;
                const double x = P.p * (rx * rx + ry * ry + rz * rz);
                const double b0 = .5 / P.p, a2 = 2 * P.ai, b2 = 2 * (P.p - P.ai);
                const double pax = P.x - A.x, pay = P.y - A.y, paz = P.z - A.z;
                for (int op = 0; op < 1 + TWO_OPS; ++op) {
                    double t2[NRG], w[NRG], fac = a.kfull * P.c * sym;
                    if (op == 0 && !(TWO_OPS && a.kfull == 0.)) {
                        rys<NRG>(a.tab, x, t2, w);
                    } else if (op == 0) {
                        continue;
                    } else {
                        const double th = a.omega * a.omega / (a.omega * a.omega + P.p);
                        rys<NRG>(a.tab, x * th, t2, w);
                        fac = a.klr * P.c * sqrt(th) * sym;
#pragma unroll
                        for (int r = 0; r < NRG; ++r) t2[r] *= th;
                    }
                    for (int r = 0; r < NRG; ++r) {
                        const double b = b0 * (1. - t2[r]);
                        double T[3][LI + 2][LJ + 2], U[3][LI + 1][LJ + 1], V[3][LI + 1][LJ + 1];
                        hrr<LI + 1, LJ + 1>(pax + t2[r] * rx, b, abx, 1., T[0]);
                        hrr<LI + 1, LJ + 1>(pay + t2[r] * ry, b, aby, 1., T[1]);
                        hrr<LI + 1, LJ + 1>(paz + t2[r] * rz, b, abz, w[r] * fac, T[2]);
#pragma unroll
                        for (int q = 0; q < 3; ++q)
#pragma unroll
                            for (int m = 0; m <= LI; ++m)
#pragma unroll
                                for (int n = 0; n <= LJ; ++n) {
                                    U[q][m][n] = a2 * T[q][m + 1][n];
                                    if (m) U[q][m][n] -= m * T[q][m > 0 ? m - 1 : 0][n];
                                    V[q][m][n] = b2 * T[q][m][n + 1];
                                    if (n) V[q][m][n] -= n * T[q][m][n > 0 ? n - 1 : 0];
                                }
                        for (int m = 0; m < NFI; ++m)
                            for (int n = 0; n < NFJ; ++n) {
                                double f = 0;
#pragma unroll
                                for (int d = 0; d < NDM; ++d)
                                    f += Fi[d * NFI + m] * Fj[(d * NJ + j) * NFJ + n][tid];
                                const int mx = I.x[m], my = I.y[m], mz = I.z[m];
                                const int nx = J.x[n], ny = J.y[n], nz = J.z[n];
                                const double yz = f * T[1][my][ny] * T[2][mz][nz];
                                const double fx = f * T[0][mx][nx];
                                const double xz = fx * T[2][mz][nz], xy = fx * T[1][my][ny];
                                da[0] += U[0][mx][nx] * yz; db[0] += V[0][mx][nx] * yz;
                                da[1] += U[1][my][ny] * xz; db[1] += V[1][my][ny] * xz;
                                da[2] += U[2][mz][nz] * xy; db[2] += V[2][mz][nz] * xy;
                            }
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                ei[q] += da[q];
                sum[3 * j + q][tid] += db[q];
                eg[q] -= da[q] + db[q];
            }
        }
        if (anyi) {
#pragma unroll
            for (int q = 0; q < 3; ++q) sum[3 * NJ + q][tid] = ei[q];
            __syncthreads();
            if (tid < 3) {
                double s = 0;
                for (int k = 0; k < NPT; ++k) s += sum[3 * NJ + tid][k];
                atomicAdd(a.ei + 3 * ish + tid, s);
            }
            __syncthreads();
        }
    }
    if (anyj) {
        __syncthreads();
        if (tid < 3 * nj) {
            double s = 0;
            for (int k = 0; k < NPT; ++k) s += sum[tid][k];
            atomicAdd(a.ej + 3 * j0 + tid, s);
        }
#pragma unroll
        for (int q = 0; q < 3; ++q) atomicAdd(a.eg + (size_t)q * a.npts + g, eg[q]);
    }
}
