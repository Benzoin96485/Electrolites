/*
 * The Becke weights' second derivative contracted with eps over the grid,
 * with the O(natm) sum over cells B of every (G, H) block done as one GEMM
 * (catalogue B9b; electrolites/fastgridresp.py).  Compiled after
 * d2w_fused.cu (the switch functions, double3/double9) and
 * d2w_fused_wrappers.cu (d2w_accumulate, D2W_ARGS).
 *
 * For a point r of atom A with cell functions P_B and Z = sum_B P_B, the
 * weight w = qw P_A / Z; with v_BG = d ln s(mu_BG) / dG (zero for B = G)
 * and T_G = sum_B dP_B/dG, GPU4PySCF's off-diagonal block (G != H, neither
 * A) is
 *
 *   d2w/dGdH = qw [ P_A/Z v_AG v_AH^T - (T_G (P_A v_AH)^T + P_A v_AG T_H^T)/Z^2
 *                   - P_A/Z^2 (S_GH + d2P_G/dGdH + d2P_H/dGdH)
 *                   + 2 P_A/Z^3 T_G T_H^T ],
 *   S_GH = sum_B P_B v_BG v_BH^T.
 *
 * The stock kernel recomputes T_G, T_H and S_GH in an O(natm) loop for every
 * (point, G, H): O(natm^3) per point.  Here
 *
 *   d2w_pre   (point, G): the O(natm) loop once -- T_G, d ln P_G/dG, v_AG to
 *             global memory, the column W[(B, r), G] = sqrt(P_B) v_BG of the
 *             GEMM operand, and GPU4PySCF's diagonal block (G = H) with its
 *             own S_GG part taken out (the GEMM supplies it);
 *   d2w_pair  (point, G, H): the remaining O(1) terms of the block above;
 *   GEMM      sum_r c_r W_r^T W_r, c_r = -eps qw P_A / Z^2, with the column
 *             of A replaced by minus the sum of the others -- the
 *             translation-invariance fill N^T X N, N = I - 1 e_A^T, that
 *             d2w_accumulate does for the kernel blocks.
 *
 * The same terms in another order.  The GEMM runs over the columns (B, r)
 * whose term c_r W W^T has norm above a threshold (fastgridresp.D2W_COLUMN_TOL,
 * 1e-24): P_B decays fast away from cell B, so on taxol 8 % of the columns
 * remain and the dropped terms sum to < 1e-20 of the total.
 */

template <bool RA, GridPartitionScheme S>
__device__ __forceinline__ void d2w_pre_body(
        double* P, double* U, double* V, const double* eps,
        double* __restrict__ Wt, double* __restrict__ Tt,
        double* __restrict__ Ut, double* __restrict__ VAt, D2W_ARGS)
{
    const int i_grid = blockIdx.x * blockDim.x + threadIdx.x;
    const int G = blockIdx.y * blockDim.y + threadIdx.y;
    const bool live = i_grid < ngrids && G < natm;
    const int A = i_grid < ngrids ? atm_idx[i_grid] : -1;
    const size_t ncol = (size_t)natm * ngrids;
    double9 d = { 0,0,0, 0,0,0, 0,0,0 };
    bool ok = false;
    if (live && (A < 0 || A == G)) {
        for (int B = 0; B < natm; B++) {
            const size_t j = (size_t)B * ngrids + i_grid;
            Wt[(size_t)(3 * G + 0) * ncol + j] = 0.;
            Wt[(size_t)(3 * G + 1) * ncol + j] = 0.;
            Wt[(size_t)(3 * G + 2) * ncol + j] = 0.;
        }
        for (int c = 0; c < 3; c++) {
            Tt[(size_t)(3 * G + c) * ngrids + i_grid] = 0.;
            Ut[(size_t)(3 * G + c) * ngrids + i_grid] = 0.;
            VAt[(size_t)(3 * G + c) * ngrids + i_grid] = 0.;
        }
    } else if (live) {
        ok = true;
        const double3 grid_r = { grid_coords[i_grid + 0 * ngrids], grid_coords[i_grid + 1 * ngrids], grid_coords[i_grid + 2 * ngrids] };
        const double3 atom_G = { atm_coords[G + 0 * natm], atm_coords[G + 1 * natm], atm_coords[G + 2 * natm] };
        const double3 Gr = atom_G - grid_r;
        const double norm_Gr = Ar_distance[G * ngrids + i_grid];
        const double norm_Gr_1 = inv(norm_Gr);
        double3 sum_dPB_dG = { 0.0, 0.0, 0.0 };
        const double P_G = PB[G * ngrids + i_grid];
        double3 dPG_dG = { 0.0, 0.0, 0.0 };
        double9 sum_d2PB_dG2 = { 0,0,0, 0,0,0, 0,0,0 };
        double9 d2PG_dG2 = { 0,0,0, 0,0,0, 0,0,0 };
        double9 s_GG = { 0,0,0, 0,0,0, 0,0,0 };

        for (int B = 0; B < natm; B++) {
            const double3 atom_B = { atm_coords[B + 0 * natm], atm_coords[B + 1 * natm], atm_coords[B + 2 * natm] };
            const double norm_Br = Ar_distance[B * ngrids + i_grid];
            const double P_B = PB[B * ngrids + i_grid];

            const double3 BG = atom_B - atom_G;
            const double norm_BG_1 = inv_atom_distance[B * natm + G];
            const double mu_BG = (norm_Br - norm_Gr) * norm_BG_1;
            const double3 dmuBG_dG = norm_BG_1 * (-norm_Gr_1 * Gr + (mu_BG * norm_BG_1) * BG);
            double a_BG = 0.0; if constexpr (RA) a_BG = a_factor[B * natm + G];
            const double q_BG = switch_function_dsdmu_over_s<S>(mu_BG, a_BG);
            const double3 dsBG_dG = q_BG * dmuBG_dG;
            sum_dPB_dG += P_B * dsBG_dG;

            double a_GB = 0.0; if constexpr (RA) a_GB = a_factor[G * natm + B];
            const double3 dmuGB_dG = -dmuBG_dG;
            const double q_GB = switch_function_dsdmu_over_s<S>(-mu_BG, a_GB);
            const double3 dsGB_dG = q_GB * dmuGB_dG;
            dPG_dG += dsGB_dG;

            const double9 d2mu_BGdG2 = (-norm_BG_1 * norm_BG_1 * norm_BG_1 * norm_Gr_1) * (outer(BG, Gr) + outer(Gr, BG))
                                     + (norm_BG_1 * norm_Gr_1 * norm_Gr_1 * norm_Gr_1) * outer(Gr, Gr)
                                     + (3 * mu_BG * norm_BG_1 * norm_BG_1 * norm_BG_1 * norm_BG_1) * outer(BG, BG)
                                     + (-norm_BG_1 * norm_Gr_1 - mu_BG * norm_BG_1 * norm_BG_1) * identity_3;
            sum_d2PB_dG2 += P_B * (q_BG * d2mu_BGdG2
                                   + switch_function_d2sdmu2_over_s<S>(mu_BG, a_BG) * outer(dmuBG_dG, dmuBG_dG));
            d2PG_dG2 += (q_GB * (-d2mu_BGdG2)
                         + switch_function_d2sdmu2_over_s<S>(-mu_BG, a_GB) * outer(dmuGB_dG, dmuGB_dG));
            d2PG_dG2 -= outer(dsGB_dG, dsGB_dG);

            s_GG += P_B * outer(dsBG_dG, dsBG_dG);
            const double sq = sqrt(fmax(P_B, 0.0));
            const size_t j = (size_t)B * ngrids + i_grid;
            Wt[(size_t)(3 * G + 0) * ncol + j] = sq * dsBG_dG.x;
            Wt[(size_t)(3 * G + 1) * ncol + j] = sq * dsBG_dG.y;
            Wt[(size_t)(3 * G + 2) * ncol + j] = sq * dsBG_dG.z;
        }

        sum_dPB_dG += P_G * dPG_dG;
        d2PG_dG2 += outer(dPG_dG, dPG_dG);
        sum_d2PB_dG2 += P_G * d2PG_dG2;

        const double3 atom_A = { atm_coords[A + 0 * natm], atm_coords[A + 1 * natm], atm_coords[A + 2 * natm] };
        const double norm_Ar = Ar_distance[A * ngrids + i_grid];
        const double P_A = PB[A * ngrids + i_grid];
        const double3 AG = atom_A - atom_G;
        const double norm_AG_1 = inv_atom_distance[A * natm + G];
        const double mu_AG = (norm_Ar - norm_Gr) * norm_AG_1;
        const double3 dmuAG_dG = norm_AG_1 * (-norm_Gr_1 * Gr + mu_AG * norm_AG_1 * AG);
        double a_AG = 0.0; if constexpr (RA) a_AG = a_factor[A * natm + G];
        const double q_AG = switch_function_dsdmu_over_s<S>(mu_AG, a_AG);
        const double3 dsAG_dG = q_AG * dmuAG_dG;
        const double3 dPA_dG = P_A * dsAG_dG;
        const double9 d2muAGdG2 = (-norm_AG_1 * norm_AG_1 * norm_AG_1 * norm_Gr_1) * (outer(AG, Gr) + outer(Gr, AG))
                                + (norm_AG_1 * norm_Gr_1 * norm_Gr_1 * norm_Gr_1) * outer(Gr, Gr)
                                + (3 * mu_AG * norm_AG_1 * norm_AG_1 * norm_AG_1 * norm_AG_1) * outer(AG, AG)
                                + (-norm_AG_1 * norm_Gr_1 - mu_AG * norm_AG_1 * norm_AG_1) * identity_3;
        const double9 d2PA_dG2 = P_A * (q_AG * d2muAGdG2
                                        + switch_function_d2sdmu2_over_s<S>(mu_AG, a_AG) * outer(dmuAG_dG, dmuAG_dG));

        const double z1 = invsumPB[i_grid];
        d += z1 * d2PA_dG2;
        d -= (z1 * z1) * outer(sum_dPB_dG, dPA_dG);
        d -= (z1 * z1) * outer(dPA_dG, sum_dPB_dG);
        d -= (P_A * z1 * z1) * (sum_d2PB_dG2 - s_GG);     // S_GG: the GEMM's
        d += (2 * P_A * z1 * z1 * z1) * outer(sum_dPB_dG, sum_dPB_dG);
        d = grid_quadrature_weights[i_grid] * d;

        Tt[(size_t)(3 * G + 0) * ngrids + i_grid] = sum_dPB_dG.x;
        Tt[(size_t)(3 * G + 1) * ngrids + i_grid] = sum_dPB_dG.y;
        Tt[(size_t)(3 * G + 2) * ngrids + i_grid] = sum_dPB_dG.z;
        Ut[(size_t)(3 * G + 0) * ngrids + i_grid] = dPG_dG.x;
        Ut[(size_t)(3 * G + 1) * ngrids + i_grid] = dPG_dG.y;
        Ut[(size_t)(3 * G + 2) * ngrids + i_grid] = dPG_dG.z;
        VAt[(size_t)(3 * G + 0) * ngrids + i_grid] = dsAG_dG.x;
        VAt[(size_t)(3 * G + 1) * ngrids + i_grid] = dsAG_dG.y;
        VAt[(size_t)(3 * G + 2) * ngrids + i_grid] = dsAG_dG.z;
    }
    const double e = ok ? eps[i_grid] : 0.;
    d2w_accumulate<32>(P, U, V, d, e, G, G, A, G < natm, natm);
}

__device__ __forceinline__ double3 load3(const double* __restrict__ a, const int G,
                                         const int i_grid, const int ngrids)
{
    return { a[(size_t)(3 * G + 0) * ngrids + i_grid], a[(size_t)(3 * G + 1) * ngrids + i_grid],
             a[(size_t)(3 * G + 2) * ngrids + i_grid] };
}

// The O(1) block of one (point, G, H), G != H, neither the point's atom A;
// without S_GH (the GEMM's).
template <bool RA, GridPartitionScheme S>
__device__ __forceinline__ double9 d2w_pair_point(
        const int i_grid, const int G, const int H, const int A,
        const double* __restrict__ Tt, const double* __restrict__ Ut,
        const double* __restrict__ VAt, D2W_ARGS)
{
    const double3 grid_r = { grid_coords[i_grid + 0 * ngrids], grid_coords[i_grid + 1 * ngrids], grid_coords[i_grid + 2 * ngrids] };
    const double3 atom_G = { atm_coords[G + 0 * natm], atm_coords[G + 1 * natm], atm_coords[G + 2 * natm] };
    const double3 Gr = atom_G - grid_r;
    const double norm_Gr = Ar_distance[G * ngrids + i_grid];
    const double norm_Gr_1 = inv(norm_Gr);
    const double P_G = PB[G * ngrids + i_grid];
    const double3 atom_H = { atm_coords[H + 0 * natm], atm_coords[H + 1 * natm], atm_coords[H + 2 * natm] };
    const double3 Hr = atom_H - grid_r;
    const double norm_Hr = Ar_distance[H * ngrids + i_grid];
    const double norm_Hr_1 = inv(norm_Hr);
    const double P_H = PB[H * ngrids + i_grid];

    const double3 sum_dPB_dG = load3(Tt, G, i_grid, ngrids);
    const double3 sum_dPB_dH = load3(Tt, H, i_grid, ngrids);
    const double3 dPG_dG = load3(Ut, G, i_grid, ngrids);
    const double3 dPH_dH = load3(Ut, H, i_grid, ngrids);
    const double3 dsAG_dG = load3(VAt, G, i_grid, ngrids);
    const double3 dsAH_dH = load3(VAt, H, i_grid, ngrids);

    const double3 GH = atom_G - atom_H;
    const double norm_GH_1 = inv_atom_distance[G * natm + H];
    const double mu_GH = (norm_Gr - norm_Hr) * norm_GH_1;
    const double3 dmuGH_dG = norm_GH_1 * ( norm_Gr_1 * Gr - mu_GH * norm_GH_1 * GH);
    const double3 dmuGH_dH = norm_GH_1 * (-norm_Hr_1 * Hr + mu_GH * norm_GH_1 * GH);
    double a_GH = 0.0; if constexpr (RA) a_GH = a_factor[G * natm + H];
    const double q_GH = switch_function_dsdmu_over_s<S>(mu_GH, a_GH);
    const double3 dsGH_dH = q_GH * dmuGH_dH;
    const double3 dsGH_dG = q_GH * dmuGH_dG;
    const double9 d2muGH_dGdH = (norm_GH_1 * norm_GH_1 * norm_GH_1 * norm_Gr_1) * outer(Gr, GH)
                              + (norm_GH_1 * norm_GH_1 * norm_GH_1 * norm_Hr_1) * outer(GH, Hr)
                              + (-3 * mu_GH * norm_GH_1 * norm_GH_1 * norm_GH_1 * norm_GH_1) * outer(GH, GH)
                              + (mu_GH * norm_GH_1 * norm_GH_1) * identity_3;
    const double9 d2sGH_dGdH = q_GH * d2muGH_dGdH
                             + switch_function_d2sdmu2_over_s<S>(mu_GH, a_GH) * outer(dmuGH_dG, dmuGH_dH);
    double9 sum_d2 = P_G * (outer(dPG_dG - dsGH_dG, dsGH_dH) + d2sGH_dGdH);

    double a_HG = 0.0; if constexpr (RA) a_HG = a_factor[H * natm + G];
    const double q_HG = switch_function_dsdmu_over_s<S>(-mu_GH, a_HG);
    const double3 dsHG_dG = q_HG * (-dmuGH_dG);
    const double3 dsHG_dH = q_HG * (-dmuGH_dH);
    const double9 d2sHG_dGdH = q_HG * (-d2muGH_dGdH)
                             + switch_function_d2sdmu2_over_s<S>(-mu_GH, a_HG) * outer(dmuGH_dG, dmuGH_dH);
    sum_d2 += P_H * (outer(dsHG_dG, dPH_dH - dsHG_dH) + d2sHG_dGdH);

    const double P_A = PB[A * ngrids + i_grid];
    const double3 dPA_dG = P_A * dsAG_dG;
    const double3 dPA_dH = P_A * dsAH_dH;
    const double z1 = invsumPB[i_grid];
    double9 d = (z1 * P_A) * outer(dsAG_dG, dsAH_dH);
    d -= (z1 * z1) * outer(sum_dPB_dG, dPA_dH);
    d -= (z1 * z1) * outer(dPA_dG, sum_dPB_dH);
    d -= (P_A * z1 * z1) * sum_d2;                    // + S_GH: the GEMM's
    d += (2 * P_A * z1 * z1 * z1) * outer(sum_dPB_dG, sum_dPB_dH);
    return grid_quadrature_weights[i_grid] * d;
}

__device__ __forceinline__ void add9(double* __restrict__ acc, const double9& d, const double e)
{
    acc[0] += e * d.x.x; acc[1] += e * d.x.y; acc[2] += e * d.x.z;
    acc[3] += e * d.y.x; acc[4] += e * d.y.y; acc[5] += e * d.y.z;
    acc[6] += e * d.z.x; acc[7] += e * d.z.y; acc[8] += e * d.z.z;
}

// a (G, H) block into out[G, H] and its transpose into out[H, G]
__device__ __forceinline__ void put_pair(double* __restrict__ out, const int G, const int H,
                                         const double* __restrict__ v, const int natm)
{
    double* p = out + ((size_t)G * natm + H) * 9;
    double* q = out + ((size_t)H * natm + G) * 9;
#pragma unroll
    for (int k = 0; k < 9; k++) {
        atomicAdd(p + k, v[k]);
        atomicAdd(q + (k % 3) * 3 + k / 3, v[k]);
    }
}

// U[G, A] += K, U[H, A] += K^T, V[A, H] += K, V[A, G] += K^T
__device__ __forceinline__ void put_uv(double* __restrict__ U, double* __restrict__ V,
                                       const int G, const int H, const int A,
                                       const double* __restrict__ v, const int natm)
{
    double* u1 = U + ((size_t)G * natm + A) * 9;
    double* u2 = U + ((size_t)H * natm + A) * 9;
    double* v1 = V + ((size_t)A * natm + H) * 9;
    double* v2 = V + ((size_t)A * natm + G) * 9;
#pragma unroll
    for (int k = 0; k < 9; k++) {
        const int t = (k % 3) * 3 + k / 3;
        atomicAdd(u1 + k, v[k]); atomicAdd(u2 + t, v[k]);
        atomicAdd(v1 + k, v[k]); atomicAdd(v2 + t, v[k]);
    }
}

// Block (16, 4, 4): 16 lanes over points, a 4 x 4 tile of (G, H) with G < H
// only (the (H, G) block is the transpose).  Each lane takes NPT points 16
// apart and sums them in registers -- U and V per run of one owning atom A,
// flushed when A changes -- and the 16 lanes reduce before the atomics.
template <bool RA, GridPartitionScheme S, int NPT>
__device__ __forceinline__ void d2w_pair_body(
        double* P, double* U, double* V, const double* eps,
        const double* __restrict__ Tt, const double* __restrict__ Ut,
        const double* __restrict__ VAt, D2W_ARGS)
{
    if (blockIdx.y * blockDim.y >= (blockIdx.z + 1) * blockDim.z)
        return;                                   // every G of the tile > every H
    const int lane = threadIdx.x;
    const int G = blockIdx.y * blockDim.y + threadIdx.y;
    const int H = blockIdx.z * blockDim.z + threadIdx.z;
    const bool gh = G < H && H < natm;
    double accP[9] = {0,0,0, 0,0,0, 0,0,0};
    double accUV[9] = {0,0,0, 0,0,0, 0,0,0};
    int curA = -1;
    if (gh) {
        const int p0 = blockIdx.x * (16 * NPT) + lane;
        for (int k = 0; k < NPT; k++) {
            const int i_grid = p0 + 16 * k;
            if (i_grid >= ngrids) break;
            const int A = atm_idx[i_grid];
            if (A < 0 || A == G || A == H) continue;
            const double e = eps[i_grid];
            if (e == 0.) continue;
            if (A != curA) {
                if (curA >= 0) {
                    put_uv(U, V, G, H, curA, accUV, natm);
#pragma unroll
                    for (int m = 0; m < 9; m++) accUV[m] = 0.;
                }
                curA = A;
            }
            const double9 d = d2w_pair_point<RA, S>(i_grid, G, H, A, Tt, Ut, VAt, D2W_FWD);
            add9(accP, d, e);
            add9(accUV, d, e);
        }
    }
    // every lane of the warp (two (G, H) of 16 lanes each) gets here
    int A0 = curA;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
        A0 = max(A0, __shfl_xor_sync(FULL_MASK, A0, off, 16));
    const bool uniform = __all_sync(FULL_MASK, curA == A0 || curA < 0);
#pragma unroll
    for (int m = 0; m < 9; m++) {
#pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            accP[m] += __shfl_xor_sync(FULL_MASK, accP[m], off, 16);
    }
    if (uniform) {
#pragma unroll
        for (int m = 0; m < 9; m++) {
#pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                accUV[m] += __shfl_xor_sync(FULL_MASK, accUV[m], off, 16);
        }
    }
    if (!gh)
        return;
    if (lane == 0)
        put_pair(P, G, H, accP, natm);
    if (uniform) {
        if (lane == 0 && A0 >= 0)
            put_uv(U, V, G, H, A0, accUV, natm);
    } else if (curA >= 0) {
        put_uv(U, V, G, H, curA, accUV, natm);
    }
}

// Column j = (B, r) of the GEMM operand: A(r)'s entries (zero from d2w_pre)
// become minus the sum of the others, and colw[j] = |c_r| |W_j|^2 -- the
// Frobenius norm of the column's term c_r W_j W_j^T -- with
// c_r = -eps qw P_A / Z^2.
extern "C" __global__ void d2w_fix_columns(
        double* __restrict__ Wt, double* __restrict__ colw,
        const double* __restrict__ eps, const double* __restrict__ qw,
        const int* __restrict__ atm_idx, const double* __restrict__ PB,
        const double* __restrict__ invsumPB, const int ngrids, const int natm)
{
    const size_t ncol = (size_t)natm * ngrids;
    const size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (j >= ncol)
        return;
    const int r = (int)(j % ngrids);
    const int A = atm_idx[r];
    double c = 0.;
    if (A >= 0) {
        const double z1 = invsumPB[r];
        c = -eps[r] * qw[r] * PB[(size_t)A * ngrids + r] * z1 * z1;
    }
    double s0 = 0., s1 = 0., s2 = 0., n2 = 0.;
    for (int G = 0; G < natm; G++) {
        const double w0 = Wt[(size_t)(3 * G + 0) * ncol + j];
        const double w1 = Wt[(size_t)(3 * G + 1) * ncol + j];
        const double w2 = Wt[(size_t)(3 * G + 2) * ncol + j];
        s0 += w0; s1 += w1; s2 += w2;
        n2 += w0 * w0 + w1 * w1 + w2 * w2;
    }
    if (A >= 0) {
        Wt[(size_t)(3 * A + 0) * ncol + j] = -s0;
        Wt[(size_t)(3 * A + 1) * ncol + j] = -s1;
        Wt[(size_t)(3 * A + 2) * ncol + j] = -s2;
        n2 += s0 * s0 + s1 * s1 + s2 * s2;
    }
    colw[j] = fabs(c) * n2;
}

#define D2W_PAIR_NPT 16
#define ENTRY_PRE(NAME, RA, S)                                                  \
extern "C" __global__ void NAME(double* P, double* U, double* V,               \
                                const double* eps, double* Wt, double* Tt,      \
                                double* Ut, double* VAt, D2W_ARGS)              \
{ d2w_pre_body<RA, S>(P, U, V, eps, Wt, Tt, Ut, VAt, D2W_FWD); }
#define ENTRY_PAIR(NAME, RA, S)                                                 \
extern "C" __global__ void NAME(double* P, double* U, double* V,               \
                                const double* eps, const double* Tt,            \
                                const double* Ut, const double* VAt, D2W_ARGS)  \
{ d2w_pair_body<RA, S, D2W_PAIR_NPT>(P, U, V, eps, Tt, Ut, VAt, D2W_FWD); }

ENTRY_PRE(d2w_pre_becke,         false, GridPartitionScheme::original_becke)
ENTRY_PRE(d2w_pre_becke_ra,      true,  GridPartitionScheme::original_becke)
ENTRY_PRE(d2w_pre_stratmann,     false, GridPartitionScheme::stratmann)
ENTRY_PRE(d2w_pre_stratmann_ra,  true,  GridPartitionScheme::stratmann)
ENTRY_PAIR(d2w_pair_becke,        false, GridPartitionScheme::original_becke)
ENTRY_PAIR(d2w_pair_becke_ra,     true,  GridPartitionScheme::original_becke)
ENTRY_PAIR(d2w_pair_stratmann,    false, GridPartitionScheme::stratmann)
ENTRY_PAIR(d2w_pair_stratmann_ra, true,  GridPartitionScheme::stratmann)
