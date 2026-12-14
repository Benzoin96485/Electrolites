# M2 correlation track, item 6: DF-RCCSD(T) analytic gradients

This is the sixth item of the correlation-and-derivatives track in the
[development plan](Electrolites_Next_Development_Plan.md), the CCSD(T)
part of row E04 ("RCCSD, CCSD(T) and UCC, then the Lagrangian for each
higher-order method. Require blocked densities for the scalable
implementation"). It builds on the DF-RCCSD gradient of item 5
([M2_DFCCSD_GRAD.md](M2_DFCCSD_GRAD.md)).

```python
from electrolites.dfccsd import DFCCSD

mycc = DFCCSD(mf, frozen=ncore)        # mf: GPU4PySCF RHF (or its DF-RHF)
mycc.kernel()
g = mycc.Gradients(ccsd_t=True).kernel()   # sets mycc.e_t = E(T)
```

The gradient is that of E_RHF + E_CCSD + E(T), with the same DF-CCSD
energy as item 5 and the (T) energy of `DFCCSD.ccsd_t()` (PySCF's RHF
(T) on the fitted integrals).

PySCF's CCSD(T) gradient (`grad.ccsd_t`) is a conventional-integral code
built on `ccsd_t_lambda_slow` and `ccsd_t_rdm_slow`. It holds several
o³v³ arrays, about 1e11 elements for alanine dipeptide/cc-pVDZ, and an
nao⁴/2 AO 2-PDM. There is no DF-CCSD(T) gradient in PySCF or GPU4PySCF.

## The Lagrangian

The (T) energy is not stationary in the amplitudes, so its gradient
needs two additions to the CCSD Lagrangian of item 5. Both are the
spin-free RHF formulas of PySCF's `ccsd_t_lambda_slow` and
`ccsd_t_rdm_slow` (JCP 147, 044104 (2017)).

**Notation.** Write p6 for the sum over the six simultaneous permutations
of (i,a), (j,b), (k,c), and

    r6(w)    = 4 w_abc + w_bca + w_cab − 2 (w_cba + w_acb + w_bac),
    as_r6(m) = 2 m_abc − m_cba − m_acb,
    w = p6[Σ_f (ia|fb) t_kj^cf − Σ_m (ia|jm) t_mk^bc] / D3,
    v = p6[(ia|jb) t_k^c + f_ck t_ij^ab] / D3,
    D3 = e_i + e_j + e_k − e_a − e_b − e_c,

so that E(T) = Σ w r6(w + v/2) D3 / 3.

1. **Λ sources.** The CCSD Λ equations gain source terms, the derivatives
   of E(T) with respect to t1 and t2:
   - l1_t D1 = ½ Σ (jb|kc) r6(w);
   - l2_t D2 from the (ovvv) and (ovoo) contractions of as_r6(2w + v/2)
     and the f_ov term of as_r6(w).

   `ccsd_lambda_gpu.kernel(..., source=(s1, s2))` adds them to the GPU Λ
   update before its division by the orbital-energy differences. The
   solve restarts from the CCSD λ when one exists. The f_ov term is
   symmetrised in (ij, ab), because the GPU solver keeps λ2
   pair-symmetric; f_ov is zero for a converged SCF.
2. **Density increments.** The CCSD densities, built with the CCSD(T)
   λ, gain the (T) terms:
   - **oo and vv blocks.** doo −= ½ g_oo and dvv += ½ g_vv, in full
     (PySCF's `for_grad=True`). The off-diagonal elements carry the
     dependence of the orbital-invariant (T) on the off-diagonal Fock
     elements. The energy therefore stays invariant to oo and vv
     rotations, and item 5's orbital response (Z-vector for vo, canonical
     frozen-core block) applies unchanged.
   - **dvo** += ½ Σ t2 r6(w).
   - **dovov** += ½ Σ t1 r6(w).
   - **dooov** and **dovvv** from t2 and r6(2w + v/2).

   They flow through the same blocked three-index density g^P, orbital
   Lagrangian, Z-vector and energy-weighted density as item 5
   (`dfccsd.grad_elec(..., ccsd_t=True)`).

## The triples kernel (`dfccsd_t.lagrangian`)

**Slab layout.** The kernel never forms an o³v³ array. A slab holds fixed
(a, b), every (i, j, k) and every c, with shape [n_b, i, j, k, c]: one a
and a block of n_b values of b. Two properties keep every contraction
inside one slab:

- **r6 and as_r6 act on the occupied indices.** w and v are
  p6-symmetric, so a permutation of (a, b, c) equals the inverse
  permutation of (i, j, k).
- **Both one-index blocks complete inside a slab.** The sums over (i, j, k)
  and over both slab virtuals run over all slabs. So the oo block (one
  occupied index free) and the vv block (with c the free index) need only
  the slab at hand. A slab over all virtuals and a block of occupieds has
  this property for the vv block only, and one over all occupieds and a
  block of virtuals for the oo block only.

**Symmetry.** The slab for (b, a) is the (i ↔ j) transpose of the slab
for (a, b). So w and v are built only for b ≤ a, and the transposed slab
is read through swapped indices, without a copy. Its energy, g_vv and dvo
equal those of (a, b) and count twice.

**Building w.** The twelve terms of p6 (six permutations, each with an
ovvv and an ovoo part) become five strided-batched cuBLAS GEMMs:

- **Concatenated contractions.** Terms with the same output structure
  have their contraction indices concatenated, f over the virtuals and m
  over the occupieds. The ovoo parts then ride along with the ovvv GEMMs
  instead of making passes of their own over the slab.
- **Two output layouts.** Each GEMM writes straight into the slab or into
  a second buffer in (i ↔ j) order.
- **Finalising kernel.** It adds the two buffers, forms v and divides by
  D3.
- **Loops.** Only one of the five passes needs a loop of GEMMs, over the
  shorter of i and the b block.

**Products.** Two "permutation-cube" kernels handle the canonical triples
i ≥ j ≥ k. Each thread loads w and v at the six orders of one triple,
which are all its operator terms need. It then writes r6(w), w + v/2,
as_r6(w), as_r6(2w + v/2) and r6(2w + v/2) at all six orders, so every
slab element is read once. The energy is accumulated in the same pass.

**Contractions.** These are GEMMs and GEMVs on the products:
- the oo and vv blocks, dvo, dovov, l1_t and l2_t;
- dooov;
- dovvv. dovvv[:, a, :, b] is complete within the slab, so it is
  contracted with the fitted coefficients at once (the h_ov and u terms
  of `dfccsd._gamma_P`) and never stored.

**Costs.**

| part | cost |
|---|---|
| w | 6 o³v⁴ flops, plus about o/v more for the concatenated ovoo parts |
| contractions | about 5 o³v⁴ flops |
| (T) energy kernel, i ≥ j ≥ k only (`ccsd_t`), for comparison | 2 o³v⁴ flops |
| slab arrays | five of o³v · n_b at most |
| other device arrays | ovvv (o v³, as the energy kernel), t2 and four o²v² accumulators |

n_b is chosen so that a slab array is about 1 GB. Slabs much larger than
that, and slabs whose size changes from one call to the next along the
triangle, ran 2x slower: 75 s for alanine dipeptide with one whole-triangle
slab per a, against 32 s.

## Validation

`tests/test_dfccsd_t_grad.py`; `quick` skips [Zn(H2O)6]²⁺.

**1. The (T) Lagrangian against PySCF's 6-index code.** On PySCF's own DF
integrals (water+Ne, cc-pVDZ, frozen 1s, RI basis), with one b per slab
and with the default slabs:

| quantity | max deviation (relative to max(1, \|ref\|)) |
|---|---|
| E(T) | 1.2e-17 / 2.5e-17 |
| l1_t D1, l2_t D2, doo, dvv, dvo, dovov, dooov, dovvv | 1.2e-17 |

E(T) from the Lagrangian kernel also matches the GPU (T) energy kernel
for [CuCl2]⁻/def2-SVP (2.0e-16) and in every benchmark below (≤ 4.9e-14,
ferrocene/TZVP).

**2. CCSD(T) Λ against `ccsd_t_lambda_slow`.**

| case | λ1, λ2 | E_corr + E(T) from the densities |
|---|---|---|
| water+Ne cc-pVDZ, exact SCF, frozen 1s(O) | 2.0e-10 | 2.0e-14 |
| water+Ne cc-pVDZ, DF-SCF, all electrons | 2.0e-10 | 8.7e-15 |

The λ differences are at the two solvers' convergence thresholds (1e-10
in the residual norm for PySCF).

**3. Gradient against finite differences.** These are Richardson central
differences (4e-3/2e-3 Bohr) of E_CCSD(T) = E_tot + E(T). As in item 5,
the test holds the correlation part (the gradient minus GPU4PySCF's SCF
gradient, against FD of E_corr + E(T)) to 1e-8. The total is printed
with the SCF gradient's own FD floor.

| case | components | correlation | total (SCF floor) | Σ_A g_A |
|---|---|---|---|---|
| water cc-pVDZ, exact SCF, all electrons | 9 | 4.6e-12 | 5.8e-11 (5.8e-11) | 2.4e-14 |
| water cc-pVDZ, DF-SCF, frozen 1s(O) | 9 | 4.3e-12 | 5.6e-11 (5.5e-11) | 4.3e-15 |
| [CuCl2]⁻ def2-SVP, DF-SCF, frozen core | 9 | 2.4e-10 | 6.5e-9 (6.2e-9) | 5.2e-13 |
| [Zn(H2O)6]²⁺ def2-SVP, DF-SCF, frozen core | 3 | 3.7e-10 | 1.1e-8 (1.2e-8) | 2.3e-13 |

[CuCl2]⁻ (Cu(I), d¹⁰) and [Zn(H2O)6]²⁺ (Zn(II), d¹⁰, 19 atoms) are the
closed-shell metal complexes of item 5. [Zn(H2O)6]²⁺ is also the second
size.

## Performance

Measured with `benchmarks/dfccsd_grad_bench.py --t --tgrad` on one
A100-SXM4-80GB per run, with up to four runs sharing the node. Every run
used a DF-RHF reference, the chemical core frozen, CC tolerances
1e-9/1e-7, and the RI basis of the orbital basis. The (T) gradient
column is the time of `Gradients(ccsd_t=True).kernel()` after the CCSD
gradient. It includes the (T) Lagrangian, the CCSD(T) Λ restarted from the
CCSD λ, and the densities and assembly.

| system | basis | o / v active | CCSD | (T) energy | Λ | CCSD gradient | (T) gradient |
|---|---|---|---|---|---|---|---|
| alanine dipeptide | cc-pVDZ | 29 / 161 | 7.1 s | 8.7 s | 2.9 s | 1.7 s | 36.2 s |
| ferrocene | def2-SVP | 33 / 173 | 15.9 s | 15.6 s | 5.9 s | 3.3 s | 67.9 s |
| ferrocene | def2-TZVP | 33 / 367 | 395 s | 232 s | 272 s | 15.5 s | 1134 s |

Stages of the (T) gradient:

| stage | alanine dipeptide | ferrocene/SVP | ferrocene/TZVP |
|---|---|---|---|
| (T) Lagrangian (`dfccsd_t`) | 31.6 s | 59.1 s | 826 s |
| CCSD(T) Λ (restarted) | 3.2 s | 5.8 s | 294 s |
| densities, Z-vector, assembly | 1.4 s | 3.0 s | 14.7 s |

- **Against the (T) energy.** The (T) Lagrangian costs 3.6–3.8x the (T)
  energy (3.6x for ferrocene/TZVP), below the flop ratio of about 5.5
  (11 o³v⁴ against 2 o³v⁴).
- **The CCSD(T) Λ.** It costs as much as the CCSD Λ (294 s against 272 s
  on ferrocene/TZVP); restarting from the CCSD λ does not shorten it
  measurably. On ferrocene/TZVP the CCSD(T) gradient after the CCSD one
  takes 1134 s, against 683 s for CCSD + Λ + CCSD gradient.
- **Development history on alanine dipeptide.** The first version took
  93 s for the (T) Lagrangian. It used one whole-triangle slab per a,
  twelve separate GEMMs per slab, and r6 by strided transposes. The
  present kernel takes 32 s. In a profile at these dimensions, it splits
  into the w GEMMs (12 s) and the contractions (20 s). Both are within
  about 2x of the device's FP64 GEMM rate and memory bandwidth.
- **Against the CPU.** PySCF has no DF-CCSD(T) gradient. Its conventional
  CCSD(T) gradient needs several o³v³ arrays, about 0.8 TB each for
  alanine dipeptide, so there is no CPU timing to compare.

Fallbacks: none. The routine raises `MemoryError` if one (a, b) slab of
five o³v arrays does not fit next to ovvv. In practice the unblocked GPU
Λ runs out of memory first (see below).

## Limits and next steps

- **Closed shells only.** The UCCSD(T) and semicanonical ROHF-CCSD(T)
  energies are item 7 ([M2_DFUCCSD.md](M2_DFUCCSD.md)), and the UCCSD Λ
  and UHF DF-UCCSD gradient item 8
  ([M2_DFUCCSD_GRAD.md](M2_DFUCCSD_GRAD.md)); the open-shell (T)
  gradient is the rest of E04.
- **Frozen virtuals** are refused by the gradient, as in item 5.
- **Memory.** The full ovvv sits on the device next to the slab arrays,
  as in the (T) energy kernel. The Λ limit of item 5 applies unchanged:
  the unblocked GPU Λ intermediates (two o v³ arrays) run out first,
  near penicillin V/cc-pVDZ.
- **Cost.** About 3.7x the (T) energy for the Lagrangian, plus a second Λ
  solve. Further steps would be to fold the oo-type GEMVs into the cube
  kernels and to avoid the transposed slab's separate passes through the
  symmetry of r6 (as_r6 is the exception).
