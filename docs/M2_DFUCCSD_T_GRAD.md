# M2 correlation track, item 9: DF-UCCSD(T) analytic gradients

This is the ninth item of the correlation-and-derivatives track in the
[development plan](Electrolites_Next_Development_Plan.md), the open-shell
CCSD(T) part of row E04. It combines three earlier items:

- item 6's closed-shell (T) Lagrangian ([M2_DFCCSD_T_GRAD.md](M2_DFCCSD_T_GRAD.md));
- item 7's UCCSD(T) energy ([M2_DFUCCSD.md](M2_DFUCCSD.md));
- item 8's UCCSD Λ and UHF gradient ([M2_DFUCCSD_GRAD.md](M2_DFUCCSD_GRAD.md)).

```python
from electrolites.dfuccsd import DFUCCSD

mycc = DFUCCSD(mf, frozen=ncore)            # mf: GPU4PySCF UHF (exact or DF)
mycc.kernel()
g = mycc.Gradients(ccsd_t=True).kernel()    # sets mycc.e_t = E(T)
```

The gradient is that of E_UHF + E_UCCSD + E(T). The CCSD energy is item
7's DF-UCCSD, and E(T) is PySCF's UCCSD(T) on the fitted integrals (item
7's `ccsd_t()`).

**Upstream.**

- **PySCF** has three CPU pieces of the UCCSD(T) Lagrangian:
  - the Λ source terms (`cc.uccsd_t_lambda`);
  - the (T) density increments (`cc.uccsd_t_rdm`);
  - a conventional-integral gradient (`grad.uccsd_t`) built on them,
    which holds several o³v³ arrays per spin case.

  The first two are right: a torch autodiff of `uccsd_t_slow` reproduces
  them to 1e-17 (below). The gradient is not:
  - it misses finite differences of E_CCSD(T) by 2.6e-4 Eh/Bohr on
    triplet water/6-31G, with and without frozen core;
  - in the closed-shell limit it misses PySCF's own RHF CCSD(T) gradient
    by 4.0e-4, although the two Λ agree to 2.5e-11 and the one-particle
    increments to 1e-13.

  The error is in its assembly of the (T) two-particle increments.
  Electrolites therefore takes only the source and density formulas from
  PySCF and assembles them as in item 8.
- **GPU4PySCF** has no UCCSD.
- **ORCA 7** lists analytic UHF-CCSD(T) gradients (AUTOCI, conventional
  integrals).

## The Lagrangian

The pieces are those of item 6, per spin case. PySCF's UCCSD(T) splits
E(T) into four spin cases:

- **aaa, bbb (same spin)**, built from t2aa (t2bb) and the same-spin
  integrals;
- **baa, abb (mixed)**, with one lone index of one spin and an
  antisymmetric pair of the other (baa: lone β (I, A), pair α (j, k, b, c)).

**1. Λ sources.** The UCCSD Λ equations of item 8 gain the derivatives
of E(T) with respect to t1 and t2. These are PySCF's
`uccsd_t_lambda.make_intermediates`, which gives l1, l2aa, l2ab and l2bb
source terms that include all four spin cases.
`dfuccsd_grad.solve_lambda(..., source=)` adds them before the division
by the denominators. The solve restarts from the CCSD λ, as in item 6.
`mycc._lambda_kind` records which Λ (CCSD or CCSD(T)) `mycc.l1` holds,
so a later CCSD gradient solves Λ again.

**2. Density increments.** These are PySCF's `uccsd_t_rdm` with
`for_grad=True`:

- **oo and vv blocks.** doo −= ½(goo + gooᵀ) and dvv += ½(gvv + gvvᵀ) per
  spin, in full. The off-diagonal elements carry the dependence of the
  orbital-invariant (T) on the off-diagonal Fock elements. The energy
  therefore stays invariant to oo and vv rotations, and item 8's orbital
  response (coupled UHF Z-vector, canonical frozen-core block) applies
  unchanged.
- **dvo** += ½ gvo.
- **Two-particle increments**, per spin pair:
  - the o²v² blocks dovov, dOVOV and dovOV. The same-spin ones are
    pair-symmetrised before item 8's `gamma_P` contracts them. PySCF adds
    them unsymmetrised, which leaves the energy unchanged but changes
    the derivative contraction;
  - the o³v blocks dooov, dOOOV, dooOV and dOOov;
  - the o v³ blocks dovvv, dOVVV, dovVV and dOVvv. These are contracted
    with the fitted coefficients c inside the triples kernel and never
    stored (below).

  They enter item 8's three-index density g^P_s through the same
  placements as the CCSD blocks (`gamma_P(..., tri=)`).

The rebuilt correlation energy, Σ_s f_s·γ_s + ½ Σ_s (pq|P)_s·g^P_s,
equals E_corr + E(T) (checked below).

## The triples kernel (`dfuccsd_t_grad.lagrangian`)

No o³v³ array is formed. For each spin case, PySCF's 6-index arrays

- R = r(w)/D3 ("rw"),
- Z = r(2w + v)/D3 (the 2-RDM "wvd"),
- X = (w + v)/D3 (the 1-RDM "wvd", p6- or r4-projected)

are built slab by slab, and every source and density block is
contracted out of a slab. Here r is the occupied antisymmetriser
(same spin) or r4 (mixed).

**Same spin.** These are item 6's (a, b) slabs [n_b, i, j, k, c]. The
p6-symmetrised UHF w equals p6 of item 6's raw RHF term with t2aa and the
same-spin integrals, so item 6's `_wv` builds W = p6(w)/D3 and
V = p6(v)/D3 unchanged. The f_ov part of v enters with half the RHF
weight. With A the antisymmetriser over (i, j, k),

    R = A W,  Z = A(2W + V),  X = W + V,  E_aaa = ⅙ Σ D3 (W + V) A W.

A permutation-cube kernel writes R, Z and X for the six orders of each
canonical triple i ≥ j ≥ k and accumulates the energy. All three are
p6-covariant, so, as in item 6:

- the (b, a) slab is the (i ↔ j) transpose of the (a, b) slab;
- the oo and vv blocks close inside a slab;
- dovvv[:, a, :, b] is complete in the slab. It is contracted with c at
  once (h += D·c_vv, u += D·c_ov).

**Mixed spin (baa; abb with the spins exchanged).** The pair is
antisymmetric under P_jk and P_bc separately, so r4 = (1 − P_jk)(1 − P_bc)
= (1 − P_jk)(1 + S), with S the simultaneous swap (j, b) ↔ (k, c).

- **Slab.** A slab holds one b, a block of I, a block of A and every
  j, k, c: [I, j, k, A, c].
- **Build.** Twelve cuTENSOR contractions (`cupyx.cutensor`, on strided
  views of t2 and of the fitted integrals) build W′ = (1 + S)w: the six
  w terms and their S images.
- **Finalising kernel.** One kernel over the pairs j ≥ k forms

      R = (1 − P_jk) W′/D3,  X̃ = r4(w + v)/D3,  Z = R + X̃,

  and accumulates E_baa = ¼ Σ (W′(1 − P_jk) + r4 v) R. The r4 v term is
  item 7's closed (1 − P_jk) formula.
- **One-particle blocks.** Every block PySCF builds from (w + v)/D3 is a
  contraction of X̃ with R, because R is antisymmetric in (j, k) and in
  (b, c):
  - goo of the pair spin closes in the slab. Its first pair index is
    free.
  - gvv of the pair spin closes too. Its second pair index c runs over
    the whole slab; by the (b, c) antisymmetry of both factors this
    equals PySCF's sum over the first index.
  - gVV of the lone spin needs every A. It closes because a first-pass
    slab holds every A.
  - gOO of the lone spin needs every I. It is one cuBLAS GEMM per slab
    (a 0.4 TF cuTENSOR reduction in the first version).
- **o v³ blocks.** With b fixed, each closes in a slab or in the group of
  slabs with that b:
  - dovvv[:, :, :, b] (summed over the I blocks);
  - the dovVV-type block at b (by the S symmetry, summed over the I
    blocks);
  - dOVvv[I, :, :, b] (by the (b, c) antisymmetry, per slab).

  Each is contracted with c as soon as it is complete, so nothing o v³
  accumulates. The ovvv b-slices (kc|eb) and (jb|ec) are rebuilt from B
  for each b. The mixed ovVV and OVvv blocks stay resident.
- **Passes.** The I block is as large as half the free memory allows
  (three slab arrays and cuTENSOR's workspace). When it holds every I,
  one pass gives everything. Otherwise a second pass over A blocks,
  with every I, builds only gOO. That pass repeats the W′ build, but
  none of the other contractions.

**cuTENSOR limit.** cupy 14's cuTENSOR 2.6 refuses some contractions
with an operand of a few GiB (`CUTENSOR_STATUS_NOT_SUPPORTED`):

- a 4.4 GB output on an A100-PCIE-40GB;
- 3.7 GB on an A100-SXM4-80GB.

`_tc` therefore splits every operand above 1 GiB in halves along its
outermost mode, recursively. A contracted mode accumulates its second
half with β = 1. Any contraction cuTENSOR still refuses is split the
same way. At alanine dipeptide dimensions a split contraction ran as
fast as an unsplit one (0.7 ms per I, against 0.6–0.9 ms on a shared
login GPU).

**Memory.** On top of item 8's resident arrays, the same-spin part holds
the full same-spin ovvv (as item 7's (T)), and the mixed part holds ovVV
and OVvv (2 × 13 GB on ferrocenium/def2-TZVP).

## Validation

`tests/test_dfuccsd_t_grad.py`; `quick` skips [Fe(H2O)6]³⁺. The host UHFs
are converged to an orbital gradient of 1e-12 (Newton where DIIS stalls),
the CCSD to ‖Δt‖ < 1e-11, and Λ and the Z-vector to 1e-10.

**1. The Lagrangian pieces against PySCF's formulas.** The test
evaluates `uccsd_t_lambda.make_intermediates` and the (T) parts of
`uccsd_t_rdm` in numpy, on the same fitted integrals, amplitudes and Fock
matrices. It compares E(T) per spin case and 26 arrays: the sources, the
oo/vv/vo blocks, every two-particle increment, and the h and u
contractions of the o v³ blocks with c.

| case | slabs | E(T) per spin case | arrays (max rel. diff) | E(T) vs item 7's kernel |
|---|---|---|---|---|
| NH2 6-31G, frozen 1s | default (one pass) | 1.1e-19 | 1.5e-15 | 2.2e-19 |
| NH2 6-31G, frozen 1s | n_b = 1, one I per slab, A blocks of 2 (two passes) | 2.2e-19 | 1.5e-15 | 1.1e-19 |
| CH2 triplet cc-pVDZ, all electrons | default | 8.7e-19 | 6.2e-15 | 2.2e-18 |
| CH2 triplet cc-pVDZ, all electrons | n_b = 3, I blocks of 2, A blocks of 5 | 8.7e-19 | 6.2e-15 | 4.3e-19 |

The PySCF formulas themselves were checked by a torch autodiff of
`uccsd_t_slow` on triplet water/6-31G (not part of the test):

- the sources equal dE(T)/dt to 1e-17. l1, l2ab have scale 1; l2aa and
  l2bb are 4 × the antisymmetrised derivative, PySCF's convention;
- the 2-RDM increments equal dE(T)/d(pq|rs) for every block to about
  1e-17;
- diag(γ_T) = dE/dε, and γ_vo + γ_ovᵀ = dE/df_vo.

**2. CCSD(T) Λ against PySCF `uccsd_t_lambda.kernel`.** Same amplitudes,
PySCF's DF integrals in the same RI basis:

| case | l1, l2 |
|---|---|
| NH2 cc-pVDZ, exact UHF, all electrons | 1.2e-12 |
| CH2 cc-pVDZ, DF-UHF, frozen 1s | 1.7e-13 |

**3. Gradient against finite differences.** These are Richardson central
differences (4e-3/2e-3 Bohr) of E_corr + E(T) against the correlation
part of the gradient (the total minus GPU4PySCF's UHF gradient). The
test tolerance is 1e-8.

| case | components | correlation part | E_corr + E(T) from the densities | Σ_A g_A |
|---|---|---|---|---|
| NH2 cc-pVDZ, exact UHF, all electrons | 9 | 1.4e-11 | 3.4e-13 | 1.5e-14 |
| CH2 cc-pVDZ, DF-UHF, frozen 1s | 5 | 1.5e-12 | 8.4e-14 | 1.7e-14 |
| FeCl4⁻ (S = 5/2) def2-SVP, DF-UHF, frozen core | 3 | 1.2e-10 | 4.5e-13 | 5.6e-13 |
| [Fe(H2O)6]³⁺ (S = 5/2) def2-SVP, DF-UHF, frozen core | 3 | 3.2e-10 | 2.0e-13 | 7.4e-13 |

FeCl4⁻ and [Fe(H2O)6]³⁺ are the high-spin Fe(III) complexes of item 8;
[Fe(H2O)6]³⁺ (19 atoms) is the second size. As in item 8, the correlation
part is checked against the FD of E_corr + E(T) rather than of the total
energy, which carries the noise of the device E_HF between displaced
geometries (about 1e-10 Eh on the Fe complexes).

**4. Closed-shell limit.** On water cc-pVDZ (DF-RHF, frozen 1s), the
DF-UCCSD(T) gradient on the RHF orbitals converted to UHF matches item 6's
DF-RCCSD(T) gradient to 2.0e-12 (E(T) to 1.5e-14).

**5. Λ kinds.** A CCSD gradient after a CCSD(T) one solves the CCSD Λ
again and reproduces the first CCSD gradient to 7.9e-14 (NH2 cc-pVDZ,
frozen 1s); the (T) changes that gradient by 1.7e-3.

## Performance

Measured with `benchmarks/dfuccsd_bench.py --t --grad --grad-t` on one
A100-SXM4-80GB per run, with up to four runs sharing the node:

- host DF-UHF with def2-universal-jkfit, chemical core frozen;
- CCSD and Λ converged to ‖Δ‖ < 1e-7 (ferrocenium: 1e-6, DIIS space 12).

The (T) gradient column is the time of `Gradients(ccsd_t=True).kernel()`
after the CCSD gradient. It covers the (T) Lagrangian, the CCSD(T) Λ
restarted from the CCSD λ, and the densities and assembly.

| system | o (α/β) | v (α/β) | CCSD | (T) energy | Λ + CCSD gradient | (T) gradient | of which (T) Lagrangian | CCSD(T) Λ | memory pool |
|---|---|---|---|---|---|---|---|---|---|
| [Fe(H2O)6]³⁺ def2-SVP | 33/28 | 131/136 | 11.0 s | 18.0 s | 11.7 s | 147.9 s | 135.8 s | 8.2 s (16) | 12.5 GB |
| alanine dipeptide⁺ cc-pVDZ | 29/28 | 161/162 | 36.0 s | 24.6 s | 40.4 s | 233.9 s | 200.6 s | 29.8 s (40) | 18.0 GB |
| ferrocenium def2-SVP | 33/32 | 173/174 | 47.0 s | 45.2 s | 38.3 s | 399.2 s | 360.8 s | 32.1 s (26) | 26.8 GB |
| [Fe(H2O)6]³⁺ def2-TZVP ¹ | 33/28 | 259/264 | 92.0 s | 170.3 s | (92 s, item 8) | 2305 s | 2214 s | 76.7 s (16) | 39.5 GB |

Λ cycle counts are in parentheses. E(T) from the Lagrangian kernel
matches item 7's energy kernel to ≤ 8.5e-14 in every run (3.5e-13 on
[Fe(H2O)6]³⁺/def2-TZVP).

¹ This run used the first version, whose gOO contraction went through
cuTENSOR. That cost 21 s of the 155 s Lagrangian on
[Fe(H2O)6]³⁺/def2-SVP and is now one cuBLAS GEMM (below). Its Λ ran
without --grad first, i.e. from λ = t. The mixed slabs held 12 and 17 of
the 28/33 lone occupieds, so both mixed cases took the second pass.

Ferrocenium/def2-TZVP (v = 367) did not finish inside the run's 7000 s
limit. Scaling the [Fe(H2O)6]³⁺ def2-SVP → def2-TZVP ratio (14x)
suggests about 2 h for its (T) Lagrangian.

**Where the Lagrangian's time goes.** Per spin case (s):

| system | aaa | bbb | baa | abb |
|---|---|---|---|---|
| [Fe(H2O)6]³⁺ def2-SVP | 23.4 | 14.3 | 54.5 | 43.4 |
| alanine dipeptide⁺ cc-pVDZ | 27.5 | 23.5 | 77.9 | 71.5 |
| ferrocenium def2-SVP | 51.2 | 42.7 | 140.3 | 126.4 |
| [Fe(H2O)6]³⁺ def2-TZVP ¹ | 224 | 140 | 1095 | 754 |

A per-call profile of the first version on [Fe(H2O)6]³⁺/def2-SVP
(158 s, every contraction and kernel synchronised and timed) splits it
as follows:

| part | time | rate |
|---|---|---|
| mixed W′ build, 12 contractions per slab | 41 s | 7.5–12 TF for the six (ovvv) terms, 2.3–3 TF for the six (ovoo) terms |
| mixed gOO (cuTENSOR) | 21 s | 0.4 TF; now one cuBLAS GEMM, which runs near the memory bandwidth |
| mixed l2 sources (Z with the integrals) | 16 s | 7–11 TF |
| mixed o v³ and o³v density blocks | 12 s | 8–12 TF |
| mixed gVV, gvv and goo blocks | 10 s | 4–9 TF |
| mixed small-output terms (l1, dvo, f_ov and t1 terms; 8 per slab) | 11 s | 0.15–0.24 TF, memory-bound |
| mixed finalising kernel | 6.5 s | memory-bound |
| same spin (item 6's slabs and GEMMs, both spins) | 39 s | contractions at 4–9 TF |

**Against the (T) energy.** The Lagrangian costs 7.5x (FeAq/SVP), 8.2x
(alanine dipeptide⁺) and 8.0x (ferrocenium/SVP) the (T) energy, against
3.6–3.8x for item 6. Two structural differences account for most of the
gap, not kernel efficiency (most contractions run at 7–12 TF):

- **Same spin.** Item 7's energy kernel builds only i > j > k and folds
  the occupied antisymmetriser into its GEMMs. The Lagrangian uses item
  6's slabs over every (i, j, k) with b ≤ a, so each same-spin case
  costs about one closed-shell (T) Lagrangian at its dimensions. On
  ferrocenium/SVP the aaa case (51 s) matches item 6's ferrocene/SVP
  Lagrangian (59 s).
- **Mixed spin.** The energy kernel builds X = w − w(j↔k) for j > k only.
  A fixed-b slab must build both w and S w (12 contractions) before its
  roughly 16 o³v⁴ flops of contractions.

**Against the CPU.** PySCF's `grad.uccsd_t` is wrong (see above). Its
cost is also of another order: it holds o³v³ arrays per spin case, about
0.8 TB each for alanine dipeptide⁺, so there is no CPU timing to compare.

Fallbacks: none. The mixed slab size adapts to the free memory, at the
cost of the second pass. The routine raises `MemoryError` if one I of a
slab does not fit.

## Limits and next steps

- **UHF references only.** Item 8's refusal of ROHF references applies
  (the semicanonical ROHF orbital response is open).
- **No frozen virtuals**, as item 8.
- **Memory.** The mixed part keeps ovVV and OVvv resident, 26 GB on
  ferrocenium/def2-TZVP, next to item 8's arrays. Beyond that size, both
  would have to be sliced over their occupied index, as item 8's density
  code does. The slabs adapt to the free memory: smaller I blocks cost
  the second pass.
- **Cost.** 7.5–8.2x the (T) energy at def2-SVP size. Three steps would
  narrow this:
  - use the (j, k) antisymmetry of R and Z, so the mixed contractions run
    over j > k only;
  - fuse the memory-bound small-output terms into one pass per slab;
  - give the same spin canonical i > j > k slabs, as item 7's energy
    kernel does.
- **Next on E04:** ROHF-CCSD gradients (the semicanonical ROHF orbital
  response).
