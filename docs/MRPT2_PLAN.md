# CASPT2 and NEVPT2: status and implementation plan

First draft 2026-12-04, based on `main` 123e348. Markers follow KT §0: `[V]` means confirmed by reading source or by running;
`[?]` means from memory or inference, **to be checked against the §7 literature before writing code**.

Reference programs: ORCA 6.1.1 (`/global/common/software/m4787/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2`),
PySCF 2.13.0 / GPU4PySCF 1.8.1 (`barw-dev`).

---

## 0. Conclusions

1. **NEVPT2 already exists, but only one variant.** `electrolites/nevpt2_gpu.py` (M7) is **single-state SC-NEVPT2**:
   the 3-RDM and the 4-RDM×ERI contraction run on the GPU (the 4-RDM is never built explicitly), and so do the 8 perturber subspaces;
   it is 15–24× faster than CPU PySCF. CAS(14,14) takes 209 s and is the limit of one 80 GB card `[V]`.
   Missing: PC/FIC-NEVPT2, QD-NEVPT2, CAS(16,16) and larger.
2. **CASPT2 does not exist at all.** It is not in the repository, and not in PySCF 2.13 or GPU4PySCF either `[V]`.
   The TeraChem build we have has no CASPT2 either (no related strings in `lib/`) `[V]`.
3. **Correction to one sentence in FEATURE_TARGETS.** §15 (the Phase 4 limitations section) says "QD-NEVPT2 … goes through PySCF code", but PySCF 2.13's
   `mrpt/` contains only `nevpt2.py` and `dfnevpt2.py` and **has no QD-NEVPT2 at all**: one can only run
   SC-NEVPT2 separately for each root `[V]`.
4. **The key design decision: both methods share one FIC engine.**
   * The first-order spaces of FIC-CASPT2 and FIC/PC-NEVPT2 are both the 8 classes (13 cases counting ±) of internally contracted excitations
     Ê_P|0⟩, and the metric S is **exactly the same**. The two differ only in the zeroth-order Hamiltonian H0: CASPT2 uses the generalized
     Fock operator, NEVPT2 uses the Dyall Hamiltonian. So the S matrix, linear-dependency removal, right-hand side and external-class integrals need to be
     written only once.
   * The most expensive intermediate in CASPT2 is the Fock-contracted 4-RDM (Molcas calls it F3):
     F3 ~ ⟨E_tu E_vx F̂ E_yz⟩ = ⟨E_ut T_xv | F̂ T_yz⟩, where T_pq = E_pq|c⟩.
     This has exactly the same structure as f3ca/f3ac in `make_dm123_f3`, ⟨E_32 T_10 | V_45⟩, except that V is replaced by
     F̂T `[?]`. The existing GPU kernels are reused directly. CASPT2 needs only two sets of V (T and F̂T), NEVPT2 needs three, so
     CAS(14,14) fits, and the time should be no more than for NEVPT2.
   * The two hardest classes in FIC-NEVPT2 (V(−1)_a and V(+1)_i, i.e. CASPT2's C and A) need the n³×n³
     Dyall matrices, which are the two 6-index tensors computed by PySCF `make_a16`/`make_a22` `[?]`.
     The SC variant contracts them with integral vectors; the FIC variant does a generalized eigendecomposition of them. These two tensors
     are already computed on the GPU in `nevpt2_gpu`.
5. **There are reliable references for validation.**
   * What ORCA 6.1.1 can do: FIC-CASPT2 (real/imaginary level shift, IPEA shift), per-class CASPT2-D
     energies, MS-CASPT2, XMS-CASPT2, and SC/FIC/QD-NEVPT2 (MS and QD-FIC only with NoRI) `[V]`.
     A trial run on H₂O/def2-SVP CAS(4,4) gave results in 1 s and printed the CASPT2-D contribution of each of the 8 classes `[V]`.
   * In addition, write a **brute-force reference in determinant space** for tiny systems (§5.1). It does not depend on any formula derivation.
6. **Recommended order:** R0 foundations → R1 FIC-NEVPT2 → R2 CASPT2-D → R3 full CASPT2 → R4 multistate
   → R5 large systems and large CAS → R6 integration. The H0 of FIC-NEVPT2 is block-diagonal between classes and needs no iterative solve,
   so use it first to validate the shared S, right-hand side and external integrals. CASPT2 then adds the Fock B matrix,
   inter-class coupling and the PCG solver on top.

---

## 1. Current status `[V]`

| Component | File | Status |
|---|---|---|
| GPU CASSCF/CASCI (DF or exact integrals, open shell, SA) | `casscf_gpu.py` (`CASSCF`, `CASCI`, `GPUDF`) | Exists; `GPUDF.lmo(c1, c2)` directly gives the fitted factors L[p,q,P] (already multiplied by V^-1/2) |
| E_rs acting on blocks of CI vectors (no atomics), ⟨T\|E\|V⟩ GEMM | `nevpt2_gpu._Excitations`, `make_dm123_f3` | Exists, determinant (α/β string) representation, na ≠ nb also works |
| SC-NEVPT2 (all subspaces, DF integrals, Sijrs with (cv\|Q)) | `nevpt2_gpu.NEVPT` | Exists; differs from PySCF by ≤ 1.5e-13 Eh, from ORCA by 3e-9 (triplet)/1.4e-6 (singlet) |
| NEVPT2 single-point correction in the ISC workflow | `isc/workflow.py` (`refine='nevpt2'`) | Exists |
| CASPT2, FIC-NEVPT2, QD-NEVPT2, MS/XMS | — | **Missing** |

ORCA defaults that differ from ours and must be changed for comparisons `[V]` (from strings in `orca_casscf` and its output):

* `D3TPre 1e-14`, `D4TPre 1e-12`: the CI vector is truncated before the D3 and D4 intermediates are computed (the H₂O trial run prints
  "CI space truncated: 19 -> 9 CFGs"). For digit-by-digit comparison, set them to 0.
* `D4Step`: the default is "PS approximation (factorized)".
* `NThresh 1e-6`: the threshold for linear-dependency removal. The Molcas default is much smaller `[?]`.
  **Correction (§8)**: ORCA 6.1.1 actually removes directions with eigenvalue < 1e-6 of the **unscaled** metric,
  and none of `NThresh`, `CASPT2_thresh`, `DThresh` changes this `[V]`.
* Orbitals: "canonical for each state".

The 1.4e-6 singlet difference in the old NEVPT2 comparison is most likely caused by the first two items `[?]`.

---

## 2. Theory essentials (the parts needed for implementation)

Notation: i, j are inactive (core) orbitals, t, u, v, x, y, z are active orbitals, a, b are virtual orbitals;
o, n, v are the numbers of orbitals of these three kinds.

### 2.1 First-order space: 13 cases

| case | Excitation operator | Number of amplitudes | Dimension of the S/B block | RDMs needed `[?]` | ORCA/NEVPT name |
|---|---|---|---|---|---|
| A | E_ti E_uv | o·n³ | n³ × n³ | G1–G3, F1–F3 | ITUV / V(+1)_i |
| B± | E_ti E_uj | ~o²n²/4 ×2 | ~n²/2 | G1–G2, F1–F2 | IJTU / V(+2)_ij |
| C | E_at E_uv | v·n³ | n³ × n³ | G1–G3, F1–F3 | TUVA / V(−1)_a |
| D | E_ai E_tu, E_ti E_au | 2·o·v·n² | 2n² × 2n² | G1–G2, F1–F2 | ITUA/ITAU / V(0)_ia |
| E± | E_ti E_aj | ~o²vn/2 ×2 | n | G1, F1 | IJTA / V(+1)_ija |
| F± | E_at E_bu | ~v²n²/4 ×2 | ~n²/2 | G1–G2, F1–F2 | TUAB / V(−2)_ab |
| G± | E_ai E_bt | ~v²on/2 ×2 | n | G1, F1 | ITAB / V(−1)_iab |
| H± | E_ai E_bj | ~o²v²/4 ×2 | 1 | — | IJAB / V(0)_ijab |

* **Right-hand side.** V|0⟩ itself can be written as Σ_Q W_Q Ê_Q|0⟩, so ⟨Φ_P|Ĥ|0⟩ = Σ_Q S_PQ W_Q,
  where W is just a linear combination of integrals `[?]`. Integrals needed per class: (ti|uv), (ti|uj), (at|uv),
  (ai|tu) and (ti|au), (ai|tj), (at|bu), (ai|bt), (ai|bj). All of them can be assembled from the DF tensor (pq|Q).
* **CASPT2 H0.** H0 = Σ_P P F̂ P, where F̂ is the spin-averaged generalized Fock operator:
  f = h + Σ_i(2J_i − K_i) + Σ_tu D_tu (J_tu − ½K_tu).
  * The block within each case is B_P = ⟨Φ_P|(F̂ − E0)|Φ_Q⟩.
  * Different cases couple through f_ti, f_at, f_ai (about twenty coupling blocks; see Andersson 1992 and the Molcas
    SGM routines) `[?]`.
  * At CASSCF convergence f_ai = 0, but **for a CASCI reference (common in the ISC workflow) f_ai ≠ 0**, so the general
    case must be implemented.
* **Solution.** First remove linear dependencies: drop the directions where the eigenvalues of S are below the threshold, transform B into the orthogonal basis and diagonalize it.
  This step gives CASPT2-D (diagonal only). In this basis, the full equations with inter-class coupling,
  (H0 − E0)Ψ1 = −V|0⟩, are solved with PCG, using the diagonal part as the preconditioner.
* **Shifts.**
  * Real level shift: add ε to the denominator, then apply an ε⟨Ψ1|Ψ1⟩ correction to the energy (Roos–Andersson 1995).
  * Imaginary level shift: D → D + ε²/D (Forsberg–Malmqvist 1997).
  * IPEA shift: modify the diagonal elements of B according to the active-orbital occupation numbers (Ghigo 2004). This definition depends on which orbital basis
    is chosen for the active space `[?]`.
* **Open shell.** The reference is a pure spin state and E_pq is spin-free, so the first-order wavefunction is automatically spin-adapted. The Fock uses the spin-averaged
  form (the IPEA shift exists to mitigate the systematic bias this causes for open shells). The existing engine already supports na ≠ nb.

### 2.2 FIC-NEVPT2

* The S matrix is the same as for CASPT2. H0 is the Dyall Hamiltonian. It is block-diagonal between classes, so each class needs only one
  generalized eigenvalue problem and no iteration.
* The K matrices of classes A and C need the 4-RDM×ERI, i.e. f3ca/f3ac, which already exist. The other classes need at most the 3-RDM.
* PC-NEVPT2 (Angeli 2002) uses the same subspaces as classes A to H here, including both products
  E_ri E_ab and E_ai E_rb for one core and one virtual orbital. Energies agree with ORCA's FIC-NEVPT2.

### 2.3 Multistate

* MS-CASPT2: build H_eff from each state's own CASPT2 wavefunction.
* XMS-CASPT2: first diagonalize F̂ in the model space to rotate the reference states, then use the same H0.
* QD-NEVPT2: Angeli 2004.
* All of these need **inter-state transition RDMs** (G1–G3, and transition versions of F3 or of the 4-RDM×ERI). The engine must support
  bra ≠ ket: replace T with E_pq|c_I⟩, and build V from |c_J⟩.

---

## 3. GPU design

1. **Active-space operator-string engine** (generalized from `make_dm123_f3`).
   * Input: one set of bra vectors T and any number of sets of V.
   * Output: ⟨E_sr T_pq | V_k⟩.
   * Built-in V: T itself, F̂T (CASPT2), Σ_j E_xj W_aj and Σ_j E_jx W_aj (NEVPT2), and
     transition versions.
   * Add a blocked mode for CAS(16,16): T and V are split into blocks over the second index, and the E operators are reapplied for each block.
2. **S/B matrices and linear algebra.** The n³×n³ blocks are only 8000² even at n = 20, so cupy `eigh` is sufficient;
   G3/F3 are about 0.5 GB each at n = 20.
3. **External classes (E, G, H and the external part of D).**
   * Integrals and σ vectors are computed on the fly on the GPU with DF (reusing the blocking of `GPUDF.lmo` and `fastdfmp2`).
   * Class H has o²v² amplitudes, which do not fit on one card for large molecules (about 157 GB at o = 100, v = 1400). Class H couples to E/G only through
     f_ti/f_at, and its diagonal elements are just orbital-energy differences, so it can be eliminated, leaving only "dressed" E/G
     equations. This is the supporting-subspace idea of Song–Martínez `[?]`. Classes G and E are handled in blocks as well.
     Decide after reading Song 2018/2020/2024.
4. **PCG solver.** Iterate in the orthogonalized basis. Each iteration's σ consists of the intra-class diagonal part plus inter-class coupling GEMMs.
   Convergence is judged by the residual and the Hylleraas energy (consistent with the quantities ORCA prints).
5. **Multi-GPU (later).** The engine's (r, s) loop can be split across GPUs, and the external classes in blocks over i or a.

---

## 4. Phases and acceptance

| Phase | Content | Acceptance |
|---|---|---|
| **R0** Foundations | Generalized engine (F̂T, transitions, blocks); brute-force reference (§5.1); input templates set up for exact ORCA comparisons | Engine agrees with explicit 4-RDM contractions from PySCF `fci.rdm` on random CI and Fock to 1e-12 |
| **R1** FIC-NEVPT2 | S for the 13 cases, linear-dependency removal, right-hand side, Dyall K matrices; single state | Agrees with the brute-force reference to 1e-10; agrees with ORCA FIC_NEVPT2 (NoRI, D3/D4TPre = 0) to 1e-8; SC part agrees with the existing `nevpt2_gpu` |
| **R2** CASPT2-D | Fock B matrix (G1–G3, F1–F3); no inter-class coupling | dE of each class agrees with the per-class CASPT2-D values printed by ORCA to 1e-8 |
| **R3** CASPT2 | Inter-class coupling, PCG, real/imaginary/IPEA shifts; both exact integrals and DF; closed and open shell | Agrees with the brute-force reference to 1e-10; agrees with ORCA FIC_CASPT2 to 1e-8 (IPEA 0 and 0.25, all shifts tested); CH₂ singlet/triplet, Cr₂ to test level shifts |
| **R4** Multistate | Transition RDMs, MS/XMS-CASPT2, QD-NEVPT2 (SC and FIC); SA-CASSCF reference | Agrees with ORCA MS/XMS/QD-NEVPT2 (NoRI) to 1e-8 |
| **R5** Scale | DF blocking and elimination of the external classes, CAS(16,16) blocking, after profiling move the remaining host einsums (a3–a25) to the GPU | Timing table (see below); memory curves |
| **R6** Integration | Register `caspt2` in `features.py`; add `refine='caspt2'` to `isc`; README and the results section of this document | ISC CH₂ workflow test passes |

Timing systems, covering organic molecules and transition metals (following the rule "optimizations must hold across different systems"):

* p-benzyne: CAS(10,10), (12,12), (14,14);
* ferrocene: CAS(10,10);
* Mn(CO)₅Br: CAS(8,8) (the ISC example), def2-SVP and def2-TZVP;
* spin states of an Fe(II) porphyrin model.

The comparison is against ORCA 6.1.1 CPU runs (32 and 128 cores, both RI and NoRI). The goal is that the CASPT2 time for CAS(14,14)
does not exceed the NEVPT2 time for the same CAS.

---

## 5. Validation

### 5.1 Brute-force reference in determinant space (tests only)

For tiny systems, e.g. H₂O/STO-3G, N₂/6-31G with frozen core, CH₂/6-31G, with no more than about 12 orbitals in total.

1. For each excitation operator of each case, build Ê_P|0⟩ explicitly in the FCI determinant space over **all orbitals**.
   E_pq is applied with PySCF's `fci` string utilities.
2. Compute S = ⟨Φ|Φ⟩, B = ⟨Φ|(F̂ − E0)|Φ⟩ and ⟨Φ|Ĥ|0⟩ directly, then solve.
3. Replacing F̂ by the Dyall Hamiltonian gives FIC-NEVPT2. Keeping only the diagonal block of each class gives CASPT2-D.

This gives a reference answer that does not depend on any formula derivation. Every class and every coupling block can be compared separately.

### 5.2 ORCA

* Always use NoRI, `D3TPre 0`, `D4TPre 0`, `NThresh` equal to our threshold, and the same frozen-core settings.
* Use the per-class CASPT2-D energies printed by ORCA to locate problems class by class.
* If an independent reference is also wanted, OpenMolcas can be installed from conda-forge. This is optional; whether to install it is your decision.

---

## 6. Risks and open questions

1. **Large volume of formulas.** S/B for 13 cases plus about twenty coupling blocks make derivation errors likely.
   The remedy is to compare every block with the §5.1 brute-force reference. Reference programs are used only to check conventions (thresholds, orbitals, the IPEA definition).
2. **Different conventions for the linear-dependency threshold.** ORCA actually uses 1e-6 on the unscaled metric (§8). This differs from Molcas and causes differences
   of order 1e-6 Eh. Thresholds must match for comparisons.
3. **The IPEA shift depends on the choice of active orbitals.** (Correction in §8: ORCA uses natural orbitals, not canonical orbitals.) Original plan: by default, follow ORCA and use each state's canonical orbitals
   (after diagonalizing the active block, rotate the CI with `transform_ci_for_orbital_rotation`). The general f_tu formulation is kept as an internal self-check.
4. **H/G/E memory for large molecules.** See §3.3. The scheme will be decided after reading Song–Martínez.
5. **CASPT2 analytic gradients are not part of this plan.** If CASPT2-level MECPs or optimizations are needed later, a separate
   plan is required (relevant literature in §7 P2).

---

## 7. Literature needed

Suggested location: `~/vibeqc/papers/mrpt2/`. All DOIs have been checked online, except those marked `[?]`.

**P0: required before starting R1–R3**

1. K. Andersson, P.-Å. Malmqvist, B. O. Roos, A. J. Sadlej, K. Wolinski, *J. Phys. Chem.* **94**, 5483 (1990). doi:10.1021/j100377a012
2. K. Andersson, P.-Å. Malmqvist, B. O. Roos, *J. Chem. Phys.* **96**, 1218 (1992). doi:10.1063/1.462209
   (S, B and coupling formulas for each case)
3. C. Kollmar, K. Sivalingam, Y. Guo, F. Neese, *J. Chem. Phys.* **155**, 234104 (2021). doi:10.1063/5.0072129
   (ORCA implementation, avoids high-order RDMs; ORCA is our reference)
4. C. Angeli, R. Cimiraglia, J.-P. Malrieu, *J. Chem. Phys.* **117**, 9138 (2002). doi:10.1063/1.1515317
   (spin-free SC/PC-NEVPT2 formulas)
5. G. Ghigo, B. O. Roos, P.-Å. Malmqvist, *Chem. Phys. Lett.* **396**, 142 (2004). doi:10.1016/j.cplett.2004.08.032 (IPEA shift)
6. N. Forsberg, P.-Å. Malmqvist, *Chem. Phys. Lett.* **274**, 196 (1997) (imaginary level shift; DOI not verified `[?]`)
7. B. O. Roos, K. Andersson, *Chem. Phys. Lett.* **245**, 215 (1995) (real level shift; DOI not verified `[?]`)

**P1: needed before R4 (multistate) and R5 (large systems)**

8. J. Finley, P.-Å. Malmqvist, B. O. Roos, L. Serrano-Andrés, *Chem. Phys. Lett.* **288**, 299 (1998). doi:10.1016/S0009-2614(98)00252-8 (MS-CASPT2)
9. T. Shiozaki, W. Győrffy, P. Celani, H.-J. Werner, *J. Chem. Phys.* **135**, 081106 (2011) (XMS-CASPT2; DOI not verified `[?]`)
10. A. A. Granovsky, *J. Chem. Phys.* **134**, 214113 (2011) (XMCQDPT2; DOI not verified `[?]`)
11. S. Battaglia, R. Lindh, *J. Chem. Theory Comput.* **16**, 1555 (2020). doi:10.1021/acs.jctc.9b01129 (XDW/RMS-CASPT2)
12. C. Angeli, S. Borini, M. Cestari, R. Cimiraglia, *J. Chem. Phys.* **121**, 4043 (2004). doi:10.1063/1.1778711 (QD-NEVPT2)
13. C. Angeli, R. Cimiraglia, S. Evangelisti, T. Leininger, J.-P. Malrieu, *J. Chem. Phys.* **114**, 10252 (2001). doi:10.1063/1.1361246 (original NEVPT2 paper, Dyall H0)
14. C. Song, T. J. Martínez, *J. Chem. Phys.* **149**, 044108 (2018). doi:10.1063/1.5037283 (supporting subspace + THC)
15. C. Song, T. J. Martínez, supporting-subspace version of XMS-CASPT2 (2020). doi:10.1063/5.0007417
16. C. Song, spin-free supporting-subspace XMS-CASPT2, *J. Chem. Phys.* (2024). doi:10.1063/5.0192478

**P2: optional**

17. C. Kollmar, K. Sivalingam, F. Neese, *J. Chem. Phys.* **152**, 214110 (2020). doi:10.1063/5.0010019 (CASPT2-K)
18. P. Celani, H.-J. Werner, *J. Chem. Phys.* **112**, 5546 (2000) (Molpro's RS2C; it can explain why Molpro and Molcas CASPT2 differ)
19. "Efficient multireference perturbation theory without high-order reduced density matrices", *J. Chem. Phys.* **153**, 164120 (2020). doi:10.1063/5.0023353 (arXiv:2008.00220; authors not verified `[?]`)
20. Review by A. Yu. Sokolov, "Multireference perturbation theories based on the Dyall Hamiltonian", arXiv:2401.11262
21. CASPT2 analytic gradients: MacLeod & Shiozaki (arXiv:1501.02780), Vlaisavljevich & Shiozaki (arXiv:1606.01273)

---

## 8. Progress (2026-12-04)

### 8.1 R0 done `[V]`

* `electrolites/mrpt2_ref.py`: brute-force reference in the all-orbital determinant space (FIC-CASPT2, FIC-NEVPT2,
  per-class CASPT2-D). Agrees with ORCA to ≤ 9e-9 (`tests/test_mrpt2_ref.py`). The **sign of the energy correction for real/imaginary level shifts
  is corrected to negative** (Hylleraas functional: V·c − ε|c|², V·c − ε² Σ c²/D) — the
  "Real/Im. shift correction" values printed by ORCA are all negative.
* `electrolites/mrpt2_sym.py`: spin-free operator algebra that reduces ⟨P|Ô|Q⟩ to active-space operator strings times external integrals.
  S, the CASPT2 H0 (81 class pairs, including coupling), the Dyall H0 and the right-hand side all agree with the brute-force reference to ≤ 2e-13
  (`tests/test_mrpt2_sym.py`). New `contract_terms`: contracts the reduced result directly with numpy/cupy einsum
  (δ merged into shared indices; with DF, (pq|rs) = Σ_P L L). Production code runs this; formulas are no longer written by hand.

### 8.2 R2 + R3 done: `electrolites/caspt2_gpu.py` `[V]`

`CASPT2(mc).kernel()`. The reference can be a CASSCF/CASCI from PySCF or from `casscf_gpu` (for SA, use `root`).

* Active strings (`active_strings`): with canonical active orbitals, F̂ = Σ ε_w E_ww is diagonal on determinants,
  so {1, E, EE, EEE, F, FE, FEE, EFE, EFEE} are all dot products or one GEMM per (r,s):
  ⟨T_pq|E_rs|V_k⟩, V ∈ {T, D·T}.
* The intra-class S and H0 − E0 depend on the external indices only through Δ = Σε_particle − Σε_hole. So the active matrices are computed once with `contract_terms` on an external "model space"
  (1–2 core/virtual orbitals, external Fock zero), then diagonalized per sub-case
  (A, C, D; distinct pairs and equal indices for B/F/E/G; the four kinds of H).
* The right-hand side and the coupling σ (f_ti, f_at, f_ai) are all `contract_terms` acting on the raw amplitude arrays.
  The coupled equations are solved with PCG in the orthogonal eigenbasis of each sub-case, starting from the CASPT2-D solution, and converge in 5–12 iterations.
* Exact integrals (small systems, full MO ERI) or DF (`GPUDF.lmo` gives L for each pair of spaces).

Validation (`tests/test_caspt2_gpu.py`, 0 failures):

| Comparison | Result |
|---|---|
| Brute-force reference, CH₄ CASCI(4,4) singlet/triplet | CASPT2-D per class ≤ 1e-15, coupled CASPT2 ≤ 1.5e-12, real shift (coupled), real/imaginary shift (CASPT2-D) ≤ 1e-12 |
| ORCA, CH₂ triplet CAS(4,4)/STO-3G | no shift 3.5e-9, real shift 0.2 2.9e-9, imaginary shift 0.2 3.5e-9, IPEA 0.25 −3.8e-7 |
| ORCA, CH₂ triplet CAS(4,4)/cc-pVDZ | no shift 7e-9, IPEA −7.0e-7 |
| ORCA, N₂ CAS(6,6)/cc-pVDZ | no shift 3.5e-9, IPEA 1.6e-6 (ORCA's own π orbital orientation is arbitrary) |
| ORCA FrozenCore (N₂ with 2 frozen, CH₂/cc-pVDZ with 1 frozen) | 5e-10, 8e-9 |
| DF vs exact integrals (same orbitals, JK-fit auxiliary basis) | 1.3e-5 |

Conventions clarified in the ORCA comparisons (all written into the module docs):

1. **Linear-dependency removal**: ORCA removes directions with eigenvalue < 1e-6 of the unscaled metric, independent of `NThresh`
   (the A/C rank of 194 for N₂ matches the "Skipped" count printed by ORCA; energy difference 5e-9). Default `metric='orca'`;
   `metric='molcas'` is the scaled metric at 1e-8 plus a norm threshold of 1e-10.
2. **Spin projection**: spin contamination of the determinant CI (~1e-7) leaks into near-zero directions. The triplet class A then differs by up to 1e-5 Eh,
   and the value jumps with the degree of CASSCF convergence. Before CASPT2 the CAS vector is projected onto the target spin (`spin_project`).
   After that it agrees with ORCA and no longer changes with the convergence threshold.
3. **IPEA**:
   * Active indices use **natural orbitals** (ORCA's final CASSCF orbitals), not canonical orbitals (difference 2e-5);
   * The shift is added on the diagonal of the raw functions, so the result depends on the raw basis: E and G use ± combinations (exact agreement); the distinct pairs of B and F use
     the plain basis, and the equal-index blocks drop duplicate functions (B, F differ by ≤ 4e-7; Molcas-style ± makes F differ by 2e-4);
   * Rotations of degenerate orbitals (the π of N₂) make the IPEA energy differ by 1e-5 between runs. The orientation is now fixed by occupation → Fock →
     second moment x²+2y²+3z², and after random rotations of the active space the results are bitwise identical.

Timing (A100-40GB, login node, DF): N₂ CAS(6,6)/cc-pVDZ 1.3 s, N₂ CAS(10,10)/cc-pVTZ 2.1 s,
benzene CAS(6,6)/cc-pVTZ (264 basis functions) 4.4 s.

### 8.3 R1 done: `electrolites/fic_nevpt2_gpu.py` `[V]`

`FICNEVPT2(mc).kernel()` gives FIC-NEVPT2 (= ORCA's FIC-NEVPT2 / PC-NEVPT2) and also
SC-NEVPT2 (`e_corr_sc`). Everything except H0 reuses `caspt2_gpu`: the first-order space, right-hand side, sub-cases,
linear-dependency removal, and the model space used for the intra-class matrices.

* The Dyall H0 has no inter-class blocks. With canonical core/virtual orbitals,
  ⟨P|H_D − E0|Q⟩ = ⟨P|H_act|Q⟩ − e_H⟨P|Q⟩ + Δ⟨P|Q⟩.
* `mrpt2_sym.dyall_terms` reduces ⟨P|H_act|Q⟩ to ⟨E H E⟩, ⟨E H E E⟩ and, in classes A and C, 4-E strings with ERIs.
  `fold_g4` rewrites the latter as 3-E strings plus ⟨E E Y⟩, ⟨E E Z⟩:
  Y_fx = Σ_y E_xy W_fy, Z_fx = Σ_y E_yx W_fy, W_fy = Σ (wz|fy) E_wz (these are the f3ca/f3ac intermediates of
  SC-NEVPT2). **No 4-RDM is needed**.
* `caspt2_gpu.dyall_strings`: all 6-index strings are ⟨T_pq|E_rs|V⟩, V ∈ {T, H·T, Y|c⟩, Z|c⟩} (Z dropped since §8.8)
  (H·T uses the GPU σ from `fci_gpu`).
* SC-NEVPT2 uses the same sub-cases but takes only one function per combination of external indices (the projection of H|0⟩):
  E2 = −Σ_e N_e² / Σ_k (b_k + Δ_e) v_ek². The projection needs almost the full range of the metric (the SC codes of PySCF and ORCA
  do not invert it), so SC uses its own eigenbasis with threshold `sc_thresh = 1e-10` (unscaled). With FIC's
  1e-6, class F of the second state of H₄ differs from ORCA by 1e-7.
* The CAS vector is not assumed to be an exact eigenvector of H_act: the H right next to |0⟩ is kept as a ⟨H E…⟩ string (`dyall_terms`
  defaults to `h_eigen=False`). Otherwise E2 of excited states with CI residual ~1e-6 differs by 1e-7 (found in the brute-force comparison
  for multi-root CASCI).

Validation (`tests/test_fic_nevpt2_gpu.py`, 0 failures; `tests/test_mrpt2_sym.py` now includes the folded Dyall blocks,
≤ 1.7e-13):

| Comparison | Result |
|---|---|
| Brute-force reference, CH₄ CASCI(4,4) singlet/triplet | per class ≤ 5e-17 |
| SC part vs PySCF `mrpt.NEVPT` | CH₄ 4e-16, CH₂ triplet cc-pVDZ 2e-9 |
| ORCA FIC-NEVPT2, STO-3G: CH₂ triplet CAS(2,2)/(4,4), H₂O CAS(2,2) | 2e-10, 6e-9, 5e-9 |
| ORCA FIC-NEVPT2, CH₂ triplet CAS(4,4)/cc-pVDZ | 1.1e-8 |
| ORCA FIC-NEVPT2, N₂ CAS(6,6)/cc-pVDZ, all electrons correlated / FrozenCore | 6e-9 / 6e-9 |
| DF vs exact integrals | 1.0e-5 |

* ORCA's FIC-NEVPT2 uses the same linear-dependency convention as its CASPT2 (unscaled metric, 1e-6). With the scaled
  metric, class F of CH₂ differs by 1.5e-5.
* Per-class energies differ from ORCA by up to 5e-8 (with cancelling signs; total energy ≤ 1.1e-8). The per-class CASPT2-D values differ by the same amount,
  and class H depends only on the orbitals, so this is a small difference between the CASSCF orbitals of the two codes, not a formula problem.
* On symmetric molecules the SC values depend on the orientation of degenerate core/virtual orbitals (the SC perturber functions are defined per external orbital and are
  not invariant under rotations of degenerate orbitals). On N₂, PySCF, `nevpt2_gpu` and this code differ pairwise by 5e-7–3e-6. FIC does not have this problem.

Timing (A100-40GB, DF): N₂ CAS(10,10)/cc-pVTZ 1.2 s, benzene CAS(6,6)/cc-pVTZ 1.7 s.

### 8.4 R4 done: `electrolites/mrpt2_multistate.py` `[V]`

* `MSCASPT2(mc)`: MS-CASPT2 (Finley 1998). Each state runs its own single-state CASPT2 (with that state's Fock and canonical
  orbitals); H_eff[I,J] = E_J δ_IJ + ⟨I|H|Ψ_J^(1)⟩, then symmetrized.
* `MSCASPT2(mc, xms=True)`: XMS-CASPT2 (Shiozaki 2011, single-state single-reference contraction, same as Molcas).
  First the state-averaged Fock is diagonalized in the model space to rotate the reference states; the H0 of every state uses the state-averaged density;
  H_eff[K,L] = ⟨K̃|H|L̃⟩ + ⟨K̃|H|Ψ_L^(1)⟩.
* `QDNEVPT2(mc)`: QD-NEVPT2 (Angeli 2004) in Van Vleck form, H_eff = diag(E) + (B + Bᵀ)/2,
  B[I,J] = Σ_μ ⟨I|H|μ_J⟩⟨μ_J|H|J⟩/(E_J⁰ − E_μJ). It uses SC perturber functions by default (= ORCA's
  `QDType QD_VanVleck`); `contraction='fic'` uses the FIC first-order wavefunction.
* The off-diagonal elements are all "inter-state right-hand sides" ⟨P_J|H|I⟩: `caspt2_gpu.transition_strings` (transition 1–3 RDMs) plus
  the same single-state `rhs_terms`, evaluated in the orbitals of J, with |I⟩ first transformed to the active orbitals of J (`CASPT2._uact`).
  `CASPT2.fock_dm_ao` can set the active density used to build the Fock (XMS uses the state-averaged one).

Validation (`tests/test_mrpt2_multistate.py`, 0 failures):

| Comparison | Result |
|---|---|
| Brute-force reference (full-space first-order wavefunction, ⟨I|H|Ψ_J^(1)⟩ with full-space σ), CH₄ three-root CASCI(4,4) | MS-CASPT2 4.5e-12, XMS-CASPT2 4.6e-12, QD-NEVPT2(FIC) 1.8e-13 |
| ORCA, CH₂ singlet SA-3 CASSCF(4,4)/cc-pVDZ, single-state CASPT2 / FIC / SC root by root | ≤ 2e-8 |
| ORCA QD-NEVPT2 (SC), CH₂ at two geometries, near-square H₄ SA-2 (off-diagonal 4e-3 Eh) | energies ≤ 2e-8; off-diagonal elements agree with the 6 decimals printed by ORCA |

* ORCA re-canonicalizes every state of a state-averaged reference ("canonical for each state"). We do the same by default,
  and agree root by root to 2e-8.
* ORCA 6.1.1's FIC_CASPT2 has no MS/XMS (`QDType` accepts only SC-NEVPT2; the value `XMS_CASPT2`
  gives an error under FIC_CASPT2), so MS/XMS-CASPT2 is compared only against the brute-force reference. For an external comparison, OpenMolcas can be installed.
* PySCF's SA-CASSCF lands on a higher solution than ORCA on H₄. The tests use a projected minimal-basis CASSCF as the initial guess.

### 8.5 R5 scale (partly done) `[V]`

**Coupling σ goes through cuTENSOR** (`mrpt2_sym.contract_terms`). The largest tensor in each term is handed directly to one cuTENSOR
contraction (beta = 1, accumulated into the result). The remaining small tensors are contracted first with einsum. This removes the transpose copies of o²v² tensors,
and no result-sized temporary arrays are created. For terms that lack an output index, the small tensors are computed first and then broadcast into the result. Outer-product-type terms fall back to einsum by a flop
criterion. Two parameters were added: `result=` accumulates in place, and `restrict=` restricts one index to a range
(needed for blocking class H).

**Setup and memory pool.** The sub-case index arrays are cached on the GPU (int32). The actual sub-cases are reused across `_subspaces` calls
(the SC pass does not rebuild them). Energy denominators are computed on the GPU. During a kernel run all allocations go through the CuPy memory pool:
gpu4pyscf hands blocks larger than 100 MB directly to cudaMalloc/cudaFree, and these two calls synchronize.

**Class H is blocked over virtual orbitals and eliminated from the equations** (`h_class='blocks'`). The default is `'auto'`: blocking switches on automatically when storing H would take more than half of the free
device memory.

* Elimination: x_H = −D_H⁻¹(v_H + C_HR x_R). PCG solves only the Schur-complement equations of the remaining classes,
  (A_RR − C_RH D_H⁻¹ C_HR) x_R = −(v_R − C_RH D_H⁻¹ v_H).
* Each σ sweeps over H once, in blocks over the first virtual index a. The right-hand side and C_HR x use `restrict` to compute only the current block. The H
  sub-cases (a<b or a=b, times i<j or i=j) apply W D⁻¹ Wᵀ elementwise by region on the dense block, and C_RH then maps the result back.
  None of the o²v² vectors of H is stored.
* Class H of FIC/SC-NEVPT2 is also summed directly in blocks. The H part of MS/XMS-CASPT2 and QD-NEVPT2 (transition right-hand side
  dotted with x_H) is also computed in the blocked sweep.

**Streaming active strings** (`caspt2_gpu._string_engine`). The V of ⟨T_pq|E_rs|V_kl⟩ is computed on the fly in blocks over kl
(T, D·T for CASPT2; T, H·T, Y, Z for Dyall), and the bra T is rebuilt for each block. So a whole family of n²×N_det vectors never has to be
stored at once (18.5 GB per family for CAS(14,14)). A small CAS fits in one block, and then it works as before.

**Orientation of degenerate core/virtual orbitals.** After the second moment x²+2y²+3z², the fourth moment x⁴+2y⁴+3z⁴ (separates δ pairs) and
a weighted AO operator (separates the rest, e.g. φ pairs) are used.

* Before, the orientation of the δ virtual orbitals of N₂ was random, and class F of SC-NEVPT2 differed by about 1e-7 between runs. It is now bitwise reproducible.
  FIC moved by 2e-8, only because of the linear-dependency threshold.
* PySCF's Srs(−2) differs by about 2e-6 between runs even with our orbitals and the CI converged to 1e-16 (from the orientation in its own
  canonicalization). The other classes agree with ours to 1e-9.

Validation (all four test files, 0 failures):

| Comparison | Result |
|---|---|
| All terms through cuTENSOR (`CUTENSOR_MIN = 0`) vs einsum: CASPT2 brute-force reference systems (with shifts), DF N₂; NEVPT2 DF N₂ | ≤ 1e-14 |
| Class H blocked vs stored: all ORCA systems (with real/imaginary/IPEA shifts, frozen core) and DF N₂, CASPT2 and FIC/SC-NEVPT2 | CASPT2 per class ≤ 6e-14 (DF N₂ 4e-13), NEVPT2 ≤ 1.3e-16 |
| Class H blocked: MS/XMS-CASPT2, QD-NEVPT2 (SC/FIC), distorted formaldehyde three-root CASCI(4,4), coupling 2–4e-5 Eh | H_eff ≤ 1.7e-13 |
| Streaming strings (forced multiple blocks) vs one block: random CI, CAS(6,6), (7,7), CASPT2/Dyall/transition strings | relative ≤ 1.4e-15 |

Timing (exclusive A100-80GB, the same CASSCF for both): naphthalene CAS(10,10)/cc-pVTZ, 412 basis functions, DF.

| | R4 | R5 |
|---|---|---|
| CASPT2 (13 PCG iterations) | 44.5 s (solve 35.1 s) | 6.3 s (solve 3.0 s) |
| FIC+SC-NEVPT2 | 7.7 s | 3.2 s |

The energies of the two agree to 1e-10. With class H blocked (32 virtual orbitals per block), the CASPT2 peak device memory drops from 21 GB to 12 GB,
and solve goes from 3.2 s to 5.2 s.

Active strings for CAS(14,14) (random CI, N_det = 1.2e7): CASPT2 75 s, peak 44 GB; Dyall
147 s, peak 50 GB. The old code had to store 3 families at once for CASPT2 (55 GB), and 4 families (74 GB) plus workspace for Dyall.

p-benzyne CAS(14,14)/def2-SVP end to end: 104 basis functions, DF, the reference is a GPU CASCI on RHF orbitals,
A100-80GB.

| | Time | Peak device memory |
|---|---|---|
| FIC-CASPT2 | 93 s (strings 72 s) | 45 GB |
| FIC+SC-NEVPT2 | 173 s (strings 148 s) | 50 GB |
| SC-NEVPT2 from `nevpt2_gpu` (for comparison) | 211 s | — |

The SC part differs from `nevpt2_gpu` by 2.0e-8, almost all of it in class C (PySCF's Sr(−1)′, 2.85e-8).

* The cause is CI convergence. With the default `conv_tol` of 1e-10 the residual threshold is 1e-5. PySCF's Sr formula assumes that the CAS vector is
  an exact eigenvector of H_act; we do not (§8.3).
* With the CI tightened to residual 1e-9, class C differs by 1.5e-11 and the total by 1.4e-9.
* Under the same CI tightening, our class C moved by only 1.2e-8, and PySCF's by 4.1e-8.

### 8.6 R6 integration `[V]`

* `features.py` registers `caspt2`, `fic_nevpt2`, `mrpt2_multistate`.
* The single-point correction of the `isc` workflow gains `refine='caspt2'` and `'fic-nevpt2'`. The CASSCF is exactly the same as for `'nevpt2'`
  (active space SOMO / AVAS CAS(N,N) / user-given, and the same S² penalty fallback), followed by FIC-CASPT2 or
  FIC-NEVPT2. `refine_options` gains caspt2_ipea, caspt2_shift, caspt2_imag_shift (default 0,
  i.e. the ORCA default) and caspt2_nfrozen / nevpt2_nfrozen. The output gains `e_pt2`, `pt2`. CASPT2 also reports
  the reference weight and the shift values used, and FIC-NEVPT2 also reports `e_sc_nevpt2`.
* Validation (`tests/test_isc_workflow.py`): at the CH₂ triplet minimum, the workflow's CASPT2 (IPEA 0.25) and
  FIC-NEVPT2 agree with hand calculations on the same CASSCF. The SC-NEVPT2 from the FIC pass agrees with `refine='nevpt2'`
  at all points. The barrier is given by the corrected energies.
* The existing `refine_active='avas'` case in the same test is flaky (3 failures in 5 runs). This is unrelated to this change
  (the CASSCF code has not been touched since c5631e5). The reasons are as follows.
  * The CH₂ singlet at the MECP uses CAS(6,6), with N = 6 taken from the AVAS count of the triplet. This needs 3 active virtual orbitals,
    but the singlet RHF has only 2 virtual orbitals with C 2p weight.
  * The weights tie at the cutoff (`avas_margin` = 2.6e-16), so the 3rd active virtual orbital is an arbitrary vector from eigh within the zero-weight degenerate
    block. It varies with the number of threads and similar factors.
  * The CASSCF then lands on different solutions (−38.9515 / −38.9413 Eh), or does not converge in 100 macro-iterations.
  * The fix needs a deterministic choice among the zero-weight orbitals (e.g. by orbital energy). That is a design decision on the ISC side.

### 8.7 Second round: the remaining items of the original §8.7 `[V]`

**XDW-CASPT2 / RMS-CASPT2** (Battaglia–Lindh 2020, `MSCASPT2(mc, xms=True, zeta=...)`).

* First do the XMS rotation, then MS-CASPT2 on the rotated states. Each state's Fock uses the dynamically weighted density
  D_K = Σ_L w_KL D̃_L, where w_KL = exp(−ζ d_KL²) / Σ_M exp(−ζ d_KM²), d_KL = ⟨K̃|H|K̃⟩ − ⟨L̃|H|L̃⟩.
* ζ → 0 is XMS-CASPT2. `zeta=np.inf` is RMS-CASPT2: each rotated state uses its own density, and only strictly degenerate states share the weight equally.
* ζ is in units of Eh⁻². Battaglia–Lindh recommend 50.

**MS-MR contraction for XMS-CASPT2** (Shiozaki 2011 Eqs. 6–10, the BAGEL default, `MSCASPT2(mc, xms=True, msmr=True)`).

* The first-order space is the union of the FIC functions E_P|M̃⟩ of all rotated reference states. H0 = Σ_N |Ñ⟩f_NN⟨Ñ| + QfQ, where f is the state-averaged Fock.
  The equation for state N is ⟨E_P L̃|f − E0_N|Ψ_N^(1)⟩ + ⟨E_P L̃|H|Ñ⟩ = 0, where E0_N = ⟨Ñ|f|Ñ⟩.
* The effective Hamiltonian is H_eff[M,N] = ⟨M̃|H|Ñ⟩ + (⟨M̃|H|Ψ_N^(1)⟩ + ⟨Ψ_M^(1)|H|Ñ⟩)/2 − δ_MN·shift·⟨Ψ_N^(1)|Ψ_N^(1)⟩.
* All states share the canonical orbitals of the state-averaged Fock, so the active Fock Σ ε_w E_ww is diagonal on determinants for every state.
  The union for each sub-case (m times as many functions as for a single state) is diagonalized only once. The states differ only in E0_N in the denominator.
* S and ⟨E_P M̃|f|E_Q L̃⟩ within the union are just the single-state formulas, with the strings replaced by transition strings.
  * `_half_transition_strings(bra, ket)` gives E, EE, EF, EEF, EFE, EEE, EEFE, F and the overlap.
  * The other half is obtained by transposition: FE = (EF^{LM})ᵀ, and likewise for FEE and EFEE.
  * `transition_active_strings` assembles them into a full set with leading (m, m) state indices.
* `contract_terms(pair=(bra, ket))` adds a leading state index to each string, so the right-hand side and the inter-class σ are contracted for all state pairs at once.
* All states are solved together in one PCG, each state with its own α, β.
* Class H is block-diagonal between states (S = δ, F = F_MM δ), so it is still eliminated in blocks. The denominator for state pair (N, M) gains an offset E0_M − E0_N.
* Only XMS (without ζ) is done. The IPEA shift raised `NotImplementedError` here, because IPEA depends on the density of each state (added with the state-averaged density in §8.8).

Validation (`tests/test_mrpt2_multistate.py`, 0 failures):

| Comparison | Result |
|---|---|
| Brute-force reference, CH₄ three-root CASCI(4,4): XDW solved state by state from the definition; MS-MR takes the union per class, orthogonalizes it and solves in the full space | XDW 9.3e-12 (off-diagonal weights 0.02–0.49), RMS 3.1e-12; MS-MR 9.2e-14, 1.2e-13 with real shift 0.2, CASPT2-D 1.4e-14 |
| Difference between MS-MR and SS-SR XMS | 4.6e-5 Eh, confirming that the two contractions really differ |
| Class H blocked vs stored: MS-MR with imaginary shift 0.1, distorted formaldehyde three-root CASCI(4,4) | H_eff 7.1e-14 (coupling 4.2e-5 Eh) |

**Active-string speedups** (`caspt2_gpu._string_engine`).

* **Transpose symmetry.** R_T[kl,s,r,pq] = R_T[pq,r,s,kl]. From [F, E_rs] = (ε_r − ε_s)E_rs it follows that
  R_D[kl,s,r,pq] = R_D[pq,r,s,kl] + (ε_r − ε_s) R_T[pq,r,s,kl].
  So only r ≤ s is computed, and `_transpose_fill` fills in the other half. The CASPT2 strings and the half-transition strings of the same state both use this symmetry.
* **One GEMM.** The V families are stacked into one (n_fam·kk, N_det) matrix, and ⟨T_pq|E_rs|·⟩ is computed for all families in one GEMM.
  V is written directly into this matrix (`_t_block(out=)`, `_apply_h(out=)`).
* **Block size.** Strings use at most 75% of free device memory (`STRING_MEMORY`), and all blocks have equal size.
* The Y and Z families of the Dyall strings have no such symmetry and get only the benefit of the merged GEMM (Z was removed in §8.8).
* Validation: against the old engine, with random CI, CAS(8,8), one block and forced multiple blocks, the difference is ≤ 1.4e-14.
  `tests/test_caspt2_gpu.py` adds a direct comparison against dense E_pq matrices on CAS(6,6): single-state strings 1.3e-15, transition strings 1.8e-15.

CAS(14,14) random CI (N_det = 1.2e7, A100-80GB, CuPy memory pool):

| | §8.5 | Now |
|---|---|---|
| CASPT2 strings | 75 s, peak 44 GB | 29 s, peak 47 GB |
| Dyall strings | 147 s, peak 50 GB | 113 s, peak 62 GB |

p-benzyne CAS(14,14)/def2-SVP end to end, same setup as §8.5. The energies are bitwise unchanged: CASPT2 E2 −0.7518489917;
FIC-NEVPT2 −0.7250400699, SC −0.7214423132.

| | §8.5 | Now |
|---|---|---|
| FIC-CASPT2 | 93 s (strings 72 s), 45 GB | 49 s (strings 29 s), 52 GB |
| FIC+SC-NEVPT2 | 173 s (strings 148 s), 50 GB | 139 s (strings 114 s), 62 GB |

Peak device memory is higher because the blocks are larger. Block size is set from free device memory, so on a 40 GB card the work is split into more blocks automatically.

**Sub-case indices built on the GPU** (`_subcases(..., xp=cp)`). At the size of naphthalene CAS(10,10)/cc-pVTZ (nc 29, nv 373):

* Class H drops from 0.91 s to 0.25 s, and class G from 0.45 s to 0.16 s.
* The index arrays are identical to the old ones, element by element.
* The MS-MR union sub-cases use the same code.

**Correction: L_vv was never built.** A hook recording the `_DFERI` calls shows that CASPT2 and FIC-NEVPT2 fetch only
L_aa, L_ac, L_ca, L_cc, L_va, L_vc. The (ai|bj)-type integrals of the external classes are all computed on the fly from L_va and L_vc.
The largest block is L_vc (nv·nc·naux). The sentence in the original §8.7 was wrong.

**Class G is not blocked and is still stored whole.**

* H can be eliminated from the equations because H is diagonal in its own sub-case basis and couples only to other classes.
* H and G couple through the core–active Fock f_ti. The block of H for its first virtual index a needs the elements of G in which a appears in either position (a↔b exchange).
* To eliminate G as well, the joint G+H block would no longer be diagonal and would need inner iterations. That would save nothing compared with the current approach.
* G is n/o times the size of H (n active, o core). On naphthalene CAS(10,10)/cc-pVTZ one G vector (± combined) is 0.32 GB.
  At 100 core orbitals, 1000 virtual orbitals and CAS(14,14) it is 11 GB, and PCG has to store about 5 such vectors.
* Going larger requires putting the G part of the PCG vectors in host memory (pinned) and moving it to the GPU block by block.

**ISC `refine_mecp` with `refine='caspt2'`** (`tests/test_isc_workflow.py`, runs only on GPU).

* The shifted HF surfaces are used to find the CASSCF(2,2) + FIC-CASPT2 crossing point. The system is the singlet/triplet pair of CH₂.
* Result: 3 points; the CASPT2 gap converges from 4574 cm⁻¹ to 6.8 cm⁻¹, and the end point is 0.203 bohr from the HF MECP.
* At the end point, both states were computed by hand with `caspt2_gpu` (CASSCF(2,2) on triplet ROHF orbitals, with an S² constraint for the singlet).
  The energies differ from the workflow's by 6.1e-10 Eh, and the gap is the same 6.8 cm⁻¹.
* There is no CASPT2 gradient, so a true CASPT2 MECP cannot be compared.

**The DF Fock always goes through `GPUDF`.**

* When the reference was a PySCF CPU DF CASCI, the code used to call its own get_jk, i.e. DF J/K on the host. Of the 10.8 s for Fe porphyrin FIC-NEVPT2, 7.4 s were spent there.
* Now it takes 3.3 s, with E2 unchanged. The same `GPUDF` also provides the right-hand-side integrals.
* References from `casscf_gpu` were already on the GPU and are not affected.

**Timing comparison with ORCA on CPU.**

Setup:

* ORCA 6.1.1 runs on one Perlmutter CPU node (2× EPYC 7763, 128 cores), with `%pal nprocs` 128 or 32, `NoFrozenCore`, and ORCA defaults otherwise.
  * NoRI means exact integrals.
  * RI means RIJCOSX + def2/J for CASSCF, and `TrafoStep RI` (def2-SVP/C) for PT2.
* We use the same ORCA CASSCF orbitals (exported with `orca_2json`) and run on one A100-80GB.
  * After import, the CASCI energy differs from ORCA by ≤ 3e-7.
  * DF uses def2-universal-jkfit.
* What is timed:
  * Ours is the wall time of the second `kernel()` call, excluding JIT compilation. The FIC-NEVPT2 column is the time for FIC and SC together.
  * ORCA's is "CASPT2 time" / "NEVPT2 time" from the output, excluding CASSCF.
* ORCA's PT2 stops with an error when CASSCF does not converge. To let all systems run, the CASSCF criteria were loosened to ETol 1e-5, GTol 3e-3.
* The ORCA inputs and outputs are in `$PSCRATCH/mrpt2_timing/<system>/`.

| System | Basis functions | CAS | ORCA CASPT2: NoRI 128 cores / 32 cores; RI 128 cores | Our CASPT2 | ORCA FIC-NEVPT2: NoRI / RI, 128 cores | Our FIC+SC-NEVPT2 |
|---|---|---|---|---|---|---|
| p-benzyne | 104 | (10,10) | 300 s / 45 s; 295 s | DF 1.6 s, exact 3.5 s | 21.9 s / 9.7 s | DF 1.5 s, exact 3.3 s |
| ferrocene | 221 | (10,10) | 736 s / 166 s; 797 s | DF 3.3 s | 70.1 s / 13.1 s | DF 1.7 s |
| Mn(CO)₅Br | 203 | (6,6) | 514 s / 101 s; 428 s | DF 2.2 s | 52.8 s / 7.4 s | DF 0.8 s |
| p-benzyne | 104 | (12,12) | — / 98 s; — | DF 4.2 s, exact 6.0 s | 66.9 s / 52.9 s | DF 6.8 s, exact 8.7 s |
| Fe porphyrin (quintet) | 427 | (6,5) | 2510 s / 789 s; 2392 s (all three unconverged after 50 iterations) | DF 106 s | 242 s / 19.5 s | DF 3.3 s |

Conclusions:

* **ORCA's CASPT2 is slower on 128 cores, not faster.** For all four systems, 32 cores are 3.2–6.7× faster than 128 cores. The speedups below are all relative to ORCA's fastest run.
* **CASPT2 is 23–50× faster; Fe porphyrin only 7× faster.** p-benzyne CAS(10,10) 28× (exact integrals 13×), CAS(12,12) 23× (exact 16×), ferrocene 50×, Mn(CO)₅Br 46×.
  * Fe porphyrin: ORCA stopped after 50 iterations without converging, with residuals of 3e-4 (NoRI) and 2e-3 (RI).
  * Our PCG converged to relative 1e-9 in 74 iterations (106 s), which is 7.4× faster than ORCA on 32 cores.
  * With `conv_tol=1e-6` it takes 36 iterations, about 55 s, which is 14× faster (see §8.8).
* **FIC-NEVPT2 is 6–9× faster** (vs ORCA RI on 128 cores). ORCA's FIC-NEVPT2 is non-iterative, and the RI version is fast on its own. Our column also includes the SC calculation.
* **Energies.**
  * Our DF differs from ORCA NoRI by 2.8–3.4e-4 (ferrocene, Mn; for Fe porphyrin both FIC-NEVPT2 and CASPT2 differ by 3.2e-4).
  * ORCA RI vs NoRI: 6e-4–1.3e-3 for FIC-NEVPT2, and 8e-3 (ferrocene) and 1.3e-2 (Mn) for CASPT2. However, ORCA's RI run reoptimizes the CASSCF with RIJCOSX, so E0 also changes by 2–9e-4.
  * On p-benzyne CAS(10,10), our DF differs from exact integrals by 1.8e-5 (CASPT2) and 2.5e-5 (NEVPT2).
* **On unconverged CASSCF, ORCA differs from us much more.** On the GTol 3e-3 orbitals above, comparing exact integrals: for p-benzyne CAS(10,10), CASPT2 differs by 1.0e-5 and FIC-NEVPT2 by 4.2e-5; for CAS(12,12), by 5.1e-6 and 9.0e-6 respectively.
  * Setting D3TPre/D4TPre to 0 changes ORCA by only 1e-7.
  * With the CASSCF tightened to GTol 1e-7 and D3TPre = D4TPre = 0, CASPT2 differs by 7.8e-8, FIC-NEVPT2 by 2.6e-7, and E0 by 3.1e-8. The remaining difference is at the precision of the json-exported orbitals (orthogonality 6e-8).
  * Our formulas do not assume the Brillouin condition, and the brute-force comparison with a CASCI reference agrees to 1e-12. So ORCA's PT2 probably relies on conditions that hold at CASSCF convergence `[?]`.
* Mn(CO)₅Br originally used CAS(8,8), and ORCA's CASSCF oscillated between two active spaces (±7 mEh).
  * Cause: in the MP2 natural orbitals, the three t2g orbitals (occupations 1.874–1.888) and the three paired orbitals (0.125–0.136) have clear gaps on both sides, but the 4th pair (1.931 / 0.059) is nearly degenerate with the neighboring orbitals (1.936 / 0.058).
  * After switching to CAS(6,6) with these 6 orbitals, the CASSCF converged in 138 s starting from MP2 natural orbitals.

### 8.8 Third round: the items left in §8.7 (2026-12-05) `[V]`

Commits 717831e and 4e73ea3. `tests/test_caspt2_gpu.py`, `test_fic_nevpt2_gpu.py`, `test_mrpt2_multistate.py`, `test_mrpt2_sym.py`
and `test_isc_workflow.py` all pass (0 failures).

**PCG: Hylleraas energy and a looser default tolerance.**

* E2 is now the Hylleraas functional E2 = v·x − x·r, where r is the residual of the equations the PCG solves.
  * The error is second order in the error of x. The old v·x was first order.
  * The formula also holds with class H eliminated: the total E2 is linear in x_R through the reduced right-hand side
    v_R − C_RH D_H⁻¹ v_H, so r is the residual of the reduced equations.
* With a real or imaginary shift, the reported energy is the unshifted Hylleraas functional at the shifted solution x_s.
  * That functional is not stationary at x_s (its gradient there is −2·shift·x_s), so the shift terms −shift·|x|² and −ε²Σx²/D keep a first-order error.
  * It is corrected to first order with x_s − x ≈ r/den, the preconditioner in place of the inverse. Class H's share of this correction is left out.
* Defaults:
  * `conv_tol=None` means 1e-6 relative to |v|, or 1e-7 when a real or imaginary shift is set (`CASPT2.pcg_tol()`).
  * The multistate drivers keep 1e-9 (`mrpt2_multistate.MS_CONV_TOL`, which `options` can override). The off-diagonal ⟨I|H|Ψ_J^(1)⟩ is linear in the error.
  * Per-class energies and the norm |x|² are also only linear in the error; the tests compare those at 1e-10.
* The PCG keeps four vectors (x, r, p, Ap) and updates them in place:
  * z = r/den exists only one class at a time;
  * den is D itself when there is no shift;
  * the old code also held old and new copies while updating.
  * Ferrocene with H stored (amplitudes 0.36 GB): peak GPU memory 8.13 → 6.35 GB, five amplitude-sized arrays fewer.

Tolerance scan: the systems of the §8.7 table, DF, A100-40GB. Each entry gives PCG iterations, then the error of the Hylleraas E2, then (in brackets) the error of the old v·x. Errors are against conv_tol 1e-10.

| System | 1e-8 | 1e-7 | 1e-6 | 1e-5 | 1e-4 |
|---|---|---|---|---|---|
| p-benzyne CAS(10,10) (11 it at 1e-10) | 9; 1e-16 (4e-10) | 7; 1e-14 (2e-8) | 6; 3e-13 (2e-8) | 5; 1e-11 (6e-7) | 4; 3e-10 (4e-9) |
| ferrocene (23 it) | 18; 0 (7e-11) | 15; 1e-14 (1e-8) | 12; 2e-12 (7e-10) | 10; 8e-11 (3e-8) | 7; 2e-8 (3e-5) |
| Mn(CO)₅Br (16 it) | 12; 0 (3e-11) | 10; 2e-14 (9e-10) | 8; 2e-12 (4e-8) | 6; 3e-10 (1e-7) | 5; 4e-9 (1e-5) |
| Fe porphyrin (81 it, 141 s) | 68, 114 s; 0 (3e-10) | 50, 86 s; 3e-14 (1e-9) | 36, 64 s; 2e-13 (4e-8) | 19, 38 s; 4e-11 (6e-7) | 16, 33 s; 2e-8 (3e-6) |

With a shift (errors against 1e-11, without / with the first-order correction):

| System | shift 0.2, 1e-7 | shift 0.2, 1e-6 | imag. 0.1, 1e-7 | imag. 0.1, 1e-6 |
|---|---|---|---|---|
| ferrocene | 2.0e-10 / 7.7e-11 | 2.5e-10 / 3.4e-11 | 1.5e-11 / 2.5e-12 | 2.8e-11 / 4.8e-11 |
| Mn(CO)₅Br | 6.9e-10 / 9.3e-12 | 1.2e-8 / 1.4e-9 | 1.1e-11 / 4.8e-12 | 1.8e-10 / 1.0e-10 |
| Fe porphyrin | 3.5e-10 / 1.8e-11 | 8.5e-9 / 1.8e-11 | 2.4e-10 / 6.7e-11 | 2.8e-9 / 7.2e-10 |

* At the new default every case is within 2e-12 Eh unshifted and within 8e-11 Eh with a shift.
* Fe porphyrin unshifted: 36 iterations instead of 74 at 1e-9 (§8.7), about half the solve time.
  * With shift 0.2 it converges in 14 iterations even at 1e-11.
  * The slow unshifted convergence comes from near-singular denominators, which a shift lifts.

**Dyall strings: the Z family is gone.**

* `fold_g4` transposes every term that would fold to Z.
  * ⟨c|A B E_yx W_fy|c⟩ = ⟨c|W_fy E_xy B† A†|c⟩, for real c and orbitals; W_fy† = W_fy because (wz|fy) = (zw|fy).
  * Folded again, the pair arrives as E_xy W_fy, which is a Y string ⟨B† A† Y_fx⟩, plus 3-E terms from the commutators.
  * The diagonal Dyall blocks had one Y and one Z string in all; now both are Y strings.
  * `fold_g4(z_ok=True)` keeps the old form.
  * The brute-force check (`test_mrpt2_sym`, Dyall H0 folded, all blocks) is unchanged at 1.1e-13.
* `dyall_strings` therefore stacks three V families (T, H·T, Y) instead of four.
  * T, which has the transpose symmetry, is computed for r ≤ s only (`_string_engine(nsym=1)`). For r > s the GEMM covers only H·T and Y.
* Symmetry for H·T or Y does not exist without the 4-RDM:
  * transposing ⟨T|E_rs|H T⟩ leaves ⟨T|[H, E_rs]|T⟩, a 4-E string whose W is not next to |c⟩;
  * [H, E_kl]|c⟩ = Z_kl − Y_lk + one-body terms only trades Z for the family E_kl H|c⟩, at the same cost.
* Block lengths: `_string_blocks` picks the V-block and T-block lengths that minimize the modeled traffic, n_Vblocks · n_Tblocks · (4 c_T + n_R c_V) vectors.
  * Every (V block, T block) pair costs n² applications of E_sr and n² GEMMs, all memory bound.
  * The old fixed 60/40 split rounded the V block down to a multiple of n.
  * CAS(14,14) on 40 GB: 7 → 5 V blocks; on 80 GB: 3 → 2.
* Profile, CAS(14,14) Dyall strings before the block change (A100-40GB, 142 s): excitation applications (E_sr on T blocks, the Y build, T rebuilds) 66 s in 8428 calls, the H·T σ 11 s, and GEMMs plus the W build most of the remaining 66 s.

CAS(14,14), random CI, both versions on the same A100-40GB (the §8.7 numbers were on an 80 GB card):

| | Committed (c6e5bdc) | Now |
|---|---|---|
| CASPT2 strings | 45.1 s | 45.1 s |
| Dyall strings | 159.8 s, peak 34 GB | 110.2 s, peak 38 GB |

**Class G.** It is still one GPU vector per PCG array.

* Its own H0 block is diagonal, as H's is.
  * G couples to H through f_ti within the same virtual pair, and to the other classes too.
  * Eliminating G together with H would need the joint G+H block of every virtual pair, which is dense: 2 n_c n_a + n_c².
* The workable route is host-resident (pinned) G vectors in the PCG, with G's inter-class σ computed a block of virtuals at a time, as for H. Not done.
* Sizes:
  * Fe porphyrin/def2-SVP (n_c 90, n_a 5, n_v 332): G is 0.4 GB, H 7.1 GB (H in blocks).
  * About ten amplitude-sized arrays remain at the PCG peak: raw right-hand side, D, v, reduced v, x, r, p, Ap, and σ's raw input and output.
  * So on 80 GB, G reaches the limit at about n_v²·n_c·n_a ≈ 7e8 (e.g. n_c 100, n_a 10, n_v ≈ 850).

**MS-MR with the IPEA shift (2026-12-06; user decision: use the state-averaged density).**

* Definition (`_MSMR`, our own; no program offers MS-MR with an IPEA shift):
  * sh_l = ipea/2 [Σ_into D_pp + Σ_out (2 − D_pp)], with D the state-averaged active density (the one the common Fock operator is built from), in its natural orbitals (`ipea_basis`).
  * It multiplies the norm² of the label-l part of a function, |Σ_M x_Ml E_l|M̃⟩|²: B[(M,l),(N,l)] += sh_l S[(M,l),(N,l)] for every state pair.
  * This form is invariant to rotations among the reference states. Adding the shift only on the diagonal M = N is not invariant, and dilutes the shift where the states' functions overlap.
* Single-state CASPT2 gained `ipea_density='fock'`: the IPEA shift from the density the Fock operator is built from (`fock_dm_ao`, the state average in XMS). The default `'state'` keeps each state's own density, as ORCA does for a single state.
* Validation (`tests/test_mrpt2_multistate.py`, 0 failures):
  * One state alone equals single-state IPEA-CASPT2, itself checked against ORCA: 0 and 2.1e-14 Eh for roots 0 and 2 of the CH₄ CASCI(4,4). IPEA moves those E2 by 2.6e-4 and 3.2e-3.
  * H in blocks vs H stored, distorted formaldehyde: H_eff 2.6e-13.
* Caveat, measured: with three states, MS-MR and SS-SR XMS differ by 1.8e-3 Eh with IPEA 0.25 (same state-averaged IPEA density; 1.7e-3 with each state's own), against 4.6e-5 without the shift.
  * The difference is spread over every class with active indices (A, C, D 3–6e-4 each on the excited states), and MS-MR is always lower.
  * Cause: the single-state shift already depends on the raw functions. In the union, one determinant-space function can come from different labels on different states, which carry different shifts.
  * So the multistate result is a convention more than a prediction. `_MSMR` logs a warning when the shift is on.
* XDW with MS-MR stays undefined. XDW gives each state its own Fock operator, while MS-MR rests on one common Fock and one canonical basis for all states.
  * Battaglia–Lindh's XDW uses state-specific (SS-SR) contraction, which is what `MSCASPT2(zeta=...)` does.
* MS-CASPT2 / QD-NEVPT2 in `isc` stays unconnected: the two states at an MECP have different spins, so each state's single-state theory is enough.

### 8.9 Not done yet

* Class G is stored whole on the GPU (see §8.8 for the sizes and the host-resident route).
* MS-MR with XDW weights needs a definition first; MS-MR with the IPEA shift is a convention of ours that differs from SS-SR XMS by 2e-3 Eh on CH₄ (§8.8).
* The CAS(14,14) Dyall strings (110 s on 40 GB) remain the largest cost of FIC-NEVPT2 there.
  * Most of it is n² applications of E_sr per (V block, T block) pair for the H·T and Y families, which have no transpose symmetry.
