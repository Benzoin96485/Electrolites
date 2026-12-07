# Kinetics of spin-flip (spin-forbidden) reactions: coverage of the ORCA calculations SPINKS needs, and work plan

First draft 2026-12-02 (c863de5), updated the same day: the cores of SI1, SI2 and SI3 are implemented
and validated (§0.1, §4.1). Several problems in SPINKS and NAST are described in §0.2.

The reference is SPINKS: Barzinmehr, Okafor, Pinto, Bellert, *J. Chem. Theory Comput.* 2026,
doi:10.1021/acs.jctc.6c01615. The PDF and SI (Part S1, S2) are in `~/vibeqc/papers/spin-inversion/`,
together with the P0 literature of §8. Three other sources were also consulted:

* the SPINKS repository `github.com/Hamed-Barzinmehr/SPINKS`: README, LICENSE, and the
  ORCA templates of the Mn example;
* the NAST repository `github.com/svarganov/NAST` (MIT): §2, §7.1 and §8 of
  `doc/NAST_Manual_v2.pdf`;
* this repository's `main` (55e1ce5), GPU4PySCF 1.8.1 / PySCF 2.13.0 /
  pyscf-properties 0.1.0 / geomeTRIC 1.1 in `barw-dev`, and `$PSCRATCH/g4pver/1.9.2`.

Markers follow KT §0: `[V]` means confirmed by reading the source or by running it; `[?]` means inferred, and must not be relied on.

---

## 0. Conclusions

1. **This repository already has nearly all of the time-consuming electronic-structure calculations in SPINKS, mostly on the GPU.**
   * Geometry optimization, analytic Hessians and frequencies/thermochemistry of the two spin states all
     exist in RKS/UKS versions. DF and open-shell Hessians also have Electrolites acceleration.
   * Gradients and Hessians of both states at the MECP also exist. Here SPINKS uses ORCA's
     `SurfCrossNumFreq` for a numerical Hessian, which takes 6N gradients per state; we use the analytic Hessian directly.
   * ROHF/UHF references, Pipek–Mezey localization (`lo_gpu`) and CASCI on ROHF orbitals
     (`casscf_gpu` + `fci_gpu`) also exist.
2. **What is really missing is three pieces, plus some glue code.**
   * **(a) An MECP optimizer between different spin states** (the n−1 crossing seam). GPU4PySCF's
     `nac/mecp.py` only handles conical intersections of same-spin TDDFT states (n−2); the `'n-1'` branch
     simply does `raise NotImplementedError` in both 1.8.1 and 1.9.2 `[V]`.
   * **(b) Spin–orbit coupling (SOC).** This needs the Breit–Pauli SOMF effective one-electron operator and
     spin-tensor transition densities between CASCI states of different S, which together give the M_S-resolved
     SOC matrix. The whole PySCF/GPU4PySCF stack has **no CASCI–SOC code at all**. What exists: CPU SOMF
     (exact four-center) and AMFI in the g-tensor / ZFS modules of pyscf-properties, and the libcint
     integrals `int1e_pnucxp`, `int2e_p1vxp1`, `int3c2e_pvxp1` `[V]`.
   * **(c) Post-processing for nonadiabatic statistical theory**, i.e. the NAST/effhess set: effective
     Hessian, reduced mass along the reaction coordinate, Landau–Zener/weak-coupling (Airy) probabilities,
     density of states from direct counting plus a classical rotor, k(E), k(T). This is pure numpy work on the CPU, and the stack has none of it.
3. **SOC and the kinetics post-processing do not depend on the MECP optimizer. They can be built and validated first on fixed geometries.**
   SPINKS itself ran the same comparison on Varganov's published rubredoxin MECP geometry; this separates
   geometry differences from electronic-structure differences. The critical path is
   **SI2 (MECP) → SI5 (MECP vibrational data) → SI6 (full workflow)**. SI1 (kinetics) and
   SI3 (SOC) run in parallel with it.
4. **Licenses limit what can be reused.**
   * The SPINKS LICENSE is "All rights reserved": private, internal, research use only, no
     redistribution. So **not a single line of its code may be copied into this repository**; this repository is on GitHub and may be public.
     Its output data also stay in `$PSCRATCH` only and do not go into the repository.
   * NAST, effhess and pyMECP are MIT. They can be run directly as oracles; porting them only requires keeping their copyright notices.
5. **The GPU gain is concentrated in two places: MECP optimization and the MECP Hessian.** The former needs
   gradients of both states at every step; for the latter, ORCA is numerical and we are analytic. SOC is
   computed once, at one geometry, and the cost of CAS(2,2) is almost entirely in the SOMF integrals.
   Get it right on the CPU (libcint) first, profile, and only then decide whether to write a GPU kernel (SI7).

### 0.1 Done (branch `plan/spin-crossing`, code in `electrolites/isc/`)

| Module | Content | Validation `[V]` |
|---|---|---|
| `kinetics.py` (SI1) | LZ/WC probabilities, rovibrational density of states, N(E), k(E), k(T), the three SOC representations | `vib='nast', parity='nast'` agrees with NAST (compiled with full-precision output) item by item: ρ, P, k(E), k(T) max relative difference 1e-11 (difference in the WC Airy implementation), k(T) 3e-14; same for the SPINKS Mn example. Closed-form checks: direct counting = exhaustive enumeration, Laplace transform = harmonic-oscillator partition function, integral of ρ_rot = classical Q_rot, LZ/WC = their physical forms, = TST when P≡1 |
| `seam.py` (SI1) | Lagrange effective Hessian, reduced mass along the reaction coordinate, |Δg|, ḡ, transverse frequencies, principal moments of inertia | H_eff = curvature of E₁ along the seam (quadratic model surface + Richardson, 1e-13); with SPINKS's weights, constant 5140.48 and mass table, the 76 transverse frequencies of the Mn example differ by 4e-8 (= the printed digits of the NAST input), μ, |Δg|, ḡ differ by 1e-15 |
| `soc.py` (SI3) | SOMF operator (exact / RI-SOMF(1X) / 1e); M_S-resolved complex matrix between CASCI states; CASCI via `casscf_gpu` + `fci_gpu`; active space: ROHF SOMOs, UHF natural orbitals (UNO), AVAS (metal d shell) or user-given; `sa_casscf`: SA-CASSCF orbitals with one state per spin (SI8 ②); SO-ECP for 4d/5d | Against ORCA 6.1.1 (ROHF first, then MORead + CASSCF maxiter 1): CH₂ S/T, C1 H₂CO S/T, C1 H₂CN D/Q, C₂H₄ T/quintet, three operators, every complex matrix element differs by ≤ 1e-3 cm⁻¹ (ORCA prints only three decimals), phases differ only by an overall sign; **converged SA-CASSCF** (the same ORCA input without maxiter 1): CH₂, H₂CN average energy differs by ≤ 8e-10 Eh, every matrix element by ≤ 4e-4 cm⁻¹; SO-ECP (physical check): ²P splitting of Br, I within 10 % of experiment, J = 3/2 lies lower |
| `somf_gpu.py` (SI7) | J/K of exact SOMF (`int2e_p1vxp1`) as one GPU4PySCF J/K: the original basis set plus a set of Cartesian derivative functions (l−1, l+1 shells with the same exponents) | relative difference to libcint 1e-13; rubredoxin site (389 AO) 63 s → 16 s; on the GPU by default from 200 AO up |
| `mecp.py` (SI2) | n−1 MECP: Newton along the gap direction + BFGS in the tangent space (Harvey gradient in SQP form), PySCF/GPU4PySCF scanners | CH₂ RHF/UHF def2-SVP: converges in 9 steps to gap 1e-12; C–H, ∠HCH differ from ORCA `SurfCrossOpt TightOpt` by 2e-5 Å, 0.004°; GPU4PySCF and CPU differ by 4e-8 bohr |
| `nast_io.py`, `orca_io.py` | NAST input/output tables, ORCA `.hess`, `.engrad`, SOC tables | used in the tests above |
| `electronic.py` (SI4) | method/state description (ORCA B3LYP = `b3lyp5`, D3 = `d3bj`, def2 ECP only for Z > 36); robust SCF (DIIS → level shift 0.5 → Newton, automatic restart on internal instability, RHF→UHF external instability only logged); geomeTRIC optimization with ORCA `TightOpt` criteria; analytic Hessian with grid response (§0.2 item 7); point group and symmetry number; Kabsch alignment | CH₂ HF/def2-SVP, both minima vs ORCA 6.1.1 `TightOpt Freq`: E differs by 6e-11 Eh, frequencies by ≤ 0.05 cm⁻¹; Mn(CO)₅Br singlet minimum vs SPINKS's ORCA 5.0.4: geometry RMSD 0.0014 Å, max difference of the 78 frequencies 0.9 cm⁻¹, ZPE differs by 4 cm⁻¹ |
| `workflow.py` (SI5, SI6) | The full chain: minima of both states (imaginary modes: displace along the mode and reoptimize) → interpolation scan → MECP (several initial guesses can be added, the lowest is taken; saddle points on the seam are displaced along the imaginary mode and reoptimized) → analytic g/H of both states at the MECP and seam analysis → ROHF + CAS SOC → k(T). Each step restarts from checkpoints keyed by an input fingerprint, and the MECP step can also resume partway through; `report.txt`, `results.json`, two NAST inputs in SPINKS style; `python -m electrolites.isc.workflow input.json workdir [--plots]` | CH₂: MECP differs from ORCA `SurfCrossOpt` by 5e-5 Å / 0.003°, MECP transverse frequencies from `SurfCrossNumFreq` by 0.56 cm⁻¹, μ, \|Δg\|, ḡ relative difference ≤ 6e-7; k(T) from running NAST on the exported NAST input differs from our NAST-convention k(T) by 4e-14; a rerun does no SCF; changing the temperature recomputes only the kinetics; the MECP resumes from its checkpoint. Mn(CO)₅Br see §4.2 |
| `active.py` (SI8) | fixed-count AVAS: the same minao projection as PySCF, doubly occupied and virtual blocks diagonalized separately, SOMOs always active (PySCF `openshell_option=3`); selection by count (n_occ, n_vir) or by threshold; `margin` = weight difference across the cut; natural occupations of the active orbitals and weights of the selected AOs | threshold mode gives the same CAS and the same active space as PySCF AVAS (RHF/ROHF, threshold 0.1/0.2/0.5, subspace singular values 1 − 1e-8); the workflow's CAS(N,N) NEVPT2 on CH₂ differs from a manual calculation (fixed-count AVAS + CASSCF + NEVPT2) by < 1e-7 Eh |
| `zhu_nakamura.py` (SI8) | Zhu–Nakamura probabilities, sloped (LZ type) and peaked (NT type), ported from NAST's `zn_*.f90` (MIT, copyright notice kept); linear model (the one-dimensional local diabatic potentials given by the MECP's \|Δg\|, ḡ, i.e. the model behind NAST's LZ/WC formulas), so every workflow run has k_ZN; turning points of the linear model in closed form, phase integrals by 128-point Gauss–Legendre after the substitution x = (1 − cos t)/2 (30 times faster than grid search + adaptive quadrature, difference < 1e-5); `coupled_channel_sloped`: exact numerical solution of the sloped linear model (renormalized Numerov coupled channels, as a reference) | vs NAST (`zn = .true.`, the manual's thiophosgene T₁→S₀ example, 4500 grid points) per grid point 7.8e-9 (using NAST's Simpson integration and the Stokes phase it computes, §0.2 item 13); the adiabatic a², b² of the linear model equal NAST's LZ/WC diabatic parameters (1e-8); comparison with the exact coupled-channel solution and with WC in §4.5 |
| `plots.py` (SI6, optional) | one PNG per panel: interpolation scan, MECP convergence (one for the gap, one for the energies), P(E), Arrhenius plot | generated in the CH₂ test |
| SI8 extensions (`kinetics.py`, `workflow.py`, `refine_dlpno.py`) | **Magnetic field**: Zeeman-split crossings (each reactant component goes through its own crossing, averaged over the Zeeman populations; single passage = NAST 2.0's LZM, double passage is the default); **isotopes/KIE**: `Workflow.isotopologue` swaps masses in the stored Hessians and recomputes frequencies, moments of inertia, seam analysis and point group, with no electronic structure; **single-point correction** (`refine` step): `'nevpt2'` (each state's own CASSCF + SC-NEVPT2, active space SOMO / AVAS / user-given) or `'command'` (any program with JSON in and out, e.g. `refine_dlpno.py` calling DLPNO-CCSD(T0), `electrolites.dlpno`), E_X is the average of the two states at the MECP; `refine_active='avas'` uses one balanced CAS(N,N) at all points and for both states, each state starting from its own ROHF/RHF; **high-level MECP** (`refine_mecp=True`, `mecp_refined` step): MECP search on the shifted DFT surfaces E_s^DFT + δ_s, with δ_s the high-level minus DFT difference at the current point, iterated until the high-level gap < `refine_mecp_tol_cm1`; crossing-point analysis, SOC and single-point correction are then all done at this point; **Zhu–Nakamura**: k_ZN alongside k_LZ, k_WC; **product-level floor**: for an uphill crossing, the LZ, WC, ZN probabilities are zero below the lowest product level (E + ZPE) (§0.2 item 17); warnings in the log and report when CASSCF does not converge or the two states differ by more than 1000 cm⁻¹ at the MECP | B = 0 double passage = LZ with the effective coupling (7.8e-15); NAST LZM: B = 0 differs by 2.8e-15, B = 200 T differs by 7.6e-15 after emulating the offset of NAST's third crossing (item 12); own-mass KIE = 1 (4e-16); CD₂ frequencies satisfy the Teller–Redlich product rule (1e-8); NEVPT2 vs ORCA 6.1.1 SC-NEVPT2 (NoRI, no frozen core) differs by 3e-9 Eh (triplet), 1.4e-6 (singlet); NEVPT2 in the AVAS active space vs a manual calculation (AVAS + CASSCF + NEVPT2) differs by 2.5e-9 Eh; when the command protocol recomputes the workflow's own SCF, energies differ by 5e-13 and rates by 1e-9 |

Tests: `tests/test_isc_{kinetics,seam,soc,mecp,workflow,gpu,zn}.py`. With `NAST_EXE` (full-precision NAST) and
`SPINKS_EXAMPLES` (SPINKS's `examples/`) set, the NAST comparisons and the SPINKS-example comparisons also run;
the GPU parts need `module load cudatoolkit/12.9`.

### 0.2 Problems found while checking against the SPINKS examples `[V]`

Recomputing item by item from the complete ORCA 5.0.4 outputs of the 11 examples in the SPINKS repository and from the NAST source found the following.
All of them affect the results, so our implementation **does not copy them**; instead, a parity mode keeps the ability to reproduce them.

1. **The vibrational density of states of NAST (and of SPINKS, which copies it) is not a multimode direct count.** `vidos.f90` places, for each
   mode, only that mode's own overtones k·ν_j, and none of the combination levels between different modes; the manual says "direct
   counting". For the Mn example (78 modes) at 300 K, Q_vib = 31, where the harmonic oscillator gives 1.34×10⁷;
   ρ_vib(9746 cm⁻¹) = 1 /cm⁻¹, where direct counting gives 1.2×10²⁰. R and X use the same wrong DOS, so the errors
   partly cancel in k(T): with Beyer–Swinehart counting, the Mn k(T) is 3.0 times larger at 300 K and 1.7 times larger at 350 K,
   while k(E) differs by more than ten orders of magnitude. This is very likely why, in §8 of the NAST manual, NAST's own low-energy
   k(E) differs strongly from Harvey–Aschi. **Direct counting is the default** (grid estep/100, Q_vib differs from
   the harmonic-oscillator product by 3e-5); `vib='nast'` reproduces NAST.
2. **When the reference state is high spin, SPINKS's effective-Hessian weights are swapped.** It always uses
   (|g_HS|·H_main + |g_LS|·H_other)/(|g_LS|+|g_HS|), which is H_eff only when main (the reference state) is low spin.
   In 4 of the 11 examples the reference state is high spin (Co(OAc)⁺, rubredoxin(1−) D/sextet,
   rubredoxin(2−) S/quintet and T/quintet): their published frequencies can all be reproduced to
   4e-8 with the "swapped weights". The correct H_eff moves the lowest few modes by 25–45%, and the spectra of Co and rubredoxin(2−) S/Q
   also contain an extra spurious imaginary frequency (which is dropped, so the mode count is also one lower). As a result, k_LZ(300 K) of rubredoxin(2−) T/Q differs by
   a factor of 2 (direct-count DOS) or by 10% (NAST DOS). We use the Lagrange form
   H_eff = (1−λ)H₁ + λH₂, λ = g₁·Δg/|Δg|², which does not depend on how the states are labeled; `weights='norm'` gives
   SPINKS's norm weights (slots assigned by gradient, not by reference state).
3. **SPINKS's SOC job does not use ROHF orbitals.** Its input is `! ROHF ...` plus `%casscf`, with no
   `MORead`: ORCA therefore does no SCF (`HFTyp CASSCF`) and does CASCI (maxiter 1) directly on the model-potential
   guess orbitals. In the Mn example, at the same geometry and with the same basis set, a separate ROHF triplet run gives
   −4552.9054 Eh, while the CAS(2,2) triplet in the SOC job is −4552.0146 Eh, 0.89 Eh higher; for a CAS(2,2) triplet on the ROHF
   SOMOs the two should be equal. So its published SOC values are values on the guess orbitals, and
   cannot be reproduced with ROHF orbitals. We implement what the paper describes (CASCI on ROHF orbitals), and use
   a two-step ORCA job (ROHF → MORead CASCI) as the oracle.
4. **In the Mn example, the MECP and the subsequent gradients do not use the same singlet.** The singlet in `SurfCrossOpt` is
   broken-symmetry UKS (⟨S²⟩ = 0.40), while the singlet of Engrad/SurfCrossNumFreq is closed-shell RKS,
   1.2 mEh higher. So at the "MECP" the two states differ by 281 cm⁻¹, g_LS and H_LS do not belong to the state whose crossing
   was found, and g₁, g₂ are not collinear (this is also why the Lagrange and norm weights differ by 0.1 cm⁻¹ on Mn).
   Our workflow keeps the orbitals of the MECP optimization at the MECP, and checks the gap and ⟨S²⟩ (SI5/SI6).
5. **Others:** rubredoxin(1−) D/sextet and rubredoxin(2−) S/quintet have ΔS = 2 and zero first-order SOC,
   yet SPINKS still outputs these two channels (with zero rate); the transverse spectrum of rubredoxin(0) S/quintet has
   an imaginary frequency of −576 cm⁻¹, so that point is not a minimum on the seam. SPINKS's I_A,I_B,I_C are back-computed from the
   rotational constants ORCA prints (5 significant digits), relative error ~5e-5; we compute them directly from the geometry.
6. **NAST's own conventions** (kept in parity mode): k(T) is not multiplied by the reaction-path degeneracy, only k(E) is;
   the WC truncation keeps the first grid point with P > 1 (SPINKS zeroes from that point on); the −2/3, −1/3 in the WC formula
   are single-precision constants; the MECP rotational DOS is one grid point shorter than the grid; `effective_number_of_states.out`
   prints N/AUTOCM.
7. **Grid-response terms of the DFT analytic Hessian: GPU4PySCF has them, but they are off by default; `isc/` now turns them on by default.**
   (What was written here before, "GPU4PySCF/PySCF have no grid-response terms", was wrong.) The RKS/UKS Hessians of GPU4PySCF 1.8.1 and of PySCF
   both implement the second derivatives of the grid (points and Becke weights moving with the atoms); the switch is
   `hessobj.grid_response`, default `False`. Electrolites's `fastgridresp` (B9,
   `docs/README_fastgridresp.md`) has already fused the most expensive part, `get_d2weight_dAdB`, into a CUDA kernel, and
   `fastxchess` falls back to the original path when it is on. Gradients likewise: `grad.grid_response`, off by default.
   When it is off, the Hessian is not the second derivative of the energy: with the default grid level 3 it violates the translational sum rule
   Σ_B H_AB = 0, with the error concentrated on the diagonal blocks of heavy atoms and roughly isotropic — the Br block of Mn(CO)₅Br is off by
   1.88 Eh/bohr², the Mn block by 0.32, and frequencies shift by up to 274 cm⁻¹ (the Br block of HOBr 0.24, shift 10 cm⁻¹);
   the error disappears on finer grids (level 5 0.15, level 7 0.003). HF Hessians involve no grid.
   Validation (`$PSCRATCH/spin_crossing/wf_dev/gridresp/`):
   * HOBr, B3LYP5/def2-SVP, DF, grid level 3, `small_rho_cutoff=0`: with it on, the sum rule is
     2.5e-9 (RKS) / 5e-9 (UKS); the difference from the finite-difference Hessian of grid-response gradients is 1.0e-5 / 2.8e-6,
     and the frequency difference 0.036 / 0.009 cm⁻¹. The old sum-rule correction (H_AA = −sym(Σ_{B≠A} H_AB)) differs by
     6e-5 / 8e-5; the finite-difference Hessians of gradients without and with grid response themselves differ by 1.9e-4.
   * Mn(CO)₅Br (B3LYP5-D3BJ/def2-TZVP, the two minima of run3): sum rule 1.88 → 8.6e-9;
     compared with the sum-rule correction, max frequency difference 0.53 cm⁻¹ (singlet) / 1.31 cm⁻¹ (triplet), ZPE difference
     0.9 / 0.6 cm⁻¹; singlet vs SPINKS's ORCA frequencies, max difference 1.01 cm⁻¹, mean 0.46 (corrected version
     0.92 / 0.45). Time 5.0 → 7.0 s (singlet), 7.8 → 10.1 s (triplet), 30–40 % more.
     Rerunning the whole chain (`run4_gr/`) changes the threshold by only 1.3 cm⁻¹ and k(300 K) by 5 % (§4.2).
   * Ni(CH₃)(OH)(CO)⁺ doublet/quartet minima (UKS, def2-TZVP), against the five-point
     finite-difference Hessian of grid-response gradients: the grid-response version differs by 1.3e-4 / 3.1e-5 (frequencies 0.42 / 0.15 cm⁻¹), the sum-rule
     correction by 7.0e-4 / 2.6e-4 (2.9 / 1.5 cm⁻¹, ZPE off by 5.6 / 2.4 cm⁻¹) (§4.3).
   * Grid response of the gradient: at the Mn singlet minimum the gradient differs by 3.7e-5 Eh/bohr (below the `TightOpt`
     gmax of 1e-4), at 7 % more time; re-running `TightOpt` with it moves the geometry by only 0.0003 Å, energy difference 1.5e-8 Eh.
     So the gradients in `isc/` (optimization, MECP) keep the GPU4PySCF default and leave it off.
   `electronic.hessian(grid_response=True, sum_rule=False)` is now the default;
   `Spec.hessian_grid_response` (default `True`) and `Spec.hessian_sum_rule` (default
   `False`, the old correction) can be changed. Changing them changes the fingerprints of three steps, the minima, the MECP (when following saddle points) and the crossing point,
   which then need recomputing. **Since 2026-12-02 it is on by default across the whole repository** (user decision): `gridresp_on` in `patch_all()`
   makes GPU4PySCF's RKS/UKS Hessian objects (DF, solvent, QM/MM inherit it) start with
   `grid_response = True`; `ELECTROLITES_GRID_RESPONSE=0` restores the original default
   (`docs/README_gridresp_on.md`). For this, its cost was cut once more (`fastgridresp` B9b:
   the sum over cells in the second derivative of the Becke weights became one GEMM; B9c: the per-atom loop over Fock derivatives became batched
   GEMMs, with the intermediates of a batch kept in one reused workspace): the whole Hessian with grid response relative to without, penicillin V
   ×1.84 → ×1.30, Cu macrocycle UKS ×1.57 → ×1.25, taxol ×1.27 → ×1.08.
8. **In SPINKS's Mn(CO)₅Br example, the triplet "minimum" and the MECP are both saddle points.** ORCA's own
   triplet Hessian has an imaginary frequency of −145.8 cm⁻¹; the effective Hessian at the MECP has one transverse imaginary frequency (ORCA
   −83.7 cm⁻¹, ours −103 at the same geometry), which SPINKS dropped. After our workflow displaces along the imaginary modes:
   the triplet minimum is 3.5 kcal/mol below that saddle point (which with our method converges in 8 steps, imaginary frequency −144.9 cm⁻¹); the seam minimum is
   4.0 kcal/mol (1402 cm⁻¹) below ORCA's MECP (reconverged with our method). The ZPE-corrected threshold drops from SPINKS's 13100 cm⁻¹
   to 11894 cm⁻¹, and SOC changes from 167 cm⁻¹ to 257 cm⁻¹ (item 3). At 300 K, k_LZ in the NAST convention
   changes from 2.8e-15 s⁻¹ to 2.2e-12 s⁻¹, and with the direct-count DOS it is 2.0e-9 s⁻¹ (§4.2).
9. **Near the MECP, the closed-shell singlet has an RHF→UHF instability.** The broken-symmetry UKS
   singlet of Mn(CO)₅Br is 330–350 cm⁻¹ below RKS, with ⟨S²⟩ of 0.40–0.44. The workflow keeps the closed-shell singlet, consistent with
   SPINKS's `SurfCrossOpt` in this example, and flags this in the log and report.
10. **Minima and MECPs are local solutions, and there may be more than one.** For Mn(CO)₅Br started from the singlet minimum,
    the triplet optimization falls into a C1 minimum 3.9 kcal/mol higher, and the following MECP also lands on a seam minimum
    5.1 kcal/mol higher; neither has an imaginary frequency, so this cannot be detected automatically. The workflow offers three tools:
    `xyz_high` gives the high-spin state its own starting point, `mecp_guesses` adds MECP initial guesses (the lowest one is taken),
    and a warning is issued when the crossing point lies below a minimum, because that shows this "minimum" is not the lowest. SPINKS has
    the same limitation: its ORCA optimizations keep the symmetry throughout and end on saddle points.
11. **SPINKS's SOMO-CAS misses the main coupling of the rubredoxin(0) T/Q crossing.** Neutral Fe(SCH₃)₄
    is formally Fe(IV), d⁴: the 4 SOMOs of the quintet ROHF are 4 Fe 3d orbitals, and the 5th d orbital mixes strongly with the sulfur lone pairs
    (the quintet UHF natural orbitals contain a pair with occupations 1.27 / 0.73), so it is not in CAS(4,4). CAS(4,4)
    gives 15.07 cm⁻¹ on our ROHF and
    12.44 on another ROHF solution that ORCA 6.1.1 converges to at the same geometry; SPINKS gives 202.6 on the model-potential guess orbitals (§0.2 item 3). With the whole d shell plus this Fe–S
    pair of orbitals in the active space, all results are in 420–675 cm⁻¹: UNO CAS(6,6) 670.0 (ORCA two-step job
    669.1), 673.6 on SA-CASSCF orbitals (gradient not converged to 1e-6); AVAS (Fe 3d) CAS(6,6) 423.6 on ROHF orbitals, and
    629.0 on SA-CASSCF orbitals (the average energies of the two SA-CASSCF solutions differ by 0.7 mEh). k_LZ(300 K) changes from
    3.9e5 (SOMO) to 7.3e7 s⁻¹; with H_eff of a few hundred cm⁻¹ the LZ probability is already close to saturation, so the rates for 423.6 and
    673.6 differ by only 7 %. For Fe(III) (1−, d⁵) the SOMOs are the whole d shell, and for Fe(II) (2−, d⁶)
    CAS(4,4) lacks only one doubly occupied d orbital: in these two cases SOMO-CAS and AVAS SA-CASSCF differ by only 1 % and
    13 % (§4.4). SOC for transition metals should use `soc_active='avas'` or `'uno'`, preferably together with
    `soc_orbitals='sa-casscf'`.
12. **NAST 2.0's magnetic-field LZM (`sp = .true.`) reads the density of states at the wrong position for the third crossing.** In `rate.f90`,
    the singlet → triplet M' = +1 crossing (at E_X + gμ_B B/2) uses `dosX(i−j+1+binX3)`, i.e. ρ_X with
    binX as origin plus an offset of binX3: the transverse density of states as a whole is binX3 − binX grid points too high. At B = 0
    the offset is zero and we differ from NAST by 2.8e-15; at B = 200 T the difference is 9.7 %, and after emulating this offset on our side it is
    7.6e-15 (`compare_lzm` in `tests/test_isc_kinetics.py`). Our implementation
    (`kinetics.zeeman_rates`) takes each crossing's own threshold as its origin.
13. **NAST's Zhu–Nakamura Stokes phase is wrong (uninitialized variables).** In `math_functions.f`,
    `cgamma` uses `IF (X1 .LT. 0)` to decide whether to take the reflection formula, but X1, Y1 are assigned only when the real part is negative;
    ZN calls it with a purely imaginary argument iδ/π, so it reads uninitialized variables. In the NAST built here it takes
    the reflection branch, returns arg Γ(−z) = −arg Γ(z), and also writes the uninitialized X1, Y1 (~1e-309) back into the caller's
    argument, turning δ/π into 0: φ_S becomes arg Γ(iδ/π) − π/4 instead of
    −δ/π + (δ/π) ln(δ/π) − arg Γ(iδ/π) − π/4 (π/4 versus −π/4 as δ → 0). A small Fortran program
    (`wf_dev/zn/ftest/t.f90`) reproduces atan = −1.49388 at y = 0.13494, and the overwritten argument.
    This affects the sloped case for b² > 0 (above the middle of the gap) and the peaked case for E > E_b; in the manual's example P differs by at most
    0.062. `stokes_phase(nast_cgamma=True)` reproduces it (parity); the default uses the correct phase.
14. **Three more ZN issues in NAST:** in the peaked case with γ → 1 (R_t = R_b), NAST uses
    a² = (E₂″ − E₁″)/(4μΔE), whereas the correct limit is (E₂″(R_b) − E₁″(R_t))/(4μΔE²) (`nast=True`
    keeps NAST's); for a < 1, NAST reads a table `omega_grid_small_aa` and adds a correction, but this file is not in its
    distribution (we do not add it, and issue a warning). The golden-section search for R_t (the top of the lower adiabatic surface) in the peaked case
    (`minimize_func` in `zn_param.f90`) has two errors: it uses the second derivatives at the two ends of the interval to decide whether to search for a minimum or a maximum,
    but on both sides of the top the lower adiabatic surface still has the positive curvature of the diabatic surfaces, so it searches for a minimum, and R_t stops at an interval end
    x_c ± 10⁻⁴; in the maximum-search branch the interval update also goes the wrong way. With R_t wrong, γ > 1 and a² < 0 (for the SOC 5 cm⁻¹
    example a² = −7.3×10⁷, correct value 1.42×10⁶), and every grid point is NaN — all three of our peaked examples (SOC 5,
    50, 200 cm⁻¹) behave this way as is. With both errors fixed (`wf_dev/zn/nast_peaked_fix.py`), R_t, R_b
    agree with ours to 2e-9 bohr, γ to 1e-10, a² to 4e-5 (ΔR is only 1.9e-4 bohr); in the SOC 5 example the grid points with E < E_b differ from `nast=True` by ≤ 2.3e-7
    (relative 6e-4), while E > E_b is still NaN; in the SOC 50 example the values that `zn_prob_peaked` computes for the grid points with E < E_t
    agree with ours (first point 1.31688e-7), but every grid point written out is still NaN, for a reason not tracked down. NAST's
    peaked intermediate region takes about 14 s per grid point (8 million QUADPACK calls), and the SOC 200 example did not finish in 50 minutes.
15. **NAST's sloped (LZ-type) ZN formula is inaccurate at weak coupling.** Compared with the exact coupled-channel solution of the sloped linear model
    (`tests/test_isc_zn.py`, §4.5): for a² ≲ 4, ZN is within 25 % (WC is off by 30 % to a factor of 60);
    for a² = 450 it is within 16 % above the crossing point and in the deep-tunneling region, but slightly below the crossing point (b² between −15 and −0.5)
    it is only 0.38–0.57 of the exact value; on the HF crossing of CH₂ (a² = 1.3×10⁶) ZN is only 0.013–0.67 of the exact value,
    while WC (first-order perturbation) differs from the exact value by < 2 %. So sloped crossings with a² > 10 use k_WC (noted in the report).
    The peaked (NT-type) formula is identical term by term to MESMER's ZN implementation (Shchepanovska et al., SI of arXiv 2101.10796),
    and agrees with WC at weak coupling (4–12 % point by point, 0.6 % in k(T)).
16. **Why the Mn(CO)₅Br singlet CASSCF does not converge: an unbalanced active space.** The CAS(8,6) or (10,7) selected by AVAS (Mn 3d, threshold 0.2)
    has more doubly occupied than virtual orbitals: the two e_g* virtual orbitals turn into the
    CO π* partners of two t₂g orbitals, and the remaining active doubly occupied orbitals have occupations 1.9993–1.9998 and Mn 3d weight of about 0. They are nearly
    redundant with the core orbitals, rotations between them and the core barely change the energy, and CASSCF therefore wanders (|g| 1e-3–1e-2,
    E ±1e-4) and never converges. In addition, at the singlet geometry the triplet ROHF falls into a high solution (−4285.8603 vs
    −4285.9713 Eh), where AVAS selects CAS(8,7), not comparable with the other points. Fix: a balanced CAS(N,N) (every
    active doubly occupied orbital has a virtual partner), each state starting from its own ROHF/RHF, and the same N at all points
    (`refine_active='avas'`; by default N is the larger of the two states' AVAS electron counts at the MECP). On Mn,
    CAS(8,8) converges at all four points; a warning is issued when an active natural occupation falls outside (0.002, 1.998). In the CH₂ test, the
    singlet at the MECP (where the two spins are degenerate) without a penalty function occasionally did not converge in 100 steps and stopped on another solution (once in four
    runs: the two states differed by 172 cm⁻¹ at the MECP instead of 5407); now a non-converged run is also redone once with an S² penalty function (all six
    runs since then passed, but none of those six hit non-convergence again, so the redo path has not actually been triggered).
17. **For an uphill crossing (product above reactant), the forward calculation of NAST/SPINKS puts tunneling at energies where there are no product states.**
    WC (and ZN) are nonzero everywhere below the threshold; if the lowest level of the product (E + ZPE) is above that of the reactant, transitions at energies below it
    have no final state. §3.1 of the NAST manual requires `rev = .true.` for this case (take the higher-energy state as reactant, and compute both
    directions in one run); SPINKS does not do this. Mn(CO)₅Br (singlet → triplet, product level
    12211 cm⁻¹ above the reactant, 316 above the threshold of 11896; k_LZ(300 K) 1.87e-9 → 2.69e-10, k_WC 1.1e-9 → 0) and CH₂ (triplet → singlet) are both uphill. In the MP2-corrected
    CH₂ workflow, the product level of 7103 cm⁻¹ is above the threshold of 6963: k_WC(300 K) drops from 1.8e6 to 1.8e-6 s⁻¹, k_ZN from
    9.8e4 to 1.1e-6, k_LZ from 2.1e-5 to 5.9e-6 — twelve orders of magnitude of "tunneling" are all such unphysical transitions.
    Now the LZ, WC, ZN probabilities are zero at all grid points below `Crossing.floor_cm1` (the workflow takes the product-minus-reactant difference in E + ZPE, using corrected energies when refining)
    (`Options.floor`, on by default; `parity='nast'` unchanged); the report states
    the product level and whether it is above the threshold.

---

## 1. Which ORCA calculations SPINKS actually runs

Sources: Figure 1, "Materials and Methods" and Steps 1–12 of the paper; the templates come from the repository's
`examples/Spin_Inversion_Mn_byp_Br_CO3_zero_singlet_triplet/step1_orca_input_templates.txt`.
The ORCA keywords in the table were all checked word for word against the SI and the input files of the examples `[V]`; the examples use
B3LYP D3 def2-TZVP (ORCA 5.0.4).

| SPINKS step | ORCA job | Keywords | What SPINKS takes from the output |
|---|---|---|---|
| 1 minima | Opt+Freq for each of the two spin states (paper B3LYP-D3/def2-TZVP; script default PBE/def2-TZVP) | `! {method} {basis} TightSCF SlowConv Opt Freq`, `%scf MaxIter 1500 SOSCFStart 0.01 LevelShift 0.5` | energies, frequencies, ZPE, rotational constants; reference state chosen by E+ZPE |
| 1 interpolation scan | single points of both states on a 10-point linear Cartesian interpolation between the two minima | `! {method} {basis} TightSCF SlowConv` | the point with the smallest gap as the MECP initial guess |
| 1 MECP | `SurfCrossOpt` (Harvey type) | `%mecp Mult {mult_other} end` | MECP geometry |
| 2 orbitals | ROHF **at the HF level** for the high-spin state at the MECP, and UHF+UNO | `! ROHF {basis}`, `! UHF {basis} UNO` `[?]` | SOMOs (default active space); or a larger active space from the UNO occupations |
| 2 localization | Pipek–Mezey localization of the SOMOs and Mulliken populations | — | analysis only (to judge metal-centeredness) |
| 2 SOC | the paper says CASCI on ROHF orbitals; the actual input has no `MORead`, and ORCA does CASCI on the model-potential guess orbitals (§0.2 item 3); SOMF, QDPT | `! ROHF {basis}`, `%rel SOCType 3; SOCFlags 1,4,3,0; SOCMaxCenter 4`, `%casscf maxiter 1; mult 1,3; nroots 1,1; nel 2; nOrb 2; rel dosoc true end` `[V]` (SI Part S2 p. S24) | M_S-resolved SOC matrix elements (real and imaginary parts) |
| 3 gradients | Engrad for each state at the MECP | `Engrad` | g₁, g₂ |
| 5 Hessian | numerical Hessian for each state at the MECP | `SurfCrossNumFreq` | H₁, H₂; rotational constants and symmetry number of the MECP |
| 4, 6–12 | no ORCA calculation | — | effective Hessian, μ⊥, LZ/WC, DOS, k(E), k(T), report, NAST input |

**Settings to match during validation.** All three must be confirmed in our own ORCA outputs `[?]`:

* ORCA's `B3LYP` uses VWN5. PySCF 2.13's `'B3LYP'` is libxc 402, i.e. VWN-RPA, the same as
  Gaussian `[V]` (`pyscf/dft/libxc.py:171`). To match ORCA, use `'B3LYP5'`.
* ORCA's `D3` means D3BJ.
* ORCA 5/6 turns on RIJCOSX by default for hybrid functionals.

---

## 2. Coverage map: status of each calculation in GPU4PySCF + Electrolites

`G:` means GPU4PySCF 1.8.1 in `barw-dev`; `P:` means PySCF 2.13.0; `E:` means this repository.

| Calculation | Status | Existing modules (all `[V]`) | Notes |
|---|---|---|---|
| SCF of both spin states (RKS/UKS, DF or direct) | ✅ GPU | G `dft/rks.py`, `uks.py`; E `patch_all()` (`fastjk`, `fastk`, `fastxc`, `fastdf`…) | SCF convergence for transition-metal systems relies on level shift and Newton, and on E `stability` (covers UHF/UKS internal and external instabilities) to confirm the lowest solution |
| D3(BJ) energy, gradient, Hessian | ✅ | G `grad/dispersion.py`, `hessian/dispersion.py` | via pyscf-dispersion |
| Geometry optimization | ✅ GPU | G `geomopt/`; P `geomopt/geometric_solver.py` + geomeTRIC 1.1 | |
| Analytic Hessian at minima, frequencies, ZPE, rotational constants, symmetry number | ✅ GPU | G `hessian/rks.py`, `uks.py`; E `fastxchess`, `fastdfhess*`, `_dfhessip_u` (`docs/OPENSHELL_HESSIAN.md`); P `hessian/thermo.py` (`harmonic_analysis`, `rotation_const`, `rotational_symmetry_number`) | upstream ROHF/ROKS Hessians give wrong results, and E `guards` makes them raise an error, so UKS is used (ORCA's default for mult>1 is also UKS) |
| Single points of the interpolation scan | ✅ | scanner | glue |
| **MECP optimization (different spins, n−1)** | ❌ | G `nac/mecp.py` has only the TDDFT n−2 (Bearpark–Robb–Schlegel); geomeTRIC 1.1 has a penalty-function MECI engine `ConicalIntersection` that can take a custom engine (`geometric/prepare.py:89-118`), but it notes "not tested with customengine" | → **SI2** |
| Gradients of both states at the MECP | ✅ GPU | G RKS/UKS gradients; E `fastgrad`, `fastdfgrad`; ROKS via E `rohf_grad` | |
| Hessians of both states at the MECP | ✅ GPU, and better than SPINKS | same as the "minima" row | the analytic Hessian holds equally at non-stationary points; ORCA needs 6N gradients per state |
| HF-level ROHF, UHF | ✅ GPU | G `scf/rohf.py`, `uhf.py` | |
| UNO (UHF natural orbitals) and analysis of their occupations | ◐ | P `mcscf/addons.py:311` `make_natural_orbitals` | glue |
| PM localization of SOMOs, Mulliken populations | ✅ GPU | E `lo_gpu` (`PipekMezey`, optional `pop_method`) | analysis only |
| CASCI on ROHF orbitals, two spin multiplicities | ✅ GPU | E `casscf_gpu.CASCI`, `fci_gpu`; `tests/test_casscf_gpu.py` has used an ROHF reference (O₂ triplet) | both multiplicities must be on the same set of orbitals (no biorthogonalization needed); low-spin state via `fix_spin_` or `spin=` |
| **SOMF operator h^SO (AO, 3 components)** | ❌ GPU / ◐ CPU | SOMF in pyscf-properties `prop/gtensor/uhf.py` (`get_jk` computes the exact four-center `int2e_p1vxp1` with `direct_mapdm`), AMFI, Koseki effective charges; libcint has `int1e_pnucxp`, `int2e_p1vxp1`, `int3c2e_pvxp1` | → **SI3** |
| **Spin-tensor TDMs between CASCI states of different S, M_S-resolved SOC matrix** | ❌ | P `fci` has only `trans_rdm1s` within the same (nα, nβ) sector | → **SI3** (take a common M sector, then apply the Wigner–Eckart theorem, see §3.2) |
| Effective Hessian, projection, μ⊥, MECP transverse frequencies | ❌ | — | → **SI1** (NAST effhess equations 7.1–7.4) |
| LZ/WC, DOS, k(E), k(T), WC truncation, channels split by M_S | ❌ | — | → **SI1** (NAST equations 2.1–2.13) |
| Workflow orchestration, report, NAST input export | ❌ | — | → **SI6** |
| SO-ECP for 4d/5d metals (beyond the scope of SPINKS) | ❌ | P has `ECPso` integrals (`gto/moleintor.py:472`); G has scalar ECPs | → SI8 |

---

## 3. Technical notes on the three gaps

### 3.1 MECP (n−1)

* **Algorithm: Harvey effective gradient + BFGS.** Reference: Harvey et al., TCA 1998; ORCA `SurfCrossOpt` and
  NAST pyMECP are both of this kind.
  * Effective gradient: G = (E₁−E₂)·x̂ + [g₁ − (g₁·x̂)x̂], where x̂ = (g₁−g₂)/|g₁−g₂|.
  * Four convergence criteria: the gap, the RMS and maximum of the effective gradient, and the RMS and maximum of the step. They are set to ORCA's
    defaults so that the geometries can match.
  * GPU4PySCF's n−2 code hands geomeTRIC the average energy together with an effective gradient that is **inconsistent** with it, and this breaks the trust-region
    logic. So n−1 does not take this route; it has its own BFGS (pyMECP does the same).
* **One SCF scanner per state.** Each step uses the previous step's orbitals as the initial guess, runs a
  stability check when needed, and monitors ⟨S²⟩ to keep the UKS solution from jumping to another state.
* **The gradients of the two states are independent and can run in parallel on two GPUs of the same node.** Note that an srun step must set
  `CUDA_VISIBLE_DEVICES` inside the step.
* **Alternative route: geomeTRIC's penalty-function MECI** (Levine–Coe–Martínez 2008). Its objective function
  and gradient are consistent, so it converges robustly; but the point where it stops is still separated from the true seam by a small gap that depends on σ, α.
  It is suitable as an initial guess or a cross-check.
* **Interface:** register an inverse check in `features.register` that asserts that upstream `nac/mecp.py`
  still raises for `'n-1'`. If upstream ever implements it, we will know.

### 3.2 SOC (SOMF + CASCI)

* **Operator (implemented, `soc.somf_integrals`).** Neese 2005 Eq. 19:
  z = h¹ᵉ + J − 3/2 K, times α²/2; h¹ᵉ from `int1e_pnucxp`, J, K from `int2e_p1vxp1`
  (PySCF `direct_mapdm`, CPU, O(N⁴)), RI-J from `int3c2e_pvxp1` plus `int2c2e`.
  The meaning of ORCA's `SOCFlags a,b,c,d` was not found in the manual web pages; it was worked out one flag at a time from
  the descriptions that ORCA 6.1.1 itself prints `[V]`:
  * a (one-electron term): 1 = on;
  * b (Coulomb): 0 off, 1 grid, 2 COSJ (semi-numerical), 3 RI (needs AuxJ), 4 exact integrals;
  * c (exchange): 0 off, 1 and 2 are Veff type with DFT Xα = 0.7, 3 = "AMFI type": when Coulomb uses exact
    integrals, multi-center integrals are taken together with J according to `SOCMaxCenter` (MaxCenter 4 means all), and when Coulomb uses
    RI only one-center terms are taken;
  * d (DFT correlation): 0 off; `SOCMaxCenter 1` reports "AMFI is deprecated".

  Correspondence (verified element by element on CH₂, H₂CO, H₂CN, C₂H₄):

  | This implementation's `method` | ORCA | Notes |
  |---|---|---|
  | `'exact'` | `SOCFlags 1,4,3,0` + `SOCMaxCenter 4`; also the CASSCF+SOC default without AuxJ | this is what SPINKS uses |
  | `'ri1x'` | `RI-SOMF(1X)` keyword (= `SOCFlags 1,3,3,0` + `def2/J`) | cheap; SOC_eff differs from exact by 1–4% (CH₂, H₂CO, H₂CN), and by 19% on the weak 0.5 cm⁻¹ coupling of C₂H₄ |
  | `'1e'` | `SOCFlags 1,0,0,0` | for checks only |

  **The mean-field density is the state-averaged CASCI density** (half from each multiplicity), not the SCF
  density: with the SCF density, 1e+J for CH₂ is 9.030 cm⁻¹; with the state-averaged density it is 9.027; ORCA gives 9.027.
* **Transition matrix elements (implemented, `soc.soc_matrix`).** The closed-shell core does not contribute; only the active space is needed.
  Wigner–Eckart is not used: each state is solved in the M = S sector, and S₋ then generates all M components;
  ⟨I|a†_{pσ}a_{qσ′}|J⟩ is taken uniformly for all four spin blocks as the inner product of a_{pσ}|I⟩ and a_{qσ′}|J⟩. This needs
  no CG tables and no phase conventions, and the result differs from ORCA's phase only by one overall sign per pair of states.
* **Output.** The complex matrix ⟨S M|H_SO|S′ M′⟩, with the phase convention aligned to ORCA (SPINKS Table 3 gives the
  real and imaginary parts). From it come SOC_eff (Eq. 1), SOC_int (Eq. 2, ±M combined) and M_S-specific
  (Eq. 3).
* **Active space.** By default the ROHF SOMOs, i.e. CAS(n_SOMO, n_SOMO); optionally selected by a UNO occupation threshold.
  PM localization and Mulliken populations are only for the report.
* **Expected SOC accuracy.** SPINKS's own results show that SOC is very sensitive to both geometry and program: at the same
  rubredoxin geometry, ORCA gives 30.88 cm⁻¹ and GAMESS gives 156.81 cm⁻¹. So acceptance is judged only against ORCA
  **at the same geometry with the same settings**, not against literature values.

### 3.3 Nonadiabatic statistical kinetics (CPU only)

The formulas given in the NAST manual are below `[V]`; deviations found during implementation are in §0.2 and summarized at the end of this section:

* **Effective Hessian:** H_eff = (|g₁|H₂ ± |g₂|H₁)/(|g₁| ± |g₂|). "+" is for peaked crossings,
  "−" for sloped crossings.
* **Projection:** translations, rotations and the reaction coordinate (RC) are projected out in mass-weighted space. The RC gets its own projection
  P_rc H P_rc, whose eigenvector transformed back to Cartesian coordinates gives μ⊥ = 1/(kᵀk).
* **Density of states:**
  * for the vibrational part the manual says direct counting on a 1 cm⁻¹ grid, but the code actually places only single-mode overtones (§0.2 item 1);
    this implementation uses Beyer–Swinehart direct counting by default;
  * the rotational part uses the classical asymmetric top, ρ_rot = 4√(2E)/ℏ³ · √(I_A I_B I_C);
  * convolving the two gives the rovibrational density of states.
* **Transition probabilities:**
  * LZ double passage: P = 2p − p²;
  * WC uses the Airy function (`scipy.special.airy`);
  * once the WC value is ≥ 1, it is truncated to zero from that point on.
* **Rates:** k(E) = σN_X(E)/(hρ_R(E)), where N_X = ∫ρ_X(E−ε)P(ε)dε. k(T) is the
  Boltzmann average over N_X, with Q_R obtained by integrating ρ_R.
* **Reaction-path degeneracy σ:** determined by σ_R, σ_X and the number of chiral isomers (Fernández-Ramos 2007).

**Resolved `[V]`:**

* The effective Hessian uses the Lagrange form (§0.2 item 2). The norm form above equals it only when g₁, g₂ are collinear,
  and SPINKS puts the reference state in the H₁ slot.
* RC = P_TR⊥ M^{-1/2}(g₂−g₁) in mass-weighted coordinates, normalized; μ = 1/Σ s_i²/m_i (SPINKS's
  "direct" reduced mass; 14.1676 amu for the Mn example reproduced to 1e-15, with standard atomic weights as masses, not the rounded masses in ORCA's
  `.hess`).
* |Δg| is the norm of the full gradient difference, unprojected; ḡ = √(|g₁·n||g₂·n|), n = Δg/|Δg| (SPINKS's
  "PROJECTED_GRADIENT_MEAN"); `seam` also gives √(|g₁||g₂|).
* The "λ = 0.98" that SPINKS reports is only a diagnostic and does not feed downstream; in the Mn example Lagrange λ = 0.9065,
  norm weight 0.9058.
* Vibrational DOS: see §0.2 item 1; NAST's other conventions: see item 6.

---

## 4. Work packages

Size uses a relative scale: S < M < L. The "dependencies" column is split into new work packages and existing modules.

| ID | Content | Depends on: new work packages | Depends on: existing modules | Acceptance (oracle) | Size |
|---|---|---|---|---|---|
| **SI0** | **Build the oracle.** With ORCA 6.1.1 (`/global/common/software/m4787/orca_6_1_1_…`), following the SPINKS templates, run the full chain for fac-[Mn(bpy)(CO)₃Br] (S/T) and [Fe(SCH₃)₄]²⁻ (T/Q): Opt+Freq ×2, `SurfCrossOpt`, `SurfCrossNumFreq` ×2, Engrad ×2, ROHF, UHF UNO, CASSCF-NoIter+SOC. Compile NAST/effhess (Fortran; the manual warns that gfortran with MKL ≥ 2019.3 gives spurious imaginary frequencies, so the toolchain must be chosen correctly). Confirm the three settings in §1. Data go to `$PSCRATCH/spin_crossing/`. Per FEATURE_TARGETS rule 1, record ORCA's time on a full node with 128 cores as the CPU baseline | none | — | it runs end to end, and the key values agree in order of magnitude with SPINKS Table 4 (differences between ORCA 5.0.4 and 6.1.1 are allowed) | S |
| **SI1** | **Kinetics core** `electrolites/isc/kinetics.py` (tentative name). Implemented independently from the formulas: effective Hessian and projection, μ⊥, transverse frequencies, ZPE-corrected barrier, energy and velocity grids, LZ (single/double passage), WC and its truncation, direct-count DOS convolved with the rotor, k(E), k(T), the three SOC representations and channels split by M_S. Reads and writes the NAST input format | none (numerical inputs can be filled in by hand at first) | P `hessian/thermo.py` (moments of inertia, symmetry number) | ① the same input compared item by item with the NAST binary, relative difference < 1e-6; ② reproduce Table 1/2 from SPINKS's published Mn example data (Δ of P < 0.001%, k identical after rounding); ③ effhess and this implementation give the same frequencies and μ⊥ for the same H/g | M |
| **SI2** | **n−1 MECP optimizer** `electrolites/mecp.py`. Two-state scanners, Harvey effective gradient, BFGS with step control, ORCA-style convergence criteria, checkpoint restart; optional geomeTRIC penalty-function route; optional parallel run of the two states on two GPUs; registered in `features.register` | none | G RKS/UKS gradient scanners, `geomopt`; E `rohf_grad`, `stability`, `patch_all()` | vs ORCA `SurfCrossOpt` (same functional, same basis set, same D3, matched grid and RI settings): geometry RMSD < 0.005 Å, E_X difference < 0.1 kcal/mol; plus the Fe(II)-porphyrin T/Q example from the NAST manual (B3LYP/def2-SVP) | M |
| **SI3** | **SOC module** `electrolites/soc.py`. ① three ways to get h^SO: exact SOMF, RI-SOMF(1X), optional AMFI; ② spin-tensor TDMs in a common M sector plus Wigner–Eckart, giving the full M_S-resolved complex matrix; ③ active space from SOMOs or UNOs, connected to `casscf_gpu.CASCI`; ④ output SOC_eff, SOC_int and the values split by M_S | none (developed on SI0's ORCA MECP geometries) | E `casscf_gpu`, `fci_gpu`, `lo_gpu`; G `scf/rohf.py`, `uhf.py`; P `mcscf/addons.py`, `fci`; pyscf-properties gtensor (as oracle) | ① vs ORCA CASSCF-NoIter SOC at the same geometry, modulus of each SOCME in the Mn example within < 0.1 cm⁻¹ or < 1 %, the same requirement for the two Fe examples; ② the difference between exact SOMF and the 1X version matches the difference between ORCA runs with different SOCFlags; ③ analytic checks on atoms or diatomics, e.g. the SOC splitting of an atomic ³P multiplet (one-electron part) | M–L (highest risk: matching ORCA's conventions) |
| **SI4** | **Step 1 driver.** Optimization, Hessian and thermo for both states, reference state chosen by E+ZPE; interpolation scan for the MECP initial guess; robust SCF for transition metals (level shift, SOSCF, stability, ⟨S²⟩ monitoring) | none | G `geomopt`, `hessian`; E `patch_all()`, `stability`, `fastxchess`, `fastdfhess*` | vs SI0's ORCA minima: frequency difference < 5 cm⁻¹, ZPE difference < 0.1 kcal/mol | S |
| **SI5** | **MECP vibrational data.** Gradients and analytic Hessians of both states at the MECP, passed to SI1's effective Hessian | SI1, SI2 | G RKS/UKS Hessians; E Hessian acceleration modules | vs ORCA `SurfCrossNumFreq` plus effhess: μ⊥ difference < 0.5 %, transverse frequency difference < 5 cm⁻¹ | S |
| **SI6** | **Full workflow** `electrolites/isc/workflow.py` (tentative name). The twelve steps from the initial geometry to k(T), a checkpoint per step, a text report, optional plots (one file per panel), NAST input export | SI1–SI5 | — | Mn and Fe examples end to end: k(T) agrees with the "ORCA + NAST" chain within the electronic-structure differences; also report GPU vs ORCA 128-core wall-clock time | M |
| **SI7** | **(Optional) SOC integrals on the GPU.** An `int3c2e_pvxp1` kernel for RI-SOMF (via E `codegen`, or reusing the derivative classes of G `int3c2e`), with the one-center part left on the CPU. **Profile first, then build** (`profile-dont-declare-a-perf-gap-unexplained`) | SI3 | E `codegen`, `_j3c*` | difference to libcint < 1e-12; measure the speedup on at least two kinds of systems (one closed-shell organic molecule, one open-shell transition-metal complex) | M–L |
| **SI8** | **(Beyond SPINKS, optional)** ① DLPNO-CCSD(T) single-point corrections of E_X and the reactant energy (`electrolites.dlpno`); ② larger CAS or NEVPT2 corrections of the state energies (E `nevpt2_gpu`), and SA-CASSCF orbitals; ③ SO-ECP for 4d/5d (`ECPso`); ④ tunneling and KIE (listed by SPINKS as future work), magnetic-field effects (NAST 2.0) | SI6 | depends on the item | defined per item | — |

---

### 4.1 Progress (2026-12-03)

| ID | Status | Notes |
|---|---|---|
| SI0 | mostly replaced by existing data | The 11 examples in the SPINKS repository come with complete ORCA 5.0.4 outputs (minima, MECP, Engrad, SurfCrossNumFreq, SOC) and serve directly as oracles for SI1/SI5; NAST compiled from source (gfortran + LAPACK, MKL's `vdtgamma` replaced by Fortran `gamma`, used only by Zhu–Nakamura), plus a second, full-precision build with the output formats changed to `es24.15`/`ES30.16`. For SOC and MECP, our own oracles from ORCA 6.1.1 on small molecules (§6). The two-step SOC oracle on transition metals (ROHF → MORead CASCI) has been run at the MECPs of the Mn(CO)₅Br and Ni examples (§4.2, §4.3) |
| SI1 | **done** | `kinetics.py`, `seam.py`, §0.1 |
| SI2 | **done** | `mecp.py`; validation on transition metals: started from ORCA's Mn(CO)₅Br MECP, it converges in 5 steps, 0.0017 Å from the ORCA geometry; Ni example MECP vs ORCA, geometry RMSD 0.08 Å, energy difference 0.2 mEh (consistent with the method difference at the minima). Checkpoint restart is in `workflow.py`. The two states in parallel on separate GPUs (`mecp_parallel`, the high-spin state in a subprocess on the second GPU): rubredoxin T/Q MECP loop 196 s → 101 s, same path and energies. Still missing: the inverse check in `features.register` |
| SI3 | **done** | `soc.py`; the ORCA two-step comparisons for Mn(CO)₅Br (S/T) and Ni (D/Q) pass (§4.2, §4.3); CASCI via `casscf_gpu` (`soc_device`); active space SOMO / UNO (`soc_active='uno'`, vs the ORCA two-step UNO job 670.0 vs 669.1 cm⁻¹) / AVAS (`'avas'`); SA-CASSCF orbitals: see SI8 |
| SI4 | **done** | `electronic.py` plus the two minimum steps of `workflow.py`; acceptance in §0.1 and §4.2 (singlet frequencies differ from ORCA by ≤ 1.0 cm⁻¹, ZPE by 0.01 kcal/mol). DFT Hessians include grid response by default (§0.2 item 7) |
| SI5 | **done** | `workflow.crossing_analysis`: at SPINKS's ORCA MECP geometry, μ differs by 0.01 %, \|Δg\| by 0.3 %, ḡ by 0.8 %, λ by 0.1 %, the 28 transverse frequencies by 2.9 cm⁻¹ on average and 10 cm⁻¹ at most (unchanged with grid level 5, so not a grid issue; the remaining difference should come from RIJCOSX vs DF and from the step-size error of ORCA's numerical Hessian), Hessian matrix elements by ≤ 0.007 |
| SI6 | **done** | `workflow.py`, `plots.py`; end-to-end results for Mn(CO)₅Br (S/T, closed shell vs open shell) and Ni (D/Q, two open shells, half-integer spin) in §4.2, §4.3; the six Fe/rubredoxin examples in §4.4 |
| SI7 | **done** | profile: on the rubredoxin site, the two-electron J/K of exact SOMF takes most of the SOC step; `somf_gpu.py` turns it into one GPU4PySCF J/K (63 s → 16 s, difference to libcint 1e-13); CASCI is also on the GPU |
| SI8 | **done** | ① DLPNO-CCSD(T0) single-point correction (`refine='command'` + `refine_dlpno.py`; the DLPNO code is in `electrolites.dlpno` since the `dlpno-gpu` merge of 2026-12-07); ② NEVPT2 state energies (`refine='nevpt2'`), SA-CASSCF orbitals (`soc_orbitals='sa-casscf'`), AVAS active space; ③ 4d/5d SO-ECP (physical check on the ²P splitting of halogen atoms); ④ KIE (`Workflow.isotopologue`, WC includes Airy tunneling) and magnetic field (Zeeman LZ, NAST 2.0). ⑤ One CAS(N,N) active space common to all points (`active.py`; why the singlet CASSCF did not converge: §0.2 item 16); ⑥ high-level MECP (`refine_mecp`, shifted DFT surfaces); ⑦ Zhu–Nakamura (`zhu_nakamura.py`, linear model at the MECP, agrees with NAST point by point; three problems in NAST in §0.2 items 13–15); product-level floor for uphill crossings (§0.2 item 17). Results in §4.5 |

### 4.2 Mn(CO)₅Br end to end (B3LYP-D3BJ/def2-TZVP, DF, grid level 3, one A100)

Data are in `$PSCRATCH/spin_crossing/wf_dev/mnco5br/`. `run2/` starts from SPINKS's singlet minimum,
with the same starting point for both states. `run3/` gives the triplet its own starting point (`xyz_high`): SPINKS's triplet
geometry. The SPINKS column is the ORCA 5.0.4 + NAST output in its repository (RIJCOSX).

| Quantity | run2 (default start) | run3 (triplet from the SPINKS geometry) | SPINKS |
|---|---|---|---|
| Singlet minimum E / Eh; ZPE / cm⁻¹ | −4291.759155; 9591.7 | same as run2 (checkpoint reused) | −4291.759596; 9587.3 |
| Triplet minimum E / Eh; lowest frequency | −4291.691860; 37.4 (C1) | −4291.698134; 1.0 (C1; first converged in 8 steps to a −144.9 cm⁻¹ saddle point, then displaced along the imaginary mode) | −4291.692887; **−145.8** (saddle point) |
| MECP E / Eh; steps | −4291.689876; 44 | −4291.697974; 30 | ORCA −4291.69196 (RKS); **transverse imaginary frequency −83.7** |
| MECP type; μ / amu; ZPE_X / cm⁻¹ | sloped, no transverse imaginary frequency; 13.10; 8493 | peaked, no transverse imaginary frequency; 12.65; 8059 | sloped; 13.69; 7823 |
| SOC_eff (exact SOMF, ROHF orbitals) / cm⁻¹ | 242.1 | 256.9 | 167.1 (model-potential guess orbitals, §0.2 item 3) |
| Threshold (ZPE-corrected, singlet reference state) / cm⁻¹ | 14107 | **11894** | 13100 |
| k_LZ(300 K) / s⁻¹: direct-count DOS; NAST convention | 3.4e-16; 2.9e-17 | **2.0e-9; 2.2e-12** | 2.8e-15 |
| GPU wall clock | 537 s (singlet 44 s, triplet 123 s, scan 33 s, MECP 263 s, Hessian 15 s, SOC 54 s) | 494 s (singlet reused) | ORCA on 12 cores about 4.7 h, of which `SurfCrossNumFreq` 88 + 79 min |

* The Hessians of run2 and run3 in the table use the old approach (no grid response, plus the translational sum-rule correction). **`run4_gr/`
  reruns from scratch with run3's input and the default grid-response Hessian** (492 s): the singlet minimum geometry is unchanged, frequencies
  differ from run3 by at most 0.53 cm⁻¹, ZPE 9592.6 (vs ORCA max difference 1.01, mean 0.47 cm⁻¹); the triplet, after displacement along
  the imaginary mode, lands in a minimum equivalent to run3's (CO permutation, interatomic-distance spectra differ by 0.05 Å, E differs by 9e-6 Eh),
  ZPE 8413.4; the MECP again takes 30 steps, E differs by 7e-7 Eh; μ 12.648 amu, ZPE_X 8060.5 (run3 8058.5);
  SOC_eff 256.87; threshold 11895.7 cm⁻¹ (+1.3); k_LZ(300 K) 1.87e-9 s⁻¹ (direct counting, run3
  1.96e-9), NAST convention 2.20e-12 (run3 2.23e-12). The sum-rule error of all Hessians is ≤ 1e-8.
* run2 is the example of §0.2 item 10: both solutions are local minima, and the workflow by itself cannot tell them apart. run3's seam minimum is
  5.1 kcal/mol below run2's, and also 4.0 kcal/mol below ORCA's seam saddle point (reconverged with our method:
  −4291.691579, C2v, transverse imaginary frequency −106).
* Started from ORCA's MECP geometry, our MECP optimization converges in 5 steps, 0.0017 Å from ORCA's geometry.
  Started from SPINKS's triplet geometry, it converges in 26 steps onto the same seam saddle point (Cs, −111.9). Displacing 0.1 bohr from this saddle point
  along the imaginary mode in each direction, both runs converge within 68 steps to run3's seam minimum (energy difference 2e-6 Eh).
* Initial MECP Hessian: using the analytic Hessians of the two minima as the guess (`mecp_hess0='minima'`) is actually
  slower on Mn (44 steps, versus 35 steps with 0.5 × identity). On CH₂ the two are the same, so the default was changed back to the identity.
* **Two-step SOC oracle (ORCA 6.1.1, run2's MECP).** ORCA's NoRI ROHF triplet is
  −4286.016885859 Eh; our ROHF without DF is −4286.016885864, the same solution (the workflow uses DF by default;
  the ROHF energy is then 0.55 mEh higher, and SOC_eff differs by only 0.009 cm⁻¹). The CASCI energies of both states agree to 1e-8.
  RI-SOMF(1X): ⟨S,0|H_SO|T,0⟩ ORCA 241.505i, ours 241.5048i; ±1 components 0.015 ∓ 0.021i,
  identical on both sides (up to one overall sign). Exact SOMF: ORCA 242.084i, ours 242.0839i. ORCA ran serially on one
  core for 20 min; we took 75 s on the CPU (libcint, 32 threads).

### 4.3 Ni example ([Ni(CH₃)(OH)(CO)]⁺, doublet/quartet, same method, both states UKS)

`$PSCRATCH/spin_crossing/wf_dev/ni_oac/run1/`. Each of the two minima starts from SPINKS's geometry; the full chain
took 328 s on the GPU.

| Quantity | Ours | SPINKS |
|---|---|---|
| Doublet minimum E / Eh; ⟨S²⟩; ZPE / cm⁻¹ | −1737.034094; 0.8205; 12440.1 | −1737.034465; 0.8195; 12442.8 |
| Quartet minimum E / Eh; ZPE / cm⁻¹ | −1737.003692; 11633.7 | −1737.003892; 11630.6 |
| Minimum frequencies vs ORCA | max 2.9 / 3.5 cm⁻¹, mean 1.1 / 0.6 | — |
| MECP E / Eh; doublet ⟨S²⟩; steps | −1737.002965; 1.658; 47 steps | −1737.003164; 1.661; geometry RMSD 0.081 Å |
| μ / amu; \|Δg\|; ḡ | 1.524; 0.02460; 0.01110 | 1.647; 0.02690; 0.01113 |
| 20 transverse frequencies; ZPE_X / cm⁻¹ | vs SPINKS max difference 76, mean 23 cm⁻¹ (different geometry); 11217 | 11372 |
| Threshold / cm⁻¹ | 5609 | 5799 |
| SOC_eff / cm⁻¹ | **7.14** (CAS(3,3), ROHF SOMOs) | **340.0** (model-potential guess orbitals) |

* The table shows `run1/` with the old approach (no grid response, plus the sum-rule correction). **`run2_gr/` reruns from scratch with the grid-response
  Hessian** (332 s): minimum geometries unchanged (the quartet differs by 0.0004 Å); doublet frequencies differ from run1 by at most
  2.9 cm⁻¹, ZPE 12435.1 (run1 12440.1); quartet max difference 1.5 cm⁻¹, ZPE 11635.9 (11633.7);
  compared with ORCA, doublet max difference 4.3, mean 1.5 cm⁻¹ (run1 2.9 / 1.1), quartet 2.5 / 0.55
  (run1 3.5 / 0.62); ZPE_X 11217.7, threshold 5614.6 cm⁻¹ (run1 5609.0), k_LZ(300 K)
  0.120 s⁻¹ (run1 0.127). Which one is right was judged against the finite-difference Hessian of grid-response gradients
  (`small_rho_cutoff=0`, `conv_tol_grad=1e-9`, five-point formula, step 2e-3 bohr,
  `wf_dev/gridresp/check_ni_fd4.py`): on the doublet the grid-response Hessian differs by 1.3e-4 (frequencies
  0.42 cm⁻¹, ZPE 0.5 cm⁻¹), the sum-rule correction by 7.0e-4 (2.9 cm⁻¹, ZPE 5.6 cm⁻¹);
  on the quartet 3.1e-5 (0.15 cm⁻¹, ZPE 0.3) versus 2.6e-4 (1.5 cm⁻¹, ZPE 2.4). So
  the grid-response version is more accurate; the difference from ORCA is the method difference between the two sides (RIJCOSX vs DF, different grids), not an error in our
  Hessian.
* **SOC differs by a factor of 48, for the reason in §0.2 item 3.** The ORCA two-step job (ROHF → MORead CASSCF maxiter 1)
  at our MECP gives ⟨D,½|H_SO|Q,½⟩ = −5.008i, with ± components −0.281 − 0.488i and
  −0.162 + 0.282i. Our results are +5.0078i, +0.2800 + 0.4885i, +0.1617 − 0.2820i, differing only by an
  overall sign (RI-SOMF(1X) agrees equally: 4.984 vs 4.98). So with the procedure written in the SPINKS paper, i.e. CAS(3,3) on the
  high-spin ROHF SOMOs, SOC_eff is 7 cm⁻¹. The 340 cm⁻¹ comes from guess orbitals without an
  SCF. Physically, the lowest doublet in CAS(3,3) is mainly the doublet spin-coupled from the three SOMOs, whose
  first-order SOC with the quartet is small to begin with; and the UKS doublet has ⟨S²⟩ = 1.66 at the MECP, which shows that CAS(3,3) may not be able to
  describe that doublet. This is exactly the problem that SI8 item ② (larger CAS, SA-CASSCF orbitals) addresses;
  results in §4.5: CAS(3,3) on SA-CASSCF orbitals gives 11.7 cm⁻¹ (the active occupations of the UHF natural orbitals are all
  1.00, the same space as the SOMOs), and AVAS (Ni 3d) CAS(7,5) gives 134–194 cm⁻¹ (this SA-CASSCF
  does not converge within 200 steps, and two runs stopped at different points).

### 4.4 Fe/rubredoxin site (Fe(SCH₃)₄, SPINKS's six examples, PBE/def2-TZVP, DF, no dispersion, grid level 3)

`$PSCRATCH/spin_crossing/wf_dev/rubredoxin/` (inputs generated by `mk_inputs.py`; SPINKS's data are only
read from `$PSCRATCH`). The two minima of each example each start from SPINKS's ORCA minimum; the full chain (two
minima, scan, MECP, three grid-response Hessians, SOC, kinetics) takes 6–13 min on one A100 (0 T/Q
510 s, 0 S/Q 360 s, −1 Q/sextet 781 s, −2 S/Q 658 s, −2 T/Q 659 s); with the two MECP states in parallel on separate GPUs,
the MECP loop of 0 T/Q goes 242 s → 147 s. The SPINKS rows are the ORCA 5.0.4 + NAST output in its repository
(RI-J). E_b is the electronic barrier of the MECP relative to the reference-state minimum, and the threshold includes ZPE, both in cm⁻¹; H_eff is
the effective SOC (cm⁻¹; on our side by default SOMO CAS on ROHF orbitals, the same procedure as SPINKS); rates at 300 K,
in s⁻¹, direct-count DOS (NAST convention in parentheses, §0.2 items 1, 6).

| Example (formal Fe oxidation state) | | E_b | Threshold | \|Δg\| | ḡ | μ / amu | H_eff | k_LZ | k_WC |
|---|---|---|---|---|---|---|---|---|---|
| 0, T/Q (Fe(IV), d⁴), triplet reference state | SPINKS | 2724.1 | 2485.9 | 0.03429 | 0.01435 | 3.677 | 202.6 | 2.14e7 | 5.35e7 |
| | Ours | 2750.6 | 2420.4 | 0.03440 | 0.01477 | 3.638 | 15.07 | 3.88e5 (3.21e5) | 5.70e5 (4.72e5) |
| 0, S/Q, singlet reference state | SPINKS | 1390.8 | 1179.4 | 0.04676 | 0.02170 | 5.914 | 0 (ΔS = 2) | 0 | 0 |
| | Ours | 1592.1 | 1247.5 | 0.04718 | 0.02342 | 6.007 | 0 | 0 | 0 |
| −1, D/sextet (Fe(III), d⁵), sextet reference state | SPINKS | 2519.1 | 2364.5 | 0.05994 | 0.02953 | 7.512 | 0 (ΔS = 2) | 0 | 0 |
| | Ours | 2534.1 | 2361.8 | 0.05961 | 0.02932 | 7.465 | 0 | 0 | 0 |
| −1, Q/sextet, quartet reference state | SPINKS | 1876.0 | 1655.1 | 0.03411 | 0.01670 | 7.028 | 268.5 | 1.80e9 | 4.18e9 |
| | Ours | 1890.6 | 1539.2 | 0.03429 | 0.01670 | 6.804 | 812.7 | 3.16e10 (4.80e9) | 1.66e11 (2.52e10) |
| −2, S/Q (Fe(II), d⁶), quintet reference state | SPINKS | 6874.5 | 6796.4 | 0.05831 | 0.02295 | 4.565 | 0 (ΔS = 2) | 0 | 0 |
| | Ours | **10320.9** | **10078.2** | 0.07494 | 0.03258 | 4.960 | 0 | 0 | 0 |
| −2, T/Q, quintet reference state | SPINKS | 3750.2 | 3666.1 | 0.03866 | 0.01503 | 3.967 | 113.6 | 1.68e4 | 2.85e4 |
| | Ours | 3757.2 | 3543.2 | 0.03843 | 0.01531 | 3.921 | 396.6 | 6.74e3 (1.55e5) | 1.69e4 (3.89e5) |

* **The four examples whose seam geometry agrees with SPINKS** (0 T/Q, −1 D/sextet, −1 Q/sextet, −2 T/Q):
  E_b differs by 7–27 cm⁻¹, \|Δg\|, ḡ by ≤ 3 %, μ by ≤ 3 %. The thresholds differ by 2–116 cm⁻¹, which comes from ZPE:
  SPINKS's transverse Hessian has swapped weights when the reference state is high spin (§0.2 item 2), and −1 Q/sextet and
  −2 T/Q differ the most. For 0 S/Q our MECP is 200 cm⁻¹ higher, because SPINKS's point has a transverse
  imaginary frequency of −576 cm⁻¹ (§0.2 item 5), while the point we converge to has no transverse imaginary frequency. For −2 S/Q our seam minimum is
  3450 cm⁻¹ above SPINKS's, a different local solution (§0.2 item 10); ΔS = 2 and the rate is zero, so it was not pursued further.
* **The rate differences come mainly from SOC.** For the three ΔS = 1 examples, H_eff differs from SPINKS by a factor of 3–13, because
  SPINKS's SOC is on model-potential guess orbitals (§0.2 item 3); for the three ΔS = 2 examples SOC is exactly zero
  (SOMF is a one-electron operator, and `soc` returns a zero matrix directly without computing integrals), and SPINKS also outputs zero. The report for 0 S/Q
  used to show 5.2e-5 cm⁻¹, computed before ΔS = 2 was set to zero directly; after recomputing the SOC step from the stored geometry
  (`zero_sq_redo/`) it is 0.
* **Active space (SI8 ②).** Changing the active space and orbitals at the same MECP (`soc_variant.py` recomputes only SOC and
  kinetics):

| Example | SOMO CAS, ROHF | AVAS (Fe 3d), ROHF | AVAS, SA-CASSCF | UNO, ROHF / SA-CASSCF | ORCA two-step | SPINKS |
|---|---|---|---|---|---|---|
| 0 T/Q: H_eff; k_LZ | CAS(4,4) 15.07; 3.88e5 | CAS(6,6) 423.6; 6.86e7 | 629.0; 7.34e7 | CAS(6,6) 670.0 / 673.6; 7.37e7 / 7.37e7 | SOMO 12.44 (another ROHF solution), UNO 669.1 | 202.6 |
| −1 Q/sextet | CAS(5,5) 812.7; 3.16e10 | — | CAS(5,5) 805.8; 3.16e10 | — | — | 268.5 |
| −2 T/Q | CAS(4,4) 396.6; 6.74e3 | — | CAS(6,5) 349.7; 6.33e3 | — | — | 113.6 |

  For the explanation of 0 T/Q see §0.2 item 11. One SA-CASSCF step takes 35–110 s on the GPU (rubredoxin site, 389 AO).

### 4.5 SI8 results

**① / ② Single-point corrections (Mn(CO)₅Br, geometries, frequencies and SOC from `run4_gr`, `refine_run.py`).** Four
single points: each minimum in its own state, and both states at the MECP. E_X is the average of the two states at the MECP; ZPE is still from DFT.

| Method | Adiabatic gap (triplet − singlet) / cm⁻¹ | Difference between the two states at the DFT MECP / cm⁻¹ | Electronic barrier / kcal/mol | k_LZ(300 K) / s⁻¹ | GPU wall clock |
|---|---|---|---|---|---|
| B3LYP-D3BJ/def2-TZVP (DFT) | 13390.5 | 0 | 38.39 | 1.87e-9 | — |
| SC-NEVPT2, SOMO CAS(2,2) (old approach with an S² penalty function on every state) | 27273.7 | −3399.2 | 82.81 | 8.2e-42 | 161 s |
| SC-NEVPT2, AVAS (Mn 3d) CAS(8,6), 200 steps | 14000.0 | −9085.5 | 48.29 | 1.2e-16 | 671 s (CASSCF converged at none of the four points) |
| DLPNO-CCSD(T0), TightPNO | 15162.2 | −776.1 | 44.46 | 7.1e-14 | 2310 s (singlet about 4 min per point, triplet about 15 min) |

The k_LZ values in the table are from before the product-level floor (§0.2 item 17) was added. With it: the DFT product level (12211 cm⁻¹)
is 316 cm⁻¹ above the threshold (11896), k_LZ(300 K) 1.87e-9 → 2.69e-10; the DLPNO product level of 13983 is below the threshold
of 14018, and k_LZ is unchanged.

* **DLPNO-CCSD(T0)** (`refine_dlpno.py`, TightPNO, ROHF reference, frozen core, `DLPNO_OFFLOAD=1`) raises the
  adiabatic gap from 13391 to 15162 cm⁻¹ and the barrier from 38.4 to 44.5 kcal/mol, and lowers k_LZ(300 K) from 1.9e-9
  to 7.1e-14 s⁻¹. At the DFT MECP the two states differ by 776 cm⁻¹ (triplet lower), so the error of taking the average for E_X is of
  order ~1 kcal/mol; the triplet has almost the same energy at the MECP as at its own minimum (difference 8e-7 Eh), which shows that at this
  level the crossing point is closer to the triplet minimum.
* **Both NEVPT2 rows are unreliable and serve only as a workflow demonstration.** With SOMO CAS(2,2) (old approach), CASSCF at the singlet minimum
  does not converge in 50 steps (the other three points converge). AVAS (Mn 3d, threshold 0.2) selects CAS(8,6), which converges at none of the four points with 200 steps and convergence threshold
  1e-8, and the NEVPT2 energy at the singlet minimum changes by 27 mEh with the settings (50 steps −4289.0783, 200 steps
  −4289.0506 / −4289.0517). Originally every state had an S² penalty function (`fix_spin_`), and it makes CASSCF oscillate:
  for the same triplet and the same AVAS orbitals, with the penalty it does not converge in 100 steps and the energy goes up and down, without the penalty it
  converges in 75 steps; without the penalty but with the workflow's original CI convergence threshold of 1e-12, it again does not converge in 100 steps
  (`wf_dev/mnco5br/casscf_conv.py`). The workflow now starts without the penalty, and adds it only when the solution falls onto another spin (this is what happens for the singlet
  at the MECP: without the penalty it falls onto the triplet), and the CI uses the solver's default convergence threshold. With this the triplet minimum
  converges, but the other three points still do not; moreover, at the singlet minimum the triplet ROHF falls into another
  solution after a restart on internal instability, where AVAS selects CAS(8,7), not comparable with the CAS(8,6) of the other points (`run5_nevpt2_avas4/`; the adiabatic gap of
  7774 cm⁻¹ is meaningless). Both problems were solved later (⑤): the non-convergence was caused by an unbalanced active space
  (§0.2 item 16), and now all points and both states use the same balanced CAS(N,N). The workflow warns in the log and report about unconverged
  CASSCF.
* **Single-point corrections at DFT geometries have their limits.** With NEVPT2, the two states at the DFT MECP differ by 3400–9100 cm⁻¹: at this level the DFT
  seam is not a crossing at all, and averaging the two states for E_X is meaningless (the workflow warns when |gap| > 1000 cm⁻¹ at the MECP).
  This is why a step that re-searches the MECP at the high level was added later (⑥).

* The NEVPT2 implementation differs from ORCA 6.1.1's SC-NEVPT2 (NoRI, no frozen core) on CH₂/def2-SVP by 3e-9 Eh
  (triplet) and 1.4e-6 Eh (singlet); with an exact-integral CASSCF on the GPU, `nevpt2_gpu` used to take
  the DF branch by mistake (difference 1e-4 Eh), and now takes DF only when the CASSCF itself is DF. In the CH₂ workflow test,
  NEVPT2 changes the HF adiabatic gap from −10815 cm⁻¹ to −5939, and the threshold 14715 → 11193 cm⁻¹.
* The DLPNO code (`electrolites.dlpno`, merged from the `dlpno-gpu` branch on 2026-12-07); `refine_dlpno.py` runs it in a separate process.
  The default is (T0); iterative (T1) needs more than 80 GB of GPU memory on this molecule. When the PNO integrals do not fit in GPU memory,
  add `DLPNO_OFFLOAD=1` to the command (Qma + Qab for Mn(CO)₅Br/def2-TZVP are already 21 GB).

**② SA-CASSCF orbitals and AVAS (SOC).** `soc_orbitals='sa-casscf'`: equally weighted SA-CASSCF with one state per spin
(each spin with its own `fix_spin_` solver); CASCI on these orbitals reproduces the two SA states.
Compared with converged SA-CASSCF in ORCA 6.1.1, the CH₂ average energy differs by 3.1e-10 Eh and the matrix elements by ≤ 3.5e-4 cm⁻¹;
H₂CN 7.6e-10 Eh, ≤ 4.1e-4 (on both CPU and GPU). On transition metals:

| Example | SOMO CAS, ROHF | SOMO CAS, SA-CASSCF | AVAS (metal d), SA-CASSCF | SPINKS |
|---|---|---|---|---|
| Ni D/Q (§4.3): H_eff; k_LZ(300 K) | CAS(3,3) 7.14; 0.120 | 11.72; 0.322 | CAS(7,5) 133.9–193.5; 32–53 (SA-CASSCF not converged) | 340.0 |
| rubredoxin 0 T/Q | CAS(4,4) 15.07; 3.88e5 | — | CAS(6,6) 629.0; 7.34e7 | 202.6 |

For Ni the active occupations of the UHF natural orbitals are all 1.00, so UNO and SOMO span the same space (11.72 after SA-CASSCF).
In both examples, putting the whole d shell into the active space raises SOC by one to two orders of magnitude. SA-CASSCF does not always converge:
Ni's AVAS CAS(7,5) and rubredoxin's UNO CAS(6,6) both fail to converge to gradient 1e-6 within 200 steps
(for the latter, two runs agree in energy to 1e-6 and both give SOC 673.56; for the former, two runs stopped at different points, 134 and 194),
and the report marks this as NOT converged. The CI convergence threshold was put back from 1e-12 to the solver default; the ORCA comparisons are unchanged.

**③ SO-ECP (4d/5d).** On ECP atoms, the one-electron Breit–Pauli term of SOMF is replaced by the spin–orbit part of the ECP
(`-ECPso`, PySCF's `ecpds*mdfso`, `crenbl`, etc.), while the two-electron mean field is still that of the valence density; atoms with only a scalar
ECP are rejected before the SCF. Physical check (`tests/test_isc_soc.py`): the
²P₃/₂–²P₁/₂ splitting of p⁵ halogen atoms, from diagonalizing the SOMF matrix over the three ²P components of SA-CASSCF(5,3): Br all-electron
Breit–Pauli 3396.6 cm⁻¹, Br CRENBL SO-ECP 3936.1, I CRENBL SO-ECP 7872.1; experiment 3685
and 7603. The fourfold-degenerate J = 3/2 lies lower, so the sign is correct.

**④ Isotope effects and magnetic field (`run4_gr`, singlet reference state, threshold 11895.7 cm⁻¹).**

* `Workflow.isotopologue(masses)` does no electronic structure: it swaps masses in the stored minimum and MECP Hessians,
  recomputes frequencies, moments of inertia, the seam μ and transverse frequencies, point group and symmetry number, and then the rates. Own masses:
  KIE − 1 = 4e-16. C5 (the carbon of one CO) replaced by ¹³C: ZPE_R −44.7, ZPE_X −35.2 cm⁻¹, threshold
  +9.59 cm⁻¹, μ 12.648 → 13.081 amu, point groups unchanged (Cs / C1); KIE_LZ 1.0371 (300 K) →
  1.0306 (350 K), KIE_WC 1.0531 → 1.0475 (WC includes Airy tunneling). In the CH₂ test the CD₂ frequencies satisfy the
  Teller–Redlich product rule (1e-8). These numbers are from before the product-level floor was added. With it, the
  effective threshold of this uphill crossing is the lowest triplet level (316 cm⁻¹ above the threshold), which ¹³C shifts less than it shifts the MECP: KIE_LZ
  1.0088 (300 K) → 1.0057 (350 K), KIE_ZN 1.0119 → 1.0085; k_WC is already truncated above the product level
  (P_WC reaches 1 first), so it is zero and KIE_WC is recorded as nan.
* Magnetic field (`field_tesla`, Zeeman-split crossings, `kinetics.zeeman_rates`): double passage (default),
  k_LZ(300 K) 0 T 1.865788e-9, 1 T 1.865676e-9, 10 T 1.927119e-9, 100 T 2.230896e-9 s⁻¹;
  B = 0 equals LZ with the effective coupling (7.8e-15). Single passage (`field_passage='single'`, NAST 2.0's LZM)
  compared with NAST on `run3/` (NAST with the offset of item 12): 10 T 1.5578e-12 vs 1.5727e-12, 100 T
  1.7319e-12 vs 1.8759e-12, 1000 T 8.662e-12 vs 9.007e-12; after emulating that offset, the difference from NAST is
  7.6e-15 (200 T, `tests/test_isc_kinetics.py`).

**⑤ One active space for all points (Mn(CO)₅Br, `run4_gr` geometries, NEVPT2 single points).** `refine_active='avas'`
(`active.py`): AVAS (Mn 3d) selects by count N/2 doubly occupied and N/2 virtual orbitals, and the open-shell SOMOs are always in
the active space, so every point and both states have the same CAS(N,N); each state starts from its own ROHF/RHF, and CASSCF
defaults to 100 steps with energy convergence 1e-10. By default N is the larger of the two states' AVAS (threshold 0.2) electron counts at the MECP, here 8.
For the cause of the non-convergence see §0.2 item 16.

| Active space | CASSCF | Adiabatic gap / cm⁻¹ | Difference between the two states at the DFT MECP / cm⁻¹ | Electronic barrier / kcal/mol | Threshold / cm⁻¹ | k_LZ(300 K) / s⁻¹ |
|---|---|---|---|---|---|---|
| AVAS threshold 0.2, CAS(8,6) / (8,7) (old) | three to four points not converged | 14000.0 | −9085.5 | 48.29 | — | 1.2e-16 |
| balanced CAS(8,8) (`run6_avas/`) | all four points converged | 14670.2 | −5556.7 | 49.66 | 15834.9 | 1.17e-17 |
| balanced CAS(10,10) (`run6_avas1010/`) | two points not converged | 19645.0 | −11065.1 | — | 23543 | 1.0e-33 |

At the points of ⑥, the active natural occupations of CAS(8,8) are 1.93–1.97 (doubly occupied), 1.00 (the two singly occupied orbitals of the triplet) and
0.04–0.10 (virtual), and the AVAS weight difference at the cut (`margin`) is 0.003–0.05. CAS(10,10) does not converge at two points,
and its gap is also further from DFT and DLPNO, so it is not used. With CAS(8,8), the two states at the DFT MECP still differ by −5557 cm⁻¹: the DFT
MECP is not a crossing point at this level (⑥).

**⑥ Re-searching the MECP at the high level (`refine_mecp=True`, `mecp_refined` step).** The high level computes only energies,
no gradients: compute the high-level energies of both states at the DFT MECP, take δ_s = E_s^HL − E_s^DFT, and on the shifted surfaces
Ẽ_s = E_s^DFT + δ_s find the crossing point with the same MECP search (DFT gradients, DFT Hessian); at the new point compute the
high-level energies again and update δ_s, until the high-level difference between the two states is below `refine_mecp_tol_cm1` (default 50 cm⁻¹).
Each round adds only two high-level single points. Crossing-point analysis (DFT g, H, which are exactly the g, H of the shifted surfaces), SOC and
kinetics are then all done at this point, with E_X the average of the two high-level states. If it does not converge, it warns and continues with the last point.

* **Validation on CH₂ (`tests/test_isc_workflow.py` item 9, HF → MP2, command protocol).** 4 points:
  MP2 difference between the two states 3873 → −285 → 15 → −0.9 cm⁻¹. Compared with the true MP2 MECP (PySCF MP2 analytic
  gradients + the same MECP search, 5 steps): E_X is only 16.9 cm⁻¹ higher, max difference in atomic positions 0.015 bohr (0.169 bohr from the HF
  MECP); r(CH)/∠HCH: HF MECP 1.1548 Å / 75.14°, shifted surfaces 1.1240 / 88.66°, true
  MP2 MECP 1.1321 / 88.96°. With only an MP2 single point at the HF MECP, E_X would be 5038 cm⁻¹
  (14.4 kcal/mol) too high.
* **Mn(CO)₅Br, SC-NEVPT2 CAS(8,8) (`run7_nevpt2_mecp/`, one A100, 845 s including the crossing-point Hessians).**
  3 points: NEVPT2 difference between the two states −5557 → 329 → −27 cm⁻¹; the new point is 1.07 bohr from the DFT MECP (largest atomic displacement),
  and E_X is 2254 cm⁻¹ lower than the average at the DFT MECP. SOC at the new point is 310.1 cm⁻¹ (256.9 at the DFT MECP),
  peaked, linear-model a² 1.78.

| Crossing point | Threshold / cm⁻¹ (kcal/mol) | Product level / cm⁻¹ | SOC / cm⁻¹ | k_LZ(300 K) | k_WC(300 K) | k_ZN(300 K) |
|---|---|---|---|---|---|---|
| DFT (B3LYP-D3BJ), DFT MECP (`run4_gr/`) | 11895.7 (34.01) | 12211.3 | 256.9 | 2.69e-10 | 0 | 2.70e-10 |
| NEVPT2 single point, DFT MECP (`run6_avas/`) | 15834.9 (45.27) | 13491.0 | 256.9 | 1.17e-17 | 6.93e-18 | 1.78e-17 |
| NEVPT2, NEVPT2 MECP (`run7_nevpt2_mecp/`) | 13521.4 (38.66) | 13491.0 | 310.1 | 5.59e-15 | 1.93e-15 | 5.57e-15 |
| DLPNO-CCSD(T0) single point, DFT MECP (`run5_dlpno/`) | 14018.0 (40.08) | 13983.0 | 256.9 | 7.10e-14 | 1.78e-14 | 7.77e-14 |
| DLPNO-CCSD(T0), DLPNO MECP (`run7_dlpno_mecp/`) | 13649.8 (39.03) | 13988.3 | 265.0 | 5.49e-14 | 0 | 3.98e-14 |

(All in s⁻¹, singlet reference state, with the product-level floor.) Re-searching the MECP at the NEVPT2 level lowers the threshold by
2314 cm⁻¹ (6.6 kcal/mol) and raises the rate by a factor of 480: at the DFT MECP the two NEVPT2 states differ by 5557 cm⁻¹,
so the averaged E_X is much too high. The new MECP is very close to the triplet minimum (the triplet energy is only 430 cm⁻¹ higher), and the threshold is only
30 cm⁻¹ above the product level.

DLPNO-CCSD(T0) (`run7_dlpno_mecp/`, TightPNO, one A100, 4588 s in total: 3437 s for the three MECP points, about 18 min per point for its
two DLPNO single points; 1092 s for the two single points at the minima): at the DFT MECP the two states differ by only −666 cm⁻¹, and over three points
−666 → −95 → 17 cm⁻¹; the new point is only 0.108 bohr from the DFT MECP; the threshold drops by 368 cm⁻¹ (1.05 kcal/mol),
SOC 265.0 cm⁻¹, peaked, a² 1.84. But the product level (13988 cm⁻¹) is 338 cm⁻¹ above the new threshold, and the rate is set by the product
level, so k_LZ(300 K) actually decreases from 7.10e-14 to 5.49e-14 (the minimum energies of the two DLPNO runs differ by
5 cm⁻¹, from PNO differences); k_WC is truncated to zero (noted in the report). At their own MECPs, the NEVPT2 and DLPNO
thresholds differ by only 128 cm⁻¹ (13521 vs 13650), while with averaging at the DFT MECP they differ by 1817 cm⁻¹ (15835 vs 14018);
the adiabatic gaps of the two methods still differ by 497 cm⁻¹ (14670 vs 15168), and the rates by a factor of 10.

**⑦ Zhu–Nakamura (`zhu_nakamura.py`).** The workflow builds a one-dimensional linear model from the MECP's |Δg|, ḡ (two
diabatic states f_a·x, f_b·x plus a constant coupling H_SO, i.e. the model behind NAST's LZ/WC formulas), and computes the probability at each grid point with the ZN formula
for sloped (g₁·g₂ > 0) or peaked, so every run has k_ZN without a scan along the reaction coordinate (NAST's
approach is to give quartic polynomials for the two states). The point-by-point comparison with NAST and the problems in NAST: §0.1 and §0.2 items 13–15.
Accuracy: the sloped linear model has an exact solution (`coupled_channel_sloped`, renormalized Numerov coupled-channel equations,
integrated from the classically forbidden side to the open side and matched to adiabatic WKB waves, P = |S₁₂|²). With |Δg| 0.02, ḡ 0.01 Eh/bohr,
μ 20 amu, the ratio of P to the exact value (E − E_X / cm⁻¹):

| SOC / cm⁻¹ (a²) | Formula | −500 | −200 | −50 | 0 | +50 | +300 | +1000 |
|---|---|---|---|---|---|---|---|---|
| 20 (453) | ZN | 0.950 | 0.434 | 0.461 | 0.902 | 0.938 | 0.841 | 0.977 |
| | WC | 1.017 | 1.013 | 1.014 | 1.014 | 1.015 | 1.032 | 1.019 |
| 100 (3.62) | ZN | 1.023 | 0.863 | 0.860 | 0.867 | 0.970 | 0.904 | 0.985 |
| | WC | 1.303 | 1.356 | 1.403 | 1.426 | 1.454 | 2.379 | 1.633 |
| 300 (0.134) | ZN | 0.869 | 0.895 | 0.956 | 0.961 | 1.016 | 1.018 | 0.753 |
| | WC | 11.8 | 18.1 | 27.2 | 33.5 | 44.3 | 14.1 | 26.7 |

At strong coupling (a² ≲ 4) ZN is within 25 %, while WC is off by 30 % to a factor of 60; at weak coupling WC (first order) is accurate, while ZN, slightly below the crossing point,
is only 0.38–0.57 of the exact value, and on the HF crossing of CH₂ (a² 1.3×10⁶) only 0.013–0.67. So the report recommends a formula by
a²: sloped with a² > 10 uses k_WC, a² < 1 (strong coupling) uses k_ZN, and the rest (including peaked) uses k_ZN;
the peaked formula agrees with WC at weak coupling (4–12 % point by point, 0.6 % in k(T)). NAST's peaked ZN, as is, gives NaN at every grid point in our three tests
(SOC 5, 50, 200 cm⁻¹) (the extremum search for R_t is wrong, §0.2 item 14); after fixing it,
the grid points with E < E_b in the SOC 5 example differ from `nast=True` by ≤ 2.3e-7, while E > E_b is still NaN. So for peaked at
E > E_b the only comparisons are with MESMER's formula and with WC.
Mn(CO)₅Br is peaked, a² 1.6–1.8, SOC 257–310 cm⁻¹. When the product level is near or above the threshold (DFT MECP,
NEVPT2 MECP) there is no tunneling region, and k_ZN differs from k_LZ by < 1 %; in the NEVPT2 single-point row the product level is 2344 cm⁻¹ below the threshold,
and k_ZN is 52 % higher than k_LZ (tunneling). The WC P exceeds 1 not far above the threshold (and is truncated), so k_WC is too low or zero.

## 5. Dependency graph

```
Existing: G RKS/UKS SCF·gradient·Hessian, geomopt │ E patch_all, stability, rohf_grad,
          casscf_gpu/fci_gpu, lo_gpu, Hessian acceleration │ P thermo, fci, pyscf-properties SOMF
                      │
   ┌──────────────────┼───────────────────────┬──────────────────────────┐
   ▼                  ▼                       ▼                          ▼
 SI0 oracle        SI4 Step-1 driver       SI2 n−1 MECP               SI3 SOC
 (ORCA+NAST)          │                       │                          │  └──► SI7 GPU SOC integrals (optional)
   │  validates ──────┼──────────────► (validates SI1–SI5)               │
   ▼                  │                       ▼                          │
 SI1 kinetics core ───┼─────────────────────► SI5 MECP vibrational data  │
   │                  │                       │                          │
   └──────────────────┴───────────────────────┴──────────────────────────┴──► SI6 end-to-end workflow ──► SI8 extensions
```

* **Critical path:** SI2 → SI5 → SI6.
* **Can start in parallel right away:** SI0, SI1, SI3, SI4. SI1 and SI3 are first developed on the ORCA MECP
  geometries produced by SI0, without waiting for SI2.
* **The only hard dependency on existing modules is `casscf_gpu.CASCI` with an ROHF reference.** It has tests, but only for
  the O₂ triplet; two cases must be added: "two multiplicities on the same set of ROHF orbitals" and transition-metal basis sets.

---

## 6. Validation and benchmark systems

* **Systems.** These meet the generalization requirement of "at least two sizes and two classes of systems"
  (`optimization-must-generalize-across-systems`):
  1. fac-[Mn(bpy)(CO)₃Br]: S/T, 26 atoms, the low-spin state is closed shell (RKS vs UKS);
  2. [Fe(SCH₃)₄]²⁻ T/Q and [Fe(SCH₃)₄]⁻ Q/S: both states open shell, with Varganov's published
     MECP geometries available;
  3. [Ni(OAc)]⁺ D/Q: half-integer spin, to test the M_S components and the ±M combination of Eq. 2;
  4. Fe(II)-porphyrin T/Q: the NAST pyMECP vs ORCA example, to test the MECP;
  5. an open-shell complex with more than 100 atoms from `benchmarks/molecules/tmc_cases.txt`, to
     measure the GPU advantage (at this size ORCA's numerical Hessian needs thousands of gradients).
* **Both versions must pass.** New modules must pass on GPU4PySCF 1.8.1 (`barw-dev`) and on 1.9.2 (
  `port/gpu4pyscf-1.9.2`). All new kernel calls go through `compat`.
* **Correct first, then fast** (FEATURE_TARGETS rule 2). SI1–SI3 all pass their oracles before any timing is reported.
* **Location of the oracle data.** All in `$PSCRATCH/spin_crossing/`, not in the repository (the SPINKS license
  does not allow redistribution):
  * `ext/spinks_dl/SPINKS-main/examples/`: the 11 SPINKS examples (the tests point the environment variable
    `SPINKS_EXAMPLES` here);
  * `ext/nast_dl/NAST-main/`: NAST source (MIT); `ext/nast_build/nast.x` is the original build,
    `ext/nast_build_hp/nast_hp.x` the full-precision-output build (only the write formats of `prob.f90`, `rate.f90`,
    `rovidos.f90` were changed; the tests point `NAST_EXE` to it);
  * `soc_dev/`: ORCA 6.1.1 SOC oracles, one `<mol>_2step/` directory per molecule
    (`rohf.inp` computes the ROHF first, then `soc_{e1,exact,ri1x,rijx,e1j}.inp` read it with MORead and run
    CASSCF maxiter 1 + SOC), and `ch2_<flags>/` for trying `SOCFlags` one by one on CH₂;
  * `mecp_dev/ch2_hf/`: the CH₂ MECP from ORCA `SurfCrossOpt TightOpt`;
  * `nast_runs/`: NAST runs on the Mn example;
  * `wf_dev/ch2_orca/`: ORCA 6.1.1 minima, Freq, EnGrad for the CH₂ workflow test;
  * `wf_dev/mnco5br/`: workflow runs for Mn(CO)₅Br (`run2/`, `run3/`, §4.2), MECP
    searches from various starting points (`from_*`, `follow_*`), and the ORCA two-step SOC oracle at the MECP (`orca_soc/`);
  * `wf_dev/ni_oac/`: the workflow run for the Ni example (`run1/`) and the two-step SOC oracle at the MECP (`orca_soc/`);
    `wf_dev/mk_orca_soc_gen.py` generates these three ORCA inputs for the MECP of any run.

---

## 7. Decisions made and items to confirm

Decided by the user (2026-12-02):

1. Do the SI8 extensions.
2. The kinetics and workflow code goes in Electrolites, in the subpackage `electrolites/isc/`.
3. SOC matches ORCA by default, with the exact version as an option.

**Item 3 confirmed (2026-12-02): default `method='exact'`.** The original recommendation assumed that "ORCA's SOMF default is RI-SOMF(1X)".
Tests (§3.2) show that the `SOCFlags 1,4,3,0` that SPINKS uses, which is ORCA's
CASSCF+SOC default without AuxJ, **is itself exact SOMF** (exact Coulomb, all-center exchange). "Match ORCA" and
"exact" are therefore the same option. The code's default is now `method='exact'`, i.e. matching SPINKS/ORCA;
`'ri1x'` (ORCA's `RI-SOMF(1X)`) is the cheap option. Cost: exact is O(N⁴) on the CPU; for the Mn example
ORCA took 600 s on 12 cores. If speed matters more, the default can be changed to `'ri1x'`, and SOC_eff will differ by 1–4%.

## 8. Required literature

**P0: correctness of the implementation depends directly on these**

1. The SPINKS SI, Part S1 and Part S2 (doi:10.1021/acs.jctc.6c01615). It contains λ, the choice of RC,
   the ZPE treatment, the ORCA inputs, and all numbers for the 11 systems.
2. F. Neese, *J. Chem. Phys.* **2005**, 122, 034107 (SOMF).
3. J. N. Harvey, M. Aschi, H. Schwarz, W. Koch, *Theor. Chem. Acc.* **1998**, 99, 95 (MECP algorithm).
4. M. Rooein, S. A. Varganov, *Mol. Phys.* **2023**, 121, e2164654 (M_S-resolved SOC and rates).
5. V. D. Dergachev et al., *Top. Curr. Chem.* **2022**, 380, 15 (NAST).
6. The three sections of the ORCA 6 manual on `%rel` (SOCType/SOCFlags/SOCMaxCenter), CASSCF+SOC, and
   `SurfCrossOpt`/`SurfCrossNumFreq`.

**P1: for validation or optional routes**

7. M. J. Bearpark, M. A. Robb, H. B. Schlegel, *Chem. Phys. Lett.* **1994**, 223, 269.
8. E. I. Dashevskaya, E. E. Nikitin, H.-J. Troe, *Z. Phys. Chem.* **2018**, 232, 311 (WC/Airy).
9. G. E. DePolo, D. S. Kaliakin, S. A. Varganov, *J. Phys. Chem. A* **2016**, 120, 8691,
   **together with the SI** (rubredoxin MECP geometries).
10. A. O. Lykhin et al., *Int. J. Quantum Chem.* **2016**, 116, 750.
11. A. Fernández-Ramos et al., *Theor. Chem. Acc.* **2007**, 118, 813 (symmetry numbers).
12. B. G. Levine, J. D. Coe, T. J. Martínez, *J. Phys. Chem. B* **2008**, 112, 405
    (needed only for the geomeTRIC penalty-function route).
13. B. A. Hess, C. M. Marian, U. Wahlgren, O. Gropen, *Chem. Phys. Lett.* **1996**, 251, 365
    (needed only for AMFI).

The NAST manual v2 is in `doc/` of the NAST repository. P0 items 1–5 and P1 item 9, as well as Rooein & Varganov
*J. Chem. Phys.* **2024**, 161, 164306 (NAST in magnetic fields, used by SI8), have all been downloaded to
`~/vibeqc/papers/spin-inversion/`. For item 6 (the `%rel` section of the ORCA manual), no description of `SOCFlags` was found in the
manual web pages on faccts.de; it was confirmed item by item from ORCA's own printout instead (§3.2).
