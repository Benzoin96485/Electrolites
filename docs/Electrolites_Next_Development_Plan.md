# Electrolites development roadmap

The next release should turn existing GPU solvers into complete, usable methods. Start with population and state analysis, standalone DLPNO-MP2, and basic magnetic properties. Then develop open-shell correlation and analytic derivatives, multistate spin–orbit coupling, and local energy decomposition. These capabilities provide the densities, response equations, and state and fragment definitions needed for the later work.

The roadmap covers all 95 rows of the [ORCA 7 gap analysis](https://github.com/Benzoin96485/Electrolites/blob/30b9ceec7cb1f0dab401610fd24f2858c8236af6/docs/ORCA7_COMPARISON_ORCA_ONLY.md). The analysis used Electrolites at `0f13575` with GPU4PySCF 1.8.1. Commit `30b9cee` added the two comparison documents without changing the implementation baseline. The roadmap records proposed work and acceptance criteria. The [companion comparison](https://github.com/Benzoin96485/Electrolites/blob/30b9ceec7cb1f0dab401610fd24f2858c8236af6/docs/ORCA7_COMPARISON_ELECTROLITES_ONLY.md) records existing capabilities.

## Implementation evidence

| Existing implementation or measurement | Development implication |
|---|---|
| The DLPNO drivers already have an LMP2 stage, including an RHF gradient level and an LMP2 stage in the high-spin ROHF/QRO driver. | Expose a standalone method and verify that its normal entry point skips CCSD and triples. |
| Canonical CCSD has Λ and density matrices. The current 2-RDM stores a dense four-index array and a virtual-space intermediate. | Build blocked derivative contractions, orbital response, and energy-weighted densities before scaling canonical CC gradients. |
| The ISC code already builds SOMF operators and spin-projection-resolved matrix elements. Its public interface couples roots from two multiplicities. | Reuse the operator and matrix elements to build a general state-interaction Hamiltonian and transform properties into the mixed-state basis. |
| GPU ADC(2) explicitly disables transition properties. The double-hybrid gradient path currently limits the XC and exchange forms it accepts. | Validate transition amplitudes and normalization before enabling ADC properties. Add the missing double-hybrid response and derivative terms before extending the functional catalogue. |
| Existing MRPT2 avoids materializing the full 4-RDM. It still has determinant-space intermediates and a resident class-G amplitude bottleneck. | Design the larger active-space solver and the corresponding PT2 contractions together. Profile both exact-CI and large-external-space limits. |
| An unscreened GPU seminumerical exchange prototype was 33–240 times slower than the exact GPU K build on the cases tested. | Revisit COSX when a screened design has a measurable end-to-end case. Compare against the current best GPU exact-exchange path. |

Implementation references: [DLPNO guide](README_dlpno.md), [DLPNO gradient validation](DLPNO_MULTIGPU_VALIDATED.md), [MRPT2 plan, §§8.8–8.9](MRPT2_PLAN.md), [PySCF feature targets, §14.3](FEATURE_TARGETS_PYSCF_2.13.md), [CCSD densities](../electrolites/ccsd_rdm_gpu.py), [ADC](../electrolites/adc_gpu.py), and [SOMF](../electrolites/somf.py).

## Priorities and milestones

Prioritize capabilities that reuse existing kernels, unlock several methods, address established workloads in transition-metal chemistry and local correlation, and have an independent numerical reference. Record the Hamiltonian, reference, approximation, and backend explicitly. Distinguish external interfaces, CPU-backed methods, and native GPU stages in the capability matrix.

| Milestone | Priority | Deliverable and exit criterion |
|---|---|---|
| M0 | P0 | Verify the capability matrix by reference, Hamiltonian, functional, fitting, solvent, derivative order, and property. Give each first-release task a method definition, a reference input, and explicit handling of unsupported combinations. |
| M1 | P1 | Deliver usable analysis and state interfaces, standalone DLPNO-MP2, basic magnetic quantities, ΔSCF, and ADC transition properties. Verify results and execution paths through public entry points. |
| M2 | P1 | Develop three independent tracks for correlation and derivatives, magnetic properties and state mixing, and fragment-based local correlation. Each track needs a small-system reference and a representative performance and memory case. |
| M3 | P2 | Extend correlated solvation, excited-state derivatives and spectroscopy, EOM, and electric and magnetic response. Validate each model and derivative under its stated reference and state conventions. |
| M4 | P2 | Expand the exact active-space backend, choose an initial selected-CI or DMRG backend, and provide compatible PT2 contractions. Demonstrate progress beyond the existing CAS(14,14) practical baseline under a stated resource budget and characterize approximation convergence. Start the literature and capacity work during M0. |
| M5 | P3 | Develop higher-order CC and MR methods, F12, local EOM/STEOM, and advanced properties. Validate the algebra independently on small problems and measure memory before scaling. |
| M6 | P4 | Evaluate specialized methods, alternative Hamiltonians, and compatibility features against specific scientific use cases. Require a method definition, usable parameters, and a reference before implementation. Apply a performance and accuracy gate to replacement algorithms. |

## First implementation queue

| Order | Task | Scope and acceptance |
|---|---|---|
| 1 | Capability probes and numerical references | Audit actual backend entry points, including finite-nucleus support, existing orbital analysis, and NTO helpers. Track energy, gradient, and property support separately. |
| 2 | Population analysis, NTOs, and FOD | Reuse orbital localization projectors, density and grid functions, and transition densities. Start with Mulliken, Löwdin, Mayer, spin populations, and TDA/TDDFT NTOs. Check charge and spin sums, the AO metric, and transition-density reconstruction. State the FOD occupation and temperature convention. Follow with Hirshfeld, MBIS, and local spin. |
| 3 | Public AVAS, UNO/UCO/QRO, and orbital tracking | Reuse the ISC and DLPNO implementations. Preserve SOMOs, report projection weights at the active-space boundary, and track subspace overlap across geometries and references. Add APC and DMET-CAS subsequently. |
| 4 | Standalone DLPNO-MP2 | Expose RHF energy and the existing analytic gradient level. Expose energy on the existing high-spin ROHF/QRO route. Verify weak and distant pair corrections, tight-threshold comparison to canonical MP2, and absence of CCSD and triples from the call path. |
| 5 | EFG, FC/SD hyperfine, and broken-symmetry exchange | Specify tensor units, isotope conventions, the spin Hamiltonian, and the projection formula. Provide the electronic EFG and hyperfine contributions. Add calibrated Mössbauer shifts, higher-order SOC terms, and property gradients as separate deliverables. |
| 6 | MOM/IMOM ΔSCF and state tracking | Support user-specified occupations and report overlap, occupation, and spin contamination. Check state retention across initial guesses and displaced geometries. Follow with state search, spin purification, nonorthogonal transition densities and dipoles, and generalized Mulliken–Hush couplings. |

Complete M1 with ADC(2) transition amplitudes and strengths and basic ECD. Validate normalization and CPU/GPU agreement separately for EE transition moments and IP/EA spectral weights. For ECD, start with supported closed-shell TD states and an explicit gauge.

### M1 status (merged to `main` in PR #4)

| Order | Status | Write-up |
|---|---|---|
| 1 | Done. Baseline matrix of 198 probes; finite nucleus, ROHF/ROKS Hessians, mGGA/RSH NMR and ROKS TD are the open gaps. | [CAPABILITY_PROBE_M0.md](CAPABILITY_PROBE_M0.md) |
| 2 | Done: Mulliken, meta-Löwdin, Löwdin, Mayer and spin populations, NTOs and FOD, on the GPU. [M3](M3_POPULATION.md) adds Hirshfeld, MBIS, local spin and UNO compositions. | [M1_POPULATION_NTO_FOD.md](M1_POPULATION_NTO_FOD.md) |
| 3 | Done: UNO, UCO, QRO, AVAS with SOMOs and boundary weights, and subspace tracking. [M3](M3_ACTIVE_SELECTION.md) adds APC-N and DMET-CAS. | [M1_ACTIVE_SPACE.md](M1_ACTIVE_SPACE.md) |
| 4 | RHF and high-spin ROHF/QRO energies and analytic gradients are available without a CC stage. Open-shell MP2 includes optional RMP2 singles. | [M1_DLPNO_MP2.md](M1_DLPNO_MP2.md), [DLPNO_OPEN_GRADIENT.md](DLPNO_OPEN_GRADIENT.md) |
| 5 | Electronic EFG, signed quadrupole moments, 57Fe quadrupole splitting, FC + SD hyperfine tensors and two-center J estimates are available. [Multicenter exchange](M3_MULTICENTER_EXCHANGE.md) adds signed spin configurations and residuals. Calibrated isomer shifts, SOC hyperfine terms, J decomposition and gradients remain open. | [M1_EFG_HFC_BS.md](M1_EFG_HFC_BS.md) |
| 6 | Done: IMOM/MOM ΔSCF from user-specified occupations, with overlap, collapse and spin diagnostics, ZRB singlet purification, gradients, and tracking across geometries. Next: state search, NOCI transition densities and Mulliken–Hush couplings. | [M1_DELTA_SCF.md](M1_DELTA_SCF.md) |
| 7 | Done: ADC(2) EE oscillator strengths and transition densities and IP/EA spectroscopic factors on the GPU; ECD rotatory strengths (length and velocity gauge, explicit origin) for RHF/RKS TDA/TDDFT. | [M1_ADC_PROPERTIES_ECD.md](M1_ADC_PROPERTIES_ECD.md) |

## M2 implementation tracks

**Correlation and derivatives.** Implement DF-UMP2 relaxed densities and analytic gradients, then high-spin ROHF-MP2 gradients. Validate the three spin blocks, frozen core, semicanonical orbitals, and orbital response. Expand double hybrids from defined global-GGA SCS/SOS parameters to meta-GGA, range separation, and open shells. Record the SCF exchange split, PT2 interaction, coefficients, and dispersion convention for each functional.

Implement RCCSD analytic gradients with the existing Λ equations, blocked density contractions, an orbital Z-vector, energy-weighted density, and frozen-core response. Extend to CCSD(T) after validating CCSD. Develop canonical UCCSD and UCCSD(T) alongside the gradient effort, then add Λ, densities, EOM, and derivatives. Distinguish UHF and semicanonical ROHF references and use the closed-shell limit as a regression check.

**Magnetic properties and state mixing.** Extract the reusable SOMF operator with explicit mean-field density, units, and complex tensor conventions. Preserve the exact, RI-J with one-center exchange, and one-electron options. Assemble the CAS state-interaction Hamiltonian on a common orbital basis, including the required within- and between-multiplicity matrix elements. Validate spin-free CAS energies first, then offer explicitly labeled diagonal PT2 energy corrections. Transform operators into the mixed-state basis.

Develop the SCF response and CAS/QDPT routes to the g-tensor separately. Report the spin–spin and SOC contributions to ZFS individually. Extend from SOC-TDA to full SOC-TDDFT after checking state phases, normalization, and mixed-state intensities. For quantitative heavy-element targets, validate finite-nucleus and property-specific X2C picture-change treatments before release. Build ligand-field and temperature- or field-dependent magnetic properties on the resulting state and operator interfaces.

**Local correlation and interaction analysis.** Define fragments, localized orbital assignments, and an energy ledger. Implement ground-state multi-level DLPNO with explicit rules for cross-fragment pairs, triples, and domain merging. Check the uniform-threshold limit and accuracy as thresholds tighten. Implement closed-shell LED, then high-spin open-shell and fragment-pairwise LED. Check reference, preparation, dispersion, nondispersion, and triples contributions and verify that they reconstruct the interaction energy. Add covalent fragmentation, dispersion interaction density, HFLD, and atomic decomposition as separate extensions.

### M2 status (branch `feat/roadmap-m2`)

| track item | status | write-up |
|---|---|---|
| Correlation 1: DF-UMP2 relaxed densities and gradients (D01, UHF half) | Done: UHF reference (exact or DF SCF), frozen core, SCS. Densities agree with PySCF `dfump2_native` to about 1e-12; the correlation gradient agrees with finite differences to 3e-10 or better. Also fixes a DF-response precision floor in the RHF path. Merged in PR #5. | [M2_DFUMP2_GRAD.md](M2_DFUMP2_GRAD.md) |
| Correlation 2: open-shell double hybrids (A05, open-shell gradients) | Done: UKS reference (global-hybrid or pure LDA/GGA parent) with the KS response, the XC cross term and frozen core; `DoubleHybrid` picks UKS for open shells. Closed-shell limit 1e-11; relaxed density against finite fields and gradient against frozen-grid finite differences to 2e-10 or better (correlation part, including FeCl4⁻). Merged in PR #6. | [M2_DH_UKS_GRAD.md](M2_DH_UKS_GRAD.md) |
| Correlation 3: high-spin ROHF-MP2 gradients (D01, ROHF half) | Done: RMP2 (semicanonical orbitals with singles, ORCA's ROMP2 conventions) energy, relaxed density and gradient, with exact or DF SCF, frozen core and SCS, in `electrolites.dfromp2`. The Z-vector uses the exact ROHF Jacobian. Energies match ORCA 6.1.1 to 1e-9; the correlation gradient matches finite differences to ≤ 1e-9 (5e-11 on NH2 and CH2, 9e-10 on [Fe(H2O)6]3+), and the gradient costs the same as DF-UMP2's (Cu macrocycle²⁺ def2-TZVP: 50.6 s). D01 is complete. Merged in PR #8. | [M2_ROMP2_GRAD.md](M2_ROMP2_GRAD.md) |
| Correlation 4: meta-GGA and range-separated double-hybrid parents (A05) | Done: double-hybrid gradients and relaxed densities with meta-GGA (τ, no Laplacian) and range-separated (short-range DFT + long-range HF) parents, RKS and UKS, exact or DF, frozen core. `PARAMETERS` holds 25 named functionals (B2PLYP/DSD/r2SCAN/ωB2PLYP/RSX families), and every entry's energy matches ORCA 6.1.1 (PBE-QIDH with ORCA's rounded coefficients): 1e-8 for LDA/GGA, 5e-8 for r2SCAN, 1.4e-8 in the PT2 part and 2.3e-6 in the KS part for range-separated (ORCA's own short-range exchange). D16 is fixed: GPU4PySCF dropped the omega of composed RSH xc strings, a silent 0.24 Eh error. The correlation gradient matches frozen-grid finite differences to ≤ 4e-10 (4.6e-11 on FeCl4⁻ with ωB2GP-PLYP, 3.5e-10 on [Fe(H2O)6]3+ with Pr2SCAN69). UKS gradient on the Cu macrocycle²⁺ (def2-SVP): 26.9 s for ωB2PLYP and 28.8 s for r2SCAN-QIDH, against 21.2 s for B2PLYP. See [M3 double-hybrid response](M3_DH_TD.md) for the global models. | [M2_DH_MGGA_RSH_GRAD.md](M2_DH_MGGA_RSH_GRAD.md) |
| Correlation 5: DF-RCCSD analytic gradients (E04, RCCSD part) | Done: closed-shell density-fitted CCSD energy, Λ, (T) energy and analytic nuclear gradients on RHF references (exact or DF SCF, frozen core) in `electrolites.dfccsd`. The existing GPU CCSD, Λ and (T) run unchanged on the fitted integrals; the 2-RDM is contracted block by block into a three-index density, never stored, then goes through the orbital Z-vector, the frozen-core response and the energy-weighted density. Energy, amplitudes, λ and (T) match PySCF's CPU DF-CCSD to ≤ 5.1e-14 / 3.0e-12 / 2.3e-12 / 7.3e-15. The correlation gradient matches finite differences to ≤ 3.1e-10 (water, [CuCl2]⁻, [Zn(H2O)6]²⁺). After Λ the gradient takes 1.5 s (alanine dipeptide/cc-pVDZ), 3.3 s (ferrocene/def2-SVP) and 16.1 s (ferrocene/def2-TZVP, v = 367). CCSD + Λ is 38x PySCF's DF-CCSD on 16 cores. Next on E04: the CCSD(T) gradient, then UCCSD/UCCSD(T). | [M2_DFCCSD_GRAD.md](M2_DFCCSD_GRAD.md) |
| Correlation 6: DF-RCCSD(T) analytic gradients (E04, CCSD(T) part) | Done: DF-CCSD(T) analytic nuclear gradients on RHF references (exact or DF SCF, frozen core): `DFCCSD(mf).Gradients(ccsd_t=True)`. `electrolites.dfccsd_t` builds the (T) Λ source terms and the triples response densities from (a, b) slabs of o³v. r6 acts on the occupied indices, through the permutational symmetry of w, so the oo and vv blocks both close within a slab. The w build is five concatenated strided-batched GEMMs, and the products come from permutation-cube kernels; dovvv is contracted with the fitted coefficients in place and never stored. The densities feed item 5's blocked three-index density, Z-vector and assembly. Sources and densities match PySCF's 6-index `ccsd_t_lambda_slow`/`ccsd_t_rdm_slow` to 1e-17, and the CCSD(T) λ to 2e-10. The correlation gradient matches finite differences to ≤ 3.7e-10 (water, [CuCl2]⁻, [Zn(H2O)6]²⁺). The (T) gradient takes 36 s (alanine dipeptide/cc-pVDZ), 68 s (ferrocene/def2-SVP) and 1134 s (ferrocene/def2-TZVP, v = 367). The (T) Lagrangian is 3.6–3.8x the (T) energy, and the rest is mostly a second Λ solve. Next on E04: UCCSD/UCCSD(T). | [M2_DFCCSD_T_GRAD.md](M2_DFCCSD_T_GRAD.md) |
| Correlation 7: DF-UCCSD and UCCSD(T) energies (E01) | Done: open-shell density-fitted CCSD and (T) on UHF and semicanonical high-spin ROHF references (exact or DF SCF, frozen core) in `electrolites.dfuccsd` and `electrolites.uccsd_t_gpu`. The amplitude equations are PySCF's `uccsd.update_amps` on device arrays; the fitted B is the only resident integral tensor, and the ladder is formed in virtual blocks (same-spin triangle only). The (T) applies the occupied antisymmetriser while it builds W, with strided-batched GEMMs whose operands are concatenated to K = v + o, at cuBLAS's FP64 rate for these shapes. Energy, amplitudes and (T) match PySCF's CPU DF-UCCSD and UCCSD(T) to ≤ 3.1e-12 / 1.3e-10 / 1.1e-14 (NH2, CH2, FeCl4⁻; [Fe(H2O)6]³⁺ by PySCF's residual). The closed-shell limit reproduces item 5's `DFCCSD`, and PySCF's UCCSD(T) matches ORCA 7's conventional UHF-CCSD(T) to 1e-10. CCSD + (T): 11 + 18 s ([Fe(H2O)6]³⁺/def2-SVP), 92 + 170 s ([Fe(H2O)6]³⁺/def2-TZVP, ROHF), 49 + 45 s (ferrocenium/def2-SVP), 797 + 642 s (ferrocenium/def2-TZVP, v = 367, 68 GB of device memory). The CCSD is 48x PySCF's CPU DF-UCCSD on 16 threads (FeCl4⁻). Next on E01/E04: UCCSD Λ, densities and gradients. | [M2_DFUCCSD.md](M2_DFUCCSD.md) |
| Correlation 8: DF-UCCSD Λ and analytic gradients (E04, UCCSD part) | Done (merged, PR #13): UCCSD Λ, response densities and DF-UCCSD analytic nuclear gradients on UHF references (exact or DF SCF, frozen core) in `electrolites.dfuccsd_grad`. Λ is PySCF's `uccsd_lambda` on device arrays and item 7's fitted integrals. It stores PySCF's four W_vvvo intermediates when they and the DIIS vectors fit, and otherwise contracts their pieces with λ every iteration. The 2-RDM blocks are contracted with the fitted coefficients as they are built: o v³ blocks in occupied slices, v⁴ blocks in virtual slices, no block whole. They give a per-spin three-index density, and the two spins' orbital responses are solved as one coupled UHF Z-vector. λ matches PySCF to ≤ 4.1e-12 and the densities match its dense RDMs to 2e-17. The correlation gradient matches finite differences to ≤ 3.3e-10 (NH2, CH2, FeCl4⁻, [Fe(H2O)6]³⁺), and the closed-shell limit reproduces item 5's gradient to 1.8e-12. Λ + gradient takes 12 s ([Fe(H2O)6]³⁺/def2-SVP), 92 s (def2-TZVP) and 633 s (ferrocenium/def2-TZVP, v = 367, 44 GB), 0.8–1.1x the CCSD. Λ runs 52–60x PySCF's 16-thread CPU code. Next on E04: the UCCSD(T) gradient, then ROHF-CCSD gradients. | [M2_DFUCCSD_GRAD.md](M2_DFUCCSD_GRAD.md) |
| Correlation 9: DF-UCCSD(T) analytic gradients (E04, UCC(T) part) | Done (merged, PR #15): DF-UCCSD(T) analytic nuclear gradients on UHF references (exact or DF SCF, frozen core): `DFUCCSD(mf).Gradients(ccsd_t=True)`. `electrolites.dfuccsd_t_grad` builds the (T) Λ sources and density increments of PySCF's `uccsd_t_lambda` and `uccsd_t_rdm` (which a torch autodiff of the UCCSD(T) energy confirms to 1e-17) from slabs, never o³v³. The same-spin cases reuse item 6's (a, b) slabs. The mixed cases use slabs of fixed b, a block of the lone occupied index and every pair index, built by cuTENSOR contractions, and every o v³ increment is contracted with the fitted coefficients once complete. The increments feed item 8's blocked densities, second Λ solve and coupled UHF Z-vector. PySCF's own `grad.uccsd_t` misses finite differences by 2.6e-4 Eh/Bohr (an assembly bug), so the oracles are finite differences and the closed-shell limit. Sources and densities match PySCF's formulas to 6e-15, the CCSD(T) λ to 1.2e-12, and the correlation gradient matches finite differences to ≤ 3.2e-10 (NH2, CH2, FeCl4⁻, [Fe(H2O)6]³⁺). The closed-shell limit reproduces item 6 to 2.0e-12. The (T) gradient takes 148 s ([Fe(H2O)6]³⁺/def2-SVP), 234 s (alanine dipeptide⁺/cc-pVDZ), 399 s (ferrocenium/def2-SVP) and 2305 s ([Fe(H2O)6]³⁺/def2-TZVP, first version). The (T) Lagrangian is 7.5–8.2x the (T) energy at def2-SVP size, against 3.7x for item 6: the open-shell energy kernel uses more of the triples' antisymmetry than the Lagrangian slabs do. Next on E04: ROHF-CCSD gradients. | [M2_DFUCCSD_T_GRAD.md](M2_DFUCCSD_T_GRAD.md) |
| Correlation 10: ROHF-CCSD and ROHF-CCSD(T) analytic gradients (E04, ROHF part) | Done (merged, PR #16): analytic nuclear gradients of item 7's ROHF-based DF-UCCSD and DF-UCCSD(T) (semicanonical high-spin ROHF, f_ov terms kept, exact or DF SCF, frozen core): `DFUCCSD(rohf).Gradients(ccsd_t=...)`. Neither PySCF (its UCCSD gradient refuses non-canonical references) nor ORCA 7 (AUTOCI gradients: RHF and UHF) has them. Item 8's Λ and densities and item 9's (T) Lagrangian run unchanged; their f_ov terms, zero on UHF, now match PySCF on ROHF Fock matrices (the CCSD and CCSD(T) λ to ≤ 7.4e-13 / 5.2e-12, the (T) sources and densities to 5e-15). The orbital response is item 3's exact ROHF Z-vector (factored out as `dfromp2._rohf_z`), driven by the spin-summed orbital gradient in the ROHF basis; its sd block carries α's (s, frozen d) rotation, to which E_c is not invariant. The frozen core of ROHF orbitals is fixed by the Roothaan condition (F_c)_fi = 0. The correlation gradient matches finite differences to ≤ 5e-12 (NH2 exact ROHF, CH2 triplet DF-ROHF with frozen 1s) and 1.0e-9 ([Fe(H2O)6]³⁺), the Lagrangian is stationary in every ROHF rotation, and the closed-shell limit reproduces item 6 to 1.9e-12. The ROHF response adds under 0.6 s, so the timings match the UHF ones: CCSD gradient 11.6 s and (T) gradient 148 s ([Fe(H2O)6]³⁺/def2-SVP), 37 s and 235 s (alanine dipeptide⁺), 37 s and 400 s (ferrocenium/def2-SVP), 91 s and 1946 s ([Fe(H2O)6]³⁺/def2-TZVP). The shared Z-vector PCG now applies the response to unit-norm vectors: an exact-integral response's absolute screening had stalled it near 5e-10 relative (300 iterations on NH2 exact ROHF, now 11–13); on an exact-SCF [Fe(H2O)6]³⁺/def2-SVP ROHF-CCSD gradient the Z-vector drops from 393 s (194 iterations) to 25.5 s (11). E04's M2 scope (RCCSD, CCSD(T), UCC on UHF and ROHF) is complete. Item 11 below covers open-shell EOM-CCSD (G09). | [M2_ROCCSD_GRAD.md](M2_ROCCSD_GRAD.md) |
| Correlation 11 — open-shell EOM-CCSD (G09, UHF/ROHF part) | Merged in [PR #17](https://github.com/Benzoin96485/Electrolites/pull/17). `DFUCCSD` provides right EOM-IP, EA, spin-conserving EE and spin-flip EE on UHF and semicanonical high-spin ROHF. The fitted four-virtual diagonal, high-spin lowering guess, target overlaps and merged EE spectrum are tested separately. The maximum relative PySCF sigma error over six references is 7.1e-12. The four-root comparisons use NH2, CH2 and FeCl4⁻. Water checks the restricted limit. The separate [Fe(H2O)6]³⁺/def2-SVP benchmark took 384 s from SCF through all sectors on an A100-40GB, with pinned host storage for the spin-flip subspace. See [M3](M3_UEOM_DYSON.md) for IP/EA left vectors and Dyson orbitals. Open-shell EE left vectors and transition moments, CCSD(2) and CVS remain open. | [M2_DFUEOM.md](M2_DFUEOM.md) |
| Magnetic 1 — CAS spin–orbit state interaction (B03, H13, I01 and I03 in part) | Merged in [PR #17](https://github.com/Benzoin96485/Electrolites/pull/17). The reusable SOMF operator and common-orbital CASCI driver support multiple roots and spins, optional diagonal SC-NEVPT2, transformed operators, Kramers-pair g values, SOC-only D, magnetization and differential susceptibility. Matched-orbital SOC levels agree with ORCA 7 within 4.1e-5 cm⁻¹ on CH2 and H2CN. The 28-component FeCl4⁻ test compares CPU, GPU and explicit spin lowering. CPU is faster for the two timed sizes. Full g-tensor terms, SCF response and picture-change corrections remain open. | [M2_CAS_QDPT.md](M2_CAS_QDPT.md) |
| Magnetic 2 — CAS dipolar spin–spin coupling (I03 and H13 in part) | Merged in [PR #17](https://github.com/Benzoin96485/Electrolites/pull/17). `with_spin_spin()` gives direct SSC and joint SOC + SSC splittings. Equal-multiplicity SSC includes transitions between roots. CH2 and H2CN, four active spaces, agree with ORCA 7 within 7.8e-5 cm⁻¹ in the levels. Full rank-two SSC including ΔS=2 is tested against explicit spin-orbital contractions through FeCl4⁻. Exact integrals are faster on CPU at the tested sizes. Coupled-perturbed and CC response remain open. | [M2_CAS_SSC.md](M2_CAS_SSC.md) |
| Magnetic 3 — restricted SOC-TDA and SOC-TDHF/TDDFT (B03 and G07 in part) | Merged in [PR #17](https://github.com/Benzoin96485/Electrolites/pull/17). `soc_td.run` and `mix` transform the full dipole matrix into the mixed basis. For TDHF/TDDFT the SOC and excited-state moments use normalized X+Y singles projections. Six RHF comparisons on H2O, H2CO and TiOCl2 give ORCA 7 level errors below 0.0063 cm⁻¹ and absolute strength errors below 3.8e-6. Some weak TDHF lines have large relative errors. Four PBE0 tests on water and formaldehyde give independent ORCA 7 level differences up to 0.0211 cm⁻¹ and up to 0.0051 cm⁻¹ with the same diagonal. Matched-grid CPU/GPU energies agree within 2e-13 Eh. Warm TiOCl2 TDHF post-SCF took 5.22 s on CPU and 3.65 s on one A100 with host SOMF. Solvent and quadratic response remain open. | [M2_SOC_TD.md](M2_SOC_TD.md) |
| Local correlation 1 — multi-level DLPNO energies (D05, F03 and the fragment bookkeeping for F04) | Merged in [PR #18](https://github.com/Benzoin96485/Electrolites/pull/18). RHF, high-spin ROHF and QRO support pair-dependent thresholds in MP2, CCSD, T0 and iterative triples, with a reconstructing energy breakdown. Fragment gradients and IP/EA-EOM assignments remain open. | [M2_MULTILEVEL_DLPNO.md](M2_MULTILEVEL_DLPNO.md) |
| Local correlation 2 — LED and fragment-pairwise LED (F04 and J04 in part) | Merged in [PR #18](https://github.com/Benzoin96485/Electrolites/pull/18). Noncovalent RHF, high-spin ROHF and QRO complexes support reference and correlation decomposition, fixed and relaxed monomer subtraction, and pairwise electronic preparation. Three-center triples stay explicit unless the user requests equal sharing. The GPU CC solver feeds a host analysis. Matched small-system checks and six ORCA 7 comparisons separate reference fitting from local correlation errors. The M3 extension below adds connected components and projected HFLD. CovaLED, DID and ADLD remain open. | [M2_LED.md](M2_LED.md) |

## M3 implementation status

| Track | Status and evidence | Record |
|---|---|---|
| Local correlation 3 — projected HFLD (A10 and J04 in part) | Merged in [PR #19](https://github.com/Benzoin96485/Electrolites/pull/19). RHF, high-spin ROHF and UHF-derived QRO, explicit or automatically detected fragments, subsystem groups, optional HF/LED and HF subsystem subtraction. The full-space projected CC equations have an independent PySCF check. The largest default LD difference from ORCA 7 on seven inputs was 1.71e-4 Eh. | [M3_HFLD.md](M3_HFLD.md) |
| Local correlation 4 — RHF HFLD strong pairs (A10 and J04 in part) | Merged in [PR #20](https://github.com/Benzoin96485/Electrolites/pull/20). The first pair-domain model matched 18 of 20 strong energies and 14 complete pair-count and LD checks at 1e-8 Eh. | [M3_HFLD_PAIR_DOMAINS.md](M3_HFLD_PAIR_DOMAINS.md) |
| Local correlation 5 — pair-resolved LED and open-shell HFLD (A10, F04 and J04 in part) | Merged in [PR #21](https://github.com/Benzoin96485/Electrolites/pull/21). Occupied-pair mechanisms, selected-column Boys starts, Pipek–Mezey particles and ROHF/QRO pair domains. The original RHF controls now match 19/20 strong energies and 15/20 complete checks with default Boys or 16/20 with the SCDM start. Of 15 additional HFLD controls, 12 pass LD and 10 pass all eleven terms. Water–OH still misses LD at zero PNO cutoff. Ordinary CCSD water dispersion passes with the SCDM start. Some intra-fragment and charge-transfer terms remain outside tolerance. | [M3_HFLD_LED.md](M3_HFLD_LED.md) |
| Magnetic 4 — multicenter exchange (I09 in part) | Merged in [PR #21](https://github.com/Benzoin96485/Electrolites/pull/21). UHF and UKS spin configurations on CPU and GPU, weighted network fits, spin populations and residuals. Checked 16 ORCA 7 UHF determinants. The H₄ model residual reaches 24.35 µEh. Orbital decomposition and multicenter spin projection remain open. | [M3_MULTICENTER_EXCHANGE.md](M3_MULTICENTER_EXCHANGE.md) |
| Population and local spin (J01) | CPU and GPU Hirshfeld and MBIS populations, spin and multipoles, Clark–Davidson fragment correlations for SCF and CAS roots, and GPU UNO compositions. H–Kr radial weights calibrated on one-electron probes. CuCl₂ charge error fell from 0.193 to 2.09e-5 e on the original control. Twelve further HF controls include P, S, Br and open-shell metals. Four PBE comparisons reach 3.51e-6 e maximum charge error. | [M3_POPULATION.md](M3_POPULATION.md) |
| Atomic electric response (I11 in part) | Static per-atom polarizabilities, charge response and common-origin dipole and quadrupole moments on CPU and GPU. Three-axis finite fields for H₂O and NH₂ and six ORCA 7 comparisons. The LiF atomic sum in ORCA differs from its analytic zz by 0.00730 a.u. | [M3_ATOMIC_RESPONSE.md](M3_ATOMIC_RESPONSE.md) |
| Triplet gradients (G02) | Conventional RHF/RKS TDA and full TDHF/TDDFT, with moving grids. Two-step energy differences and 16 ORCA 7 controls, including TiOCl₂. ORCA's H₂S second-triplet TDHF analytic gradient disagrees with its own energy differences. | [M3_TRIPLET_GRAD.md](M3_TRIPLET_GRAD.md) |
| RI-CIS(D) (G05 in part) | RHF singlet and triplet corrections with independent same- and opposite-spin T and U coefficients. Explicit determinant projections for LiH and 84 ORCA 7 excitation energies, including TiOCl₂. | [M3_CIS_D.md](M3_CIS_D.md) |
| Global double-hybrid TDA and TDDFT (G05 and A05 in part) | Nine global models for singlets and triplets, including SCS and SOS. Matched ORCA 7 calculations check 108 uncorrected and 240 corrected excitation energies. Three projections tested on 54 full TDDFT roots support the response-normalized X+Y convention. | [M3_DH_TD.md](M3_DH_TD.md) |
| Long-range corrected double-hybrid excitations (G05 and A05 in part) | Six LC parents and nine SCS/SOS variants. Two ORCA 7.0.0 controls check 312 parent roots and 768 corrected energies on CPU and GPU. Explicit X and X+Y projections, separate NoRI and RIJONX conventions. | [M3_DH_TD_LC.md](M3_DH_TD_LC.md) |
| Frozen occupied cores for excitation energies (G05 in part) | Matched occupied windows for the response and doubles. CPU diagonalization and GPU iteration check 84 bare and 168 corrected energies against 42 ORCA 7.0.0 inputs. | [M3_FROZEN_TD.md](M3_FROZEN_TD.md) |
| K-edge absorption (G06 in part) | Restricted singlet TDA and full TDHF/TDDFT in explicit donor and virtual windows. CPU and GPU checks cover 130 unshifted energies and electric dipole strengths in both gauges, including TiOCl₂. | [M3_XAS.md](M3_XAS.md) |
| One-photon absorption (G06 and G08 in part) | Core and valence multipoles, adjusted origins, signed second-order interference and full transverse plane waves. 225 ORCA 7 transitions including 165 full semiclassical strengths. The ORCA 7.0.0 second-order velocity table changes under origin shifts. | [M3_OPS.md](M3_OPS.md) |
| Localized K edges and transient spectra (G06 in part) | Pipek–Mezey donors with projected Fock blocks or ORCA 7.0.0 orbital energies. Same-spin CIS/TDA absorption and ECD, including 340 upward transitions on CPU and GPU and independent determinant tests. | [M3_TRANSIENT.md](M3_TRANSIENT.md) |
| Unrestricted core and valence spectra (G06, G08 in part) | Spin-conserving UHF and UKS windows with separate donors, localization and virtual ranges. Ground and excited-state absorption and ECD. CPU and GPU checks cover 412 roots and 544 transient lines. Origin controls isolate an ORCA 7.0.0 dependence of unrestricted transient length strengths. | [M3_UXAS.md](M3_UXAS.md) |
| Magnetic circular dichroism (G08, H13 and I10 in part) | Restricted SOC-TDA, projected TDHF/TDDFT and CAS spin–orbit models. Both dipole gauges, transverse plane waves, equilibrium magnetic response and zero-field subtraction. The comparison covers 79 field and temperature settings from 37 ORCA 7 inputs. | [M3_MCD.md](M3_MCD.md) |
| Charged EOM-CCSD states (G09 in part) | GPU IP and EA left eigenvectors and two-sided ground-state Dyson orbitals on UHF and high-spin ROHF. Explicit determinant tests check all 88 charged basis vectors of H₅. Twelve NH₂ ionizations isolate a one-orbital offset in frozen-core ORCA 7.0.0 exports. | [M3_UEOM_DYSON.md](M3_UEOM_DYSON.md) |
| Excited-state populations (G15 in part) | Unrelaxed spin densities, attachment, detachment and transition populations. Optional Z-vector relaxation for restricted singlets and triplets. Ten ORCA 7 UPop and 28 relaxed dipole controls. | [M3_EXCITED_POPULATION.md](M3_EXCITED_POPULATION.md) |
| Active-space selection (H03 in part) | DMET-CAS and APC-N selectors on CPU and GPU. Six SCF references, including closed- and open-shell metal complexes, gave the same 12 orbital subspaces as PySCF. Water checks continue through GPU CASCI. | [M3_ACTIVE_SELECTION.md](M3_ACTIVE_SELECTION.md) |

## Dependencies for later work

**Solvation.** Start with an equilibrium reaction field inside the CASSCF variational problem. Define MP2 and double-hybrid total energies and relaxed-density coupling before their derivatives. Continue with RPA and CC, followed by nonequilibrium or state-specific excited-state models and local-correlation solvent response. Label calculations that evaluate a gas-phase correlation expression on solvated SCF orbitals by that approximation. Define MRPT2 reaction-field and density conventions separately. Track SMD nonelectrostatic terms and their derivatives independently. Treat openCOSMO-RS, MOIST, and DRACO as distinct method projects.

**Excited states and spectroscopy.** Use the [restricted triplet gradients](M3_TRIPLET_GRAD.md) as energy derivative references. Start analytic TDA Hessians with a small supported HF/DFT set, then add CPCM and more functionals. Use numerical Hessians as references. Use [IP/EA left and right vectors and Dyson orbitals](M3_UEOM_DYSON.md) for charged states. Develop CVS, neutral left vectors and state tracking before EOM gradients. Develop ROHF-CIS/TDA before ROCIS and PNO-ROCIS. Start vibronic spectra with harmonic Franck–Condon and Duschinsky terms, then add Herzberg–Teller, phosphorescence, resonance Raman, CPL, and golden-rule rates with their respective inputs. Retain separate model names for golden-rule and curve-crossing ISC rates.

**Large active spaces.** Profile string indexing, Davidson vectors, transition densities, determinant-space operator intermediates, and external amplitudes independently. Address known bottlenecks such as resident class-G storage. Define the backend contract for multiple roots, ordinary and transition RDMs, and selected higher-order contracted operators. Compare selected CI and DMRG on shared chemistry cases under the same resource budget and choose one initial production backend. Verify CASSCF capacity and subsequent PT2 capacity as separate milestones. Benchmark SC, FIC/PC, and uncontracted NEVPT2 under their respective definitions. Specify approximation controls for MPS and time-dependent calculations.

**Higher-order correlation.** Reuse existing symbolic and contraction infrastructure where the algebra is shared. Prototype residual, Λ, and response generation for CC2 and other tractable increments, then move to CC3/CCSDT-1, CCSDT, and higher orders. Validate energy, densities and response, and derivatives at each applicable level. For F12, begin with RI-MP2-F12, CABS, and the required integrals, then add canonical CC, DLPNO, and MR variants. Start local IP/EA-EOM after canonical EOM, state handling, and localization controls are stable, then add STEOM and bt-PNO variants.

**Specialized methods.** Reopen COSX and COS-BUPO/J with an explicit screening and memory design and measured accuracy and performance benefits on the target workload. Prioritize X2C property consistency until a specific application calls for DKH or ZORA. Establish definitions and usable parameters before extending 3c, xTB, Skala, ADFT, σ-functionals, and NEVPTS. Count NBO and MRCC as external interfaces where applicable. Keep TDDFT-ris and sTDA/sTD-DFT as distinct methods.

## Acceptance and testing

| Area | Evidence required |
|---|---|
| Algebra and energies | Use an independent CPU implementation or small determinant-space reference. Compare components under matched reference orbitals, Hamiltonian, frozen core, and fitting or PNO choices. Use about 1e-8 Eh as a starting numerical tolerance where the reference supports it. Report errors from different approximations separately. |
| Analytic gradients | Recompute the electronic state and relevant orbital or local-space solutions at displaced geometries. Use at least two appropriate finite-difference steps. A starting target is about 1e-6 Eh/bohr, refined against response and grid error. Record any change in discrete domains, ranks, or screening decisions. |
| Properties | Check units, nuclear data, symmetry, rotation covariance, and applicable origin or gauge behavior. Use finite fields where suitable. Set absolute and relative tolerances per observable. |
| Excited states and SOC | Track roots and near-degenerate subspaces. Check normalization, phase invariance, Hermiticity, the zero-SOC limit, and time-reversal or Kramers behavior where applicable. Compare degenerate subspaces through invariant quantities. |
| Scope and scale | Use two sizes and two applicable chemical classes for each major release. Include a closed-shell metal complex for restricted-only features and an appropriate radical or transition-metal complex for open-shell methods. |
| Execution and performance | Verify expensive steps through the real call path. Report end-to-end wall time, stage timings, peak device and host memory, hardware, CPU threads, and cold or warm runs. Use the best existing GPU method as the baseline for alternative algorithms. Log backend fallbacks and unsupported input combinations. |

Preserve the established DLPNO gradient validation scope in regression reports. The documented production gradient uses RHF, real orbitals, Boys localization, and a nonrelativistic all-electron Hamiltonian. The 120-atom case includes a full analytic gradient and finite differences for two components at two step sizes. See the [validation record](DLPNO_MULTIGPU_VALIDATED.md).

## Literature needed before implementation

| Topic | Timing and questions |
|---|---|
| Magnetic response, QDPT, and relativistic properties | Before freezing M2 formulas, establish all g-tensor and spin–spin terms, mean-field densities, spin-projection conventions, and finite-nucleus and picture-change operators. [Neese, JCP 122, 034107 (2005)](https://doi.org/10.1063/1.1829047) is a starting point for SOMF. |
| LED and multi-level DLPNO | Before defining the M2 ledger, confirm HF/QRO reference and preparation energies, weak and strong pairs, triples, fragment association, and covalent partitioning. See [Schneider et al., JCTC 12, 4778–4792 (2016)](https://doi.org/10.1021/acs.jctc.6b00523) and the [ORCA LED documentation](https://orca-manual.mpi-muelheim.mpg.de/contents/spectroscopyproperties/led.html). |
| Large active spaces and PT2 | Start during M0. Compare backend operator contracts and methods that avoid higher-order density matrices or expensive determinant-space intermediates. See [Sokolov et al.](https://arxiv.org/abs/1703.10830) and [NEVPT2/CASPT2 without higher-order density matrices](https://doi.org/10.1063/5.0072129). |
| OO/regularized MP2, double hybrids, and correlated PCM | Before freezing the relevant M2/M3 model, establish the effect of regularization on derivatives, each range-separated PT2 interaction, and coupling to variational or relaxed densities. |
| F12, higher-order CC/MR, and advanced vibronic models | Before the first M5 prototype, identify the exact approximation, required operators or integrals, independent numerical reference, and memory requirements. |

Each implementation task should cite its scientific definition, list supported inputs and reused entry points, provide a reproducible numerical reference, and document validation, resource use, and failure behavior. Update the corresponding comparison entries as each subcapability ships.

## Coverage of the 95 ORCA comparison rows

IDs below use the section letter and row number in the [original comparison](ORCA7_COMPARISON_ORCA_ONLY.md). M0 checks the definition and current status of every row. Milestones indicate the order of subcapabilities within a row. Repeated items share one implementation.

### A. SCF, integral approximations, and DFT

| ID | Capability | Milestone | Order and scope |
|---|---|---|---|
| A01 | COSX, RIJCOSX, COSX26, COS-BUPO/J | M6 | Benchmark screened K first, then gradients and range separation. Evaluate the Coulomb path separately. |
| A02 | Point-group symmetry in SCF and CASSCF | M4 | Add orbital irreps and occupation constraints, block SCF, then extend to CI and CASSCF. Check the C1 limit and degenerate rotations. |
| A03 | TRAH, SmartSCF, frozen and anti-core orbitals | M1, M3, M6 | Start with occupation and orbital constraints and recovery diagnostics. Use an actual SCF failure set to justify trust-region or BFGS work. Verify named ORCA solver equivalence separately. |
| A04 | Skala energies and gradients | M6 | Confirm model definition, parameters, inference, and derivatives before adding support. |
| A05 | Double hybrids, open shells, gradients, TD and magnetic properties | M2, M3, M5 | Ground-state energies and gradients cover RKS and UKS. [Nine global](M3_DH_TD.md) and [15 long-range corrected](M3_DH_TD_LC.md) TD models cover closed-shell excitations with an optional [frozen core](M3_FROZEN_TD.md). Open-shell TD, correlated NMR and g-tensors remain open. |
| A06 | HF-3c, PBEh-3c, B3LYP-3c | M6 | Match basis and empirical corrections. Validate total energies and complete gradients. |
| A07 | ADFT and RI-RPA@ADFT | M6 | Implement the fitted XC representation and energy, its derivatives, then RPA coupling. |
| A08 | ΔSCF and associated properties | M1, M3 | [MOM/IMOM, spin purification and tracking](M1_DELTA_SCF.md) available. Automatic search, nonorthogonal densities and strengths, then GMH remain. |
| A09 | SGS-DFT for X-ray spectroscopy | M3, M6 | Reuse core-state occupation control and spectrum output. Implement the specific SGS-DFT model. |
| A10 | HFLD | M3 | Projected solver, HF subtraction and experimental RHF, ROHF and QRO pair domains. Resolve the water–OH partition, H₂···H and OH singles and strong doubles, Ne···He pair selection and partially occupied external domains. See [controls](M3_HFLD_LED.md) and J04. |
| A11 | FOD | M1 | [Fermi smearing, FOD densities and atomic populations](M1_POPULATION_NTO_FOD.md) available. |
| A12 | NDDO/NDO/ZINDO and GFN0/1/2-xTB | M6 | Select a first method family and validate parameters, energies and gradients, then extend to ZINDO-CIS or ALPB. Document external and native backends. |
| A13 | Finite quadrupolar fields | M1, M3 | Define operator, origin and components, then finite-field energies and quadrupolar response. Share with I11. |
| A14 | ROHF Fock variants and UNO/UCO/QRO | M1, M3 | Expose orbital analysis first, then match each Fock and semicanonical convention to the correlation methods. |

### B. Relativity and spin–orbit coupling

| ID | Capability | Milestone | Order and scope |
|---|---|---|---|
| B01 | DKH2 and ZORA | M6 | Implement the requested scalar Hamiltonian with matched nuclear and basis conventions, followed by gradients and properties. |
| B02 | Finite nuclei and picture-change corrections | M0, M2, M3 | Audit backend support, validate finite nuclei, then property-specific X2C operators and response. |
| B03 | SOMF, QDPT, SOC-TDDFT/ROCIS/STEOM | M2, M3, M5 | Share SOMF operators across CAS-QDPT, SOC-TDA/TDDFT, ROCIS and STEOM. Validate effective-charge, RI-JK, and RIJCOSX options separately. |

### C. Solvation and pressure

| ID | Capability | Milestone | Order and scope |
|---|---|---|---|
| C01 | openCOSMO-RS | M6 | Start with σ-profiles and moments, then parameterized statistical thermodynamics and free energies. An external adapter is a valid first delivery. |
| C02 | MOIST potentials, cavities, and GSOLV | M6 | Implement cavity definitions and derivatives, then distinct LPB, SLIC, DPCM, and nonlocal models, followed by GSOLV. |
| C03 | DRACO dynamic radii | M6 | Establish parameters and charge or density dependence, then iteration and solvent-consistent derivatives. |
| C04 | ALPB, ddCOSMO, CPCM-X for xTB | M6 | Select the xTB backend under A12 and match each solvent model's parameterization. |
| C05 | pV and GOSTSHYP | M6 | Define cavity and pressure energy for a specific high-pressure application, then derivatives. |
| C06 | Continuum models beyond SCF and TDDFT | M3, M5 | CAS equilibrium, MP2/DH, RPA/CC, EDA-NOCV, STEOM and IH-FSMR. Specify reaction field, correlated density, and state model. |

### D. MP2 and single-reference perturbation theory

| ID | Capability | Milestone | Order and scope |
|---|---|---|---|
| D01 | UHF and high-spin ROHF RI-MP2 gradients | M2 | DF-UMP2 density and Z-vector, gradient, then ROHF. Test supported SCF fitting choices individually. |
| D02 | RIJCOSX-RI-MP2 gradients | M6 | Requires COSX energy, derivative integrals, and exchange response from A01. |
| D03 | Orbital-optimized and regularized MP2 | M3 | Define energy and regularization, then consistent density, orbital gradient and solver, and nuclear gradients. |
| D04 | MP2/DH electric and magnetic response | M3, M5 | Relaxed densities, static and dynamic electric response, then magnetic response with the required equations. |
| D05 | Standalone, multi-level, and open-shell DLPNO-MP2 | M1, M2, M5 | RHF energies and gradients and existing ROHF/QRO energies, multi-level thresholds, general UHF, and second-order properties. |
| D06 | MP2, CC, DLPNO and NEVPT2 F12 | M5 | Share CABS and F12 integrals. Implement MP2-F12, canonical CC-F12, then local and MR variants. |
| D07 | Arbitrary-CSF ROPT2 | M5 | Define CSF reference, metric, and spin conventions, then contractions and an independent small-space reference. |
| D08 | MP3/MP4/MP5 and gradients | M5 | Validate MP3 energy and generated algebra first, then higher orders, densities, and derivatives. |
| D09 | dRPA densities, gradients, σ-functionals and solvation | M3, M6 | Extend unrestricted energy, relaxed density, gradient, then PCM. Treat Görling σ-functionals as a distinct model. |

### E. Canonical coupled cluster and CI

| ID | Capability | Milestone | Order and scope |
|---|---|---|---|
| E01 | UHF/ROHF CCSD and CCSD(T) | M2 | UCCSD, UCCSD(T), then semicanonical ROHF conventions. Check spin blocks, frozen core, and the restricted limit. |
| E02 | QCISD(T), CCD, BCCD, CEPA, CPF, ACPF, AQCC, pCC, OOCCD, CISD/CISDT | M3, M5 | Start with CCD, QCISD, and selected CISD work. Follow with the remaining variants and generated higher-excitation algebra. |
| E03 | CC2, CC3, CCSDT-n, CCSDT, CCSDTQ | M5 | Prototype CC2/CC3 and resource use, then proceed by excitation rank. Extend the spin algebra for unrestricted variants. |
| E04 | Analytic CC and CEPA gradients | M2, M5 | RCCSD, CCSD(T) and UCC, then the Lagrangian for each higher-order method. Require blocked densities for the scalable implementation. |
| E05 | CC electric, magnetic and second-order response | M3, M5 | Static, then dynamic electric response, followed by NMR/EPR/HFC/ZFS/FC-J and CC2/CC3 second-order response. Check gauge and nuclear-orbit terms. |
| E06 | CIM-MP2, CIM-CC and CIM-DLPNO | M5 | Define fragments, buffers and energy reconstruction, then adapt each correlation backend. |
| E07 | MRCC interface | M6 | Validate external invocation, input and result conventions, and version or failure handling. |

### F. Local correlation

| ID | Capability | Milestone | Order and scope |
|---|---|---|---|
| F01 | Broader open-shell DLPNO-(T)/(T1) | M0, M2, M5 | Distinguish existing ROHF/QRO, genuine UHF, broken-symmetry single references, and cases requiring multireference treatment. Use E01 as the independent canonical reference. |
| F02 | DLPNO-F12 C and D approximations | M5 | Share D06 infrastructure, then add local C/D definitions and matching thresholds. |
| F03 | Ground- and excited-state multi-level DLPNO | M2, M5 | Ground-state threshold rules, derivative or property consistency, then IP/EA-EOM threshold assignments. |
| F04 | LED, pairwise LED, CovaLED, DID, ADLD | M2, M3, M5 | Noncovalent RHF and high-spin ROHF/QRO LED and fp-LED, automatic connected components, directed transfers and local versus crossed excitations. Resolve residual water transfer and TightPNO differences. Add covalent cuts, DID and ADLD by definition. Share with J04. |
| F05 | DLPNO-HFC1/2 | M5 | Validate correlated spin density or response, local truncation, and each preset definition. |
| F06 | Local IP/EA-EOM, bt-PNO and STEOM, Dyson orbitals | M5 | Canonical left and right vectors, local spaces and state tracking, Dyson orbitals, then STEOM/bt-PNO. UHF depends on E01/G09. |
| F07 | DLPNO-NEVPT2 | M5 | Connect the M4 contracted active-space backend to a local external space. Measure both truncation errors. |

### G. Single-reference excited states

| ID | Capability | Milestone | Order and scope |
|---|---|---|---|
| G01 | Analytic TDA Hessians, including CPCM | M3 | Start with restricted HF and selected DFT. Add XC and solvent terms and validate against numerical derivatives. |
| G02 | Triplet gradients on closed-shell references | M2, M3 | [TDA and full TDHF/TDDFT](M3_TRIPLET_GRAD.md) available for conventional RHF/RKS in vacuum, including moving grids. |
| G03 | ROHF-CIS/TDA/RPA, ROCIS, PNO-ROCIS, L-edge and RIXS | M3, M5 | ROHF response, ROCIS definitions, SOC and core spectra, then PNO truncation. |
| G04 | sTDA and sTD-DFT | M6 | Add specific methods when reproducibility or a target application warrants them. Retain TDDFT-ris as a separate approximation. |
| G05 | CIS(D) and DH-TD doubles corrections | M3 | [RHF RI-CIS(D)](M3_CIS_D.md), [global](M3_DH_TD.md) and [long-range corrected](M3_DH_TD_LC.md) double-hybrid TDA and TDDFT on CPU and GPU with optional [frozen occupied cores](M3_FROZEN_TD.md). Open-shell references remain open. |
| G06 | TDDFT core-window XAS and transient spectra | M3 | Done for conventional all-electron [K-edge windows](M3_XAS.md), [localized cores and CIS/TDA excited-state absorption](M3_TRANSIENT.md) on restricted and [spin-conserving unrestricted references](M3_UXAS.md). Full X,Y response applies to transitions from the reference. |
| G07 | SOC-TDDFT and spin-mixed spectra | M2, M3 | SOC-TDA, full TDDFT, and transformed strengths. Share B03. |
| G08 | ECD/MCD and multipolar or velocity-gauge strengths | M1, M3, M5 | [ECD in both gauges](M1_ADC_PROPERTIES_ECD.md) and [multipolar and full semiclassical absorption](M3_OPS.md) for restricted singlets and [spin-conserving UHF/UKS](M3_UXAS.md). [Finite-field MCD and magnetic response](M3_MCD.md) for restricted SOC-TDA and projected TDHF/TDDFT. Explicit ORCA 7 operator convention. |
| G09 | Unrestricted EOM, CCSD(2), CVS and Dyson orbitals | M3, M5 | [Open-shell IP/EA/EE and spin flip](M2_DFUEOM.md) and [IP/EA left vectors and ground-state Dyson orbitals](M3_UEOM_DYSON.md) available. Add CVS for core ionization and excitation. Validate CCSD(2) separately. |
| G10 | EOM analytic gradients and root tracking | M1, M3, M5 | Shared state tracking, left and right vectors and EOM Lagrangian, then gradients. |
| G11 | STEOM, IH-FSMR, solvent, SOC and core variants | M5 | Start with STEOM and IH-FSMR, then attach validated solvent, SOC and core models. |
| G12 | ADC(2) transition moments | M1 | [Closed-shell EE strengths and transition densities, IP/EA amplitudes and factors](M1_ADC_PROPERTIES_ECD.md) available. |
| G13 | DFT/MRCI | M5 | Specify parameterization and configuration selection, then the Hamiltonian, spectra and properties. |
| G14 | ESD/ASA vibronic spectra, rates, resonance Raman and CPL/CD | M3, M5 | Harmonic FC/Duschinsky, HT and fluorescence, then SOC phosphorescence/ISC, IC, Raman and CPL/CD. Add line-shape and profile fitting later. |
| G15 | NTOs and excited-state population analysis | M1, M3 | [NTOs](M1_POPULATION_NTO_FOD.md) and [TDA and TDHF/TDDFT populations](M3_EXCITED_POPULATION.md) available, including relaxed RHF/RKS singlets and triplets. Unrestricted relaxation and ADC/EOM populations remain open. |

### H. Multireference methods

| ID | Capability | Milestone | Order and scope |
|---|---|---|---|
| H01 | RAS and ORMAS CASSCF | M4 | Restricted configuration space and σ/RDM operations, then orbital optimization, state averaging, and transition quantities. |
| H02 | ICE/CIPSI, DMRG, and corresponding SCF/PT2 methods | M0, M4 | Compare candidate backends early. Define a shared contract, then deliver the first backend, SCF, and compatible PT2. Track external and native stages. |
| H03 | Active-space selection, symmetry, CPCM | M1, M3, M4 | [AVAS](M1_ACTIVE_SPACE.md), [DMET-CAS and APC-N](M3_ACTIVE_SELECTION.md) available. Point-group adaptation (A02) and variational solvent coupling (C06) remain open. |
| H04 | CASPT2-K | M4 | Establish the revised zeroth-order Hamiltonian, then reuse the FIC engine for state-specific energies and perturber validation. |
| H05 | AC0 and NEVPTS | M4, M5 | Confirm each method definition, prototype response and contractions, and then characterize scaling. |
| H06 | NEVPT3, NEVPT4(SD), NEVPTX | M5 | Build on FIC intermediates with a resource model, then extend energies and properties by order. |
| H07 | FIC-MRCI/CEPA/ACPF/MRCC and RIC-MRCC | M5 | Choose the first FIC target, define residual and metric, then energy, unrelaxed densities and natural orbitals. Validate RIC separately. |
| H08 | Uncontracted MRCI/MRPT, SORCI and DDCI with SOC | M5 | Establish selection and σ action, validate a first MRCI+Q or other chosen model, then the remaining corrections and SOC adapters. |
| H09 | MR-EOM and MR-EOM-CCPT | M5 | Requires a validated MR reference and metric and CC response. Use independent small-space diagonalization. |
| H10 | DCD-CAS | M5 | Define the dressed Hamiltonian, connect the CAS solver, and check energies, states, and densities. |
| H11 | ct-MC-PDFT and variational long-range CAS/short-range DFT | M4, M5 | Extend translated on-top functional evaluation, then develop variational short-range coupling and response separately. |
| H12 | MC-RPA, XAS, NTOs and electric response | M4 | CAS orbital and CI response, excitations and transition densities, polarizability, then core spectra. |
| H13 | QDPT magnetism and correlated energies | M2, M3, M4, M5 | [CAS state mixing, g/ZFS, magnetic response and diagonal SC-NEVPT2](M2_CAS_QDPT.md), [spin–spin coupling](M2_CAS_SSC.md) and [MCD](M3_MCD.md). Higher-level energy adapters and correlated SOC operators remain open. |
| H14 | AILFT and ESAILFT | M4 | Define the multistate mapping and subspace, then one-shell and two-shell models. Check rotations and Hamiltonian reconstruction. |
| H15 | CAS/RAS XAS, RIXS and XES | M4, M5 | Core spaces and operators, XAS and XES, then RIXS intermediate states and broadening. RAS depends on H01. |
| H16 | NEVPT2 unrelaxed densities and natural orbitals | M4 | Define perturbative normalization and density, implement blocked contractions, then natural orbitals. |

### I. Electric, magnetic, and spectroscopic properties

| ID | Capability | Milestone | Order and scope |
|---|---|---|---|
| I01 | SCF, CC and QDPT g-tensors | M2, M5 | Establish independent SCF response and QDPT routes, validate relativistic treatments, and extend to CC response. |
| I02 | Hyperfine, SOC0, FC/SD derivatives and EFG | M1, M2, M5 | FC/SD and EFG, PSO/SOC, SOC0, then coupling derivatives. Report included contributions. |
| I03 | Spin–spin and SOC ZFS, CP and QDPT | M2, M3 | Validate each component, then total D and independent CP and QDPT comparisons where applicable. |
| I04 | Magnetizability with meta-GGA, PCM and ECPs | M3 | Second-order GIAO and response, then HF/GGA, meta-GGA, solvent and ECP cases. |
| I05 | NMR meta-GGA/RSH, NICS, paramagnetic shifts, decomposition and spectra | M1, M3, M5 | Audit ghost/probe NICS, add meta-GGA/RSH response, then paramagnetic NMR and decomposition or spectra. |
| I06 | Spin-rotation constants | M3 | Define nuclear and rotational conventions and use an independent response reference. |
| I07 | RSH spin–spin coupling and unrestricted/CC FC-J | M3, M5 | RSH two-electron and XC response, then UHF/UKS and CC. Share CC work with E05. |
| I08 | Mössbauer shifts and quadrupole splitting | M1, M3 | Electronic density at the nucleus and EFG first, then isotope and calibration under the specified Hamiltonian. |
| I09 | Broken-symmetry exchange and decomposition | M1, M3 | Two-center estimates and [multicenter product-state fits](M3_MULTICENTER_EXCHANGE.md) with state checks. Validate transition-metal networks, spin projection and orbital decomposition separately. |
| I10 | SINGLE/POLY_ANISO, magnetic relaxation and MCD | M3, M4, M5 | [Single-center finite-field MCD](M3_MCD.md) and magnetic moments. Coupled centers, the ANISO modules and relaxation models remain open. |
| I11 | Higher-multipole, velocity-gauge and atomic polarizabilities | M1, M3 | [Atomic moments and static polarizabilities](M3_ATOMIC_RESPONSE.md) available. Extend to mixed and quadrupolar real- and imaginary-frequency response and the velocity gauge. |
| I12 | General SCF first hyperpolarizability | M3 | Extend meta-GGA and RSH higher-order response and spin cases. Test against finite fields and permutation symmetries. |
| I13 | VCD, NRVS, Raman, NEARIR, VPT2/GVPT2 | M3, M5 | Start with solvent Raman and NRVS. Add magnetic derivatives for VCD, excited response for resonance Raman, and higher force constants and resonance treatment for anharmonic properties. |

### J. Population, bonding, and energy decomposition

| ID | Capability | Milestone | Order and scope |
|---|---|---|---|
| J01 | Population, bond order, local spin and UNO | M1, M3 | [M1 AO partitions](M1_POPULATION_NTO_FOD.md) and [stockholder analysis, SCF/CAS local spin and UNO populations](M3_POPULATION.md) available. Calibrated Hirshfeld profiles for H–Kr. Heavier elements and ECPs remain open. |
| J02 | NBO/NPA, deletions and chemical shielding | M6 | External interface and density/orbital exchange, then a deletion round trip and shielding integration. |
| J03 | EDA-NOCV/ETS, BSSE, PCM, DH and ADLD | M3, M5 | Define fragments, reference and antisymmetrization, then ETS-NOCV, BSSE, validated solvent and double-hybrid models, and ADLD. |
| J04 | LED, HFLD and ADLD(D/NL) | M2, M3, M5 | [LED mechanisms and HFLD comparisons](M3_HFLD_LED.md) are shared with F04 and A10. Test additional open-shell localizations. Validate D and NL atomic partitioning independently. |
| J05 | Polar surface area | M1 | Establish the electron-density surface definition and threshold, then use existing surface and grid infrastructure. |

Review priorities after M1. Allocate more M2 effort to SOC and M4 state analysis if transition-metal spectroscopy is the primary workload. Emphasize correlation derivatives, multi-level DLPNO and LED for larger interaction and structure calculations. Bring forward the first active-space backend and PT2 contracts if CAS capacity already limits a target application. Advance M6 items when a real workload or measured accuracy, speed, or capacity gain supports the change.
