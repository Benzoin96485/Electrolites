# Electrolites vs ORCA 7.0 — Part 2: what ORCA 7.0 has and Electrolites does not

Companion document: [Part 1 — what Electrolites has and ORCA 7.0 does not](ORCA7_COMPARISON_ELECTROLITES_ONLY.md).
That document also gives the full scope and ground rules.

For numerical checks and limitations see the [ORCA 7 discrepancy log](ORCA7_DISCREPANCIES.md).

## Scope and ground rules (short form)

* **Versions.** Electrolites `main` at `0f13575` (2026-12-07) on GPU4PySCF 1.8.1, against the
  ORCA 7.0.0 manual. Page numbers are **PDF page indices** of `orca_manual_7_0_0.pdf`.
* **Electronic-structure methods only.** Force fields, geometry, TS, NEB and IRC algorithms,
  GOAT, DOCKER, SOLVATOR, MD, conformer search, OPI and Compound scripting, file I/O, utilities
  and QM/MM drivers are excluded. Basis-set *families* (GARC-ANO, SIGMA, EP-VnZ, ...) are data
  rather than methods, so they are not compared.
* **What the status column means.**
  * **absent**: Electrolites has nothing for it, and neither does the GPU4PySCF 1.8.1 it runs on.
  * **partial**: something related exists, described in the cell.
  * **done** marks a subsequent implementation within the reference and model stated in that row. The original comparison predates these updates.

  Tags [E] and [G] mark where an existing partial capability comes from: this repository or
  GPU4PySCF upstream.
* **CPU PySCF column.** It marks rows where PySCF 2.13 or pyscf-properties already has a CPU
  implementation, as catalogued in `docs/FEATURE_TARGETS_PYSCF_2.13.md` §4 (IDs in brackets).
  A GPU port of these has a reference implementation to check against. Rows without a mark may
  still exist on the CPU; they are simply not catalogued there.

---

## A. SCF, integral approximations and DFT models

| ORCA 7.0 capability | pp. | Electrolites | CPU PySCF |
|---|---|---|---|
| COSX and RIJCOSX seminumerical exchange (ORCA's default for hybrids), COSX26, and COS-BUPO/J linear-scaling semi-numerical Coulomb | 130–137, 11–12 | **partial**. [RIJCOSX](M6_COSX.md) energies and gradients for RHF/UHF/RKS/UKS [E `cosx`]. COSX26 and COS-BUPO/J are absent. | yes (S1, `sgx`) |
| Point-group symmetry (D2h and its subgroups) in SCF and CASSCF | 272–280 | **partial**. [SCF, CI and CASSCF](M4_SYMMETRY.md) in D2h subgroups with symmetrized geometries and state labels [E `symmetry`]. No integral speedup. | — |
| SCF solvers TRAH, SmartSCF, SmartSCF(AH) and SmartSCF(BFGS); frozen and anti-core orbitals in the SCF | 65–89, 1740 | **partial**. DIIS, SOSCF/CIAH [G], adaptive recovery [E, opt-in] and [TRAH with frozen orbitals and windows](M1_TRAH_SCF.md) [E `trah`, opt-in]. SmartSCF is absent. | — |
| Skala functional (energy and gradient) | 320 | **done**. [Skala 1.1](M6_SKALA.md) [E] for all-electron molecular RKS/UKS with D3(BJ), full-grid XC and analytic gradients. Uses a user-supplied CPU or CUDA checkpoint. | — |
| A broad double-hybrid library with analytic gradients: range-separated parents (ωB2PLYP, RSX-QIDH), meta-GGA parents (PWPB95, DSD-PBEB95), SCS/SOS families and open-shell use; DH NMR shifts and g-tensors; DH-TDDFT doubles correction | 307–312, 372, 965 | **partial**: RKS, and since M2 UKS for open shells [E `dhdft`]. Since M2 item 4, gradients cover LDA/GGA, meta-GGA (r2SCAN, B95) and range-separated parents, and 25 named functionals reproduce ORCA 6.1.1's energies (DSD-PBEB95, ωB2PLYP, RSX-QIDH, the r2SCAN DHs; not PWPB95). NLC parents raise. [Nine global](M3_DH_TD.md) and [15 long-range corrected](M3_DH_TD_LC.md) TD double hybrids support singlets, triplets and [open shells](M3_DH_TD.md#open-shell-references). DH magnetic properties remain open. | — |
| 3c composites HF-3c, PBEh-3c and B3LYP-3c | 351–355 | **partial**. B97-3c, r²SCAN-3c and ωB97X-3c [G]. [PBEh-3c and B3LYP-3c](M6_COMPOSITE_3C.md) for H to Rn and HF-3c without Li, Be, Na, Mg and Tl to Rn [E `composite_3c`]. | — |
| ADFT (analytic DFT), including RI-RPA@ADFT | 355–357 | **done**. [ADFT and RI-RPA@ADFT](M6_ADFT.md) [E] with restricted and unrestricted fitted exchange, analytic ground-state and [TDA and TD-ADFT gradients](M6_ADFT_EXCITATION.md), response and [analytic and numerical Hessians and dipole derivatives](M6_ADFT_HESSIAN.md). XFit can be imported from user output. | — |
| DeltaSCF: excited-state SCF, AutoDeltaSCF, spin purification, transition densities between non-orthogonal states, TDMs and oscillator strengths, generalised Mulliken–Hush couplings | 1258–1272 | **partial**. [MOM and IMOM](M1_DELTA_SCF.md), singlet spin purification, geometry tracking, and [nonorthogonal transition properties, NOCI and GMH](M3_NONORTHOGONAL_STATES.md) [E `nonorthogonal`]. AutoDeltaSCF remains open. | partial (S8, `mom_occ`) |
| SGS-DFT (static ground-state DFT for X-ray spectra) | 1318–1332 | **done** for the model in the manual. [XES, XAS and RIXS](M3_SGSDFT.md) [E `sgsdft`]. SOC with X2C is not transformed. | — |
| HFLD (HF plus London dispersion) | 1312 | **partial**. [Projected HFLD](M3_HFLD.md) and [experimental pair domains](M3_HFLD_LED.md) support RHF, high-spin ROHF and UHF-derived QRO. Of 20 RHF controls, 19 match strong energies and 15 also match LD and pair counts with default Boys, 16 with an SCDM start. Five of eight additional QRO controls match LD at 1e-8 Eh and three match all components. All three water–OH controls miss LD. | — |
| FOD (fractional-occupation-weighted density) analysis | 873–879 | **done**. [Fermi smearing, FOD densities and atomic populations](M1_POPULATION_NTO_FOD.md) [E]. | — |
| Semiempirical NDDO and NDO methods: MNDO, AM1, PM3, CNDO/INDO, ZINDO/1,2 and ZINDO/S (with CIS); external GFN0/1/2 and native GFN1/2-xTB with ALPB | 333–343 | **done** for the listed molecular methods. [MNDO, AM1 and PM3](M6_NDDO.md), [CNDO, INDO and ZINDO](M6_NDO.md) and [ZNDDO](M6_ZNDDO.md) [E] with RHF/UHF, gradients, stability, CIS, [analytic CIS gradients](M6_NDO_CIS_GRAD.md) and MP2. [GFN1/2 and spGFN1/2 via tblite, GFN0/1/2 via xtb](M6_XTB.md) [E] with ALPB. [Native GFN1/2 and spGFN1/2](M6_GFN.md) [E] with FOD, [thermal stability](M6_GFN_STABILITY.md), [ALPB](M6_GFN_ALPB.md) and analytic gradients on CPU and CUDA. See [CuH₂](M6_GFN_CUH2.md) for a mixing discrepancy | — |
| Finite *quadrupolar* electric fields | 251–253 | **done**. [Six Cartesian field components](M3_MULTIPOLE_RESPONSE.md) for molecular HF and KS with optional uniform field, fixed origin and nuclear energy on CPU and GPU [E]. | — |
| ROHF variants and options (Fock-operator choices, UNO/UCO/QRO generation) | 291–295 | **done** for HF. [Canonicalizations, CAHF and SAHF](M1_ROHF_VARIANTS.md), [CSF-ROHF with gradients](M1_CSF_ROHF.md) [E], and public [UNO/UCO/QRO](M1_ACTIVE_SPACE.md). `ROHF_Restrict` is absent. | — |

## B. Relativistic Hamiltonians and spin–orbit coupling

| ORCA 7.0 capability | pp. | Electrolites | CPU PySCF |
|---|---|---|---|
| DKH2 and ZORA (with the one-centre approximation) | 153–158 | **partial**. [DKH2 and ZORA](M6_DKH_ZORA.md) with the one-centre form and a model potential [E `scalar_rel`]. Total ZORA energies differ from ORCA, whose densities are unpublished. | — |
| Finite-nucleus model; picture-change corrections for properties | 160–162 | **partial**. [Finite nuclei and corrected dipoles, electric field gradients and contact densities](M6_DKH_ZORA.md) for DKH2 and sfX2C1e [E `scalar_rel`]. Magnetic operators remain open. | — |
| SOMF in property and excited-state codes: SOC-TDDFT (QDPT), CASSCF/MRCI/ROCIS QDPT, STEOM SOC; effective-nuclear-charge SOC; RI-JK and RIJCOSX SOMF | 967, 1200–1204, 643 | **partial** since M2. Exact, RI-J with one-centre exchange, and one-electron SOMF serve ISC, CASCI and restricted TD state interaction [E `somf`, `qdpt`, `soc_td`]. [ROCIS SOC](M3_ROCIS_SOC.md) uses the same operators [E `rocis_soc`]. STEOM SOC remains open. | — |

## C. Implicit solvation and pressure

| ORCA 7.0 capability | pp. | Electrolites | CPU PySCF |
|---|---|---|---|
| openCOSMO-RS (solvation free energy, σ-profiles and moments) | 163, 1740 | **done** for neutral molecules. [openCOSMO-RS 24a](M6_COSMORS.md) [E `cosmors`]. | — |
| MOIST: LPB, SLIC, non-local electrostatics, DPCM; smooth and crevice-free SvdW-DROP, isodensity and CFC cavities; GSOLV in one run | 192–224 | **partial**. [Eight models, SvdW-DROP, GSOLV and gradients](M3_MOIST.md) [E `moist`]. [Isodensity cavity, cavitation and dispersion](M3_CAVITY_TERMS.md) [E `isodensity`, `nonelectrostatic`], the latter for H, C, N and O. The CFC cavity is absent. | partial (V1, ddCOSMO/ddPCM) |
| DRACO dynamic radii | 163 | **partial**. [Equations and gradients](M6_DRACO.md) [E `draco`] with user-supplied parameters. | — |
| ALPB, ddCOSMO and CPCM-X for xTB | 163 | **done** for [molecular xTB](M6_XTB.md) [E]. The legacy COSMO used by ORCA 7 and ddX are separate choices. GFN2-only CPCM-X. Numerical gradients for CPCM-X, legacy COSMO and GFN0 solution | — |
| Pressure models (pV, GOSTSHYP) | 224–231 | **done** for PCM and DROP cavities. [pV and GOSTSHYP](M3_PRESSURE.md) [E `pressure`], also on the isodensity cavity. | — |
| Continuum solvation beyond SCF and TDDFT: CPCM with CASSCF-based methods, RI-RPA, RIJK-MP2, EDA-NOCV, STEOM (experimental) and IH-FSMR | 1741, 1735–1740, 1040–1042 | **partial**. [CASCI, CASSCF and NEVPT2](M3_CAS_CPCM.md) [E `cas_pcm`], [MP2, double hybrids, RPA, CCSD(T) and EDA-NOCV](M3_SOLVENT_CORR.md) [E `solvent_corr`]. STEOM, IH-FSMR and DLPNO in solvent are absent. | — |

## D. MP2 and perturbation-theory families (single reference)

| ORCA 7.0 capability | pp. | Electrolites | CPU PySCF |
|---|---|---|---|
| Open-shell MP2 gradients: UHF and high-spin ROHF RI-MP2 and RIJK-MP2 | 363–371 | **done** since M2: UHF [E `dfmp2_grad`, docs/M2_DFUMP2_GRAD.md] and high-spin ROHF (RMP2, ORCA's ROMP2 conventions; energies match ORCA 6.1.1) [E `dfromp2`, docs/M2_ROMP2_GRAD.md] RI-MP2 gradients. Both run with exact or density-fitted (RIJK) SCF integrals, frozen core and SCS | — |
| RIJCOSX-RI-MP2 gradients | 370 | **done** on the GPU. [RI-MP2 gradients on a RIJCOSX reference](M6_COSX.md) [E `cosx`]. | — |
| Orbital-optimised MP2 (OO-RI-MP2, OO-RIJK-MP2) and regularised MP2 | 386–389 | **done** for RHF and UHF. [Energies, densities and gradients](M3_OOMP2.md) [E `oomp2`]. | — |
| MP2 and double-hybrid response properties: polarisability, NMR shielding, EPR | 371–372, 1191 | **partial**. [Static polarizabilities](M3_MP2_POLARIZABILITY.md) [E `mp2_polar`], [NMR, g, hyperfine and EFG](M3_MP2_MAGNETIC.md) [E `mp2_magnetic`]. | — |
| DLPNO-MP2 as a standalone method: UHF DLPNO-MP2, multi-level DLPNO-MP2, DLPNO-MP2 second derivatives (polarisability, NMR) | 373–382 | **partial**. M1 added standalone RHF energy and gradient and high-spin ROHF/QRO energy. M2 adds [multi-level ground-state energies](M2_MULTILEVEL_DLPNO.md). [DLPNO-UMP2](M5_DLPNO_UMP2.md) adds UHF and UKS references with gradients on the CPU [E `dlpno_ump2`]. Second-order properties remain open. | — |
| Explicitly correlated F12: F12-MP2 and F12-CCSD(T), DLPNO-CCSD(T)-F12, NEVPT2-F12 | 382, 411–414, 445, 592 | **partial**. [MP2-F12](M5_MP2_F12.md) and [CCSD(T)-F12](M5_CCSD_F12.md) for RHF and UHF, [DLPNO-F12](M5_DLPNO_F12.md) for RHF [E]. NEVPT2-F12 is absent. | — |
| CSF-ROPT2 (restricted open-shell PT2 for arbitrary CSF references) | 390–393 | **done** for [CSF-ROPT2 energies](M5_CSF_ROPT2.md) [E]. Arbitrary spin couplings with [sparse projection](M5_CSF_ROPT2.md#sparse-projection) tested through twelve open orbitals on stationary exact CSF-ROHF references, internal CISD or [projected CEPA(0)](M5_CSF_CEPA0.md) and optional RI. ORCA DoCEPA differs under a swap of two singly occupied orbitals. [Analytical CPU gradients](M5_CSF_ROPT2_ANALYTIC.md), [state-tracked numerical gradients](M5_CSF_ROPT2_GRADIENT.md) and [explicit CISD roots](M5_CSF_ROPT2_ROOTS.md) | — |
| MP3, MP4, MP4(SDQ) and MP5 with gradients (AUTOCI) | 446 | **partial**. [MP3 and MP4 energies](M5_CC_FAMILY.md) and [gradients](M6_CC_FAMILY_GRAD.md) [E `cc_family`]. MP5 remains open. | — |
| RI-RPA beyond energies: relaxed densities, analytic gradients, Görling σ-functionals, solvation | 358–360, 11 | **done** for energies and gradients. [Relaxed densities, gradients and all σ-functionals](M3_RPA.md) [E `rpa`] and [PCM](M3_SOLVENT_CORR.md). | partial (P8, URPA) |

## E. Canonical coupled cluster and CI

| ORCA 7.0 capability | pp. | Electrolites | CPU PySCF |
|---|---|---|---|
| Open-shell canonical CC: UHF and ROHF CCSD and CCSD(T) | 394–444, 446 | **done** since M2 item 7 (energies): density-fitted UCCSD and UCCSD(T) on UHF and semicanonical high-spin ROHF references, frozen core [E `dfuccsd`, docs/M2_DFUCCSD.md]. The CC integrals are fitted in the RI basis; ORCA's UHF CC keeps the four-external integrals exact. PySCF's UCCSD(T), the reference, matches ORCA 7's conventional UHF-CCSD(T) to 1e-10. ORCA 7's MDCI refuses canonical ROHF-CCSD. Since M2 item 8, the UCCSD Λ, response densities and UHF DF-UCCSD analytic gradients [E `dfuccsd_grad`, docs/M2_DFUCCSD_GRAD.md], since item 9 the UHF DF-UCCSD(T) gradient [E `dfuccsd_t_grad`, docs/M2_DFUCCSD_T_GRAD.md], and since item 10 the ROHF-CCSD and ROHF-CCSD(T) gradients [E `dfuccsd_grad`, docs/M2_ROCCSD_GRAD.md], which ORCA 7 lacks. Since item 11, open-shell EOM-IP/EA/EE-CCSD and spin-flip EOM-CCSD on those references [E `dfueom`, docs/M2_DFUEOM.md] | yes (P7, UCCSD/UCCSD(T)) |
| QCISD and QCISD(T), CCD, Brueckner CC, CEPA/n, NCEPA, CPF/NCPF, ACPF/NACPF, AQCC, pCCSD, orbital-optimised CCD, CISD/CISDT | 442–443, 446 | **partial**. [CCD, CISD, QCISD(T), CEPA(0), CEPA(1), ACPF, ACPF/2, NACPF, AQCC and NCEPA](M5_CC_FAMILY.md) [E `cc_family`], [pCCSD, BCCD(T) and orbital-optimized CCD](M5_PCCSD.md) [E `pccsd`] and CISDT [E `cc_triples`]. CPF and NCPF remain open. | partial (P2, QCISD(T), CCD, BCCD) |
| CC2, CC3, CCSDT, CCSDT-1 to -4, UHF CCSDTQ (AUTOCI) | 446 | **partial**. [CC2, CC3, CCSDT-1/2/3/4 and CCSDT](M5_CC_TRIPLES.md) energies [E `cc_triples`]. CCSDTQ remains open. | — |
| **Analytic CC gradients** (AUTOCI, RHF and UHF): CCSD, CCSD(T), CC2, CC3, CCSDT, CEPA(0) | 446–448 | **partial**: closed-shell DF-CCSD (M2 item 5) and DF-CCSD(T) (M2 item 6) analytic gradients on RHF references (exact or DF SCF, frozen core) [E `dfccsd`, `dfccsd_t`], since M2 item 8 DF-UCCSD analytic gradients on UHF references [E `dfuccsd_grad`], since M2 item 9 DF-UCCSD(T) analytic gradients on UHF references [E `dfuccsd_t_grad`, docs/M2_DFUCCSD_T_GRAD.md], and since M2 item 10 ROHF-CCSD and ROHF-CCSD(T) gradients, which AUTOCI does not have [E `dfuccsd_grad`, docs/M2_ROCCSD_GRAD.md]. [MP3, MP4, CCD, CISD, QCISD(T), CEPA, ACPF and AQCC gradients](M6_CC_FAMILY_GRAD.md) serve RHF and UHF [E `cc_family_grad`]. There are no CC2, CC3 or CCSDT gradients | — |
| **CC response properties** (AUTOCI): polarisabilities, CC GIAO-NMR shieldings, EPR g-tensor, hyperfine (with nuclear-orbit term), ZFS spin–spin term, J-coupling (FC); CC2 and CC3 second-order response | 448–453, 12 | **partial**. [Static and dynamic CCSD polarizabilities](M3_CC_POLARIZABILITY.md) [E `cc_polarizability`]. [CCSD shieldings, g, hyperfine, spin–spin D and Fermi-contact J](M6_CC_MAGNETIC.md) [E `cc_magnetic`] for small molecules. CC2 and CC3 response are absent. | — |
| Cluster-in-molecule (CIM-RI-MP2, CIM-CCSD(T), CIM-DLPNO-CCSD(T)) | 417–418 | **partial**. [CIM energies for RHF](M5_CIM.md) with MP2, CCSD(T) and DLPNO-CCSD(T) clusters and our own domains [E `cim`]. | — |
| Arbitrary-order CC through the MRCC interface (external program) | 472 | **partial**. [MRCC adapter](M6_MRCC.md) [E] with closed-shell integral and control export, isolated execution and failure handling. Awaiting live CCSD(T) and CCSDTQ validation with a separate installation. | — |

## F. Local correlation (DLPNO family)

| ORCA 7.0 capability | pp. | Electrolites | CPU PySCF |
|---|---|---|---|
| DLPNO-CCSD(T) and (T1) for general open shells | 418–437 | **partial**: high-spin ROHF or QRO (from UHF) references, energies only [E] | — |
| DLPNO with F12 (C and D approximations) | 445 | **partial**. [DLPNO-MP2-F12 and DLPNO-CCSD(T)-F12](M5_DLPNO_F12.md) for RHF [E `dlpno_f12`]. No open shells, not linear scaling. | — |
| Multi-level DLPNO, with different PNO thresholds per fragment, including for IP/EA-EOM | 437–442 | **done** for energies on RHF and high-spin ROHF/QRO. [Fragment pair thresholds and triplet exclusions](M2_MULTILEVEL_DLPNO.md) for MP2 and CCSD(T), [local IP/EA-EOM assignments](M5_MULTILEVEL_EOM.md) with optional constrained HF regions, CPU and GPU reduced actions. Fragment gradients remain open. | — |
| Local energy decomposition: closed- and open-shell LED, fragment-pairwise LED, CovaLED (open-shell CovaLED is new in 7.0), dispersion interaction density, automatic fragmentation, ADLD | 1288–1317 | **partial**. M2 supports [LED and fp-LED](M2_LED.md) on noncovalent RHF and high-spin ROHF/QRO fragments. M3 adds [connected components](M3_HFLD.md#fragments-and-subsystems), [pair mechanisms and particle localization choices](M3_HFLD_LED.md). [ADLD and DID](M3_ADLD.md) are available. CovaLED remains open. | — |
| DLPNO-CCSD hyperfine couplings (DLPNO-HFC1/2 presets) | 445 | **partial**. [Spin densities and hyperfine tensors with both presets](M5_DLPNO_HFC.md) [E `dlpno_hfc`]. No spin–orbit term or (T). | — |
| DLPNO excited and charged states: IP/EA-EOM-DLPNO (RHF; UHF IP-EOM-DLPNO with Dyson orbitals is new in 7.0), bt-PNO-EOM and bt-PNO-STEOM, DLPNO-STEOM | 897–901, 1043–1046, 1739 | **partial**. [RHF and UHF IP/EA and Dyson orbitals](M3_LOCAL_EOM.md), direct [RHF](M3_LOCAL_EOM_RI.md) and [UHF](M3_LOCAL_UEOM_RI.md) RI actions, [local and bt-PNO STEOM, IH-FSMR and bt-EOM](M3_LOCAL_STEOM.md) [E]. Pair actions for [RHF](M3_LOCAL_EOM_PAIR.md) and [UHF](M3_LOCAL_UEOM_PAIR.md) avoid dense reference T2. [RHF pair STEOM and IH-FSMR](M3_LOCAL_STEOM_PAIR.md) and [direct EE](M3_LOCAL_EE_PAIR.md) also avoid it. [EE domain refinement](M3_LOCAL_EE_PAIR_REFINE.md) uses both residuals and flags root exchanges. | — |
| DLPNO-NEVPT2 | 590 | **done** for [single-root DLPNO-NEVPT2](M5_DLPNO_NEVPT2.md) [E] in all eight FIC classes with sparse RI, Fock graph, dipole and SC screens, CPU/GPU active contractions and CPU pair solve with [optional GPU H projection](M5_DLPNO_NEVPT2_H_TILED.md). Batched CAS through (12,12), frozen and correlated core and four PNO preset controls. [H projection controls](M5_DLPNO_NEVPT2_H.md) through 81 atoms. [Optional class D screen and mass controls](M5_DLPNO_NEVPT2_D.md). Exact active CI vectors, no state averaging in PT2 | — |

## G. Excited states (single-reference)

| ORCA 7.0 capability | pp. | Electrolites | CPU PySCF |
|---|---|---|---|
| TDDFT **analytic excited-state Hessians** (TDA; HF and DFT; CPCM) | 982, 11 | **done** for isolated singlets and triplets on conventional RHF/RKS references. [Analytic CPU Hessians](M3_TDA_HESSIAN.md) [E] for vacuum and [equilibrium and non-equilibrium LR-C-PCM](M3_TDA_CPCM.md) with moving cavities, LDA, GGA and global hybrids. Range separation and meta-GGA remain outside this scope. [ORCA controls](ORCA7_DISCREPANCIES.md#singlet-cis-and-tda-hessians) compare analytic derivatives to displaced energies and gradients. | — |
| Triplet TDDFT gradients from a closed-shell reference | 885, 979 | **done** for [conventional RHF/RKS in vacuum](M3_TRIPLET_GRAD.md) [E]. TDA and full response on CPU and GPU include moving grids. Frozen orbitals and density fitting are excluded. | — |
| General ROHF-based CIS/TDA and RPA (new in 7.0); ROCIS, DFT/ROCIS and PNO-ROCIS; L-edge and RIXS spectra from ROCIS | 994–1016, 11 | **partial**. [High-spin ROHF CIS/TDA and RPA](M3_ROHF_CIS.md) with orbital windows and absorption on CPU and GPU [E `rohf_cis`]. [Spin-adapted ROCIS](M3_ROCIS.md) includes high-spin references and additional multiplicities [E `rocis`]. [Spin-orbit mixing and L₂,₃ absorption](M3_ROCIS_SOC.md) support explicit 2p shells [E `rocis_soc`]. [ROCIS RIXS](M3_ROCIS_RIXS.md) uses two donor windows and optional SOC [E `rocis_rixs`]. [DFT/ROCIS](M3_ROCIS_DFT.md) uses explicit high-spin ROKS with S, S+1 and [contracted S−1](M3_ROCIS_LOWER.md) without open-to-open flips [E `rocis`]. [Core PNO-ROCIS](M3_ROCIS_PNO.md) supports explicit core MOs and Li–Kr absorber selection [E `rocis`]. [Convergence checks](M3_ROCIS_PROJECTION.md) separate virtual truncation and model rebuilding [E `rocis_convergence`]. [Root scans](M3_ROCIS_ROOTS.md) test absorption and [RIXS maps](M3_ROCIS_ROOTS.md#rixs-maps) versus the spin-free cutoffs, and [window scans](M3_ROCIS_WINDOWS.md) the maps versus the orbital windows. [Core-hole widths](M3_ROCIS_RIXS.md#core-hole-widths) follow each level rather than [grid ranges](ORCA7_DISCREPANCIES.md#width-ranges-in-orca_mapspc). On ROHF the lower spin also takes [open-shell donors](M3_ROCIS_LOWER.md#open-shell-donors). General references and lower-spin open donors on ROKS remain open. See the [triplet to singlet sum rule](ORCA7_DISCREPANCIES.md#triplet-to-singlet-rocis-coupling) and [limits on virtual particles](ORCA7_DISCREPANCIES.md#contracted-lower-spin-rocis). See [driver and orbital comparisons](ORCA7_DISCREPANCIES.md#high-spin-dftrocis). | — |
| sTDA and sTD-DFT | 959–965 | **done** in vacuum. [sTDA and sTD-DFT](M6_STDA.md) [E `stda`]. | — |
| CIS(D) and the double-hybrid doubles correction | 965–967 | **partial**. [RI-CIS(D)](M3_CIS_D.md) for conventional RHF and [UHF](M3_CIS_D.md#unrestricted-references), and [nine global](M3_DH_TD.md) and [15 long-range corrected](M3_DH_TD_LC.md) double hybrids for RKS and [UKS](M3_DH_TD.md#open-shell-references) TDA and full TDDFT [E]. Both spin sectors on CPU and GPU with optional [frozen occupied cores](M3_FROZEN_TD.md) for restricted and unrestricted references. Corrected transition moments, density-fitted parents and arbitrary orbital windows remain open. | — |
| TDDFT XAS (core-excitation windows); transient spectra | 973–979 | **done** for conventional all-electron [K-edge XAS](M3_XAS.md), [localized cores and CIS/TDA transient absorption](M3_TRANSIENT.md) with restricted and [spin-conserving unrestricted references](M3_UXAS.md) [E `xas`, `ops`]. The unrestricted length strengths use orthogonal CIS states. See the ORCA 7.0.0 origin controls. | — |
| SOC-TDDFT (SOMF and QDPT), with spin–orbit-mixed spectra | 967 | **partial** since M2. Closed-shell SOC-TDA and projected TDHF/TDDFT with length-gauge absorption [E `soc_td`, [tests](M2_SOC_TD.md)]. [SOC response](M3_SOC_RESPONSE.md) adds phosphorescence moments, full X and Y vectors, solvent and other SOMF options [E `soc_response`]. | — |
| ECD and MCD spectra from TDDFT and CIS; full semiclassical multipolar and velocity-gauge intensities (One Photon Spectroscopy) | 993, 1046–1055, 1226–1230 | **done** within the stated models. [ECD in both gauges](M1_ADC_PROPERTIES_ECD.md) and [multipolar and full semiclassical absorption](M3_OPS.md) for restricted singlets and [spin-conserving UHF/UKS](M3_UXAS.md) [E `ecd`, `ops`]. [MCD and magnetic response](M3_MCD.md) use restricted SOC-TDA or projected TDHF/TDDFT [E `mcd`]. The ORCA 7 comparison uses a separate excited-state normalization. | — |
| EOM-CCSD beyond RHF: UHF EE/IP/EA, the CCSD(2) approximation, core-level CVS-EOM (RHF and UHF; XPS and XAS), Dyson orbitals (UHF IP-EOM, new in 7.0) | 1025–1033, 1055–1068 | **done** for the listed sectors [E]. UHF and high-spin ROHF support [DF EOM-IP/EA/EE and spin flip](M2_DFUEOM.md), [IP/EA left vectors and two-sided ground-state Dyson orbitals](M3_UEOM_DYSON.md) and [spin-conserving EE left vectors, transition densities and strengths](M3_UEOM_PROPERTIES.md). [CVS-EOM-IP and EE](M3_CVS.md) include RHF singlet and open-shell spin-conserving absorption. [RHF EOM-CCSD(2)](M3_EOM_CCSD2.md) provides singlet EE, IP and EA energies and right eigenvectors. Spin-flip left vectors and CCSD(2) transition moments remain outside this scope. | partial (P6, EOM-UCCSD) |
| EOM-CCSD analytic gradients and root tracking (AUTOCI) | 453–458, 12 | **done** for isolated valence EE states. [Analytic gradients](M3_EOM_GRAD.md) [E] and [tracking with both transition densities](M3_EOM_TRACKING.md) [E] cover RHF singlets and spin-conserving UHF states with DF correlation. High-spin ROHF is also available. CVS supports tracking only. | — |
| STEOM-CCSD (with solvation, SOC and core variants), IH-FSMR-CCSD | 1033–1043 | **partial**. [STEOM and IH-FSMR](M3_STEOM.md) with STEOM dipoles and core excitations [E `steom`]. Solvent and SOC are absent. | — |
| ADC(2) transition moments | 890–892 | **done** for [closed-shell ADC(2)](M1_ADC_PROPERTIES_ECD.md) [E]. EE transition densities and strengths, IP/EA amplitudes and spectroscopic factors. | partial (P10, ADC(2)-X, ADC(3)) |
| DFT/MRCI | 1272 | **done**. [Selected DFT/MRCI](M5_DFT_MRCI.md) [E] for closed-shell BHLYP references, R2016 and R2016-short, iterative multiroot selection, sparse CSF spectra and ORCA 7 file exchange. | — |
| Excited-state dynamics (ESD): vibronic absorption and fluorescence, fluorescence and phosphorescence rates, ISC and IC rates, resonance Raman, CPL and CD; orca_asa band-shape and resonance-Raman profile fitting | 901–945, 1069–1121 | **partial**. [Resonance Raman](M3_RRAMAN.md) [E] includes single-state harmonic Franck–Condon propagation with optional Duschinsky mixing at 0 K. [Thermal absorption and fluorescence](M3_VIBRONIC.md) [E] include linear Herzberg–Teller terms and radiative rates over the selected window. [Phosphorescence](M3_PHOSPHORESCENCE.md) [E] resolves three spin–orbit sublevels of one isolated triplet and supports thermal populations and linear dipole derivatives. [Golden-rule rates](M3_NONRADIATIVE.md) [E] include bidirectional singlet–triplet ISC with optional linear SOC derivatives and singlet IC to S₀. [Same-spin excited-state IC](M3_EXCITED_IC.md) [E] adds analytic derivative couplings and rates between isolated singlets or triplets. [Vibronic CD and CPL](M3_CHIROPTICAL.md) [E] include circularly polarized fluorescence and phosphorescence. [Analytic controls](ORCA7_DISCREPANCIES.md) document anomalous ORCA 7.0.0 HT spectra and CPF rates. [ASA fitting](M3_ASA.md) [E] covers Voigt bands and [joint absorption and Raman fits](M3_ASA_SURFACES.md) with frequency changes and coherent electronic paths at 0 K. [ASA controls](ORCA7_DISCREPANCIES.md#asa-interference-and-frequency-changes) isolate negative Raman intensities. [Thermal ASA fits](M3_ASA_MODES.md) [E] support mode rotations and signed Raman shifts through second order. [Linear dipole fits](M3_ASA_HT.md) [E] include signed Herzberg–Teller terms in absorption and in both Raman vertices. [ESD controls](ORCA7_DISCREPANCIES.md#linear-dipoles-in-esd-raman-spectra) separate the symmetric tensor convention and second-order HT discrepancies. [Grouped IC](M3_IC_SUBSPACE.md) [E] allows near-degeneracy within each of two separated manifolds and linear vibronic mixing for small mode sets. Intergroup crossings and nonperturbative dynamics remain open. The spin-crossing kinetics in `isc/` use a separate rate theory (Part 1 §7). | — |
| Natural transition orbitals and excited-state population analysis | 957, 968 | **done** for [NTOs](M1_POPULATION_NTO_FOD.md) and [TDA and TDHF/TDDFT populations](M3_EXCITED_POPULATION.md) [E]. Includes relaxed RHF/RKS singlets and triplets and spin-conserving UHF/UKS states. [Correlated populations](M3_EOM_POPULATION.md) cover relaxed and fixed-orbital EOM-EE-CCSD and fixed-orbital singlet EE-ADC(2). | — |

## H. Multireference

| ORCA 7.0 capability | pp. | Electrolites | CPU PySCF |
|---|---|---|---|
| RAS and ORMAS CASSCF | 473–491 | **done**. [RAS and ORMAS CI and CASSCF](M4_ORMAS.md) [E `ormas`]. | — |
| Large active spaces: ICE-CI / CIPSI and ICE-SCF; DMRG (DMRG-SCF and DMRG-NEVPT2); ICE-NEVPT2 | 561–586, 595 | **partial**. [Selected CI with PT2](M4_SELECTED_CI.md) as CASCI and CASSCF solver [E `selected_ci`]. [FIC- and SC-NEVPT2](M4_SCI_NEVPT2.md) on these references [E `sci_nevpt2`], run up to CAS(18,18). The selection differs from ICE. DMRG is absent. The practical limit of PT2 is about CAS(14,14) on 80 GB. | partial (M9, selected CI) |
| Automatic active spaces (AVAS) as a CASSCF guess, CASSCF with symmetry and with CPCM | 498–510, 1741 | **done**. [AVAS](M1_ACTIVE_SPACE.md), [DMET-CAS and APC-N](M3_ACTIVE_SELECTION.md), CASSCF with [symmetry](M4_SYMMETRY.md) and with [C-PCM](M3_CAS_CPCM.md). | yes (M9, AVAS/DMET-CAS/APC) |
| CASPT2-K (revised H0) | 603–607 | **done**. [Energies and MS-CASPT2-K](M5_CASPT2K.md) [E `caspt2k`]. Seven of eight excitation classes agree with ORCA. | — |
| AC0 (linearised adiabatic connection) and NEVPTS | 608–609 | **done** for energies. [AC0, AC0D and NEVPTS](M4_AC0.md) [E `ac0`]. Deviations from ORCA for three inputs are explained there. | — |
| Higher-order FIC theories: NEVPT3, NEVPT4(SD) and NEVPTX (AUTOCI) | 464–467, 12 | **done** for energies of small active spaces. [NEVPT3, NEVPT4(SD) and NEVPTX(SD)](M5_FIC_NEVPT.md) [E `fic_nevpt`]. | — |
| FIC-MRCI, FIC-CEPA(0) and ACPF, FIC-MRCC, RIC-MRCCSD; their unrelaxed densities and natural orbitals | 447, 458–470 | **partial**. [FIC-MRCI, CEPA(0), ACPF and AQCC](M5_FIC_MRCI.md) for small active spaces [E `fic_mrci`]. FIC-MRCC and RIC-MRCC are absent. | — |
| Uncontracted MRCI and MRPT (MRCI+Q, MR-ACPF/AQCC, SORCI, MRDDCI, MR-MP2) with individual selection, plus the SOC submodule | 613–669 | **partial**. [MRCI family, DDCI, SORCI and MRMP2](M5_MRCI.md) with SOC [E `mrci`]. SORCI with default thresholds differs from ORCA by up to 1e-4 Eh. | — |
| MR-EOM-CC and MR-EOM-CCPT | 669–695 | **partial**. [MR-EOM-CC and CCPT](M5_MR_EOM.md) [E] on real restricted CAS references, including direct four-body traces. T, SXD and U sequences, spin-resolved roots, EKT orbital selection, perturbative pair projection, bare CI properties and spin–orbit coupling. [CAS(1,1) SXD option](M5_MR_EOM_SXD.md) checked on 60 ORCA inputs. [Spin-specific CI spaces and CAS-only diagnostics](M5_MR_EOM_CLASSES.md). Multi-orbital residual differences remain. | — |
| DCD-CAS (dynamic-correlation-dressed CAS) | 695–699 | **done** for small active spaces. [Energies and magnetic properties](M5_DCDCAS.md) [E `dcdcas`]. | — |
| CAS + DFT hybrids: complex-translated MC-PDFT (ctLDA, ctPBE, ctPBE0) and variational long-range CASSCF / short-range DFT (srDFT) | 609–613 | **done** for energies. [Variational CAS-srDFT and complex-translated MC-PDFT](M4_CAS_SRDFT.md) [E `cas_srdft`, `ct_mcpdft`]. | partial (M8, L-PDFT, CMS/XMS-PDFT) |
| CASSCF linear response (MC-RPA) for excitation energies, XAS and NTOs, and for response properties (polarisabilities etc.) | 1017–1024, 1192–1196 | **done** for state-specific CASSCF. [Excitations, core window, transition orbitals and polarizabilities](M4_MCRPA.md) [E `mcrpa`]. | — |
| CASSCF properties through QDPT: SOC/SSC state mixing, g-tensors, ZFS, magnetisation, susceptibility and MCD, also with NEVPT2/NEVPT3/NEVPT4(SD)/MRCI energies | 529–531, 1208–1220 | **done**. Common-orbital CASCI with SOC and dipolar SSC, optional diagonal SC-NEVPT2, projected g and D, field-dependent moments and differential susceptibility [E `qdpt`, [scope](M2_CAS_QDPT.md)]. [Finite-field CAS MCD](M3_MCD.md) is available. [NEVPT2, NEVPT3/4, CASPT2, AC0, DCD-CAS(2) and MRCI energies](M5_CAS_MAGNETIC.md) enter through one interface [E `cas_magnetic`]. | — |
| Ab initio ligand-field theory (1- and 2-shell AILFT, ESAILFT) | 531–552 | **partial**. [One-shell AILFT](M4_AILFT.md) [E `ailft`], [two-shell AILFT and ESAILFT](M4_AILFT_SHELLS.md) [E `ailft_shells`]. No program for ligand-field spectra. | — |
| CAS-CI and RAS-CI core spectra (XAS, RIXS, XES) | 552–558 | **done** for electric dipole transitions. [XAS, XES and RIXS](M4_CAS_XRAY.md) [E `cas_xray`]. | — |
| NEVPT2 unrelaxed densities and natural orbitals | 596 | **done**. [FIC and SC densities](M4_NEVPT2_DENSITY.md) [E `nevpt2_density`]. | — |

## I. Magnetic, spectroscopic and electrical properties

| ORCA 7.0 capability | pp. | Electrolites | CPU PySCF |
|---|---|---|---|
| EPR g-tensor (SCF, CC, QDPT) | 1174–1178 | **partial**. QDPT [E `qdpt`, `kramers`], [SCF response](M3_EPR_RESPONSE.md) [E `epr_response`] and [MP2 and double hybrids](M3_MP2_MAGNETIC.md). CC response is absent. | yes (O5, `gtensor`) |
| Hyperfine A-tensor, including second-order SOC (SOC0), analytic gradients of FC and SD couplings, and quadrupole coupling (EFG) | 1178–1183, 12 | **partial**. FC, SD and EFG [E `efg_hfc`], [second-order SOC and gauge correction](M3_EPR_RESPONSE.md) [E `epr_response`]. Property gradients are absent. | yes (O5, `hfc`, `efg`) |
| Zero-field splitting D (spin–spin and SOC; CP, QDPT) | 1183–1191 | **done** within the listed models. QDPT with SOC and SSC [E `qdpt`, [conventions](M2_CAS_SSC.md)], and [SCF spin–spin and coupled-perturbed SOC](M3_EPR_RESPONSE.md) [E `epr_response`]. | yes (O5, `zfs`) |
| Magnetisability (HF and DFT including meta-GGA, CPCM, ECP) | 1160 | **partial**. [GIAO magnetizabilities](M3_MAGNETIZABILITY.md) for HF, LDA to range-separated hybrids and meta-GGA [E `magnetizability`]. CPCM and ECPs remain open. | yes (O4) |
| NMR shielding for meta-GGA and range-separated hybrids; NICS; paramagnetic NMR; shielding orbital decomposition; spectrum simulation | 1156–1170 | **done**. [Meta-GGA and range-separated shieldings and NICS](M3_NMR.md) for closed and open shells [E `nmr`]. [Paramagnetic shieldings with zero-field splitting](M3_PNMR.md), localized orbital contributions and [strongly coupled spectra](M3_NMR_SPECTRUM.md) [E `pnmr`, `nmr_spectrum`]. | — |
| Spin-rotation constants | 1170 | **done** in vacuum with all electrons. [Spin-rotation and rotational g tensors](M3_MAGNETIZABILITY.md) [E `magnetizability`]. | yes (O5, `nsr`) |
| Spin–spin couplings with range-separated hybrids, and the CC-level Fermi-contact J (AUTOCI, UHF-based) | 1161–1163, 448 | **partial**. [Range-separated and unrestricted couplings](M3_NMR.md) [E `nmr`]. [CCSD Fermi contact](M6_CC_MAGNETIC.md) [E `cc_magnetic`]. | — |
| Mössbauer isomer shift and quadrupole splitting | 1197–1199 | **partial** since M1. ⁵⁷Fe quadrupole splitting from EFG [E `efg_hfc`]. Isomer shifts require calibration. | partial (O5, EFG) |
| Broken-symmetry exchange coupling J (with approximate spin projection) and decomposition of J | 1204–1208 | **done** for two centers. Noodleman, Bencini and Yamaguchi estimates, [multicenter collinear UHF/UKS fits](M3_MULTICENTER_EXCHANGE.md), and [spin projection, UCO overlaps and decomposition of J](M3_EXCHANGE_ANALYSIS.md) [E `exchange_analysis`]. For more than two centers the published recomposition covers S = 1/2, and our own network definition the higher spins. | — |
| SINGLE_ANISO, POLY_ANISO, magnetic relaxation (orca_magrelax), MCD simulation | 1220–1258 | **partial**. [Pseudospin Hamiltonians, crystal field and coupled centers](M3_ANISO.md) [E `aniso`] and [MCD](M3_MCD.md) [E `mcd`]. Relaxation is absent. | — |
| Dynamic dipole–quadrupole and quadrupole–quadrupole polarisabilities (real or imaginary frequency), static velocity-gauge α, atomic dipole moments and polarisabilities | 1144–1155 | **done**. [Molecular dipole and quadrupole response](M3_MULTIPOLE_RESPONSE.md) at static, real and imaginary frequencies, static velocity response and [static atomic moments and polarizabilities](M3_ATOMIC_RESPONSE.md) for molecular HF and KS [E]. | — |
| Static first hyperpolarisability β for SCF methods in general ("HF, DFT") | 1152 | **done**. [Static electric beta](M3_MULTIPOLE_RESPONSE.md) for real RHF/RKS and UHF/UKS on CPU and GPU, including tau meta-GGA and range-separated hybrids with third XC derivatives [E]. | — |
| Vibrational spectroscopy beyond harmonic IR and Raman: VCD; NRVS; resonance Raman; NEARIR overtones and combination bands; VPT2/GVPT2 anharmonic analysis and vibrational corrections to properties; Raman with solvent | 1121–1144 | **partial**. [Equilibrium C-PCM Raman and zero-temperature iron NRVS](M3_VIBRATIONS.md), [analytic GIAO VCD in vacuum](M3_VCD.md) and [resonance Raman](M3_RRAMAN.md) [E]. The latter covers fundamentals, first overtones and combination bands at 0 K. [VPT2, GVPT2 and NEARIR](M3_VPT2.md) [E `anharmonic`]. | — |

## J. Population, bonding and energy-decomposition analyses

| ORCA 7.0 capability | pp. | Electrolites | CPU PySCF |
|---|---|---|---|
| Mulliken, Löwdin, Mayer, Hirshfeld and MBIS populations, local spin, UNO populations | 847–862 | **partial**. [AO populations and bond orders](M1_POPULATION_NTO_FOD.md), [Hirshfeld and MBIS with spin and moments, SCF/CAS local spin and per-UNO populations](M3_POPULATION.md). Calibrated H–Kr Hirshfeld profiles. The original spherical HF option remains available. | Mulliken, meta-Löwdin and FCI local spin |
| NBO and NPA (through NBO), NBO deletions, natural chemical shielding | 862–873 | **done**, own implementation. [NPA, NBO, NLMO and deletions](M3_NBO.md) [E `nbo`] and [natural chemical shielding](M3_NCS.md) [E `ncs`]. Cores differ from NBO 7. ORCA needs the external NBO program. | — |
| EDA-NOCV / ETS-NOCV, with BSSE, solvation, double hybrids and ADLD | 1273–1288 | **partial**. [HF and KS with BSSE, PCM and ADLD](M3_EDA_NOCV.md) [E `eda_nocv`]. Double hybrids remain open. ALMO-EDA2 exists too [G]. | — |
| LED family, HFLD, ADLD(D/NL) | 1288–1317 | **partial**. [LED and fp-LED](M2_LED.md) as in §F. [Pair mechanisms and HFLD models](M3_HFLD_LED.md) as in §A. [ADLD and DID](M3_ADLD.md) for D3, D4, VV10, LED and HFLD [E `adld`]. The D3 and D4 tables of the ADLD article are reproduced, LED atoms within about 10% at TightPNO; atomic NL terms depend on grid weights. | — |
| Polar surface area | 879 | **done**. [Atomic spheres and isodensity surfaces](M1_POLAR_SURFACE.md) [E `polar_surface`]. | — |

---

## Summary of the gaps

Counted by row, ORCA's lead is greatest in five areas:

1. **Magnetic and EPR properties** (§I): g-tensors, hyperfine couplings, ZFS, magnetisability,
   QDPT magnetism and the ANISO modules. M1 added EFG, FC/SD hyperfine and exchange.
   M2 adds CAS spin–orbit and dipolar spin–spin interactions. Full response remains open.
2. **Methods beyond CCSD(T) and CASPT2/NEVPT2** (§E, §H): the AUTOCI
   hierarchy (CC2, CC3, CCSDT, MPn) with gradients and response, the FIC/RIC-MR families,
   MR-EOM, and large-active-space solvers (ICE, DMRG).
3. **Excited-state breadth** (§G): STEOM and IH-FSMR, ROCIS, MC-RPA, DFT/MRCI, SOC-TDDFT with solvent,
   and vibronic spectroscopy (ESD and ASA).
4. **Relativistic and solvation infrastructure** (§B, §C): DKH, ZORA, picture-change corrections,
   openCOSMO-RS, MOIST and pressure models.
5. **Analysis and decomposition** (§J): LED, EDA-NOCV, NBO and the population analyses.

Electrolites' own lead (Part 1) is in GPU execution, periodic systems, DLPNO-CC analytic
gradients, multistate CASPT2, SA-CASSCF and excited–excited NACs, response with VV10
functionals, and spin-crossing kinetics.
