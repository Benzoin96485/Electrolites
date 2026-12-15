# Electrolites vs ORCA 7.0 — Part 1: what Electrolites has and ORCA 7.0 does not

Companion document: [Part 2 — what ORCA 7.0 has and Electrolites does not](ORCA7_COMPARISON_ORCA_ONLY.md).

## Scope and ground rules

* **Compared versions.** Electrolites `main` at `0f13575` (2026-12-07), running on GPU4PySCF 1.8.1,
  against the *ORCA Manual, Release 7.0.0* (`orca_manual_7_0_0.pdf`, 1834 pages). ORCA page
  references below are **PDF page indices**. They are not the page numbers printed in the manual,
  which run about 20 lower.
* **Electronic-structure methods only.** This comparison excludes force fields (SURFF, MM),
  geometry optimisation, transition-state, NEB, IRC and DHS searches, GOAT, DOCKER, SOLVATOR,
  molecular dynamics, conformer search, OPI and Compound scripting, file import and export,
  plotting utilities, and QM/MM drivers.
* **What "Electrolites has" means.** It means what a user gets after `import electrolites`.
  Every row is tagged with where the capability comes from:
  * **[E]**: implemented in this repository (`electrolites.enable(...)`, `electrolites/isc/`,
    `electrolites/dlpno/`, `rreom_gpu.py`, ...).
  * **[G]**: GPU4PySCF 1.8.1 upstream, which Electrolites patches or runs on top of.
    **[G+E]** means upstream has the method and Electrolites replaces its kernels or extends it.

  Code that exists only on the CPU in PySCF or pyscf-properties is **not** counted.
* **What "ORCA does not have" means.** The capability is not documented in the 7.0.0 manual.
  Where the manual says explicitly that something is unavailable, the page is cited.
* **Availability is not parity.** A row says a method exists. It says nothing about accuracy,
  robustness or speed against ORCA.

---

## 0. The largest practical difference: where the code runs

| | Electrolites | ORCA 7.0 |
|---|---|---|
| GPU coverage | Runs on the GPU throughout: SCF, analytic gradients and Hessians, every response property, TDDFT, MP2, CCSD(T), EOM, CASSCF and PT2, DLPNO **[G+E]** | GPU support is new in 7.0 and covers only the RI-JK J/K Fock build and its first gradient. RI-J is not supported. Range-separated hybrids give **wrong energies** with `UseGPU` (pp. 289–290) |
| Multi-GPU | DLPNO energies and analytic gradients across all GPUs of a node **[E]**; GPU4PySCF multi-GPU JK, DF, XC, gradients, Hessians and DF-MP2 **[G]** | Not documented |

This is an implementation difference, not a method difference. It is nevertheless the reason
Electrolites exists, and it applies to every row in Part 2 that Electrolites does cover.

---

## 1. Periodic electronic structure

ORCA has no periodic quantum-mechanical method. Its periodic boundary conditions are for MM and
MD only (particle-mesh Ewald, p. 14 and p. 1739), and CRYSTAL-QMMM (p. 1351) is an
embedded-cluster model.

| Capability | Source | Notes |
|---|---|---|
| Γ-point and k-point HF and DFT: RHF, UHF, RKS, UKS, plus k-point DFT+U and unrestricted CDFT | [G] | GDF, AFT and FFT density fitting; GTH pseudopotentials; multigrid |
| Periodic analytic gradients and **stress tensors** | [G+E] | `fastpbcgrad` replaces the local 1e term and the non-local PP strain term |
| Periodic spin-free X2C1e | [G] | |
| Periodic TDA, Γ point and k-points (kshift 0), RHF/RKS, singlets and triplets | [E] | `pbc_tdscf.py` |
| Periodic RHF/RKS stability analysis, Γ point and k-points | [E] | `pbc_stability.py` |
| k-point MP2 (KRHF, GDF) | [E] | `kmp2_gpu.py` |

---

## 2. Correlated wavefunction methods

| Capability | Source | ORCA 7.0 |
|---|---|---|
| **Analytic nuclear gradients of DLPNO-CCSD, DLPNO-CCSD(T0) and DLPNO-CCSD with iterative (T)**, closed shell, with LMP2 also available as a gradient level. The dense "oracle" path covers small systems and the local-adjoint path production runs. Selected finite-difference checks reach 120 atoms (`docs/DLPNO_MULTIGPU_VALIDATED.md`) | [E] | The only DLPNO gradient is for RHF DLPNO-MP2; "no gradient is presently implemented for the UHF-DLPNO-MP2 variant" (p. 377). No DLPNO-CCSD or DLPNO-CCSD(T) gradient is documented |
| **Multi-GPU DLPNO** energies and gradients within one node; checkpoint and restart after the PNO stage and from CC amplitudes | [E] | DLPNO runs on CPU/MPI only |
| **ROHF-CCSD and ROHF-CCSD(T) analytic nuclear gradients** on semicanonical high-spin ROHF references (f_ov terms kept), density-fitted CC integrals, exact or DF SCF, frozen core; they match finite differences to ≤ 1.0e-9 | [E] (`dfuccsd_grad`, docs/M2_ROCCSD_GRAD.md) | AUTOCI's analytic CC gradients cover RHF and UHF references only; its one ROHF method is a CISD energy (pp. 446–447), and MDCI refuses canonical ROHF-CCSD |
| **Rank-reduced CC**: RR-CCSD, RR-Λ and RR-EOM-CCSD (the TeraChem scheme), with transition properties, closed-shell singlets | [E] | No rank-reduced or THC coupled cluster |
| **G0W0** quasiparticle energies (analytic continuation, diagonal Σ), closed shell | [E] | No GW of any kind |

---

## 3. Multireference methods

| Capability | Source | ORCA 7.0 |
|---|---|---|
| **Multistate CASPT2**: MS-, XMS-, XDW- and RMS-CASPT2, and XMS-CASPT2 with the MS-MR contraction | [E] | Single-state FIC-CASPT2 and CASPT2-K only. "In the future we might consider further extension such as the (X)MS-CASPT2" (p. 607) |
| **QD-NEVPT2 with FIC (= PC) perturbers** in addition to SC | [E] | Quasi-degenerate NEVPT2 is available for SC-NEVPT2 only (`QDType` is listed under "SC-NEVPT2 specific features", pp. 598 and 603) |
| **Analytic SA-CASSCF non-adiabatic couplings**, density-fitted, with or without electron-translation factors | [E] | NACMEs are documented only for CIS/TD-DFT (p. 991). Conical-intersection optimisation is "currently only available using TD-DFT" (p. 803) |

Single-state CASPT2 (real, imaginary and IPEA shifts), SC- and FIC-NEVPT2, MC-PDFT and SA-CASSCF
gradients exist in both programs, so they are not listed here. Electrolites' CASPT2 matches ORCA
6.1.1 to 1e-8 Eh, and to 1e-6 Eh with the IPEA shift.

---

## 4. Excited states

| Capability | Source | ORCA 7.0 |
|---|---|---|
| **Excited–excited TDDFT non-adiabatic couplings**: TD-RHF/RKS singlets, spin-flip UKS, TDDFT-ris, and a batched solver that returns the force and all NACs in one call | [G+E] (`fastnacms`) | NACMEs only "between ground and an excited state" (p. 991) |
| **Spin-flip TDA/TDDFT with a multi-collinear XC kernel**, with analytic gradients and NACs | [G+E] (`fastsfxc`) | Collinear SF-TDA only (p. 952) |
| **GHF-based TDA and TDHF** | [E] | No GHF or GKS reference exists |
| **Spin-flip EOM-CCSD, and EOM-IP/EA/EE-CCSD on semicanonical high-spin ROHF references** (density-fitted, frozen core; the spin-flip start includes S₋\|0⟩, so the M_s − 1 component of the reference multiplet is found) | [E] (`dfueom`, docs/M2_DFUEOM.md) | Spin flip only for CIS/TDA/TDDFT (pp. 952–957); EOM-CC takes RHF or UHF references (pp. 1028–1031), ROHF only in the bt-PNO variants |
| **TDDFT and CPKS response with VV10 non-local functionals** (ωB97M-V, ωB97X-V, B97M-V, ...): excitation energies and response properties include the NLC kernel | [G+E] (`fastfnlc`, `fastvnlch`) | "TD-DFT calculations are not yet available" with NL, and nothing that needs the second derivative of NL is possible (p. 332). Caveat: GPU4PySCF's TDDFT *gradients* drop the NLC term |

---

## 5. SCF and DFT models

| Capability | Source | ORCA 7.0 |
|---|---|---|
| **DFT+U** (RKS/UKS and k-point; linear-response U), with gradients | [G] | Not available |
| **Constrained DFT** (unrestricted; charge and spin constraints on atom groups or orbitals, with MINAO or Becke projectors), with gradients | [G] | Not available |
| **GKS / non-collinear DFT** with multi-collinear functionals | [G+E] (`fastmcfun`) | Not available |
| **Two-component spin–orbit X2C1e SCF** (GHF/GKS), energies | [G] | "Two-component calculations are not implemented in ORCA" (p. 109) |
| **PM6** semiempirical: RHF energy and gradient (still under development upstream) | [G] | "ORCA has no implementation of newer MNDO methods like PM6" (p. 334) |
| **PARI** (robust pair-atomic RI) fitting for J and K: opt-in, energies only, 2e-5 to 8e-5 Eh per atom from global DF | [E] (`dflocal.py`) | Not available. ORCA offers RI-J, RIJCOSX, RI-JK and COSX |
| **Stability analysis into complex and GHF space**: RHF/RKS → complex or UHF, UHF/UKS → complex or GHF; ROHF/ROKS internal only | [E] (`stability.py`) | Real RHF, UHF and ROHF stability only (pp. 248–250) |
| SAP initial guess (minor) | [E] (`sap.py`) | Guesses are HCore, PModel, Hückel, PAtom and basis projection (p. 280) |

---

## 6. Response and second-derivative properties

| Capability | Source | ORCA 7.0 |
|---|---|---|
| **Analytic Hessians (and so IR and Raman) and polarizabilities for VV10 functionals** | [G+E] (`fastfnlc`, `fastvv10ft`, `fastvnlch`) | Not possible with NL: "analytic Hessians, dipole polarizabilities, and double-hybrid gradients" are listed as unavailable (p. 332) |
| Built-in **C6 dispersion coefficients** from Casimir–Polder quadrature over the full TDDFT spectrum | [G+E] (`fastc6`) | Gives α(iω) and notes that a contour integration yields dispersion coefficients (p. 1155), but has no C6 driver |
| **ALMO-EDA2** (frozen, polarisation and charge-transfer terms, optional gradient) | [G] | No ALMO-EDA. ORCA's decompositions are EDA-NOCV and LED (see Part 2) |

---

## 7. Spin-crossing kinetics (`electrolites/isc/`)

ORCA has an MECP optimiser (p. 805) and computes intersystem-crossing rates in the ESD module.
Those rates are golden-rule rates with vibronic correlation functions, and the manual labels them
"unpublished" (p. 914). ORCA has no rate theory based on curve crossing. The MECP search itself is
a geometry algorithm and is out of scope here. The electronic-structure and rate parts are:

| Capability | Source |
|---|---|
| Non-adiabatic transition-state theory rates at the MECP, from double-passage **Landau–Zener**, weak-coupling (Airy) and **Zhu–Nakamura** probabilities (sloped and peaked), with an exact coupled-channel reference, Zeeman-split crossings, kinetic isotope effects, a product-level floor for uphill crossings, and k(E)/k(T) from a direct-count density of states | [E] |
| Spin–orbit coupling between the CASCI roots of two multiplicities with the Breit–Pauli **SOMF** operator, in exact (≡ ORCA `SOCFlags 1,4,3,0`), RI-J + one-centre-exchange and one-electron variants, using SO-ECPs on ECP atoms, with GPU J/K | [E] (SOMF itself is also in ORCA) |
| Single-point corrections at a refine level (SC-NEVPT2, FIC-NEVPT2, CASPT2, or any external program such as DLPNO-CCSD(T0)), and an MECP on refine-shifted DFT surfaces | [E] |

---

## 8. Present in both, so not listed above

Each of these exists in both programs, though not always with the same scope. For example, ORCA's
ADC(2) and Electrolites' are both closed-shell only (ORCA p. 892).

| Capability | Note |
|---|---|
| TDDFT-ris [G] vs sTDA/sTD-DFT (ORCA p. 959) | Different simplified-TDDFT approximations for the same purpose |
| Adaptive SCF recovery [E] vs TRAH/SmartSCF (ORCA pp. 65–89) | Different SCF-convergence strategies |
| RIJONX (DF-J with exact K) [E repaired] | ORCA RIJONX (p. 130) |
| sfX2C1e gradients [E], ROHF/ROKS gradients [E], DF-MP2 gradients and relaxed density [E], double-hybrid energies and gradients [E], dRPA [E], ADC(2) [E], EOM-IP/EA/EE-CCSD [E], CCSD(T) [E], UHF and ROHF CCSD(T) energies [E `dfuccsd`], CCSD Λ and RDMs [E], UHF-CCSD Λ and gradients [E `dfuccsd_grad`], UHF-CCSD(T) gradients [E `dfuccsd_t_grad`], UHF EOM-IP/EA/EE-CCSD [E `dfueom`] | ORCA has all of these, usually with wider scope (Part 2) |
| UKS NMR shielding [E], NMR spin–spin couplings [E], UKS IR and Raman [E], static first hyperpolarisability [E] | ORCA has them for HF/DFT (static β: p. 1152) |
| MC-PDFT [E], CASPT2 and NEVPT2 [E], FCI [G+E], orbital localisation (Boys, PM, IBO) [E] | ORCA has them. Electrolites' DF Edmiston–Ruedenberg localisation has no ORCA documentation, which is minor |
| C-PCM, COSMO, IEF-PCM, SS(V)PE and SMD with gradients and Hessians, and LR-PCM TDDFT [G] | ORCA has them, and more (Part 2) |
