# What PySCF 2.13 computes that GPU4PySCF 1.8.1 does not run on the GPU — the next phase for Electrolites

**Who this is for**: whoever plans the next phase of this repository, and
whoever picks greenfield entries for the LLM-GPU-QM benchmark task suite.

**What it is**: the companion to `docs/KERNEL_TARGETS_1.8.1.md` ("KT" below).
KT catalogued what is *slow* in the features GPU4PySCF 1.8.1 already runs, and
its 31 ranked entries have since been built, measured or rejected (KT §13).
This document catalogues what GPU4PySCF does **not run on the GPU at all**.
That covers every feature of PySCF 2.13.0, and of its official
`pyscf-properties` extension, that GPU4PySCF 1.8.1 lacks, stubs out, runs only
after `to_cpu()`, or runs and gets wrong. It ranks them as targets for new GPU
implementations in this repository. A gap that was already a KT entry (B19,
C6, C13, I6, I7, E3, …) is cited rather than repeated, and carried forward
with whatever is new.

**Scope**: all 35 subpackages of PySCF 2.13.0, molecular and periodic (§2
lists them), plus `pyscf-properties`. Excluded:

- the `md/` and `geomopt/` drivers, which call methods rather than being
  methods;
- `symm/` and `data/` as libraries;
- checkpoint I/O;
- the `*_slow.py` reference implementations;
- the MPI variants.

**What this document is not**: no GPU code was written. The survey has three
parts:

1. a reading of the two source trees;
2. a runnability probe, `benchmarks/feature_gap_probe.py`, added with this
   document, which asks a GPU4PySCF object for each missing feature on
   molecules of two or three atoms and prints what happens, including two
   finite-difference checks;
3. one CPU grid count (S1).

Nothing was timed. Every timing quoted is one already measured in this
repository's `docs/`, with its pointer. **§5's ranking is therefore a
judgment** on demand, GPU fit, reuse and oracle, not on measured shares. §8
lists the CPU baselines and anatomies owed before any entry is built, and
taking them is the first task of the phase (§9).

---

## 0. How to read this

The tag conventions are KT §0's, which are 06 §0's:

- `[V]` — verified against a primary source: the line was read in the tree
  named, the probe was run, or the number was measured in this repository and
  is written in the `docs/` file cited.
- `[?]` — unverified or inferred.  **Never load-bearing.**
- `[X]` — contradicts a claim in circulation (here: in KT or in this
  repository's code); the corrected statement follows.

**Paths**: `P:` is PySCF 2.13.0 as installed in `barw-dev`
(`…/envs/barw-dev/lib/python3.13/site-packages/pyscf/`). `G:` is the
GPU4PySCF 1.8.1 source tree (`/pscratch/sd/w/weiliang/g4psrc/g4p-1.8.1/gpu4pyscf/`,
git `5b284c2`). `electrolites/` is this repository. `KT:B19` is entry B19 of
`KERNEL_TARGETS_1.8.1.md`.

**Status vocabulary** (the "GPU today" column):

| Status | Meaning |
|---|---|
| **absent** | no GPU module, class or method; asking for it raises |
| **stub** | the name exists but is `NotImplemented`, `pass`, or raises |
| **host** | works only after `mf.to_cpu()`, and then the *whole method* runs on the CPU, including the J/K, XC and response builds that are fast on the GPU here |
| **partial** | the named part runs on the GPU and the rest does not |
| **WRONG** | runs on the GPU without an error and returns a wrong number |
| **ahead** | GPU4PySCF has it and PySCF does not |

KT's three rules carry over: a share is not a speedup, a patch target is not a
code path, and a share is not size-independent.  Four more apply to work that
*adds* a feature rather than replacing a kernel:

1. **Two baselines, never pooled.** The baseline depends on what the GPU
   feature replaces:
   - **No GPU path today** ("absent", "stub", "host"): the baseline is
     **PySCF 2.13 on the CPU**, on a whole Perlmutter CPU node (2 × 64-core
     EPYC 7763, `OMP_NUM_THREADS=128`). Every GPU-against-CPU ratio states
     that core count in the same sentence. The LLM-GPU-QM landscape review
     (`02.review_qm_landscape.md`, §"three papers, three different CPU core
     counts") found that published GPU-against-CPU headlines cannot be
     compared because none of them does.
   - **An alternative route to something already on the GPU** (COSX against
     exact K, DF-CASSCF integrals against direct ones): the baseline is
     **the best existing GPU path under `patch_all()`**.

   Neither kind is pooled with KT's GPU-against-GPU ratios (06's B10 rule).
2. **The oracle comes before the speed.** Every new feature is checked against
   the PySCF CPU implementation (§6) on two systems before any timing is
   quoted.  An approximate method (COSX, reduced precision) is opt-in,
   reports its error next to its time, and is never a default.
3. **Generalisation is an acceptance criterion**, as for every round here: a
   second size *and* a second class, i.e. a closed-shell organic molecule and
   an open-shell transition-metal complex from
   `benchmarks/molecules/tmc_cases.txt`.  That set is **all open-shell** (six
   complexes, doublet to sextet), so a restricted-only method (RCCSD(T),
   RMP2 gradients) needs a closed-shell complex added (a low-spin d⁶ or a d¹⁰
   one) before it can meet this rule.
4. **A declined case goes back to the CPU loudly.** When a new module cannot
   handle an input, it hands over to PySCF through `to_cpu()` with a logged
   warning. It never does so silently, and never by computing something else;
   §3.2 has two places where GPU4PySCF 1.8.1 does exactly that today.

**IDs** use new letters so they do not collide with KT's A–K:

| Letter | Area |
|---|---|
| **S** | SCF- and DFT-level |
| **M** | multireference |
| **P** | single-reference correlated and Green's-function |
| **O** | molecular properties |
| **V** | solvation and embedding |
| **X** | periodic |
| **T** | tools |
| **Z** | infrastructure and correctness |

**Diff.** is easy / mod / hard / greenfield and **Contam.** is high / moderate
/ low, both as in KT, and Contam. is `[?]` everywhere. **Demand** is high /
moderate / low and is also `[?]` everywhere. It is a judgment from what the
method is used for and from this repository's own workload: 83 % of the
28 242-entry CSD-derived transition-metal set behind `tmc_cases.txt` is
open-shell (README). It is not a survey of users.

---

## 1. What was surveyed

| Item | Value |
|---|---|
| PySCF | **2.13.0** in `barw-dev`; `pyscf-dispersion` 1.5.0 alongside; `mcpdft` (merged from pyscf-forge) is part of the 2.13 tree `[V]` |
| pyscf-properties | **not installed** in `barw-dev`; the module list (§4 O) was read from `github.com/pyscf/properties` on 2026-10-13, so line numbers there are the repository's, not an installed copy's |
| GPU4PySCF | 1.8.1 source `5b284c2` "1.8.1 release"; the installed wheel matches it on every file the probes touched `[V]` |
| Electrolites | this repository at `f218991` (2026-10-13), every module in `electrolites/` and every file in `docs/` |
| Method | Four read-only passes, one per area: (1) mean field, DFT and tools; (2) multireference and `ao2mo`; (3) correlated and Green's-function methods; (4) solvation, properties and PBC. Each pass diffed P against G file by file and read both trees. Then `benchmarks/feature_gap_probe.py` (§3) ran on the login node's shared A100 80 GB PCIe with water, H₂O⁺, N₂ and a two-atom H₂ cell. The probe results in §3 are this run's. Rows marked "survey probe" in §4 come from the passes' own scratch probes, which are not in the repository |
| Measurements | **none timed**; one CPU grid count (S1) |
| Environment for the probe | `module load cudatoolkit/12.9` before `conda activate barw-dev`. Under the default `cudatoolkit/13.2`, `import gpu4pyscf` fails (`libcusolver.so.11` missing) `[V]` |

---

## 2. The coverage map

Package by package, PySCF 2.13.0 against GPU4PySCF 1.8.1.  Electrolites adds
no feature to this table: it replaces kernels inside features GPU4PySCF
already has.  The two rows where it changes the picture are noted.

| PySCF package | what PySCF provides | GPU4PySCF 1.8.1 | entries |
|---|---|---|---|
| `scf` | RHF/UHF/ROHF/GHF/DHF, stability analysis, addons, CPHF | RHF/UHF/ROHF/GHF SCF, smearing, Newton (RHF/UHF/ROHF). `stability` **stub** (G `scf/hf.py:865`, `uhf.py:324`, `rohf.py:100`, `ghf.py:147`). DHF **absent**. ROHF derivatives stub or **WRONG** | S2, S3, S4, S8, Z1 |
| `dft` | RKS/UKS/ROKS/GKS/DKS, SAP/vSAP guesses, xcfun backend, symmetry-adapted KS | RKS/UKS/ROKS/GKS, DFT+U, CDFT. DKS **absent**. SAP **absent**. vSAP broken by a typo. `rks_symm` absent. An xcfun backend is silently ignored | S4, S8 |
| `sgx` | COSX (seminumerical exchange) energy and gradient | **absent** | S1 |
| `grad` | gradients of every SCF type, TDDFT, CC, CISD, MP2, CASCI/CASSCF/SA-CASSCF, MC-PDFT, DHF | RHF/RKS/UHF/UKS, with DF, TDDFT, +U, CDFT and dispersion. ROHF/ROKS **stub** (asserts). Every correlated gradient **absent** | S3, M6, P3, P4 |
| `hessian` | RHF/RKS/UHF/UKS, `thermo` | the same four. `thermo` works on GPU output. ROHF/ROKS **WRONG** | Z1 |
| `tdscf` | TDA/TDDFT for R/U/G HF and KS, DHF/DKS | R/U HF and KS, plus spin-flip and ris. GHF/GKS/DHF/DKS **absent**. ROHF TDA raises | S6 |
| `x2c` | sfX2C1e SCF, gradient and Hessian; j-adapted X2C SCF, TDDFT and stability | sfX2C1e SCF and X2C1E GSCF. Gradient **stub** (G `x2c/sfx2c1e.py:77-78`). j-adapted classes **absent** | S5 |
| `lo` | Boys, Pipek–Mezey, Edmiston–Ruedenberg, IBO/IAO, NAO, meta-Löwdin, VVO | **absent**; every entry point raises on CuPy input | S7 |
| `soscf` | the generic CIAH solver (used by `lo`) | its own Newton for RHF/UHF/ROHF (ROHF raises) | — |
| `mcscf` | CASCI/CASSCF (+DF, unrestricted, state-average), AVAS/DMET-CAS/APC | **absent** | M2–M5, M9 |
| `fci` | `direct_spin0/1`, `direct_uhf`, `direct_nosym`, selected CI, RDMs, spin operators | **partial**: `contract_2e` only (G `fci/direct_spin1.py`, 192 lines). It breaks inside any CASCI above 400 determinants and inside every CASSCF (§3) | M1 |
| `mrpt` | SC-NEVPT2 (+DF) | **absent** | M7 |
| `mcpdft` | MC-PDFT, L-PDFT, MS/CMS/XMS-PDFT and their gradients | **absent** | M8 |
| `ao2mo` | general four-index transforms | **absent**. G `scf/int4c2e.py:191` builds a dense nao⁴ tensor that nothing outside tests calls; `electrolites/fastmp2.py` builds ovov | Z2 |
| `mp` | RMP2/UMP2/GMP2 and DF variants, RDMs, natural orbitals, gradients | RMP2 and DF-RMP2/DF-UMP2 energies (Electrolites: `fastmp2`, `fastdfmp2`). Conventional UMP2/GMP2 raise. RDMs and gradients **absent** | P3, P5 |
| `cc` | RCCSD/UCCSD/GCCSD, (T), Λ, RDMs, gradients, EOM, DF-CCSD, QCISD(T), CCSDT(Q) | RCCSD energy only (Electrolites: `fastccsd`, device-resident). `ccsd_t`, Λ, EOM, RDMs, gradients **stub** (G `cc/ccsd_incore.py:574-591`). UCCSD **absent**. DF-CCSD silently runs conventional. Electrolites `dfccsd` (M2 correlation 5, 6): closed-shell DF-CCSD energy, Λ, (T), and CCSD and CCSD(T) analytic gradients (`dfccsd_t`: the (T) Λ sources and densities). Electrolites `dfuccsd` (M2 correlation 7–10): DF-UCCSD and UCCSD(T) energies on UHF and semicanonical ROHF references (`uccsd_t_gpu`); UCCSD Λ and DF-UCCSD and DF-UCCSD(T) analytic gradients on UHF and semicanonical high-spin ROHF references (`dfuccsd_grad`, `dfuccsd_t_grad`; PySCF refuses ROHF-based UCCSD gradients). Electrolites `dfueom` (M2 correlation 11): open-shell EOM-IP/EA/EE-CCSD and spin-flip EOM-CCSD on those amplitudes (PySCF's `eom_uccsd` on the device, fitted ladders, device Davidson) | P1, P2, P6, P7 |
| `ci` | CISD, UCISD and gradients | **absent** | §5.4 |
| `gw` | G0W0 (AC, CD, exact), RPA, URPA | **absent** | P8, P9 |
| `adc` | RADC/UADC IP/EA/EE at (2), (2)-X, (3), CVS | **absent** | P10 |
| `agf2` | AGF2 | **absent** | §5.4 |
| `eph` | electron–phonon coupling | **absent** | P11 |
| `solvent` | PCM family, SMD, ddCOSMO, ddPCM, polarizable embedding, COSMO-RS file | PCM family and SMD, with gradients, Hessians and TDDFT including gradients and NACs. The TDDFT-PCM gradient is **ahead**: PySCF raises `NotImplementedError('PCM-TDDFT Gradients')` (P `solvent/_attach_solvent.py:795`) `[V]`. ddCOSMO/ddPCM/polarizable embedding **absent** | V1, V4, V5 |
| `qmmm` | point and Gaussian MM charges, SCF and gradient, PBC | point charges: SCF, gradient and TDA gradient. Gaussian charges assert. Hessian **WRONG** | V2, V3 |
| `pyscf-properties` | NMR shielding, spin–spin coupling, magnetizability, g-tensor, hyperfine, EFG, ZFS, NSR, rotational g, frequency-dependent and hyper-polarizability | RHF/RKS NMR shielding (with its GIAO two-electron term on the CPU), static RHF/RKS polarizability, RHF/RKS IR/Raman, EDA, C6. Nothing else | O1–O5 |
| `pbc` | SCF/DFT incl. ROKS/GKS, TDSCF, MP2, CC, CI, ADC, GW, EPH, stability, ECP, VV10, spin–orbit X2C | k-point SCF/DFT, GDF/FFTDF/multigrid, gradients and stress, +U, sfX2C. TDSCF/MP2/GW/CC/stability/ECP **absent**. GHF/KGHF empty stubs. VV10 broken at Γ and at k | X1–X7 |
| `tools` | cube files, Molden, FCIDUMP, WFN, `mo_mapping` | none of its own. Molden works; the rest raise on CuPy input | T1 |
| `df` | DF J/K, DF gradients and Hessians, including ROHF/ROKS and CASSCF/MC-PDFT gradients | DF J/K, gradients and Hessians for R/U HF and KS, plus TDDFT gradients and NACs; DF ROHF/ROKS gradients raise; the DF CASSCF and MC-PDFT gradients are **absent** | S3, M6 |
| `nac` | SA-CASSCF and MS-PDFT NACs | none of these, but TDDFT NACs, which PySCF lacks (**ahead**) | M6 |
| `md`, `geomopt`, `symm`, `dispersion`, `data`, `gto`, `lib`, `tddft` | drivers, libraries, data; `tddft` is an alias of `tdscf` | own `md`/`geomopt` drivers; dispersion re-exports PySCF's (KT:F1) | — |

**Reading**:

- **The large gaps are whole method families**, not single operators: all of
  multireference; coupled cluster beyond the RCCSD energy; GW/RPA/ADC;
  excited states and correlation under PBC.
- **The "host" route works for almost everything, at a price.** It moves the
  whole method to the CPU, including the parts this repository has already
  made fast on the GPU.
- **Two places run and are wrong**: the ROHF/ROKS Hessian and the QM/MM
  Hessian (§3.2). They come before any optimisation.

---

## 3. What a user hits today

`benchmarks/feature_gap_probe.py`, run as `python benchmarks/feature_gap_probe.py`
and again with `--patch all` (the same table: no Electrolites module provides
any of these features).  `[V]` for every row.

### 3.1 The four doors, and where each one fails

A user with a GPU4PySCF mean field `gmf` has four ways to ask for a PySCF
feature GPU4PySCF lacks:

| door | what happens | why |
|---|---|---|
| `mol.to_gpu().CCSD` / `.CASSCF` / `.MP2` / `.CISD` | `NotImplementedError` | G `gto/mole.py:449-451` raises for any key containing CI, CC, CAS or MP |
| `gmf.CASSCF`, `gmf.COSX`, `gmf.TDA` (GHF), `gmf.ddCOSMO` | `AttributeError` | G's `SCF` is a `StreamObject` (G `scf/hf.py:695`), not a `pyscf.scf.hf.SCF`, so the methods PySCF binds onto its own classes (P `cc/__init__.py:92`, `mcscf/mc1step.py:1332`) are not there |
| `pyscf.<method>(gmf)` | usually a CuPy implicit-conversion `TypeError`, sometimes an assertion | PySCF's drivers take NumPy arrays and PySCF classes (P `mcscf/mc_ao2mo.py:92`, `cc/ccsd.py:1522`, `sgx/sgx.py:76`, …) |
| `cpu_obj.to_gpu()` | `ModuleNotFoundError: gpu4pyscf.<path>` | P `lib/misc.py:1545` maps `pyscf.X.Y` to `gpu4pyscf.X.Y` and the module does not exist |

The only route that works is `gmf.to_cpu()`, after which the method runs
entirely on the CPU.

The probe, row by row (`G:` / `P:` give the innermost frame that raised):

| ID | call | result |
|---|---|---|
| S1 | `gmf.COSX()` | AttributeError |
| S1 | `pyscf.sgx.sgx_fit(gmf).kernel()` | AssertionError, P `sgx/sgx.py:76` |
| S2 | `gmf.stability()` | TypeError: `'NotImplementedType' object is not callable` |
| S2 | `pyscf.scf.stability.rhf_stability(gmf)` | TypeError (CuPy implicit conversion), P `lib/linalg_helper.py:1416` |
| S3 | GPU `ROHF(...).Gradients().kernel()` | AssertionError, G `grad/rhf.py:424` |
| S3 | GPU `ROHF(...).Hessian()` | **runs; WRONG** (§3.2) |
| S3 | GPU `ROHF(...).TDA().kernel()` | TypeError: `_gen_uhf_response() got an unexpected keyword argument 'singlet'`, G `tdscf/rhf.py:414` |
| S4 | `pyscf DHF(mol).to_gpu()` | ModuleNotFoundError `gpu4pyscf.scf.dhf` |
| S5 | GPU `RKS.sfx2c1e().Gradients().kernel()` | NotImplementedError, G `x2c/sfx2c1e.py:78` |
| S6 | GPU `GHF(...).TDA()` | AttributeError |
| S7 | `lo.Boys(mol, cupy_mo).kernel()`, `lo.ibo.ibo(mol, cupy_mo)` | TypeError (CuPy), P `lo/boys.py:123`, `lo/iao.py:91` |
| S8 | GPU RKS `init_guess='sap'` | AttributeError: no `init_guess_by_sap`, P `scf/hf.py:2022` |
| S8 | GPU RKS `init_guess='vsap'` | AttributeError: no `get_vsap`, P `dft/rks.py:531` |
| T1 | `tools.cubegen.density(mol, f, cupy_dm)` | AttributeError (`ctypes`), P `lib/numpy_helper.py:983` |
| M1 | `mol.to_gpu().CASSCF` | NotImplementedError, G `gto/mole.py:451` |
| M1 | `pyscf.mcscf.CASSCF(gmf, 6, 6).run()` | TypeError (CuPy), P `mcscf/mc_ao2mo.py:92` |
| M2 | CASCI(6,6) on N₂ (400 determinants) with `gpu4pyscf.fci.direct_spin1.FCI` | **runs, ΔE = 2.8e-14** — the GPU kernel is never called (§3.4) |
| M2 | CASCI(8,8) (4 900 determinants), the same solver | ValueError, G `fci/direct_spin1.py:153` |
| M2 | CASSCF(6,6), the same solver | TypeError: `contract_2e() missing … 'link_index'`, P `mcscf/mc1step.py:1121` |
| P1 | GPU `CCSD(gmf).run().ccsd_t()` | TypeError (`ccsd_t = NotImplemented`, G `cc/ccsd_incore.py:575`) |
| P1 | `pyscf.cc.CCSD(gmf).run()` | AssertionError, P `cc/ccsd.py:1522` |
| P2 | GPU `MP2(gmf).run().Gradients()` | NotImplementedError, G `mp/mp2.py:352` |
| P2 | GPU `MP2(GPU UHF)` | NotImplementedError, G `mp/__init__.py:10` |
| P3 | `dft.RKS(mol, xc='B2PLYP')`, CPU **or** GPU | KeyError: libxc has no such name, P `dft/libxc.py:632` |
| P4 | `pyscf.gw.GW(GPU PBE)` / `pyscf.gw.rpa.RPA(GPU PBE)` | TypeError, P `gw/gw_ac.py:776` / P `mp/mp2.py:210` |
| P5 | `pyscf.adc.ADC(gmf)` | TypeError (CuPy), P `adc/radc.py:365` |
| O1 | GPU UKS NMR shielding | ValueError, G `properties/shielding.py:34` |
| O2 | GPU frequency-dependent polarizability | AttributeError: no such entry point |
| V1 | GPU `RKS.ddCOSMO()` | AttributeError |
| V2 | GPU QM/MM Hessian | **runs; WRONG** (§3.2) |
| X1 | GPU Γ-point PBC `RKS.TDA()`; `pyscf.pbc.tdscf.TDA(GPU RKS)` | AttributeError (P `pbc/tdscf/__init__.py:53`) |
| X2 | `pyscf.pbc.mp.KMP2(GPU KRHF)` | TypeError (CuPy), P `pbc/mp/kmp2.py:452` |
| X3 | GPU Γ-point PBC RKS with a VV10 functional | TypeError: `'NotImplementedType' object is not callable`, G `pbc/dft/rks.py:98` |

The probe row IDs are its own grouping, not §4's entry IDs. In particular,
the probe's P2–P5 are §4's P3 (MP2 gradient), P4 (double hybrids), P8/P9
(GW, RPA) and P10 (ADC). The probe's X3 is §4's X6.

### 3.2 Silent wrong answers

These run on the GPU without an error and return the wrong number.  Each was
checked against finite differences of a gradient that is itself correct, with
a control row that passes. The probe's step is 1e-4 bohr at `conv_tol` 1e-12.

| | system | analytic GPU Hessian against FD | control |
|---|---|---|---|
| **ROHF/ROKS Hessian** | H₂O⁺ doublet, STO-3G, the O-z rows; FD of **PySCF CPU** ROHF gradients | **max error 0.509 Eh/bohr²** | GPU UHF Hessian on the same doublet: 4.2e-7 |
| **QM/MM Hessian** | water/6-31G/PBE with ±0.8 e point charges about 3 bohr away, the O-x rows; FD of the GPU QM/MM gradient | **max error 0.0646 Eh/bohr²** | the same with the charges scaled by 1e-3: 1.7e-4 |

- **ROHF/ROKS: cause.** `class ROHF(hf.RHF)` (G `scf/rohf.py:73`) inherits
  the `Hessian` that G `hessian/rhf.py:937` attaches to `scf.hf.RHF`, so the
  RHF formula is applied to an ROHF wavefunction. `nuc_grad_method` is set to
  `NotImplemented` (G `scf/rohf.py:103`), but `Gradients`, `Hessian` and
  `TDA` are not. PySCF's own CPU `ROHF.Hessian()` correctly raises.
- **ROHF/ROKS: DF.** The DF variants fail loudly, so only the direct path is
  silent (survey probe).
- **QM/MM: cause.** Nothing in G `hessian/`, `grad/td*`, `tdscf/` or
  `solvent/` references `mm_mol` (survey grep). The Hessian therefore omits
  the MM charges' second-derivative terms.
- **QM/MM: no CPU oracle.** PySCF has no QM/MM Hessian either.
- **QM/MM: the TDA gradient is fine.** It agrees with FD: −0.2434100 against
  −0.2434099 (survey probe).

Both are guarded in Z1 and implemented in S3 / V2.

### 3.3 Other defects found on the way (not targets)

Each is small.  They belong in `docs/UPSTREAM_BUGS.md` and, where they are
upstream's, in an upstream report.

| # | defect | evidence |
|---|---|---|
| D1 | vSAP guess cannot run. RKS defines no `get_vsap`, and UKS binds it under the misspelled name `get_vasp` | G `dft/uks.py:107`; probe S8 |
| D2 | `ROHF.newton().run()` raises a CuPy implicit-conversion TypeError | G `scf/rohf.py:46` (survey probe) |
| D3 | `CCSDBase.to_cpu()` is broken. It calls `_scf.to_cpu()` on a CPU object, and would import the nonexistent `pyscf.cc.ccsd_incore` | G `cc/ccsd_incore.py:597-599` |
| D4 | GPU CCSD on a UHF reference dies with a bare `IndexError` instead of "restricted only" | P `mp/mp2.py:737` (survey probe) |
| D5 | GPU CCSD on a **DF** reference runs **conventional** CCSD on DF orbitals, with a logged warning; the result is 5.9e-7 Eh from conventional CPU CCSD (not a defect on reflection: §9 status) | G `cc/ccsd_incore.py:612-613` (survey probe) |
| D6 | `gmf.MP2` exists only after `import gpu4pyscf.mp`, and only on RHF | G `mp/mp2.py:375` |
| D7 | DF-MP2 with `frozen` and `with_t2=True` asserts. t2 is allocated with the unfrozen `nocc`/`nmo` | G `mp/dfmp2.py:66-69`, `dfmp2_addons.py:1154` (survey probe) |
| D8 | `mcscf.CASSCF(GPU UHF)` **silently** builds an RHF-type CASSCF; `mcscf.UCASSCF(GPU UHF)` dies on `to_uhf = NotImplemented` | P `mcscf/__init__.py:188,256`; G `scf/hf.py:869` (survey probe) |
| D9 | GPU PBC `GHF`/`KGHF` are `class GHF: pass` | G `pbc/scf/ghf.py:23-24`, `kghf.py:23-24` |
| D10 | latent argument-order bug: the PBC response's singlet branch passes `singlet` into `nr_rks_fxc`'s `fxc` slot and `fxc` into `kpts` | G `pbc/dft/rks.py:323-324` (also `krks.py:253-254`) against the signature at G `pbc/dft/numint.py:505` |
| D11 | `hf_symm` is an alias that silently drops point-group symmetry; `RKS(symmetric mol).to_gpu()` raises `ModuleNotFoundError gpu4pyscf.dft.rks_symm` | G `scf/hf_symm.py` (survey probe) |
| D12 | setting `_numint.libxc = xcfun` is silently ignored; the GPU always resolves libxc IDs | G `dft/numint.py:1903-1914` (survey probe) |
| D13 | `[X]` this repository's `electrolites/fastdfmp2.py:24` docstring says `with_t2` is "on by default"; GPU4PySCF's default is `False` | G `mp/dfmp2_addons.py:57` |
| D16 | the device libxc functionals ignore the omega of a composed range-separated xc string (`'0.47*ITYH + 0.53*HF + 0.47*LR_HF(0.3), 0.73*LYP'`): the short-range DFT exchange keeps libxc's default omega while K uses the requested one, a **silently** wrong SCF (0.24 Eh for water). Fixed in `electrolites.xc_omega` (applied by `fixes` and by `DoubleHybrid`) | G `dft/numint.py:1903` (`_init_xcfuns` passes no external parameters); M2 correlation item 4 |

### 3.4 Corrections to KT

| KT | claim | correction |
|---|---|---|
| §12.4, §5.1 runnability walls | "1.8.1's GPU FCI solver cannot run inside a CASCI at all" | `[X]` **Too strong.** It runs and is exact (ΔE 2.8e-14) while the CAS has ≤ 400 determinants: P `fci/direct_spin1.py:682` then diagonalises the P-space directly and never calls `contract_2e`. Above 400, or with `davidson_only=True`, the Davidson hands it a 1-D vector and it fails (G `fci/direct_spin1.py:153`). **Every CASSCF** fails regardless: P `mcscf/mc1step.py:1121` calls `contract_2e` without `link_index`, which G makes a required argument (`:150`, `:192`). The kernel itself is right: a 2-D call agrees with PySCF to 1.8e-15 (closed shell) and 4.4e-16 (nα ≠ nβ) (survey probe) |
| §3.3 last-but-one row | COSX "greenfield", filed under "Measured and rejected here — do not re-propose" | `[X]` It was never measured, so it is not a rejection. It is S1 here |
| §4 J, last line | "k-point VV10 … absent" | `[X]` Also broken at **Γ**. The Γ path warns and then calls `nr_nlc_vxc = NotImplemented` (G `pbc/dft/rks.py:85-98`, `pbc/dft/numint.py:841`); the k-point path raises (G `pbc/dft/krks.py:63-64`). PySCF's own PBC VV10 is the molecular double integral over one cell, with no lattice sum, so there is no periodic oracle in PySCF either (X6) |

---

## 4. The catalogue

Columns:

- **PySCF 2.13**: where the cost is.
- **GPU today**: the §0 status, with its evidence.
- **Carries it**: what already exists on the GPU, in GPU4PySCF or in
  Electrolites.
- **To build**: the new work.

Oracles are in §6.

### S. SCF- and DFT-level

| ID | Feature | PySCF 2.13 | GPU today | Carries it | To build | Diff. | Contam. | Demand |
|---|---|---|---|---|---|---|---|---|
| **S1** | **COSX (seminumerical exchange) energy, then gradient** | `sgx_fit` (P `sgx/sgx.py:36-110`). The default `pjs=False` makes both J and K seminumerical; `pjs=True` gives DF-J plus P-junction-screened K (`:96-101`). Level-2 LKO grids (`:389-390`). Hot loop `get_k_only` (P `sgx/sgx_jk.py:1043-1133`), per grid block: AOs; F = (w·ao)(proj·D); **G[ν,g] = Σ_λ (νλ\|g) F[λ,g]** in C (`SGXnr_direct_k_drv`, `:1342-1416`); then K = aoᵀG. Incremental ΔD builds, rebuilt every 5 cycles (`sgx.py:129,183-230`). **2 918 grid points per atom** at level 2, against 12 370 for the level-3 DFT grid (penicillin V/def2-SVP, PySCF CPU grid build, measured here `[V]`). Gradient: P `sgx/grad/rhf.py:288-494` (`int1e_grids_ip`, LKO weight and overlap-fit derivatives) | **absent** (§3.1) | GPU `eval_ao`; DF-J (`fastdfj`, 5–6x GPU4PySCF's); `fast1e`'s int3c1e Rys/Boys code, far-field branch and launch tuning (`electrolites/fast1e.py:415-500`, `_plain_chunk`); grouped GEMMs. **Neither** existing contraction of `int1e_grids` (charge-contracted, density-contracted: G `gto/int3c1e.py:307,393`) is the one K needs, and the plain one stages (ngrids, nao, nao) through pinned host memory (`:211-305`) | a **K-contracted int3c1e** kernel, G[ν,g] = Σ_λ(νλ\|g)F[λ,g]: shell-pair × grid-tile blocks, F in shared memory, pair and \|F\| screening, no atomics. LKO grids: the GPU partition kernel knows only Becke and Stratmann (G `dft/gen_grid.py:194-201`), so build them on the host once or add the scheme. ΔD builds. Short-range ω for RSH (the GPU int3c1e asserts ω ≥ 0, G `gto/int3c1e.py:213`). Gradient: the ip variant and the `s1` form | mod (unscreened energy); hard (screened, gradient) | moderate (GauXC's sn-K is public, BSD) | high (RIJCOSX is ORCA's hybrid default) |
| **S2** | **SCF stability analysis** (KT:C13) | P `scf/stability.py`: RHF/UHF/ROHF internal (`:283,432,468`); RHF→UHF and real→complex external (`:325-430`); UHF→GHF (`:503-640`); GHF (`:176`); DHF (`:231`). A Davidson over the orbital Hessian, about one TDA iteration per step | **stub** (§2 row `scf`); PySCF's driver on `gmf` raises (§3.1); **host** works | `gen_g_hop_rhf/rohf/uhf` (G `scf/soscf.py:34,70,106`); `gen_response` with `singlet` None/True/False and `hermi` 0/1/2 (G `scf/_response_functions.py`); the Davidson `eigh` (G `tdscf/_lr_eig.py:44`); every response kernel Electrolites already speeds up (`fastjk`, `fastk` at `hermi=2`, `fastxcfxc`, `fastrshresp`) | glue (≈150 lines `[?]`). GHF/GKS also need `gen_g_hop_ghf` (the GPU Newton raises for GHF, G `scf/soscf.py:714`) and S6's GKS `fxc` | easy | low | **high**: every UKS solution in the TMC set should be checked `[?]` |
| **S3** | **ROHF/ROKS gradient; Hessian** (KT:B19) | Gradient = the UHF gradient with a focka/fockb energy-weighted density (P `grad/rohf.py:28-56`, `roks.py`, `df/grad/rohf.py`). **PySCF has no ROHF/ROKS Hessian** (P `hessian/` holds rhf, rks, uhf, uks) | gradient **stub** (asserts); TDA raises; Hessian **WRONG** (§3.2) | G `grad/uhf.py:35-71` `grad_elec` (needs the stacked tag that G `dft/roks.py:31-37` already builds for `get_veff`), `grad/uks.py`, the DF versions; Electrolites' UHF/UKS gradient modules (reach them: `coverage_probe`) | gradient glue; Hessian greenfield (ROHF CPHF) | easy (gradient); greenfield (Hessian) | low | moderate |
| **S4** | four-component DHF/DKS (+DF, TD-DHF/DKS, DHF gradient) | P `scf/dhf.py`: LLLL/SSLL/SSSS spinor ERIs (`:913,939,968`; SSSS on by default `:483`), Gaunt/Breit (`:623-640`); DF `df/r_incore.py:61-62`; DKS `dft/r_numint.py`; gradient `grad/dhf.py:231-270`. ERI-bound on a complex 2-spinor basis; SSSS carries l+1 on all four centres | **absent** | the real-basis σ·p identity reduces SSLL to the `ipvip1` class: G has 3c2e `ipvip1` (`df/int3c2e.py:1190,1311`), so a DF Dirac–Coulomb is existing kernels + complex GEMM + `sph2spinor` `[?]` | direct SSSS needs new fourth-derivative J/K classes | greenfield / hard | low | low (X2C covers most uses), but the **cleanest greenfield benchmark** in S |
| **S5** | sfX2C1e gradient and Hessian | P `x2c/sfx2c1e_grad.py`: per atom, 3 × several (2n_unc)³ GEMMs/solves plus `_get_r1` (`:50-89,149-215`), i.e. O(natm·n_unc³); ip 1e integrals on the uncontracted basis (`:109-126`). Hessian `sfx2c1e_hess.py:115-176`, O(natm²·n_unc³) `[?]` | gradient **stub**; the Hessian object builds and its `kernel` raises | strided-batched GEMM / cuSOLVER; a GPU `pvp`-type kernel exists in PBC X2C (G `pbc/x2c/x2c1e.py:316-318`, KT:K3) | per-atom linear algebra batched over atoms × 3; GPU `ippnucp`/`ipprinvp`-type integrals | mod | low | moderate (all-electron heavy-element geometries; the Pt complex of KT §12.4) |
| **S6** | GHF/GKS TDDFT (and X2C-GHF spin–orbit TDDFT) | P `tdscf/ghf.py:53-97`, `gks.py:169-176` (mcol/ncol `fxc`). PySCF has no GHF/GKS gradients either | **absent**; no `_gen_ghf_response` in G; `numint2c.nr_fxc` raises (G `dft/numint2c.py:545-547`) | complex spin-blocked J/K (G `scf/ghf.py:36-123`); `_lr_eig`; `mcfun_gpu.eval_xc_eff` to deriv 2; `fastmcfun`'s antipodal-pair halving of the 770 samples (KT §13.15) | GHF response (glue); a GKS `fxc` contraction (grid kernel, complex four-component ρ₁) | easy–mod (GHF); mod–hard (GKS) | low | low–moderate |
| **S7** | orbital localization | Boys (P `lo/boys.py`). Pipek–Mezey **recomputes `orth_ao('meta_lowdin')` on every `atomic_pops` call** (P `lo/pipek.py:76`) and holds `projR` (natm × nmo², `:67-80`). IBO is a **pure-Python triple loop** (i, j<i, atom) per sweep (P `lo/ibo.py:148-200`). Edmiston–Ruedenberg feeds nmo rank-1 densities into a direct `get_jk` each iteration (P `lo/edmiston.py:31-37`) | **absent**; CuPy input raises | cuBLAS; DF cderi (ER as Σ_P B_pq B_ii); meta-Löwdin is already measured small (1.0–3.7 s at ≤ 284 atoms, KT §12.4) | device CIAH; parallel round-robin Jacobi sweeps for IBO/PM; DF-ER | easy–mod | low–moderate | moderate (local correlation, embedding, bonding analysis) |
| **S8** | initial guesses and SCF addons | SAP guess (P `scf/hf.py:738-760,801-845`: int3c2e against SAP charges); vSAP (grid); `mom_occ`; `remove_linear_dep_` | SAP **absent**; vSAP broken (D1); `mom_occ` and `remove_linear_dep_` fail on CuPy (survey probe) | `contract_int3c2e_auxvec` (as G `x2c/sfx2c1e.py:174` uses it); the grid code | one call each; the D1 fix | easy | low | moderate. The two TMCs that do not converge in 50 cycles (KT §5.1 runnability walls) are the cases a better guess is for `[?]` |

### M. Multireference

Nothing in GPU4PySCF beyond `fci/direct_spin1.py`, and nothing in Electrolites
(its only FCI code is `benchmarks/path_anatomy.py`'s `feature_fci`).

| ID | Feature | PySCF 2.13 | GPU today | Carries it | To build | Diff. | Contam. | Demand |
|---|---|---|---|---|---|---|---|---|
| **M1** | **a device FCI solver** (`direct_spin1` complete: σ, Davidson, RDMs, multi-root) | P `fci/direct_spin1.py:87-148` → C `FCIcontract_2e_spin1`; Davidson; RDMs via C `FCIrdm12_drv` (P `fci/rdm.py:123-160`). σ ≈ 2·npair²·Nα·Nβ flop: ≈ 6e12 at CAS(16,16) (arithmetic) | **partial**: σ only, and correct. It is **34–39x** the CPU σ at CAS(16,16) (KT §12.4). Every call rebuilds and uploads the address tables (G `:131-148,158`), uploads `eri` and `ci0` (`:151,156`) and returns `out.get()` (`:187`). `uint16` addresses cap Nα, Nβ ≤ 65 535 (`:134,144`), so CAS(18,18) is the largest closed shell. It fails on 1-D vectors and without `link_index` (§3.4) | the σ kernel; `_lr_eig.eigh` | a PySCF-compatible signature; device-cached link tables; device Davidson and `make_hdiag`; multi-root σ (nroots × 32 GEMM columns per tile); RDM1/RDM12/`trans_rdm12` as GEMMs; 32-bit addresses. At CAS(18,18) one vector is 18.9 GB, so a 12-vector subspace needs host staging or a two-vector Olsen solver. Hand back NumPy at the end: P `mcscf/mc1step.py:445` replaces a non-NumPy CI vector by a bool | mod | moderate–high (G's CUDA is public; GANSU has FCI) | high (CAS(14–18) double-shell 3d spaces) |
| **M2** | CASCI/CASSCF driver and the **direct** active-space integrals | CASCI: `get_h2eff` → `ao2mo.full` (P `mcscf/casci.py:1107-1125`). CASSCF `_ERIS` (ppaa, papa, vhf_c) rebuilt **every macro-iteration** (P `mcscf/mc1step.py:353,435`) by `mc_ao2mo`. That goes outcore whenever `_scf._eri` is absent (P `mcscf/mc_ao2mo.py:274-291`), with Python shell-pair loops and HDF5 round trips (`:194-250`). 2·nmo²·ncas² of storage: 4.1 GB at nmo 1000, ncas 16 | **absent** (§3.1; D8) | Two routes, both verified against P (survey probes): (a) (pq\|uv) = Cᵀ J[C_u C_vᵀ] C over ncas² densities with GPU `get_jk(hermi=0)` matches ppaa to 4.6e-10, and papa via K to 4.8e-10; (b) `fastmp2.get_int4c2e_ovov(mol, C_act, C_all)` returns papa to 6.2e-10. GPU and libcint integrals differ at ~5e-10, so the cross-code CASCI tolerance is 1e-9 | a `CASSCF` subclass that keeps P's macro/micro control flow and overrides `ao2mo`, `gen_g_hop`, `update_jk_in_ah`, `update_casdm`, `get_jk`; a four-coefficient `fastmp2` (C1C2\|C3C4) for ppaa (Z2); h1eff from the GPU `get_veff` | mod | moderate (TeraChem's AO-direct CASSCF is closed) | high |
| **M3** | **DF-CASSCF integrals** | P `mcscf/df.py:302-396`: the full (L\|pq) transform every macro-iteration, **written to HDF5 as naux·nmo² doubles** (`fxpp`, `:349`) and read back (`:383-386`), which is 32 GB at nmo 1000, naux 4000; papa GEMM 2·naux·(nmo·ncas)² | **absent**: G `df/df.py:272` `ao2mo = NotImplemented`; a GPU DF object is not routed to DFCASSCF (P `mcscf/__init__.py:190`) | `get_j3c_ovl_gpu_bdiv` (G `mp/dfmp2_addons.py:871`) and `decompose_j3c_gpu` (`:501`) build B[u,p,L] for any coefficient pair, in fp64 (DF-MP2's default is fp32); DF `get_jk` and `fastdf` for vhf_c | papa = BBᵀ; ppaa blocked over p; no nmo²·naux tensor | easy–mod | low–moderate | **high**: the production route for 50–150-atom TMCs |
| **M4** | the CASSCF orbital step on the device | `gen_g_hop` has Python per-orbital loops (P `mcscf/mc1step.py:63-75,104-108`). **Each AH iteration does one two-density J/K** (`:194,1021`; ≤ 30 per micro-step), and `gorb_update` does another (`:97`) | **absent** | `_davidson_cc` (G `scf/soscf.py:308`); `fastjk` (n_dm densities, one integral pass); DF `get_jk` | the per-orbital loops as batched GEMMs | mod | moderate | (with M2/M3) |
| **M5** | state averaging | P `mcscf/addons.py:896-1030`; RDMs root by root (`:982-990`) | **absent** | M1 | σ and RDMs batched over roots | easy (after M1) | moderate | high (ligand-field and spin manifolds, 5–20 roots) |
| **M6** | **(SA-)CASSCF gradients and NACs** | Direct: per atom, **every** `int2e_ip1` integral, unscreened, contracted with the AO active 2-RDM (P `grad/casscf.py:125-131`); `grad/casci.py` adds an RHF Z-vector; SA-CASSCF via a Lagrangian CG (P `grad/lagrange.py:130`); NACs P `nac/sacasscf.py:140`. DF: P `df/grad/casscf.py` with `solve_df_rdm2` (P `df/grad/casdm2_util.py:84`), `int3c2e_ip1` (`:449`), `int2c2e_ip1` (`:290`). All on the host | **absent** | **DF, nearly a drop-in**: G `df/grad/rhf.py`'s `_jk_energy_per_atom` builds Γ^P_μν from a factorised density and calls the general `sum_ejk_int3c2e_ip1` (`:158`) and `int2c2e_ip1_per_atom`. Putting d_{P,uv} and C_act in gives the active 2-RDM term, and `fastdfgrad` already speeds that function up. `fastcphf` serves the Z-vector. **Direct**: `fasttdejk`'s density-pair ip1 family covers the core/active terms | a hook and transition-RDM variants (DF). Direct: the 2-RDM term as ncas(ncas+1)/2 J-gradient pairs, or a native Γ-contracted ip1 kernel | mod (DF); hard (direct) | low–moderate (TeraChem's is closed) | high (geometry optimisation, conical intersections; pairs with `fastnacms`) |
| **M7** | **SC-NEVPT2** | Two regimes. **Large CAS**: dm123 plus two 4-RDM × ERI contractions in C (`_contract4pdm`, `NEVPTkern_*`, P `mrpt/nevpt2.py:796-798`), O(N_det·ncas⁶) `[?]`, then ~60 host `einsum`s up to ncas⁸. **Large molecule**: Sijrs needs **cvcv** (core × virtual)² from `ao2mo.outcore.general` (`:385`), MP2-like N⁵ with o²v² memory; DF variant P `mrpt/dfnevpt2.py` (cvcv via HDF5) | **absent** | cvcv: `fastmp2` (occupied → core, virtual → virtual) or `fastdfmp2`-style DF. M1's RDM kernels | the **4-RDM contraction kernel** (string gather + GEMM): greenfield | hard | **low** | high (dynamic correlation on CASSCF for TMC spin states) |
| **M8** | MC-PDFT family (MC-PDFT, L-PDFT, MS/CMS/XMS-PDFT, gradients) | P `mcpdft/`: E_ot over the CPU `block_loop` (`otfnal.py:200`); on-top density as an ngrid·ncas⁴ GEMM (`otpd.py:115-121`); translated functionals through CPU libxc; veff builds a **grid papa** (`pdft_eff.py:123`); gradients use CPU `eval_ao` (P `grad/mcpdft.py:292`) | **absent** | GPU numint `eval_ao`/`eval_rho`, GPU libxc, cuBLAS | the on-top contraction and translated-functional glue; veff; gradients | easy (energy); mod (veff, gradients) | **low** | moderate–high (TMC spin states `[?]`) |
| **M9** | the rest | UCASSCF: `half_e1` with `nocc`, MP2-like (P `mcscf/umc_ao2mo.py:78,112`); `direct_uhf`; selected CI (irregular sparse string lists); AVAS/DMET-CAS/APC (host linear algebra; fail only on CuPy input) | **absent** | M1–M3; `fastmp2` per spin | as the lines say; AVAS & co. need only a `.get()` shim | mod / greenfield / easy | low | low |

**M2 and M3, when built**, cut the cost that dominates per macro-iteration
today on the host. M1 cuts the CI step. M6–M8 then sit on top of them. A
minimal GPU CASSCF in build order is §9 Phase 2.

### P. Single-reference correlated and Green's-function methods

| ID | Feature | PySCF 2.13 | GPU today | Carries it | To build | Diff. | Contam. | Demand |
|---|---|---|---|---|---|---|---|---|
| **P1** | **RCCSD(T)** | P `cc/ccsd_t.py:34-131`. `_sort_eri` builds `vvop` = v²·o·(o+v) doubles (`:135-175`), in HDF5 unless incore. Loops over a ≥ b virtual blocks, each into the C kernel `CCsd_t_contract` (`:74`, source not shipped). Cost ≈ 2·o³v⁴ flop `[?]`, about 2o CCSD-ladder iterations. At alanine dipeptide/def2-SVP (o = 39, v = 161) that is ≈ 8×10¹³ flop, about 5x the 14 iterations `fastccsd` now finishes in 10.1 s (KT §13.27) — so once CCSD is on the device, (T) is the step `[?, arithmetic]` | **stub** (`ccsd_t = NotImplemented`). `pyscf.cc.ccsd_t.kernel` on GPU ERIs fails (G has no `ovvv`; its ovvv/vvvv are AO-direct). **host** works (7e-15 against CPU on water, survey probe) | `fastccsd`'s device t1/t2 and ovoo/oovv/ovvo, and its cache of **all AO integral blocks — dropped at the end of the solve** (`electrolites/fastccsd.py:658`); `fastmp2`'s half transform (two virtual quarters give (ia\|bc) per occupied batch); cuTENSOR | **ijk-driven** triples: W_abc from v × v × v² DGEMMs on the fp64 tensor cores (PySCF's abc layout gives thin (o², v)·(v, o) GEMMs); one reduction kernel for the six-permutation energy; keep the AO cache into (T); frozen core; ovvv streamed by k-batch when o·v³ does not fit | mod | **high** (ByteQC, Apache-2.0, ships multi-GPU CCSD(T); NWChem; ExaChem/TAMM) | **high** |
| **P2** | riders on P1 and `fastccsd`: QCISD(T), CCD, BCCD; **DF-CCSD** | QCISD(T) is a copy of the (T) driver with its own kernel (P `cc/qcisd_t.py:35-126`); CCD zeroes t1 (P `cc/ccd.py:28-33`). DF-CCSD (P `cc/dfccsd.py`) assembles vvvv from vvL·vvLᵀ every iteration (`:101-110`) | **absent**; DF runs conventional, with a warning (D5) | P1; `fastccsd`; `fastdf*` cderi | DF-CCSD: no `GINTfill`, so none of `fastccsd`'s f-shell 37 GB local-memory wall (KT §13.27), plus a DF ovvv for (T) | easy–mod (riders); mod (DF) | moderate | moderate |
| **P3** | **DF-MP2 relaxed density and gradient** (KT:I7, first half) | **PySCF has no DF-MP2 gradient at all**: every DF class raises (P `mp/dfmp2.py:177-178` and the U/native variants). The conventional `grad/mp2.py` builds an AO 2-PDM per shell block and recomputes `int2e_ip1` (`:86-100`); the Z-vector goes through `cphf.solve` | **stub** (G `mp/mp2.py:351-352`) | G `df/grad/rhf.py:158`: the general three-index density into `sum_ejk_int3c2e_ip1`; `int2c2e_ip1_per_atom`; `fastdfgrad`; `fastdfmp2`'s per-block amplitudes; CPHF and the response path. **No new integral kernel** `[?]` | Γ^P_ia and the relaxed density; the Lagrangian; the Z-vector | mod | moderate | **high** (RI-MP2 geometries). Once built it is **ahead** of PySCF |
| **P4** | **double-hybrid DFT** (KT:I7, second half) | **no support in PySCF**: `B2PLYP` → KeyError (P `dft/libxc.py:632`, CPU and GPU, §3.1). The manual recipe is DFT with scaled exchange plus scaled MP2. `grad/mp2.py` on an RKS reference is **not** a valid double-hybrid gradient (HF exchange and `get_veff` in its Z-vector) | **absent**; a manual B2PLYP on G (DF-RKS + DF-MP2) runs and lands 8.9e-7 Eh from the CPU recipe (survey probe) | P3; `fastdfmp2`'s os/ss components | energies: a parameter table and os/ss scaling (front end); gradients: P3 + `fxc` in the Z-vector + the XC gradient | easy (energy); mod (gradient) | moderate | high `[?]` |
| **P5** | MP2 RDMs and frozen natural orbitals; conventional UMP2/GMP2 | P `mp/mp2.py:151-173` (`make_rdm1`), `:217-272` (`make_fno`) | **absent**: G binds only `ao2mo`/`init_amps` (G `mp/mp2.py:365-371`); UMP2/GMP2 raise; D7 | `fastdfmp2` writes t = g/D per block, so P_ij and P_ab are two more GEMMs | as stated | easy | moderate | moderate (FNO-CCSD(T) with P1) |
| **P6** | EOM-CCSD (IP, EA, EE) and CCSD Λ | P `cc/eom_rccsd.py`: host Davidson; **EA stores the full Wvvvv** (v⁴, P `cc/rintermediates.py:180-188`); EE costs an o²v⁴ ladder per root per iteration. Λ costs about one CCSD solve (P `cc/ccsd_lambda.py`) | **stub** | `fastccsd`'s AO-direct ladder (which removes the v⁴ store); `_lr_eig` | IP first, then EE/EA; Λ | easy–mod (IP); mod–hard (EE/EA) | moderate (ExaChem/TAMM) | moderate |
| **P7** | UCCSD / UCCSD(T) / DF-UCCSD | P `cc/uccsd.py` (three amplitude spin blocks), `uccsd_t.py` (four C kernels) | **absent** upstream. Electrolites `dfuccsd` + `uccsd_t_gpu` (M2 correlation 7, `docs/M2_DFUCCSD.md`): device DF-UCCSD and UCCSD(T) energies, UHF and semicanonical ROHF, matching PySCF to 1e-12; since M2 correlation 8 (`docs/M2_DFUCCSD_GRAD.md`) the UCCSD Λ (PySCF to 4e-12) and the UHF DF-UCCSD analytic gradient (correlation part within 3.3e-10 of FD); since M2 correlation 9 (`docs/M2_DFUCCSD_T_GRAD.md`) the UHF DF-UCCSD(T) gradient (within 3.2e-10 of FD; PySCF's `grad.uccsd_t` is off by 2.6e-4); since M2 correlation 10 (`docs/M2_ROCCSD_GRAD.md`) the ROHF-CCSD and ROHF-CCSD(T) gradients (within 1.0e-9 of FD), which PySCF refuses; since M2 correlation 11 (`docs/M2_DFUEOM.md`) EOM-IP/EA/EE-CCSD and spin-flip EOM-CCSD on UHF and ROHF references (PySCF's `eom_uccsd` sigma vectors to ≤ 7.1e-12 relative) | P1's kernels | a whole device UCCSD first (≈ 3x the `fastccsd` work `[?]`) | hard | moderate | moderate (open-shell thermochemistry) |
| **P8** | dRPA / URPA | P `gw/rpa.py:43` (40 frequencies): per frequency an naux²·ov SYRK and a determinant; `get_ov_blk` re-reads ovL from HDF5 every frequency | **absent** | G's device `cderi_ovl` (`mp/dfmp2_drivers.py:80-82`) | nothing new: cuBLAS SYRK, a Cholesky log-determinant | easy | moderate–low | moderate |
| **P9** | G0W0 (AC, CD), UGW | P `gw/gw_ac.py`: the **full** Lpq[naux, nmo, nmo] on the host (`:913-916`), 100 frequencies; per frequency a Π SYRK, an naux³ inverse and a Qmn GEMM. CD adds complex per-pole terms | **absent** | as P8 | build only L_ia and L[:, orbs] (≈ 50 GB for the full Lpq at 1 200 AOs `[?]`); batch the frequencies | mod | moderate | moderate–high |
| **P10** | ADC(2), ADC(2)-X, ADC(3) | P `adc/radc_ee.py:913-919`: the vvvv ladder applied to every Davidson vector; DF `adc/dfadc.py:69-84` | **absent** | `fastccsd`'s device tensors and AO-direct ladder | RADC(2) first | mod; hard (ADC(3), UADC-EE) | low | moderate (photochemistry) |
| **P11** | electron–phonon coupling (molecular) | P `eph/rhf.py:35-50`: the Hessian's `make_h1`, `solve_mo1`, `hess_elec` | **absent** | GPU equivalents in MO conventions (G `hessian/rhf.py:54,422,640`); `fastjkip1` | glue, plus a density-side-only flag in `fastjkip1` (G's `_get_jk_ip1` sums both halves) | mod | low | low |

### O. Molecular properties

`pyscf-properties` modules: efg, esr, freq, gtensor, hfc, infrared,
magnetizability, nmr, nsr, polarizability, rotational_gtensor, ssc, zfs, plus
`pbc/prop/{efg, polarizability}`. Most have rhf/rks/uhf/uks variants, and nmr,
ssc and efg also have dhf. **None has a GPU counterpart.**

GPU4PySCF's own `properties/` coverage is restricted-only:

- NMR shielding: RHF/RKS, GIAO, no RSH, meta-GGA or NLC (G
  `properties/shielding.py:40,120-122`).
- Polarizability: static only.
- IR and Raman: RHF/RKS, although G `hessian/uks.py` exists.
- EDA: restricted only.

| ID | Feature | PySCF / pyscf-properties | GPU today | Carries it | To build | Diff. | Contam. | Demand |
|---|---|---|---|---|---|---|---|---|
| **O1** | **the GIAO two-electron term** (KT:C6) **and UKS NMR** | `int2e_ig1` via `_vhf.direct_mapdm` on the host (G `properties/shielding.py:139-150`). After `fastnmr` it is **5.9 / 38.7 / 1175.0 s of 8.6 / 44.3 / 1207.5 s** NMR runs at 22 / 42 / 113 atoms, i.e. 69–97 % (`docs/README_fastnmr.md`) `[V]` | **partial**: RKS on the GPU except this term; UKS raises (G `properties/shielding.py:34`) | the ip1 Rys machinery (the ig factor is an origin shift, KT:C6); `ucphf`; `hermi=2` response; `fastnmr` | a GPU (ig1) Rys J/K kernel; a spin-resolved `fastnmr` and the UKS driver | hard (kernel); easy–mod (UKS) | **low** | high |
| **O2** | **NMR spin–spin coupling** | `ssc`: DSO via `int3c1e_iprinv` per nucleus pair; PSO via `int1e_prinvxp` per nucleus and a singlet `hermi=2` CPHF; FC from AO values at the nuclei and a **triplet** CPHF (`gen_response(singlet=False)`); FC+SD via `int1e_sa01sp`. About 3·N_nuc + N_nuc (or 6·N_nuc) right-hand sides | **absent** | multi-RHS CPHF, which is exactly what `fastcphf`, multi-density `fastjk`/`fastk` and `fastxcfxc` (triplet `fxc`) win at; `int3c1e_ipip` with nuclei as grid points; `eval_ao` at the nuclei | rinv-type 1e kernels batched over nuclei (KT:C9's family) | mod | **low** | high (organic NMR prediction `[?]`) |
| **O3** | frequency-dependent polarizability, first hyperpolarizability; the UKS gates on IR, Raman and polarizability | `polarizability/rhf.py`: `hyper_polarizability`, `cphf_with_freq` (SciPy `newton_krylov`), `polarizability_with_freq` | **absent** (static RHF/RKS only, G `properties/polarizability.py:52-90`); IR/Raman assert restricted (G `properties/ir.py:40`, `raman.py:210`) | `ABBA_krylov_solver` with `'shifted_linear'` (G `tdscf/_krylov_tools.py:708`); RKS/UKS `gen_response`; G `hessian/uks.py` | drivers; β needs `kxc` (a third XC derivative, `fastxcfxc`-like) | easy–mod; mod (β) | low–moderate | moderate |
| **O4** | magnetizability | `int2e_gg1`, `int2e_g1g2` through `jk.get_jk(…, 's4', 9)`; CPHF from NMR | **absent** | O1's kernel family | second-order GIAO J/K | hard | low | low–moderate |
| **O5** | EPR and the rest: hyperfine, g-tensor, EFG/Mössbauer, ZFS, NSR, rotational g | Hyperfine: FC (AOs at the nucleus) and SD (`int1e_ipiprinv`) are cheap; PSO needs 3 RHS per nucleus. g-tensor: two-electron spin–orbit integrals (`int2e_p1vxp1`, …) through `direct_mapdm`. EFG: 1e per nucleus. ZFS: two-electron spin–spin dipolar | **absent** | `int3c1e_ipip`; UHF response | hyperfine FC+SD and EFG: drivers; g-tensor and ZFS: greenfield two-electron kernels | easy (HFC FC+SD, EFG); hard (g-tensor, ZFS) | low | moderate for open-shell TMCs `[?]` |

ECD rotatory strengths are Im(μ·m) of transition moments G already computes
(`tdscf/rhf.py:493-549`). That is trivial and not a kernel target.

### V. Solvation and embedding

| ID | Feature | PySCF 2.13 | GPU today | Carries it | To build | Diff. | Contam. | Demand |
|---|---|---|---|---|---|---|---|---|
| **V1** | ddCOSMO / ddPCM (SCF, gradient, TDDFT gradient) | P `solvent/ddcosmo.py`: per cycle `make_phi` (int3c2e on cavity points, `:406-460`), a per-atom `block_loop` (`:490-509`), and a dense (natm·nlm)² solve **every call** (`:531`) | **absent** | `int1e_grids` and `fastpcmbatch`; `eval_ao`; one cuSOLVER LU instead of a solve per call | small Ylm projection kernels | mod | low | **low**: GPU4PySCF's PCM family covers the same use |
| **V2** | **QM/MM Hessian** (MM-charge terms) | none in PySCF | **WRONG** (§3.2) | `int3c1e_ipip.py`; the PCM Hessian's charge-contracted `h1` path (`fastpcmbatch`) | the MM charges' `ipip`/`ip` second derivatives into `hess_elec` and `h1` | easy–mod | low | moderate (QM/MM frequencies) |
| **V3** | Gaussian-smeared MM charges | P `qmmm/itrf.py:158-195` (SCF), `:324-437` (gradient) | hcore already passes exponents (G `qmmm/itrf.py:150-153`), but `energy_nuc` asserts point charges (`:97`) and so does the gradient (`:221`) | `int1e_grids(charge_exponents=)`, `int1e_grids_ip*` | an erf nucleus–MM term | easy | low | moderate |
| **V4** | polarizable embedding (CPPE) | two `int3c2e_ip1` passes on the polarizable sites per cycle (P `solvent/pol_embed.py:386-405`); induced dipoles solved in CPPE on the CPU; no gradients | **absent** (`cppe` not installed) | `int1e_grids_ip1`, density- and dipole-contracted (G `gto/int3c1e_ip.py:468`); KT:F9's batching | a GPU induced-dipole solver | mod | low–moderate | low–moderate |
| **V5** | TDDFT-PCM gradient: three dense builds where one will do (extends KT:F11) | — (PySCF has none) | **ahead**, but `grad_solver` runs three times per gradient (via `pcmobj.grad`, G `solvent/pcm.py:717-724`, and G `solvent/tdscf/pcm.py:199,203`; NACs three more, `:279,288,289`). Each run rebuilds dense dF, dA and [3, n, n] dD, dS for IEF-PCM, SMD and SS(V)PE (G `solvent/grad/pcm.py:575-579,651-655`) | the upstream code | one build serving all three, since the term is bilinear | easy | low | moderate |

### X. Periodic

| ID | Feature | PySCF 2.13 | GPU today | Carries it | To build | Diff. | Contam. | Demand |
|---|---|---|---|---|---|---|---|---|
| **X1** | **Γ-point TDA/TDDFT** (RKS/UKS) | P `pbc/tdscf/rhf.py:206-230`: the molecular `gen_vind` with `exxdiv=None`, plus velocity-gauge oscillator strengths with the GTH non-local commutator (`:140-170`) | **absent** (§3.1). The molecular GPU TDA on a Γ object fails because the PBC `gen_response` takes one density (G `pbc/dft/rks.py:317`, `reshape(1,1,nao,nao)`) | `gen_response` (G `pbc/dft/rks.py:285`, written for SOSCF); `nr_rks_fxc` (G `pbc/dft/numint.py:505`); multigrid_v2 `fxc`; the GPU Davidson; FFTDF/GDF/RSJK K | a multi-density `vind`; the D10 fix; `exxdiv`; the velocity gauge | easy–mod | low–moderate | high (no GPU path anywhere in PySCF's ecosystem `[?]`) |
| **X2** | **k-point TDA/TDDFT** (kshift = 0; then kshift ≠ 0) | P `pbc/tdscf/krhf.py:237-287`: per trial vector, nk transition densities built with Python `einsum` k-loops, then the response. K dominates for hybrids, as KT:J3 | **absent**. The k-point `gen_response` exists at kshift = 0 only (G `pbc/scf/khf.py:781-790`). The GDF kshift J/K are stubs that raise (G `pbc/df/df_jk.py:126-127,260-262`) | `fastfftk` already takes nset > 1 (time reversal holds for transition densities, checked); `fastpbcdf` | k-blocked transition-density GEMMs; a batched-RHS FFTDF K; GDF kshift J/K | mod; mod–hard (kshift ≠ 0) | low | high |
| **X3** | PBC stability analysis | P `pbc/scf/stability.py:56-147` | **absent** (TypeError, G `pbc/scf/khf.py:654`) | X1 / X2; S2 | a driver | easy–mod (after X1) | low | moderate |
| **X4** | k-point MP2 | P `pbc/mp/kmp2.py:111-143`: a ki·kj·ka loop of `einsum('Lia,Ljb->iajb')`, O(nk³·o²v²·naux); `Lov` built on the host per k-pair (`:156-226`) | **absent** (§3.1) | GDF k-pair cderi on the device (`fastpbcdf`); the `fastdfmp2` pair-GEMM pattern | a k-blocked complex `Lov` transform; batched pair GEMMs reduced on the device | mod | moderate | moderate |
| **X5** | PBC G0W0 | P `pbc/gw/krgw_ac.py:162-181`: Π per k, per frequency, per k-shift | **absent** | GDF cderi, ZGEMM, batched inverses | as P9 with k | hard | moderate | moderate |
| **X6** | periodic VV10 / rVV10 | no lattice sum in PySCF (§3.4) | **broken** at Γ and k | `fastvv10ft`/`fastnlc` ideas; the FFT mesh | a Román-Pérez–Soler FFT kernel (truly periodic); the oracle is an external code (e.g. Quantum ESPRESSO rVV10) | mod–hard (greenfield) | low | moderate |
| **X7** | PBC ECP | P `pbc/gto/ecp.py:31-75`: a one-time lattice-summed ECP | raises `NotImplementedError('ECP in PBC SCF')` (G `pbc/scf/hf.py:252-253`) | G `gto/ecp.py` and the BvK supercell machinery | the lattice-summed ECP and its gradient | mod | low | moderate (one-time cost; it decides whether heavy elements run at all) |

Not targets now:

- GHF/KGHF (empty stubs, D9);
- spin–orbit X2C;
- k-point symmetry;
- ROKS/GKS;
- MDF;
- periodic CC, CI and ADC;
- `eph_fd`.

### T. Tools

| ID | Feature | PySCF 2.13 | GPU today | Carries it | To build | Diff. | Contam. | Demand |
|---|---|---|---|---|---|---|---|---|
| **T1** | cube files: density, orbitals, MEP (KT:E3); CuPy shims for FCIDUMP, WFN, `mo_mapping` | P `tools/cubegen.py:96-101`: `eval_gto` per 8 000-point block; MEP by CPU int3c2e per 600 points (`:198-205`) | **absent** (raises on CuPy, §3.1) | GPU `eval_ao`; `fast1e`'s density-contracted `int1e_grids` **is** the MEP | drivers | easy | low | moderate (every visualisation workflow) |

`hessian/thermo.py` works on the GPU Hessian, which is returned as NumPy, so
it is not a target `[V]` (survey probe).

### Z. Infrastructure and correctness

| ID | Item | Why | Diff. |
|---|---|---|---|
| **Z1** | **guards for the silent wrong answers**, then the §3.3 defects | §3.2: the ROHF/ROKS `Hessian`, `Gradients` and `TDA` must raise until S3 exists; the QM/MM Hessian must raise until V2 does. Ship the guards as an Electrolites module and report them upstream | easy |
| **Z2** | **a general device ao2mo**, (C1C2\|C3C4), direct and DF | Serves CASCI and CASSCF (M2), NEVPT2's cvcv (M7), CCSD(T)'s ovvv (P1), FCIDUMP (T1) and UCASSCF (M9). `fastmp2._half_into` already takes two coefficient pairs (`electrolites/fastmp2.py:91-114`); its last two GEMMs (`:221-224`) need a second pair. The DF version is `get_j3c_ovl_gpu_bdiv` in fp64 | mod |
| **Z3** | **delivery: modules that *add* a feature** | Electrolites so far *replaces*: `_TARGETS` in `electrolites/__init__.py` names the GPU4PySCF attribute each module overwrites and fails loudly if it moved. A feature module needs the inverse. It **asserts that the attribute is absent or `NotImplemented`** in GPU4PySCF (so an upstream implementation is noticed, not shadowed). It then (a) attaches methods to G's classes (`RHF.stability`, `RHF.CASSCF`, `RHF.COSX`, …), (b) registers a `gpu4pyscf.<path>` module where PySCF's `to_gpu()` will look for it (P `lib/misc.py:1545`), and (c) falls back to `to_cpu()` with a warning (§0 rule 4) | easy |
| **Z4** | one device eigensolver / Krylov layer | Stability (S2), FCI (M1), EOM (P6), ADC (P10), PBC TDDFT (X1/X2) and frequency-dependent response (O3) all need a device Davidson or a shifted linear solver. G has `_lr_eig.eigh`, `_krylov_tools.ABBA_krylov_solver` and `soscf._davidson_cc`; reuse rather than add a fourth | easy |
| **Z5** | a CPU-baseline harness | `benchmarks/cpu_baseline.py`: the same molecules, functionals and flags as `path_anatomy.py`, on PySCF 2.13 on a CPU node, recording the core count. Owed before any §5.1 timing (§0 rule 1) | easy |

---

## 5. Ranked

Two orderings, as KT §5, because they barely overlap; plus the glue items that
need no new kernel, and what not to do now.  **No entry has a measured share
yet**, so every rank is a judgment on four inputs. In order of weight they are:

1. **demand**, in this repository's workload and generally;
2. **GPU fit**: GEMM- or integral-bound arithmetic, rather than host-side
   irregular work;
3. **reuse**: how much of the GPU work already exists here;
4. **oracle cleanliness and cost.**

§8's measurements can reorder it, and §5.1 is re-ranked when they are taken,
as KT's was.

### 5.1 Kernel and method targets — where the optimisation work is

| Rank | Entry | Reaches | Why this rank |
|---|---|---|---|
| 1 **done** (P1, P5; P2 open) | **P1** RCCSD(T) (+ **P5** FNO, **P2** DF-CCSD) | every CCSD(T) single point | Once `fastccsd` has made CCSD 2.4–10.9x faster (KT §13.27), (T) — still CPU-only — is ≈ 2o ladder iterations of work, so it is **the** step of a CCSD(T) run `[?]`. Every input but ovvv is already on the device, and the AO blocks ovvv needs are computed and then thrown away (`fastccsd.py:658`). The work is DGEMM-bound on fp64 tensor cores. The oracle is exact and deterministic. Highest demand of any correlated method. Contamination is high (ByteQC), which is fine for throughput but poor for the benchmark track. **Measured (§11.2)**: CPU (T) is 76–91 % of today's fastest route. **Built (§12.2)**: GPU (T) 7.1–7.9x the CPU node, ≤ 6e-15 Eh from PySCF |
| 2 **done** (M1, M3, M5, M2; M4's J/K) | **M1 → M3 → M4 → M5** a GPU (DF-)CASSCF | CASCI, CASSCF, SA-CASSCF; then M6–M8 | The largest capability gap, on this repository's own workload (open-shell TMCs). Every piece but the FCI Davidson/RDMs exists and is verified: the σ kernel at 34–39x, DF B[u,p,L], ppaa/papa from J/K and from `fastmp2`. PySCF's DF-CASSCF writes naux·nmo² to disk every macro-iteration and does a J/K per AH step on the host. **Measured (§11.3)**: J/K + `_ERIS` 85–93 % at CAS ≤ (10,9), FCI 29 % at (14,13), no gain from more CPU cores **Built (§13)**: DF-CASSCF 20–38x a CPU node per macro-iteration on two open-shell TMCs, 8.8–15.6x on p-benzyne; energies ≤ 1e-9 from PySCF |
| 3 → §5.4 (gate failed, §14.3) | **S1** COSX energy (gradient after) | every hybrid SCF at TZ/QZ or with diffuse functions, opt-in | The one new **integral kernel** in this plan with throughput upside on the SCF itself, and the place KT left off: exact K is 66.8 % of a patched SCF and at the machine (KT §2.1). It is an approximation and an *alternative route*, so its baseline is `fastk`, and its rank is gated on §8 item 1's crossover. Rank 3 if it wins at def2-TZVP; drop to §5.4 if it does not win anywhere `fastk` runs. **Measured (§11.1)**: CPU COSX loses to GPU exact K by 20x at SVP but only 3.7x at TZVPD and 2.6x on open-shell TZVP; kept for TZVP+/diffuse, error 3e-4–1.2e-3 Eh **Gate (§14.3)**: an unscreened GPU sn-K on GPU4PySCF's int3c1e kernel costs 42x the exact K at penicillin V/TZVPD (131 s against 3.1 s per build) -- slower even than the CPU COSX. Not built |
| 4 **done** | **P3 + P4** DF-MP2 gradient; double hybrids | RI-MP2 and double-hybrid geometries | **Ahead of PySCF**, which has neither. No new integral kernel: G's general three-index derivative contraction, `fastdfgrad`, `fastdfmp2` and CPHF carry it. Double-hybrid energies are a front end on the same code **Built (§14)**: DF-MP2 gradient 1.2 s (alanine dipeptide/SVP) to 80 s (taxol/SVP) on one A100, 19-58x PySCF's DF-MP2 relaxed density alone; double hybrids (B2PLYP & co.) with analytic gradients |
| 5 **done** (O1, O2) | **O1** GIAO two-electron kernel (KT:C6) + UKS NMR; **O2** spin–spin coupling | every NMR run; open-shell NMR; J-couplings | O1 is the **measured** remainder of NMR after `fastnmr`: 69–97 % (`README_fastnmr.md`), the only entry here with a share already in hand. O2 is a many-RHS triplet + PSO CPHF, the batching this repository is best at. Both are low contamination **Built (§15.6–15.7)**: the GIAO J/K as blocks of ordinary GPU J/K on a shifted (l+1) basis — no new kernel; UKS NMR; SSC 16–67x pyscf-properties |
| 6 **done** (X1, X2) | **X1 → X2** PBC TDA/TDDFT | excited states of solids and surfaces | No GPU path exists. `gen_response`, `fxc`, the Davidson and `fastfftk`'s multi-density K are in place; batching K over nroots·nk² pays more here than in the SCF **Built (§15.5)**: Γ-point RKS/RHF TDA to 3e-7 eV, D10 fixed; C54 diamond in 64 s, PySCF's CPU TDA does not finish beyond C2. **Built (§16.2)**: k-point TDA at kshift 0, 31–134x PySCF at 2×2×2 |
| 7 **done** | **M6** DF-(SA-)CASSCF gradients and NACs | geometry optimisation, conical intersections | Nearly a hook on G's DF gradient machinery, which `fastdfgrad` already speeds up. After rank 2 **Built (§15.1)**: 7–9x per gradient on the TMCs; DF NACs, which PySCF lacks |
| 8 **done** | **M8** MC-PDFT, then **M7** NEVPT2 | dynamic correlation on CASSCF | MC-PDFT is about one XC evaluation once CASSCF is on the GPU. NEVPT2 is the cleanest high-value greenfield kernel (4-RDM contraction) and the cvcv half is `fastmp2`'s. After rank 2 **Built (§15.2–15.3)**: MC-PDFT 8–10x; NEVPT2 15–24x, CAS(14,14) in 209 s against 3201 s |
| 9 **done** | **P8 → P9** RPA, then G0W0 | correlation energies; quasiparticle energies | Pure cuBLAS/cuSOLVER on G's device `cderi_ovl`. The design rule is never to build the full Lpq **Built (§15.4)**: RPA 6–15x, G0W0 8–13x |
| 10 **done** (§17.5; Hessian open) | **S5** sfX2C1e gradient (Hessian after) | all-electron heavy-element geometries | Per-atom dense linear algebra, which maps to strided-batched GEMM; needs GPU `pnucp`-type ip integrals |
| 11 **done** (GHF; §17.6) | **S6** GHF/GKS TDDFT | spin–orbit and non-collinear excitations | A new complex four-component `fxc` grid kernel; GHF-TDHF is nearly glue |
| 12 **done** (§17.1) | **S7** IBO / PM / ER localisation | local correlation, embedding, analysis | Host-bound Python sweeps (IBO's triple loop, PM's uncached `orth_ao`), and ER via DF |
| 13 **done** (§17.4) | **X4** k-point MP2 | periodic correlation | GEMM-bound O(nk³); extends `fastdfmp2` and `fastpbcdf`; the `Lov` memory wall is the interesting part |
| 14 **done** (IP/EA, ADC(2); §17.2–17.3) | **P6** EOM-CCSD + Λ; **P10** ADC(2) | excited / ionised states at CC quality | On `fastccsd`'s ladder and the shared Davidson (Z4) |
| 15 **done** (§16.4, §16.7) | **O3** frequency-dependent α, β | NLO, dispersion | The Krylov solver exists; β needs `kxc` |

### 5.2 Glue — no new kernel, do alongside

Each of these reuses only what is already on the GPU, and each closes a door
that users hit today (§3).

| Order | Entry | What it closes |
|---|---|---|
| 1 | **Z1** guards + **D1–D13** | two silent wrong answers; a dozen crashes |
| 2 | **Z3** delivery, **Z5** CPU baseline harness | the mechanism and the measurement every §5.1 entry needs |
| 3 **done** | **S2** stability analysis | the check every open-shell TMC solution should get, currently CPU-only: **measured 53–126x the GPU SCF it follows (§11.4)**; first item of Phase 1. **Built (§12.1)**: 41–66x the CPU node |
| 4 **done** | **S3** ROHF/ROKS gradient (§12.3) | ROKS geometries (ΔSCF, radicals) |
| 5 **done** | **S8** SAP guess (§12.4), vSAP fix | a better guess for the TMCs that do not converge (`[?]` until tried) |
| 6 | **V3**, **V2** QM/MM Gaussian charges, QM/MM Hessian | the assertion; the wrong Hessian |
| 7 | **V5** one TDDFT-PCM gradient build | 3x on that term `[?]` |
| 8 | **T1** cube files on the GPU; CuPy shims (`lo`, `tools`, AVAS) | every visualisation and active-space selection workflow |
| 9 | **O3** UKS IR/Raman/polarizability drivers | open-shell IR and Raman |
| 10 | **X3** PBC stability (after X1) | — |

### 5.3 By benchmark cleanliness (low contamination)

For the LLM-GPU-QM track. Greenfield results are **never pooled into speedup
statistics** with replacement kernels (06's B10 rule):

| Entry | Why it is clean | Oracle |
|---|---|---|
| **M7** NEVPT2's 4-RDM × ERI contraction | no public GPU SC-NEVPT2 located `[?]` | P `mrpt.NEVPT` per-subspace energies |
| **O1** GIAO `(ig1)` two-electron J/K | no public GPU GIAO two-electron integrals `[?]`; and a measured 69–97 % share | P `int2e_ig1` element-wise; shieldings |
| **O2** spin–spin coupling | no public GPU J-coupling `[?]` | pyscf-properties `ssc` |
| **M3/M8** DF-CASSCF integrals; MC-PDFT on-top terms | no public GPU DF-CASSCF or MC-PDFT located `[?]` | P `mcscf.df._ERIS`; P `mcpdft` E_ot |
| **S4** DF Dirac–Coulomb | no public GPU 4c code located `[?]` | P DF-DHF |
| **S6** GKS multi-collinear `fxc` | recent and niche | P `tdscf.gks` |
| **X6** periodic rVV10 | greenfield; even PySCF has none | an external periodic code |
| **P3** DF-MP2 gradient | moderate (RI-MP2 gradient theory is public; the GPU codes are closed) | finite differences; P `dfmp2_native.make_rdm1(relaxed=True)` |
| **P1** CCSD(T) | **high** — throughput track only | P `ccsd_t.kernel` |
| **S1** COSX | moderate (GauXC) — and **the** probe for silently degrading chemistry (02 review rank 5) | P `sgx_jk` at a fixed grid, element-wise |

### 5.4 Not recommended now

| entry | reason |
|---|---|
| conventional CC / CISD / MP2 gradients | a non-separable four-centre derivative contraction (an AO 2-PDM of nao⁴/2 on disk in PySCF, P `grad/ccsd.py:80`); the DF route (P3) gets the same users. Built for CCSD and CCSD(T) as the DF route: `electrolites.dfccsd`, `electrolites.dfccsd_t` (`docs/M2_DFCCSD_GRAD.md`, `docs/M2_DFCCSD_T_GRAD.md`) |
| CCSDT, CCSDTQ, GCCSD(T), CISD, AGF2, `gw_exact` | small-molecule or niche; T3 alone is o³v³/6, ≈ 85 GB at o = 20, v = 200 `[?]` |
| UCASSCF, selected CI (M9) | low demand / irregular greenfield |
| ddCOSMO/ddPCM (V1) | the PCM family covers it |
| full 4c DHF direct SSSS (S4) | X2C covers the users; keep S4's DF form as a benchmark only |
| P11 EPH, PBC CC/CI/ADC/GW | niche, or too far from what exists |
| V5 one TDDFT-PCM gradient build | §16.6: built and measured -- 55.3 against 55.4 s at penicillin V/TZVP; the three `grad_solver` calls are 8 % of the gradient, whose time is the TDDFT XC-kernel contraction and the Z-vector. Dropped |
| S1 COSX / sn-K on the GPU | §14.3: the one GPU kernel for its integrals (GPU4PySCF's `GINTfill_int3c1e`) makes an unscreened sn-K build 33-240x the exact K it would replace, and 16x the CPU COSX build at penicillin V/TZVPD. Reopen only with a new grid-integral kernel ≥ 40x faster, with screening |

---

## 6. Correctness oracles

KT §6 / 06 §6 apply: element-wise against libcint/PySCF in fp64; finite
differences for derivatives; integrated quantities only for anything
approximate. Additions for the new classes:

| Target class | Oracle | Why it holds |
|---|---|---|
| any glue on existing GPU pieces (S2, S3 gradient, S8, P5, O3 drivers) | the PySCF CPU result on `mf.to_cpu()`, to 1e-10 (eigenvalues, energies) / 1e-8 (gradients) | same equations, both in fp64 |
| CCSD(T) and riders (P1, P2) | P `ccsd_t.kernel(mycc, eris, t1, t2)` **on the same t1/t2** to 1e-10 Eh | removes CCSD convergence from the comparison; (T) is non-iterative and deterministic |
| FCI / CASCI / CASSCF (M1–M5) | P `direct_spin1` energies to 1e-10 and RDMs to 1e-12 at fixed integrals; then CASSCF energies to **1e-9** (GPU and libcint integrals differ at ~5e-10) with `conv_tol` 1e-11; `g_orb` and `h_op(x)` on random x element-wise; test nα = nβ and nα ≠ nβ, with and without `davidson_only` | fixed integrals isolate the solver; the orbital step is checked before the macro loop |
| DF-CASSCF (M3, M6) | P `mcscf.df._ERIS` arrays with the same auxbasis to 1e-11; DF-CASSCF gradients to 1e-9; FD | identical DF approximation |
| NEVPT2, MC-PDFT (M7, M8) | per-subspace energies (Sr, Si, Sijrs, …) / E_ot on the same grid, to 1e-10 | each term has a CPU twin |
| COSX (S1) | P `sgx_jk.get_k_only` at a fixed density on **the same grid**, element-wise; its `debug=True` path (int3c2e on a fake molecule) for the exact-integral reference; then the error against exact K reported next to every timing | exact at a fixed grid; the approximation is the grid's, measured separately |
| DF-MP2 gradient, double hybrids (P3, P4) | FD of the DF-MP2 / double-hybrid energy; P `dfmp2_native.make_rdm1(relaxed=True)` to 1e-9; P's conventional MP2 gradient to ~1e-5 (DF error) | PySCF has no DF-MP2 gradient, so FD is the real oracle |
| GW / RPA (P8, P9) | P `GWAC` quasiparticle energies to 1e-8 on the same frequency grid; P `RPA` e_corr to 1e-9 | same quadrature |
| GIAO / SSC / properties (O1–O5) | pyscf-properties on `mf.to_cpu()` (installed in a separate environment, not `barw-dev`); integrals element-wise against libcint | every component has a CPU twin |
| QM/MM Hessian, ROHF Hessian (V2, S3) | FD of the (correct) gradient, as `feature_gap_probe.py` already does | no PySCF Hessian exists for either |
| PBC TDDFT, KMP2 (X1–X4) | P `pbc.tdscf` / `pbc.mp.KMP2` on `mf.to_cpu()`, per k, element-wise | |

---

## 7. Quarantine: unverified, to re-check

| # | Claim | Status |
|---|---|---|
| Q1 | every **Demand** cell | `[?]` by definition; §5's order rests on it, so §8's measurements and any user input outrank it |
| Q2 | P1: (T) ≈ 2o CCSD iterations; 5x `fastccsd`'s CCSD at alanine dipeptide | arithmetic from flop counts, not a measurement; §8 item 2 |
| Q3 | S1: COSX beats `fastk` at TZ/QZ and may lose at DZ | the deciding question for rank 3; §8 item 1 |
| Q4 | P3: "no new integral kernel" | read from G `df/grad/rhf.py:158`'s generality; not built |
| Q5 | M7: NEVPT2's 4-RDM contraction is O(N_det·ncas⁶) | the C source is not shipped; inferred |
| Q6 | S4: SSSS ≈ 10x LLLL; DF-DHF from existing `ipvip1` kernels | inferred |
| Q7 | P9: full Lpq ≈ 50 GB at 1 200 AOs | arithmetic |
| Q8 | pyscf-properties line references | read on GitHub, not run here |
| Q9 | contamination tiers | `[?]` exactly as 06 §0: no recall probe was run |
| Q10 | S8: a SAP guess helps the two non-converging TMCs | untried |
| Q11 | "≈150 lines" (S2), "≈ 3x the work" (P7) | estimates |
| Q12 | the "survey probe" rows | run by the survey passes in a scratch directory; the load-bearing ones (§3.1, §3.2, the CASCI correction) are in `benchmarks/feature_gap_probe.py` and were re-run for this document |

---

## 8. Measurements owed, in the order they would change §5

All of these fit an interactive allocation. Run the CPU side on a CPU node
(`salloc -C cpu --qos=interactive`, `OMP_NUM_THREADS=128`) and the GPU side on
one A100 with `patch_all()`. When `/pscratch` is down, use `-L cfs` and keep
files under `~/vibeqc/_el_jobs/`. Each measurement uses two sizes, and a TMC
where the method allows one.

1. **COSX crossover** (gates §5.1 rank 3). PySCF SGX (`pjs=True`, level 2) on
   the CPU node, against the patched GPU exact-K SCF. Systems: penicillin V
   and taxol at def2-SVP, def2-TZVP and def2-TZVPD, plus Ni dithiolene⁻ UKS.
   Record the SGX energy error against exact K. Also an upper bound for a GPU
   sn-K: the CPU SGX K-build's integral count against `fastk`'s quartet count.
2. **CCSD(T) split** on the CPU node: glycine/def2-TZVP and alanine
   dipeptide/def2-SVP, CCSD against (T) wall time; against `fastccsd`'s CCSD.
   This also times today's only hybrid route (GPU CCSD → host → CPU (T)).
3. **DF-CASSCF anatomy** on the CPU node: CAS(10,10) and CAS(14,14) on Ni
   dithiolene⁻ and the Cu macrocycle at def2-SVP, with 5-root SA. Per
   macro-iteration: `_ERIS`, the J/K in AH, FCI, and the rest.
4. **Stability on the host route**: UKS internal stability via `to_cpu()`, on
   Ni dithiolene⁻ and the Co sextet, against the GPU SCF time. This is the
   penalty S2 removes.
5. **NEVPT2 anatomy** on item 3's systems: the 4-RDM contractions against
   cvcv.
6. **The NMR remainder at UKS, and SSC** (pyscf-properties in a separate
   environment): glycine and alanine dipeptide.
7. **PBC TDA on the CPU**: diamond8 Γ and 2×2×2, FFTDF and GDF.
8. **RPA / G0W0 on the CPU**: alanine dipeptide/def2-SVP and penicillin V.
9. **The reference for a DF-MP2 gradient**: the conventional MP2 gradient on
   the CPU (the only PySCF reference) and the cost of an FD DF-MP2 gradient,
   at glycine and alanine dipeptide.
10. **Localisation on the CPU**: IBO, PM and Boys at taxol and PfPMT.

---

## 9. The next phase: work plan

Each item ships the way KT §13's did:

- an `electrolites/<module>.py`;
- `tests/test_<module>.py` against the §6 oracle on two systems;
- a `docs/README_<module>.md` with the measured table (two sizes, and a second
  class where the method allows one);
- a `coverage_probe` / `feature_gap_probe` row showing it is reached;
- the row in §5 marked **done**, with what is left.

The phases are ordered by dependency, not by calendar.

**Phase 0 — correctness and the means to measure** (before anything else)

- **Z1**: guard the ROHF/ROKS `Hessian`/`Gradients`/`TDA` and the QM/MM
  `Hessian` so they raise. Fix D1, D3, D4, D5 (raise instead of the silent
  conventional fallback), D7 and D13. Add §3.2/§3.3 to
  `docs/UPSTREAM_BUGS.md`.
  - *Accept*: `feature_gap_probe.py` shows no `WRONG` row.
- **Z3**: the feature-registry mechanism, with its "absent upstream"
  assertion. **Z5**: `benchmarks/cpu_baseline.py`.
- **§8 items 1–4.** These decide whether S1 stays at rank 3, give P1 its
  share, give M1–M5 their per-iteration anatomy, and give S2 its penalty.
- Add a closed-shell transition-metal complex to `benchmarks/molecules/` (§0
  rule 3).

*Status (2026-10-14)* — Phase 0 done. The taxol/def2-TZVPD GPU reference
did not converge in 150 cycles (§11.1):

| item | what was done | evidence |
|---|---|---|
| **Z1** guards | `electrolites/guards.py`, in `patch_all()`. The ROHF/ROKS `Hessian` and `TDA`/`TDHF`/`TDDFT` raise with the reason (PySCF has neither). The ROHF/ROKS `Gradients`, direct and DF, go to PySCF's gradient on the CPU with a warning (`cpu_fallback`), agreeing with it to 6e-8. The QM/MM `Hessian` raises; `undo_qmmm().Hessian()` still gives the vacuum one. | `tests/test_guards.py` (13 checks); `feature_gap_probe.py --patch all`: the two `WRONG` rows are now `raises` |
| defects | `electrolites/fixes.py`, in `patch_all()`. **D1** a device vSAP (PySCF's matrix to 2.8e-14 on the same grid; RKS/UKS/ROKS reach the minao energies to 1e-12). **D2** ROHF Newton (the guess is now a device array; 2.4e-12 from the plain SCF). **D3** `CCSD.to_cpu()` (its (T) matches PySCF to 5e-11). **D4** a clear error for open-shell CCSD. **D7** frozen-core DF-RMP2/UMP2 with `with_t2` (asserted before; now 5e-10 from PySCF's DF-MP2). **D13** the docstring. | `tests/test_fixes.py` (11 checks) |
| D5 | **left as is** `[X]` of §3.3's wording: the DF→conventional CCSD substitution is not silent. GPU4PySCF logs "DF-CCSD not available. Run the standard CCSD." at the default verbosity, and the calculation it runs is a well-defined one. Raising would break working inputs. DF-CCSD is P2 | — |
| **Z3** feature interface | `electrolites/features.py`: `register` / `enable` / `check_absent` (an added feature's slot must be missing, `None` or `NotImplemented` upstream, else `enable` refuses); `attach` (refuses to shadow); `register_gpu_module` (PySCF's `to_gpu()` then finds the GPU class); `cpu_fallback`; `not_available`. Exported as `electrolites.enable`, `enable_all`, `check_absent` | `tests/test_features.py` (9 checks, on a throw-away feature) |
| **Z5** CPU baseline | `docs/CPU_BASELINE.md` (the protocol) and `benchmarks/cpu_baseline.py` (features `scf`, `sgx`, `ccsd_t`, `casscf`, `nevpt2`, `stability`; stage times; the node, both BLAS libraries and thread counts recorded). Smoke-tested on two- and three-atom systems | — |
| closed-shell TMC | `benchmarks/molecules/tmc_ferrocene.xyz` (idealised D5h), added to `tmc_cases.txt`. RHF/def2-SVP converges (221 AOs, gap 0.46 Eh) | — |
| §8 items 1–4 | **run 2026-10-13/14**: results and what they change in §5 are **§11**. Scripts and environments are in `~/vibeqc/_el_jobs/phase0/` (`docs/CPU_BASELINE.md` §8) | §11 |

Found on the way: PySCF 2.13's wheel runs its C kernels on a **bundled
OpenBLAS 0.3.3**, not on NumPy's 0.3.30. `docs/CPU_BASELINE.md` §3 says how
that is labelled, and what is owed before a (T) or FCI ratio is quoted in a
summary.

**Phase 1 — the cheap capability items, and CCSD(T)**

- **S2** stability analysis (RHF/UHF/ROHF/RKS/UKS, internal and external).
- **S3** ROHF/ROKS gradient. **S8** SAP and vSAP. **P5** MP2 RDMs and FNO.
- **P1** RCCSD(T), keeping `fastccsd`'s AO cache into the triples.
  - *Accept*: (T) to 1e-10 against P on the same amplitudes, on glycine/TZVP,
    alanine dipeptide/SVP and the new closed-shell complex. Report the
    GPU-against-CPU-node ratio with the core count. Report the ratio against
    today's GPU-CCSD + CPU-(T) hybrid.
- Then **P2**'s DF-CCSD if item 2 shows the f-shell `GINTfill` wall still
  binds.

**Phase 2 — a GPU CASSCF, DF first**

1. **M1**: the device FCI solver (signature, link tables, Davidson, multi-root
   σ, GEMM RDMs, 32-bit addresses).
2. **M3**: the DF `_ERIS` (`get_j3c_ovl_gpu_bdiv` in fp64, papa = BBᵀ, ppaa
   blocked over p).
3. **M4**: the orbital step (vectorised `gen_g_hop`, J/K through `fastjk` or
   DF `get_jk`, `_davidson_cc`).
4. **M5**: state averaging.
5. **M2**: the direct route via Z2's four-coefficient `fastmp2`.

*Accept*: CASSCF energies to 1e-9 against PySCF with the same auxbasis, at
CAS(10,10) and CAS(14,14), on an organic diradical and on Ni dithiolene⁻ and
the Cu macrocycle; GPU against the CPU node per macro-iteration.

*Status (2026-10-14)* — Phase 2 done: §13. The `casscf` feature is PySCF's
CASSCF/CASCI with the FCI solver (σ, Davidson, RDMs), the `_ERIS` and every
J/K on the device, DF and exact. Left: M4's host loops (`gen_g_hop`,
`solve_approx_ci`), and CAS above 65 535 strings per spin.

**Phase 3 — the kernels with an open crossover question**

- **S1** COSX, *if* §8 item 1 shows a crossover inside the range users run.
  Start with the unscreened K-contracted kernel and element-wise agreement
  with PySCF at a fixed grid; then screening, ΔD builds, RSH, and the
  gradient.
- **P3 + P4**: the DF-MP2 relaxed density and gradient, double-hybrid energies
  and gradients.

*Status (2026-10-14)* — Phase 3 done: §14. P3 and P4 built (`dfmp2_grad`,
`dhdft`). S1's gate measured and failed, so S1 moves to §5.4.

**Phase 4 — on top of Phase 2, and the independent tracks**

- **M6** DF-(SA-)CASSCF gradients and NACs; **M8** MC-PDFT; **M7** NEVPT2.
- **O1** the GIAO two-electron kernel and UKS NMR; **O2** spin–spin coupling.
- **X1 → X2** PBC TDA/TDDFT (with D10 fixed first).
- **P8 → P9** RPA, then G0W0.

*Status (2026-10-15)* — Phase 4 done: §15. All of M6, M7, M8, O1, O2,
X1 (with D10), P8 and P9 built and tested against PySCF / pyscf-properties;
X2 (k-point TDDFT) is not started.

**Phase 5 — the host loops Phase 4 measured, k-points, and the glue**
(planned 2026-10-15, after §15)

- **M4 proper**: `gen_g_hop`'s per-orbital loops as batched device GEMMs,
  `solve_approx_ci` and the AH vectors on the device. §13.3 measured the
  host side as most of a CAS(14,14) macro-iteration, and §15.1 the SA
  gradient and NACs (PySCF's Lagrange CG over `gen_g_hop`) at 5–8x where
  the device-only single-state gradient is 7–9x.
  - *Accept*: CASSCF energies unchanged to 1e-10; per-macro time at
    p-benzyne (14,14) and Ni (14,13) against §13.3; SA gradient and NAC
    against §15.1.
- **X2 → X3**: k-point TDA at kshift = 0 (k-blocked transition densities,
  multi-density FFT K), then PBC stability on X1/X2.
- **Glue** (§5.2): V3 Gaussian MM charges, V2 the QM/MM Hessian's MM-charge
  terms, V5 one TDDFT-PCM gradient build, O3 the UKS IR/Raman/polarizability
  drivers and the frequency-dependent polarizability, T1 cube files / MEP.

*Status (2026-10-15)* — Phase 5 done: §16. M4, X2, X3, V2, V3, O3 (α(ω) both
spins, UKS IR, β, UKS Raman) and T1 built; V5 built, measured without
gain, dropped. An analytic dα/dR for Raman goes to §5.4.

**Phase 6** — §5.1 ranks 10–15 (S5, S6, S7, X4, P6, P10), re-ranked first
against what Phases 4–5 measured.

*Status (2026-10-16)* — Phase 6 done: §17. Re-ranked S7, P6, P10, X4, S5,
S6; built localisation (all four methods), EOM-IP/EA-CCSD, ADC(2)
EE/IP/EA, k-point MP2, sfX2C1e gradients and GHF TDA/TDHF. Three upstream
defects found and worked around (frozen-core CCSD, X2C SCF eigensolver,
batched GHF J/K). Singlet EOM-EE-CCSD and Λ followed (§17.8).
ADC(2)-x/(3), the X2C Hessian and GKS TDDFT remain.

§5.2's glue items run alongside every phase. They need no kernel work, and
each closes a crash or a host-only route that users hit today.

---

## 10. Reproducing the survey

The runnability table (§3.1, §3.2):

    module unload cudatoolkit; module load cudatoolkit/12.9
    conda activate barw-dev
    python benchmarks/feature_gap_probe.py                 # GPU4PySCF 1.8.1 as shipped
    python benchmarks/feature_gap_probe.py --patch all     # the same table
    python benchmarks/feature_gap_probe.py --only S3,V2    # just the wrong-answer rows

The SGX grid count (S1), on any node:

    python -c "from pyscf import gto, dft, sgx; \
      m = gto.M(atom='benchmarks/molecules/penicillinV.xyz', basis='def2-svp'); \
      s = sgx.SGX(m); s.build(level=2); g = dft.gen_grid.Grids(m); g.level = 3; g.build(); \
      print(s.grids.coords.shape[0] / m.natm, g.coords.shape[0] / m.natm)"

The coverage map (§2) is a diff of the two trees' file lists:

    P=$CONDA_PREFIX/lib/python3.13/site-packages/pyscf
    G=/pscratch/sd/w/weiliang/g4psrc/g4p-1.8.1/gpu4pyscf
    for d in $(ls $P); do echo "$d: $(ls $G/$d 2>/dev/null | wc -l) files in G"; done

Every other `file:line` is a reading of P (2.13.0) or G (1.8.1, `5b284c2`). The
line numbers will move with either release, and the claim beside each one
says what to look for.

---

## 11. Phase 0 measurements (2026-10-13/14): §8 items 1–4

Taken by `docs/CPU_BASELINE.md`'s protocol, with these settings:

- **CPU side**: `benchmarks/cpu_baseline.py` on a whole Perlmutter CPU node
  (2 × EPYC 7763), PySCF 2.13 wheel, at the thread count §11.0 chose.
- **GPU side**: `benchmarks/path_anatomy.py --patch all` on one
  A100-SXM4-80GB.
- **Common**: `conv_tol` 1e-9, level-3 grids, all-electron.
- **Records**: JSON in `~/vibeqc/_el_jobs/phase0/results/`, logs beside them,
  tables by `phase0/compile.py`.

Each table states its gate: the agreement between the GPU and CPU numbers.
No GPU feature was built, so the ratios below are of **today's** routes.
They say how large each §5.1 target is, not what any target will deliver.

### 11.0 Threads, and three ways the first launch went wrong

**Thread scaling** on a 128-core node (`item0_threads_cpu.sh`):

| case | 32 threads | 64 | 128 |
|---|---|---|---|
| CCSD(T), glycine/def2-SVP | 17.5 s | 19.2 s | 23.7 s |
| CCSD(T), glycine/def2-TZVP | 164 s | **138 s** | 173 s |
| CCSD(T), alanine dipeptide/def2-SVP | 854 s | **707 s** | 932 s |
| CCSD(T), ferrocene/def2-SVP | 2338 s | 1988 s | **1866 s** |
| COSX SCF, penicillin V/def2-SVP | 102 s | 75 s | **72 s** |
| DF-CASSCF(8,7), Ni dithiolene⁻ | 1341 s | 1392 s | 1295 s |

**Choice**: CC at the fastest per system (64, 64, 128); SCF, COSX and
stability at 128; DF-CASSCF at **32**.

PySCF's DF-CASSCF does not scale past 32 threads. At 64 its J/K got faster
(731 → 509 s) and its `_ERIS` slower (430 → 750 s): the `_ERIS` step writes
naux·nmo² to HDF5 and reads it back every macro-iteration. On a CPU node, then,
more cores do not help the host CASSCF at all.

**Three launch hazards**, each of which made numbers that were then
discarded:

1. **`salloc` with a script runs the script on the login node.** It must be
   `salloc … srun …`. Both `phase0/*_env.sh` now refuse to run on a login
   node.
2. **`OMP_PROC_BIND=spread` pins NumPy's OpenBLAS pthreads to one core.**
   Binding the master thread does this, because those threads inherit its
   affinity: the harness then saw 2 visible CPUs instead of 256. Process
   binding is left to `srun --cpu-bind=cores`.
3. **`pkill -f` / `pgrep -f` on a pattern also matches the shell issuing it.**
   Twice it revoked a fresh allocation.

`docs/CPU_BASELINE.md` §2–3 now say all three.

### 11.1 Item 1 — COSX against the GPU's exact exchange (S1, rank 3)

COSX here is PySCF's SGX with `pjs=True` (DF-J, P-junction-screened K) and
level-2 grids, on the CPU node at 128 threads. The comparison is the patched
GPU exact-K SCF. The COSX error is measured against the GPU exact energy,
which agrees with PySCF's own exact SCF to 6e-10 Eh (penicillin V/SVP, the
one CPU exact run).

| system / basis | nao | CPU COSX SCF (cycles) | CPU COSX K, total | GPU exact SCF (cycles) | GPU `get_k`, total | K per build, CPU COSX / GPU exact | COSX error |
|---|---|---|---|---|---|---|---|
| penicillin V / def2-SVP | 430 | 72.5 s (13) | 20.7 s | 4.4 s (14) | 1.1 s | 20x | −4.2e-4 Eh |
| penicillin V / def2-TZVP | 858 | 171.6 s (14) | 68.3 s | 18.3 s (14) | 10.7 s | 6.4x | −4.7e-4 |
| penicillin V / def2-TZVPD | 1074 | 233.7 s (14) | 116.8 s | 45.6 s (14) | 31.9 s | **3.7x** | −4.7e-4 |
| taxol / def2-SVP | 1123 | 394.8 s (14) | 229.6 s | 13.7 s (15) | 6.8 s | 36x | −1.0e-3 |
| taxol / def2-TZVP | 2228 | 1509.7 s (15) | 1003.4 s | 134.6 s (14) | 95.0 s | 9.8x | −1.2e-3 |
| Ni dithiolene⁻ UKS / def2-SVP | 327 | 149.7 s (37) | 27.5 s | 11.3 s (35) | 4.6 s | 5.7x | −2.9e-4 |
| Ni dithiolene⁻ UKS / def2-TZVP | 689 | 382.0 s (49) | 111.0 s | 48.4 s (39) | 34.0 s | **2.6x** | −2.7e-4 |

**Taxol/def2-TZVPD** (nao 2795; no CPU COSX run) **does not converge on
the GPU**:

- **50 cycles**: 2286 s, `get_k` 1722 s, unconverged.
- **150 cycles** (`max_cycle` 150): 5938 s, `get_k` 4481 s, still
  unconverged. Its energy wanders at the 2e-5 Eh level (−2930.665299 after
  50 cycles, −2930.665279 after 150).

This is a convergence finding, not a timing row: diffuse functions on 113
atoms defeat the default DIIS. It needs a stability check (S2), level
shifting or SOSCF before it can serve as a reference. The one number it does
give is a GPU exact-K build of **~30 s per Fock build** at this size: 4481 s
over ~150 builds, i.e. 1722 s over 50 in the first pass, ~34 s, and less in
the later, tighter-screened builds. That is the number a GPU sn-K would have
to beat here.

**Reading:**

- **Who is faster.** Today's GPU exact K beats 128 CPU cores running COSX
  everywhere, by 2.6–36x per Fock build.
- **The gap shrinks with the basis**: 20x → 6.4x → 3.7x from SVP through
  TZVP to TZVPD on penicillin V, and 5.7x → 2.6x on the open-shell complex.
  That is the scaling argument for sn-K, measured.
- **What a GPU COSX would need.** It has to beat the CPU COSX by more than
  these ratios to win at all. At the ~10x a GPU kernel typically gets over a
  full CPU node `[?]`:
  - it would **lose at def2-SVP**;
  - it would **break even around def2-TZVP**;
  - it would **win 2.5–4x at def2-TZVPD** and on open-shell def2-TZVP.
- **Accuracy.** The approximation costs 2.7e-4 to 1.2e-3 Eh in the absolute
  energy (0.2–0.75 kcal/mol), and the error grows with the system.

**Consequence for §5.1 rank 3**:

- **Kept**, with a narrowed scope: diffuse and triple-ζ-or-larger bases, and
  large open-shell systems.
- **The first build step** must measure a GPU sn-K against `fastk` at
  penicillin V/def2-TZVPD before anything else is built on it.
- **The error budget** must be reported on relative energies, not only on
  absolute ones.

### 11.2 Item 2 — CCSD and (T) (P1, rank 1)

The CPU side is PySCF RCCSD followed by `ccsd_t`, all-electron, at the best
thread count. The GPU side is `fastccsd`'s CCSD, re-run at the CPU's
`conv_tol` 1e-9 (`path_anatomy.py --cc-conv-tol 1e-9`, added for this).

| system / basis | nao | CPU CCSD | CPU (T) | GPU CCSD (cycles) | CCSD: CPU / GPU | **(T)'s share** of today's fastest route (GPU SCF + CCSD, then CPU (T)) | gate: \|ΔE_corr\| |
|---|---|---|---|---|---|---|---|
| glycine / def2-TZVP | 185 | 102.2 s (64 thr) | 35.3 s | 6.3 s (16) | 16x | **76 %** | 2.5e-8 |
| alanine dipeptide / def2-SVP | 200 | 554.1 s (64) | 151.9 s | 12.4 s (19) | 45x | **91 %** | 2.7e-9 |
| ferrocene / def2-SVP | 221 | 1450.1 s (128) | 413.9 s | 66.1 s (24) | 22x | **85 %** | 3.6e-8 |

**The gate is 1e-7 and not 1e-8.** Independently converged CCSD energies at
`conv_tol` 1e-9 with PySCF's default `conv_tol_normt` 1e-5 differ by up to
3.6e-8 between the two codes. The amplitudes, not the integrals, set that
floor: the SCF energies agree to 4e-10. `docs/CPU_BASELINE.md` §5 now says
so. (T) on identical amplitudes keeps its 1e-10.

The first GPU pass ran at PySCF's default 1e-7, and its ferrocene e_corr was
1.7e-6 off: a default-tolerance run is not a valid comparison.

**Reading:**

- **(T) dominates today's fastest route.** Once CCSD is on the GPU, the CPU
  (T) is **76–91 %** of the fastest route that exists today. Q2's estimate
  (arithmetic) is now a measurement: P1 stays **rank 1**.
- **(T) on the CPU node alone takes 5.6–12x as long as the whole GPU CCSD**
  that precedes it. A GPU (T) at ~10x over a CPU node (the CCSD got 16–45x
  here) would take today's 47–485 s route down to ~15–112 s `[?]`.
- **These CPU (T) times use the wheel's bundled OpenBLAS 0.3.3**
  (CPU_BASELINE §3). A source-built PySCF comparison is owed before a (T)
  ratio is quoted in a summary.

### 11.3 Item 3 — DF-CASSCF anatomy on the CPU (M1–M5, rank 2)

PySCF DF-CASSCF from ROHF orbitals, def2-SVP, 32 threads. There is no GPU
side, because no GPU CASSCF exists (§3).

| system, CAS | wall | DF J/K (all calls) | ..of it in the AH step | `_ERIS` rebuilds | FCI solver (σ) | J/K + `_ERIS` | FCI |
|---|---|---|---|---|---|---|---|
| Ni dithiolene⁻, (8,7) | 1341 s | 731 s | 588 s | 430 s | 0.8 s | **87 %** | 0.1 % |
| Ni dithiolene⁻, (10,9) | 1960 s | 1111 s | 912 s | 621 s | 3.6 s | **88 %** | 0.2 % |
| Ni dithiolene⁻, (10,9) SA-5 | 1779 s | 775 s | 622 s | 735 s | 8.5 s | **85 %** | 0.5 % |
| Ni dithiolene⁻, (14,13) | 4996 s, not converged | 1409 s | 1159 s | 807 s | 1428 s (σ 1317 s) | 44 % | **29 %** |
| Cu macrocycle²⁺, (10,9) | 2821 s | 1908 s | 1475 s | 716 s | 0.6 s | **93 %** | 0.0 % |

Caveats on two rows:

- **Cu macrocycle**: the ROHF reference did not converge in 100 cycles (on
  the CPU). The CASSCF converged from those orbitals, so the anatomy stands,
  but the energy is not a reference.
- **Ni (14,13)**: stopped at PySCF's macro-iteration limit unconverged. Its
  per-iteration split is still valid.

**Reading:**

- **Up to CAS(10,9)**, 85–93 % of a host DF-CASSCF is the J/K and the `_ERIS`
  rebuild that **M3 + M4** move onto GPU kernels that already exist. Neither
  scales with CPU cores (§11.0).
- **At CAS(14,13)** the FCI σ build grows to 29 %: σ grows as C(14,7)², the
  integrals do not. That makes **M1** — a device FCI solver whose σ kernel
  is already 34–39x the CPU's at CAS(16,16) (KT §12.4) — as necessary as
  M3/M4.
- **Rank 2 stands**, and its build order (M1 → M3 → M4 → M5) is confirmed.
  The Amdahl bound for M3 + M4 alone is about 7–14x at CAS ≤ (10,9).

### 11.4 Item 4 — stability analysis on the host route (S2)

PySCF UKS internal + external stability (`mf.stability(external=True)`) on
the CPU node at 128 threads, against the GPU UKS SCF it would follow. The
GPU and CPU SCF energies agree to 3e-9 (Ni) and 7e-9 Eh (Co).

| system | CPU SCF (cycles) | CPU stability: internal + external | GPU SCF (cycles) | **stability / GPU SCF** | result |
|---|---|---|---|---|---|
| Ni dithiolene⁻ / def2-SVP (21 atoms) | 120.5 s (37) | 320.5 + 275.9 = **596 s** | 11.2 s (35) | **53x** | internally stable, externally unstable |
| Co(II) sextet / def2-SVP (113 atoms) | 2639 s (78) | 3529.5 + 4467.6 = **7997 s** | 63.7 s (58, at `max_cycle` 150) | **126x** | internally stable, externally unstable |

**Reading:**

- **Checking a solution costs far more than finding it.** Today, checking a
  GPU UKS solution for stability takes 53–126 times as long as finding it,
  2.2 hours for the 113-atom complex.
- **The work is already on the GPU in another form.** It is two Davidson
  solves on orbital-Hessian products, and those products are J/K and XC
  response builds that this repository already runs on the GPU.
- **S2 should open Phase 1**: it is easy glue on measured-large time.
- **A second finding**: GPU4PySCF's default `max_cycle` 50 does not converge
  this complex (58 cycles on the GPU, 78 on the CPU), the same wall KT §5.1
  recorded for Ni-dithiolene⁻/def2-TZVPP.

### 11.5 What §5 and §9 take from this

| §5.1 / §5.2 entry | before | after the measurements |
|---|---|---|
| P1 CCSD(T), rank 1 | (T) "the step" `[?]` | **measured**: 76–91 % of today's fastest route; rank 1 confirmed |
| M1–M5 GPU CASSCF, rank 2 | J/K per AH step, disk `_ERIS` `[?]` | **measured**: 85–93 % J/K + `_ERIS` at CAS ≤ (10,9); FCI 29 % at (14,13); flat in CPU cores; order M1 → M3 → M4 → M5 confirmed |
| S1 COSX, rank 3 | gated on the crossover | CPU COSX loses to GPU exact K by 2.6–36x per build, the gap closing with the basis. **Kept for TZVP+/diffuse/large open-shell**; first build step is a GPU sn-K against `fastk` at penicillin V/def2-TZVPD |
| S2 stability, glue #3 | "CPU-only" | **measured**: 53–126x the GPU SCF; moved to the **first item of Phase 1** |

Still owed:

- a converged taxol/def2-TZVPD reference (§11.1; needs SOSCF or level
  shifting);
- the wheel-against-source-build BLAS comparison for (T) and FCI
  (CPU_BASELINE §3);
- §8 items 5–10.

---

## 12. Phase 1, built (2026-10-14)

Five features. Each follows the same pattern:

- added through `electrolites.features` (`enable(name)`), each refusing to
  load if GPU4PySCF has filled its slot;
- each with its test suite against PySCF 2.13 on the CPU;
- all eight Phase 0/1 suites pass on a compute node, under `patch_all()`
  where it applies (`~/vibeqc/_el_jobs/phase0/logs/p1_tests.log`).

Timings are taken on one A100 (40 or 80 GB, as stated) against
§11's CPU-node records, by `docs/CPU_BASELINE.md`.

### 12.1 S2 — stability analysis (`electrolites/stability.py`, `enable('stability')`)

**What it is.** PySCF's `scf/stability.py`, term by term:

- RHF/RKS internal, real → complex and RHF → UHF;
- UHF/UKS internal, real → complex and UHF → GHF;
- ROHF/ROKS internal.

The orbital-Hessian products are **batched**: a block of trial vectors is one
`gen_response` call over a stack of transition densities. The eigensolver is
a block Davidson on device vectors.

**Correctness** (`tests/test_stability.py`). Seven cases: water RHF, B3LYP and
DF-PBE0; N₂ at 2.0 Å (unstable in all three senses); H₂O⁺ UHF and UKS (ROHF
is checked against energy differences, see below). At Davidson tol 1e-8 on both sides, every lowest eigenvalue agrees with
PySCF's to < 1e-5, and every stable/unstable verdict agrees. The rotated N₂
orbitals take a UHF SCF 0.020 Eh below the RHF.

**Found on the way** `[X]`: PySCF's UKS UHF → GHF "Hessian" is **not
symmetric**. With its collinear XC kernel on spin-mixing densities,
|H − Hᵀ| = 0.023 on H₂O⁺/B3LYP. PySCF's symmetric Davidson therefore
returns a tolerance-dependent number: −0.07138 at its default tol and
−0.07270 at 1e-8. The operator's actual lowest real eigenvalue, from the
dense matrix, is **−0.07269**. This solver treats that one operator as
non-symmetric and returns −0.072690, which is what the test checks.

**ROHF/ROKS product corrected (2026-12)** `[X]`. `gen_g_hop_rohf` of PySCF
2.13 and GPU4PySCF 1.8.1 adds the α and β UHF products for the shared
rotations. With closed (c), open (o) and virtual (v) orbitals, a c–o rotation
followed by an o–v rotation also changes the c–v density at second order.
The missing part of the energy is

$$\Delta E=\sum_{vco}\left[F^\beta_{vc}-F^\alpha_{vc}\right]x_{vo}\,x_{oc}
+\sum_{vco}F^\alpha_{vo}\,x_{vc}\,x_{oc}-\sum_{vco}F^\beta_{oc}\,x_{vo}\,x_{vc}.$$

At an ROHF solution $F^\alpha_{vo}=F^\beta_{oc}=0$ and
$F^\alpha_{vc}=-F^\beta_{vc}$, so the first term stays. Effect: for triplet O₂
(1.2 Å, def2-SVP, ROHF) the upstream product gives a lowest eigenvalue of
+0.0045 (stable), the exact one is −0.0121, and the rotated orbitals lead to a
lower ROHF energy. The upstream second-order ROHF solver uses the same
product, which affects its convergence but not its stationary points.
`stability.py` now uses the exact product (`_rohf_product`), so its ROHF
eigenvalues differ from PySCF's. PySCF and GPU4PySCF themselves are not patched.

**ROHF with PCM** `[X]`. The solvent `gen_response` of both packages tests
for UHF only. An ROHF reference then gets, for each spin, the reaction field
of that spin density alone instead of that of the total density. The ROHF
analysis here adds the reaction field of the total density. It is included
only for an unfrozen solvent, as for UHF. Both products agree with energy
differences in `tests/test_stability.py`, with and without C-PCM. NLC
response in the ROHF analysis is still refused.

**Timed** (`benchmarks/stability_bench.py`, A100-80GB, `patch_all()`; the
CPU side is §11.4, 128 cores):

| system | GPU SCF (cycles) | **GPU stability, internal + external** | CPU stability (§11.4) | ratio | verdicts |
|---|---|---|---|---|---|
| Ni dithiolene⁻ / def2-SVP, UKS B3LYP | 13.7 s (35) | 7.8 + 6.9 = **14.7 s** | 596 s | **41x** | (stable, unstable) = CPU's |
| Co(II) sextet / def2-SVP, UKS B3LYP (113 atoms) | 65.6 s (58) | 84.4 + 36.9 = **121.3 s** | 7997 s | **66x** | (stable, unstable) = CPU's |
| penicillin V / def2-SVP, RKS B3LYP | 6.9 s (14) | 4.9 + 4.3 = **9.2 s** | — | — | (stable, stable) |

Checking a solution's stability now costs about as much as the GPU SCF that
found it (1.1–1.9x), where it cost 53–126x.

### 12.2 P1 — the closed-shell (T) correction (`electrolites/ccsd_t.py`, `enable('ccsd_t')`)

**What it is.** `CCSD.ccsd_t()` on GPU4PySCF's CCSD object.

- **Loop order.** PySCF's energy, rearranged to a loop over occupied triples
  i ≥ j ≥ k. For each (i, j) and a batch of k, the six occupied orders of W
  are strided-batched cuBLAS GEMMs on views of (ia|bc), (ia|jk) and t₂. Two
  CUDA passes form the permutation sum X and the energy.
- **Integrals.** From a generalisation of `fastmp2`'s half transformation
  (`get_int4c2e_ovpq`).
- **Fock matrix.** From one GPU Fock build, so a non-canonical f_vo enters as
  in PySCF.

**Correctness** (`tests/test_ccsd_t.py`). On identical amplitudes and
orbitals, it agrees with PySCF's `ccsd_t` to **≤ 6e-15 Eh**, across closed
shells, frozen core, frozen core + virtuals, and the batched-k path.

The first version assumed the summand symmetric in the occupied indices
alone. It is not, and that version was 10 % off on water (caught by a numpy
prototype). Each canonical triple now sums its six orders explicitly.

**Timed** (`benchmarks/ccsd_t_bench.py`, A100-80GB, on `fastccsd`'s
amplitudes at `conv_tol` 1e-9; the CPU side is §11.2):

| system / basis | o / v | **GPU (T)** (integrals + triples) | CPU (T), best threads | ratio | whole CCSD(T), GPU | whole CCSD(T), CPU node | |Δe_T| vs CPU |
|---|---|---|---|---|---|---|---|
| glycine / def2-TZVP | 20 / 165 | **4.6 s** (1.5 + 3.1) | 35.3 s (64) | **7.7x** | 14.8 s | 138 s | 5.7e-8 (CCSD-limited) |
| alanine dipeptide / def2-SVP | 39 / 161 | **21.4 s** (1.2 + 20.2) | 151.9 s (64) | **7.1x** | 38.2 s | 707 s | 1.8e-9 |
| ferrocene / def2-SVP | 48 / 173 | **52.6 s** (6.2 + 46.4) | 413.9 s (128) | **7.9x** | 124.1 s | 1866 s | 4.1e-8 (CCSD-limited) |

The (T) differences against the CPU runs are the CCSD amplitudes'
differences (§11.2's 1e-7 gate), not the (T) kernel's. Against today's
fastest route (GPU CCSD + CPU (T), 47–485 s), the all-GPU CCSD(T) is
**3.1–4.4x**.

**Profile and what is left** (`ELECTROLITES_T_PROFILE`, alanine dipeptide):

- **The fix that mattered.** The first build spent 101 of 116 s in the W
  GEMMs. CuPy's `matmul` with a broadcast operand copies it per batch
  element. Replacing every contraction with a strided-batched cuBLAS call on
  views took that to 13.4 s.
- **What is left.**
  - The GEMMs are 13.4 s, against an fp64 tensor-core floor of ~4.5 s for the
    o³v⁴ work.
  - The two energy passes are 6.8 s, memory-bound. Their permuted reads of
    W and X are uncoalesced.
  - A tiled energy kernel and larger GEMM batches (several (i, j) at once)
    are the next steps.
- **Memory.** It holds o·v³ for (ia|bc) and seven k-batch × v³ blocks.

### 12.3 S3 — ROHF/ROKS gradients (`electrolites/rohf_grad.py`, `enable('rohf_grad')`)

**What it is.** PySCF's ROHF/ROKS gradient — the UHF/UKS gradient with the
Roothaan energy-weighted density and a UHF-shaped density tag — on
GPU4PySCF's UHF/UKS gradient classes, direct and density-fitted. It replaces
`guards`' CPU fallback when enabled (`guards` defers to it).

**Correctness** (`tests/test_rohf_grad.py`, also with `--patch-all`).
Against PySCF's ROHF/ROKS gradients, to **≤ 2.2e-8 Eh/bohr**, across:

- ROHF, ROKS PBE, ROKS B3LYP, DF-ROKS B3LYP and DF-ROHF;
- H₂O⁺ (doublet) and CH₂ (triplet).

The analytic gradient agrees with a finite difference to 9e-6 (the step's
error).

### 12.4 S8 — the SAP initial guess (`electrolites/sap.py`, `enable('sap')`)

**What it is.** PySCF's Gaussian-fit SAP. V_sap is one
`contract_int3c2e_auxvec` call against all atoms' SAP charges, and the guess
follows PySCF's recipe for RHF, UHF (with `init_guess_breaksym`) and ROHF.

**Correctness** (`tests/test_sap.py`):

- V_sap agrees with PySCF's `make_sap` to 1.2e-12, and the guess densities
  to 1e-12.
- An SCF from it lands on the minao energy (water RKS, H₂O⁺ UKS, Ni
  dithiolene⁻ UKS). The Ni complex takes 35 cycles against 37: no
  convergence rescue on this case (Q10 stays open for the two
  non-converging TMCs).

**Also fixed.** The generalised `eigh` the guess would have used fails on a
compute node, though not on the login node (cause not isolated). The guess
uses canonical orthogonalisation instead, as does `fixes`' vSAP.

### 12.5 P5 — MP2 1-RDM and frozen natural orbitals (`electrolites/mp2_rdm.py`, `enable('mp2_rdm')`)

**What it is.** PySCF's `make_rdm1` (unrelaxed, spin-traced) and `make_fno`
on GPU4PySCF's conventional RMP2 and DF-MP2: the occupied and virtual blocks
as two GEMMs over the device amplitudes, with the MP2 re-run with `with_t2`
when none are stored.

**Correctness** (`tests/test_mp2_rdm.py`), against PySCF on the same
orbitals (the DF case against PySCF's DF-MP2), with and without frozen core:

- the 1-RDM to 2e-14 (MO basis) and 2e-13 (AO basis);
- the FNO frozen lists identical, and the active-virtual projectors to 2e-11.

With P1 this gives FNO-CCSD(T): `frozen, no = pt.make_fno(...)` →
`CCSD(mf, frozen=frozen, mo_coeff=no)` → `ccsd_t()`.

### 12.6 What §5 takes from Phase 1

| entry | status | measured |
|---|---|---|
| **P1** rank 1 | **built** | (T) 7.1–7.9x a CPU node; whole CCSD(T) 9.3–18.5x; the route GPU-CCSD + CPU-(T) is gone. Left: GEMM efficiency (3x headroom) and the energy pass |
| **S2** glue #3 | **built** | 41–66x the CPU node's analysis; now 1.1–1.9x the GPU SCF |
| **S3** glue #4 | **built** | GPU ROHF/ROKS gradients, direct and DF; the CPU fallback is no longer reached when enabled |
| **S8** glue #5 | **built** (SAP; vSAP was Phase 0's D1) | no convergence gain on the one TMC tried |
| **P5** | **built** | prerequisite for FNO-CCSD(T) |

---

## 13. Phase 2, built (2026-10-14): a GPU CASSCF

One feature, `casscf` (`electrolites.enable('casscf')` binds `mf.CASSCF` and
`mf.CASCI` on GPU4PySCF mean fields; `electrolites.casscf_gpu.CASSCF` /
`CASCI` are the same without the binding). It covers §9's items M1, M3, M4's
J/K, M5 and M2:

| file | what |
|---|---|
| `electrolites/fci_gpu.py` | M1: the FCI solver |
| `electrolites/casscf_gpu.py` | M3/M4/M2: the integrals, the J/K, and the assembly onto PySCF's CASSCF |
| `electrolites/casscf.py` | the feature binding |
| `tests/test_casscf_gpu.py` | 17 checks against PySCF 2.13 |
| `benchmarks/casscf_bench.py` | timing, with three CPU cross-checks (`--cpu-ref`, `--casci-check`, `--polish`) |
| `benchmarks/molecules/pbenzyne.xyz` | the organic diradical (idealised D2h p-benzyne) |

Timings are on one A100-SXM4-80GB against the CPU node of §11.3 (2× EPYC
7763, DF-CASSCF at 32 threads, `docs/CPU_BASELINE.md`), all def2-SVP from
(RO)HF orbitals.

### 13.1 What it is

**The object is PySCF's.** `CASSCF(mf, ncas, nelecas)` returns PySCF's own
`mcscf.CASSCF` (or `DFCASSCF`) built on `mf.to_cpu()`, with a mixin ahead of
it in the MRO. The macro/micro iteration, the augmented-Hessian solver, the
convergence tests, state averaging (`state_average_`), `frozen`, `natorb`,
the results and their attributes are PySCF's code. What moved to the device:

- **The FCI solver (M1)**, `fci_gpu.FCISolver`, a `direct_spin1.FCISolver`:
  - σ is GPU4PySCF's two kernels behind PySCF's signature (optional
    `link_index`, 1-D or 2-D vectors), with the address tables built once per
    (norb, nelec) and kept on the device.
  - The RDMs (`make_rdm1/12`, `trans_rdm1/12`): one gather kernel builds
    T[pq, I] = (E_pq c)[I] block by block, then dm1 = T c and
    ⟨E_pq E_rs⟩ = T Tᵀ are GEMMs; PySCF's `reorder_rdm` follows.
  - The Davidson runs on device vectors (`kernel`/`eig` overrides). It keeps
    `lib.davidson1`'s rules — |Δe| < tol and |r| < √tol, the subspace size
    `max_space + 4(nroots − 1)`, restart from the Ritz vectors, the
    level-shifted diagonal preconditioner taken at the lowest root for every
    root — so it takes the same path as PySCF's (13.4 says why that matters).
    PySCF's `kernel_ms1` still makes `hdiag`, the pspace step and the initial
    guess.
- **DF `_ERIS` (M3)**: three-centre integrals from GPU4PySCF's
  `get_j3c_ovl_gpu_bdiv`, fitted by the Cholesky factor of the metric (fp64),
  then ppaa, papa = B Bᵀ, j_pc, k_pc in blocks of p on the device. No HDF5 —
  PySCF's DF route writes naux·nmo² to disk and reads it back every
  macro-iteration (§11.3).
- **Every J/K (M4's)**: the AO-basis fitted tensor L[μ,ν,P] is built once and
  kept (when 2.5·nao²·naux·8 B fits in 30 % of free memory). J is two GEMVs;
  K for a symmetric density goes through its eigendecomposition — the CASSCF
  densities (core; the AH step's core/active rotations) are low rank — as
  K = Σ_P M_P s M_Pᵀ with M_P = L_P U. Otherwise GPU4PySCF's DF J/K.
- **The exact-integral route (M2)**, taken for a non-DF mean field (as
  `mcscf.CASSCF` does) or with `density_fit=False`:
  - ppaa and papa come from one batch of GPU4PySCF direct J and K over the
    active-pair densities D_uv = c_u c_vᵀ (u ≤ v): J[D_uv + D_vu] = 2(μν|uv)
    and K[D_uv] = (μu|νv).
  - Every other J/K is GPU4PySCF's direct J/K.
  - j_pc and k_pc, which PySCF reads only for the orbital step's diagonal
    preconditioner (`mc1step.py:150`), come from the fitted integrals, so
    the converged result does not depend on them.
  - The first build transformed the four-centre integrals
    (`fastmp2.get_int4c2e_ovpq`, two passes). The J/K form is 2.8x faster
    on the TMCs: 8.4 → 3.0 s per macro-iteration on Ni, 33.6 → 12.3 s on Cu.

**What is not on the device**: `gen_g_hop`'s Python loops and the AH
Davidson (PySCF's, on nmo² vectors), `solve_approx_ci`'s host σ calls (one
transfer each), and the CI vectors between macro-iterations. 13.4 says what
they cost.

### 13.2 Correctness

`tests/test_casscf_gpu.py` (17 checks, all pass on the login node; PySCF on
the same orbitals and the same auxiliary basis):

| check | worst difference |
|---|---|
| σ, rdm12 (both orderings), trans_rdm12; CAS(6,(3,3)) … CAS(9,(5,4)), random integrals | 2.4e-15 relative |
| device Davidson, 1–3 roots, CAS(10,(5,5)), (10,(5,4)), (11,(6,5)) | 3.6e-14 Eh |
| N₂/6-31G CAS(8,8) DF-CASSCF; CAS(6,6) DF-CASCI | 6.7e-13; 8.0e-13 |
| N₂ SA-4 DF-CASSCF from the same start | 1e-12 (states 5e-9: a degenerate Π pair) |
| O₂ triplet CAS(6,8) DF-CASSCF (ROHF) | 6.5e-13 |
| the same three without DF (M2) | 7e-14 – 8e-13 |
| `gpu_mf.CASSCF` = `CASSCF(gpu_mf)`, DF and not | 1e-9 gate |

**At scale**, three cross-checks, all in `casscf_bench.py`:

- **Independent runs.** GPU and CPU (§11.3's runs, which started from DF-ROHF
  orbitals, not the GPU's) land on the same minimum: Ni (10,9) **7.9e-13**,
  p-benzyne (14,14) **3.3e-10**, p-benzyne (10,10) exact **2.7e-11**, Cu
  exact **2.6e-10** (the CPU's from its unconverged ROHF).
- **Polish.** PySCF's CPU CASSCF is restarted from the GPU's converged
  orbitals and CI vectors at `conv_tol` 1e-10. It stops in 1 macro-iteration
  and moves the energy by **4e-11 – 1.0e-10** wherever the GPU ran at 1e-10
  (Ni SA-5, the exact route on all four systems). From GPU runs at PySCF's
  1e-9 the move is 0.8–1.1e-9 in 3–4 macro-iterations: that is the
  convergence tolerance, not a difference between the codes.
- **Same-orbital CASCI** (`--casci-check`, round 6). At the GPU's final
  orbitals, the GPU and CPU CASCI energies, both with CI tolerance 1e-12,
  agree to **1.8e-12 – 1.2e-11** on all six DF systems: p-benzyne (10,10)
  and (14,14); Ni (10,9), SA-5 and (14,13); Cu. This is the
  implementation's agreement with convergence taken out. The CASSCF's own
  `e_tot` is up to 9e-9 above it at (14,13), because PySCF solves the last
  CI only to `fcisolver.conv_tol` 1e-8.

**The 1e-9 acceptance of §9 is met** on every system. Converged-energy
checks hold on p-benzyne (10,10) and (14,14), Ni dithiolene⁻ (10,9) and
SA-5, and the Cu macrocycle (10,9), DF and exact. The same-orbital check
holds on all six, including Ni (14,13), whose CASSCF does not converge to
1e-9 on either code (13.4).

### 13.3 Timed

**DF-CASSCF, GPU against the CPU node per macro-iteration** (round 4, final
code; `conv_tol` 1e-9 except SA-5 at 1e-10; the CPU side is §11.3 plus two
new p-benzyne runs, `cpu_cas10_pb`/`cpu_cas14_pb`; macro-iterations counted
as `_ERIS` builds on both sides):

| system, CAS | GPU: macro, wall | **GPU s / macro** | CPU s / macro (macro) | **ratio** | GPU J/K, `_ERIS`, rest per macro |
|---|---|---|---|---|---|
| p-benzyne (10,10) | 35, 12.4 s | **0.35** | 5.47 (39) | **15.6x** | 0.10, 0.03, 0.22 |
| p-benzyne (14,14) | 30, 122.7 s | **4.09** | 35.8 (25) | **8.8x** | 0.10, 0.03, 3.96 |
| Ni dithiolene⁻ (10,9) | 112, 241.6 s | **2.16** | 42.9 (45) | **19.9x** | 0.99, 0.20, 0.97 |
| Ni dithiolene⁻ (10,9) SA-5 | 46, 67.3 s | **1.46** | 41.7 (42) | **28.6x** | 0.52, 0.11, 0.83 |
| Ni dithiolene⁻ (14,13) | 59, 369.7 s | **6.27** | 97.4 (51, unconverged) | **15.5x** | 0.97, 0.15, 5.15 |
| Cu macrocycle²⁺ (10,9) | 33, 135.0 s | **4.09** | 155.5 (17) | **38.0x** | 1.81, 0.36, 1.92 |

Whole runs are not compared: the two sides start from different orbitals,
so they take different numbers of macro-iterations (Ni (10,9): 112 on the
GPU, 45 on the CPU, to the same energy). On the Cu macrocycle they even end
at different minima (13.4).

**Exact integrals (M2)** (round 4/5; `conv_tol` 1e-10; the CPU side is new,
`cpu_cas10_pb_exact`, `cpu_cas10_ni_exact`, `cpu_cas10_cu_exact`, 32
threads, all with the ERIs in core):

| system, CAS | GPU: macro, wall | **GPU s / macro** | CPU s / macro (macro) | ratio | GPU J/K, `_ERIS` per macro |
|---|---|---|---|---|---|
| p-benzyne (10,10) | 33, 27.2 s | 0.82 | 0.75 (38) | 0.9x | 0.21, 0.42 |
| p-benzyne (14,14) | 35, 153.9 s | 4.40 | — | — | 0.20, 0.66 |
| Ni dithiolene⁻ (10,9) | 110, 764.0 s | 6.95 | 24.5 (51, unconverged) | 3.5x | 3.29, 2.84 |
| Cu macrocycle²⁺ (10,9) | 26, 477.0 s | 18.35 | 115.9 (34) | 6.3x | 6.72, 10.28 |

Reading:

- **DF route.** On the TMCs it is **20–38x per macro-iteration**, past
  §11.3's Amdahl estimate of 7–14x for M3 + M4 alone. The FCI step went to
  the device too (M1), and the CPU's J/K + `_ERIS` was not just moved but
  replaced: no HDF5, and a J/K that reuses the fitted tensor.
- **The organic diradical gains less** (8.8–15.6x). Its integrals are cheap
  on the CPU as well (104 AOs). At (14,14) the GPU macro-iteration is 97 %
  CI work: σ (11.8 M determinants), RDMs, and the host side of PySCF's
  `solve_approx_ci` and `gen_g_hop`.
- **Exact route.** It is not faster than the CPU for a small molecule:
  PySCF holds the 104-AO ERIs in memory, and the ERIs-in-core CASSCF is
  0.75 s per macro-iteration. On the TMCs the CPU's in-core ERIs are still
  cheaper than its DF route (24.5 against 42.9 s on Ni). The GPU's
  exact-route cost is the direct J/K, about 20 builds per macro-iteration at
  0.01–0.4 s each, plus the `_ERIS` J/K batch. **For a GPU CASSCF, DF is the
  fast route**: 3.2x (Ni) and 4.5x (Cu) faster per macro-iteration than the
  GPU's exact one.

### 13.4 How it got there, and what was found

**Rounds** (A100-80GB):

| round | change | Ni (10,9) s / macro | p-benzyne (14,14) s / macro | Ni (14,13) s / macro |
|---|---|---|---|---|
| 1 | GPU DF integrals, GPU4PySCF DF J/K, GPU σ/RDMs, PySCF Davidson on the host | 3.37 | — | — |
| 2 | J/K from the cached fitted tensor (low-rank K) | 2.53 | 8.36 | 16.4 |
| 3 | Davidson on the device | 2.22 | 4.16 | 6.28 |
| 4 | Davidson made PySCF's exact rule set; exact `_ERIS` through J/K | 2.16 | 4.09 | 6.27 |

- **Round 2 → 3: from the profile.** cProfile of p-benzyne (14,14), 6
  macro-iterations: of 58.5 s, `lib.davidson1`'s host work took about 30 s —
  `_outprod_to_subspace` 12.5 s, `_normalize_xt_` 8.6 s, and 9.0 s of σ
  results copied to the host. Moving the vectors to the device halved the
  macro-iteration.
- **What the (14,14) macro-iteration is now** (round 3 profile, 5
  macro-iterations, 19.9 s):
  - device synchronisation waits (`.get`) 6.0 s, mostly σ;
  - the RDM GEMMs 5.3 s (29 calls);
  - PySCF's `mc1step` Python 3.1 s;
  - J/K 0.5 s.
  
  The next steps, at this CAS size, are `solve_approx_ci` on the device and
  M4's vectorised `gen_g_hop`.

**Found on the way:**

- **Davidson rule parity is a correctness matter.** The first device
  Davidson applied each root's own level shift and a `max_space + nroots`
  subspace. Its energies matched PySCF's to 1e-13 on every non-degenerate
  test. On one run of the N₂ SA-4 test, with its degenerate Π pair, it
  converged to a solution 3.2e-3 Eh away. With PySCF's rules (preconditioner
  at e₀, `max_space + 4(nroots − 1)`) it matches to 1e-12 on five
  consecutive runs and on both J/K paths. `[X]` That one failure was not
  reproduced in isolation, so its trigger is not pinned down.
- **An Electrolites bug, fixed: `fastjk` crashed on an all-zero density.**
  `compat.tril_pair_mappings` reduced an empty array (every shell pair
  screened out) and raised `ValueError`. The CASSCF AH step asks for that
  when a trial vector has no core–external block. It is now an empty pair
  list, and the build returns zeros. `tests/test_jk.py` gained the check,
  and it fails without the fix.
- **The Cu macrocycle has many CASSCF minima a few mEh apart.** Seven GPU
  DF runs from the GPU ROHF ended at five energies: −2558.0910 (twice),
  −2558.0914, −2558.1155, −2558.1192 and −2558.1360 (twice); an eighth
  (round 6) ended at −2558.1154. The CPU's
  −2558.1154 came from its own, unconverged, ROHF. The selection is
  sensitive to tolerances and round-off in the first 20 macro-iterations.
  One `conv_tol` 1e-10 run sat 301 macro-iterations at −2558.09100 without
  converging; the same settings converged in 35 in a separate job. Every end
  point checks out against PySCF from the same orbitals (polish ≤ 3e-9). The
  exact route, a different Hamiltonian, reached −2558.115845 twice,
  identically. So Cu energies are not comparable between independent runs,
  and §11.3's CPU Cu energy is not a reference.
- **Ni (14,13) is flat.** GPU runs at 1e-9 stop at −4104.183761604 to
  −4104.183761613. PySCF restarted from there still lowers the energy by
  2.2e-8 over 50 macro-iterations without converging, as §11.3's own CPU run
  did not converge in 50. This is PySCF's convergence test on a flat
  surface, not a GPU difference.
  - A GPU run at 1e-10 went 301 macro-iterations without converging
    (−4104.183761616).
  - At fixed orbitals the GPU and CPU agree to 1.2e-11 (13.2).

### 13.5 What is left

- **M4 proper**: `gen_g_hop`'s loops, `solve_approx_ci` and the AH vectors
  on the device. They are most of the macro-iteration at CAS(14,14)
  (13.4), and a small share for the TMCs at (10,9).
- **CAS beyond 16 bits of strings.** GPU4PySCF's address tables are
  16-bit, so above 65 535 strings per spin (e.g. CAS(18,18)) σ falls back to
  PySCF's (logged), and so does the Davidson. M1's 32-bit addresses were
  not needed for this plan's sizes and are not done.
- **Memory.** The cached fitted tensor is 2.5·nao²·naux·8 B: 5 GB for the Cu
  macrocycle. Past 30 % of free memory the J/K goes back to GPU4PySCF's DF
  J/K, which is correct and about 2x slower (round 1 against round 2).
- **Not covered**: UCASSCF (M9), `newton_casscf` (untested; it uses the
  same hooks), `fix_spin_` (it runs on PySCF's Davidson by design), and
  NEVPT2/MC-PDFT/gradients (M6–M8, Phase 4).

### 13.6 What §5 takes from Phase 2

| entry | status | measured |
|---|---|---|
| **M1 → M3 → M4 → M5** rank 2 | **built** (M4 = its J/K; the host loops are left) | DF-CASSCF 20–38x a CPU node per macro-iteration on two open-shell TMCs at (10,9)–(14,13), 8.8–15.6x on an organic diradical; energies to ≤ 1e-9 against PySCF where both converge |
| **M2** | **built** | correct to 1e-10; 3.5x (Ni) and 6.3x (Cu) the CPU node's in-core exact CASSCF per macro-iteration, 0.9x on the 104-AO organic. The GPU's DF route is the fast one: 3.2–4.5x faster per macro-iteration than its exact route on the TMCs |
| **M6–M8** | unblocked | they sit on this object (`mc.ci`, `mc.mo_coeff`, the RDMs on the device) |

---

## 14. Phase 3, built (2026-10-14): DF-MP2 gradient, double hybrids, and the COSX gate

Two features and one negative result:

| file | what |
|---|---|
| `electrolites/dfmp2_grad.py` | P3: `DFMP2.Gradients()`, `DFMP2.make_rdm1_relaxed()` (feature `dfmp2_grad`) |
| `electrolites/dhdft.py` | P4: `DoubleHybrid(mol, 'B2PLYP')`, energies and gradients (feature `dhdft`) |
| `tests/test_dfmp2_grad.py`, `tests/test_dhdft.py` | 8 + 4 checks |
| `benchmarks/dfmp2_grad_bench.py` | GPU timing with a stage split |
| `benchmarks/snk_gate.py` | S1's gate |
| `benchmarks/cpu_baseline.py` | new features `mp2grad`, `dfmp2` |

Timings are on one A100-SXM4-80GB, one process per card, after a warm-up
run. The CPU side is the §11 node (2× EPYC 7763, 128 threads).

### 14.1 P3 — the DF-MP2 relaxed density and gradient (`enable('dfmp2_grad')`)

**What it is.** The closed-shell RI-MP2 gradient. **PySCF has none**: every
PySCF DF-MP2 class raises in `nuc_grad_method`, and only `dfmp2_native` has
the relaxed density. GPU4PySCF's `DFMP2.Gradients` is a stub raising
`NotImplementedError`. Supported:

- an RHF reference, exact or density-fitted;
- frozen core;
- spin-component scaling (`mp.ps`, `mp.pt`, PySCF's names);
- through P4, a global-hybrid or pure RKS reference.

**Derivation.** It was checked first as a numpy prototype, to 4e-11 against
finite differences. In outline:

- E2 = Σ t̃ (ia|jb)_RI, with t̃ = (c_os + c_ss) t − c_ss tᵀ.
- The Hylleraas form gives dE2 = P·dF + Σ D2 d(ia|jb), with:
  - P_ij = −2 Σ t t̃ and P_ab = 2 Σ t t̃;
  - D2 = 2t̃;
  - the three-index two-particle density Γ^P_ia = Σ_jb D2 c^P_jb on the
    raw auxiliary index.
- The orbital response:
  - occupied-occupied and virtual-virtual rotations take the symmetric
    gauge (−½S¹), which is valid because the non-canonical Hylleraas
    functional is invariant to them;
  - frozen-active rotations follow from keeping the orbitals canonical
    (non-iterative, as `dfmp2_native` does);
  - the virtual-occupied ones go through one Z-vector.
- The result is a relaxed density P_rel and an energy-weighted W.
- The gradient is the sum of:
  - the SCF's own gradient at D;
  - h¹ and S¹ contracted with P_rel and W;
  - the skeleton cross term P_rel·(J − ½a_x K)¹[D], plus P_rel·V_xc¹[D] on
    a KS reference;
  - the non-separable 2 Σ (μν|P)¹ Γ^P_μν − Σ (P|Q)¹ Γ̃_PQ.

**On the GPU.**

- **Amplitudes.** Fitted (ia|P) come from GPU4PySCF's bdiv int3c2e. The
  amplitudes are blocked over the first occupied index and never stored
  whole; per block:
  - K is one GEMM;
  - t and t̃ come from a division kernel and a tiled transpose kernel
    (shared-memory 32×32: 2.2 s → 0.07 s per five taxol-sized blocks
    against CuPy's 4-D transpose);
  - P_vv is one 2-D GEMM per occupied orbital (CuPy's batched matmul with a
    transposed operand copies it — the same trap as §12.2's (T));
  - P_oo is a batched GEMM;
  - Γ is one GEMM;
  - E2 is read off Γ at the end (½ Σ Γ·(ia|P)) instead of a per-block
    reduction.
- **Y and Z** (the Lagrangian's Γ-integral contractions) come from one pass
  over the AO three-index integrals (GPU4PySCF's evaluator), not from MO
  integrals per orbital block: 10.2 → 1.2 s at penicillin V/TZVP.
- **The non-separable derivative** is GPU4PySCF's `sum_ejk_int3c2e_ip1` —
  the kernel of its DF J/K gradient — fed Γ as a general pair density, plus
  `int2c2e_ip1_per_atom`.
  - The kernel's normalisation was measured element-wise against PySCF's
    `int3c2e_ip1`/`ip2`/`int2c2e_ip1`: ½ on the 3c part, −1 on the 2c part.
  - The two MO indices are contracted larger-first, which keeps the pair
    density at nao²·min(ni, nj).
- **The SCF cross term on a DF reference.**
  - J goes by polarisation (any rank costs the same).
  - K goes through the same three-index kernel, with D's occupied factor
    on one side and P_rel in the MO basis on the other.
  - The first build polarised the full J/K gradient instead. That
    factorises a full-rank P_rel, which ran out of memory at taxol and took
    13 s at penicillin V/TZVP.
- **The Z-vector** is preconditioned CG through the SCF's own response
  (`mf.gen_response`), to |r| < 1e-7 |b|. GPU4PySCF's DF response builds
  stagnate near 3e-8 relative; that is their round-off.

**Correctness** (`tests/test_dfmp2_grad.py`, 8 checks, all pass on the
login node and on a compute node):

| check | worst |
|---|---|
| three-index derivative contraction against PySCF's ip integrals (random Γ) | 4.8e-13 relative |
| water/cc-pVDZ, all 9 components, against Richardson FD of the GPU DF-MP2 energy | 2.2e-10 |
| the same with frozen core | 2.0e-10 |
| formaldehyde/def2-SVP, frozen core, 4 components | 5.8e-10 |
| relaxed density against PySCF `dfmp2_native` (exact RHF), with and without frozen core | 1.6e-7 (PySCF's side, below) |
| the feature binding; a range-separated reference raises | — |

**Found on the way** `[X]`: PySCF's `dfmp2_native` relaxed density is good
only to about 1e-7.

- Its `cphf.solve`, at `cphf_tol` 1e-12, leaves a 2e-7 error in the
  Z-vector.
- Solving the same equations exactly (a dense solve in the prototype) moves
  the prototype's gradient from 4e-8 to 4e-11 against finite differences.
- The 1.6e-7 in the table is that error, not this code's.

**Timed** (frozen chemical core, DF-RHF with the default JK-fit basis, RI with
PySCF's default mp2fit basis):

| system / basis | nao / naux | GPU SCF | GPU SCF grad | GPU DF-MP2 energy | **GPU DF-MP2 gradient** | CPU: PySCF conventional MP2 gradient | CPU: PySCF `dfmp2_native` relaxed density alone |
|---|---|---|---|---|---|---|---|
| alanine dipeptide / SVP | 200 / 648 | 1.2 s | 0.3 s | 0.3 s | **1.2 s** | 27.7 s (23x) | 23.0 s (19x) |
| ferrocene / SVP | 221 / 763 | 2.4 s | 0.6 s | 0.6 s | **2.4 s** | 42.7 s (18x) | 27.7 s (12x) |
| ferrocene / TZVP | 415 / 1092 | 1.8 s | 0.9 s | 0.9 s | **4.6 s** | — | 73.6 s (16x) |
| penicillin V / SVP | 430 / 1418 | 2.0 s | 0.7 s | 0.6 s | **4.5 s** | 506.5 s (113x) | 262.3 s (58x) |
| penicillin V / TZVP | 858 / 2131 | 3.1 s | 1.4 s | 1.9 s | **15.3 s** | — | — |
| taxol / SVP | 1123 / 3690 | 12.1 s | 2.7 s | 10.9 s | **80.4 s** | — | — |

Reading:

- **There is no like-for-like CPU number.** PySCF has no DF-MP2 gradient.
  - Its analytic MP2 gradient is the conventional one, a different
    approximation, 18-113x slower.
  - Its DF route can produce only the relaxed density, which alone is
    12-58x slower than the whole GPU gradient.
  - A CPU DF-MP2 gradient today means finite differences: 6N energies.
- **The gradient costs 4-8x the GPU DF-MP2 energy.**
- **What the taxol gradient is** (80 s):
  - amplitudes, P and Γ: 27 s, 2.5x the energy's K GEMMs, as the extra
    Γ and P GEMMs make it;
  - the Z-vector: 22.5 s, 17 DF response builds;
  - the DF K cross term: 13.7 s;
  - everything else: under 5 s each.
- **Optimisation rounds** at penicillin V/TZVP: 39.9 s → 19.7 s (Y/Z
  through AO integrals; K cross term by the three-index kernel) → 16.8 s
  (batched P GEMMs) → 15.3 s (fused t̃, E2 from Γ, 2-D GEMMs for P_vv).
  Taxol: out of memory → 111 → 80 s.
- **What is left.**
  - The Z-vector's response builds (one DF J/K each), and the
    K cross term's (pi|P).
  - P_oo as one GEMM after a transpose kernel (now a batched GEMM over
    nv·ni small products, 1.6-1.9 s per five taxol blocks).

### 14.2 P4 — double hybrids (`electrolites.dhdft`, `enable('dhdft')`)

**What it is.** Neither PySCF nor GPU4PySCF has them. `B2PLYP` is a
`KeyError`: the wheel's libxc lacks its double-hybrid entries, and so do the
`HYB_GGA_XC_*` names. `DoubleHybrid(mol, name)` is:

- a GPU RKS with the functional's DFT part (a PySCF xc string);
- then GPU4PySCF's DF-MP2 on its orbitals, scaled per spin component:
  E = E_KS + c_os E_os + c_ss E_ss.

Built in: B2PLYP, B2GP-PLYP, mPW2PLYP, PBE0-DH and PBE-QIDH, with their
literature parameters. Any (xc, c_os, c_ss) works as a custom functional.

**The gradient** is §14.1's code on the RKS. Three things differ from RHF:

- the response in the Z-vector and in every G[·] of the Lagrangian is the
  KS one (`gen_response` with fxc and the scaled exact exchange);
- the K cross term is scaled by a_x;
- a new term, P_rel·V_xc¹[D] (`xc_cross_grad`): the AO derivatives of
  V_xc's basis functions contracted with P_rel, plus those of ρ_D under
  fxc·ρ_P contracted with D. It uses GPU4PySCF's own KS-gradient XC
  kernels, has no grid response (as its KS gradient), and covers LDA and
  GGA.

Meta-GGA, range-separated and NLC parts raise.

**Correctness** (`tests/test_dhdft.py`):

| check | worst |
|---|---|
| B2PLYP/water energy against the CPU recipe (PySCF DF-RKS + 0.27 PySCF DF-MP2, same grid and basis sets) | 1.7e-10 |
| B2PLYP gradient, all 9 components, against Richardson FD on a (99, 590) grid | 2.3e-7 |
| PBE0-DH, frozen core, 4 components | 3.1e-8 |
| a custom LDA double hybrid (0.5 HF + 0.5 Slater, 0.75 VWN5; c_os 0.25, c_ss 0.20), 4 components | 8.4e-8 |

The 2.3e-7 is the KS gradient's own: GPU4PySCF's RKS gradient of the same
DFT part, on the same grid, sits 2.3e-7 from its finite difference too
(grid response). The double-hybrid terms add nothing measurable to it.

**Timed** (DF-RKS, default grids, frozen core):

| system / functional | GPU SCF | GPU DH energy (MP2 part) | **GPU DH gradient** |
|---|---|---|---|
| alanine dipeptide / SVP / B2PLYP | 2.0 s | 0.3 s | **2.0 s** |
| ferrocene / SVP / PBE0-DH | 3.2 s | 0.7 s | **3.1 s** |
| penicillin V / SVP / B2PLYP | 3.1 s | 0.7 s | **7.6 s** |
| penicillin V / TZVP / B2PLYP | 5.3 s | 1.8 s | **16.4 s** |

The KS response makes the Z-vector 2-5x the RHF one: each build also
evaluates fxc on the grid. Everything else is as in §14.1. There is no CPU
double-hybrid gradient to compare with.

### 14.3 S1 — the COSX gate (not built)

§11.1 left S1 at rank 3 on one condition: a GPU seminumerical exchange
would have to beat `fastk`'s exact K at triple-ζ/diffuse sizes. The gate
measured the floor of such a build with the GPU kernel that exists for its
integrals.

- **The build.** K_μν = Σ_g w_g φ_μ(g) Σ_λ A_νλ(g) F_λ(g), with
  A_νλ(g) = (ν|1/|r−g||λ) from GPU4PySCF's `GINTfill_int3c1e` (the PCM/QM-MM
  kernel). It runs device-resident in grid slices, on PySCF's SGX level-2
  grids. The contraction is a batched GEMV plus a GEMM.
- **No screening**, so this is the lower bound of an unscreened sn-K.
- **The K it produces** sits 6e-5 to 2e-4 from the exact K: the expected
  COSX error, which sanity-checks the contraction.

`benchmarks/snk_gate.py`, one A100-80GB:

| system / basis (SGX grid) | nao | grid points | **sn-K build** (of it: the A integrals) | exact K (`fastk`) | ratio |
|---|---|---|---|---|---|
| penicillin V / SVP (pruned) | 430 | 122 576 | 19.4 s (19.1 s) | 0.08 s | 240x slower |
| penicillin V / TZVP (pruned) | 858 | 123 008 | 82.1 s (80.5 s) | 1.09 s | 75x slower |
| penicillin V / TZVPD (pruned) | 1074 | 123 648 | 130.6 s (123.5 s) | 3.14 s | **42x slower** |
| penicillin V / TZVPD (unpruned) | 1074 | 304 952 | 310.9 s (299.6 s) | 3.14 s | 99x slower |
| Ni dithiolene⁻ / TZVP (pruned) | 689 | 67 776 | 31.3 s (29.2 s) | 0.96 s | 33x slower |

**Reading.**

- **The integrals are 95-98 % of the build.** The kernel runs at
  5.8e8 grid-point × pair integrals per second at TZVPD (7.1e10 in 124 s).
- **Even the CPU beats it.** The CPU COSX K build of §11.1 at the same size
  is 8.3 s (116.8 s over 14 builds, 128 cores, screened, P-junction).
- **What would be needed.** A GPU sn-K would have to evaluate those
  integrals more than 40x faster before any screening to tie with `fastk`,
  and more still to win.
- **Verdict.** That is a new kernel project with an uncertain payoff, not
  S1's "a K-contracted kernel on what exists". **S1 moves to §5.4.**
  `fastk` stays the exact-exchange route on the GPU at every size measured,
  diffuse TZVPD included.

### 14.4 What §5 takes from Phase 3

| entry | status | measured |
|---|---|---|
| **P3** rank 4 | **built** | the RI-MP2 gradient PySCF lacks: 1.2-80 s, 4-8x the GPU energy; 12-58x PySCF's relaxed density alone, 18-113x its conventional MP2 gradient; FD to ≤ 6e-10 |
| **P4** rank 4 | **built** | double-hybrid energies (to 1.7e-10 against the CPU recipe) and gradients (FD to the KS gradient's own grid-response floor) |
| **S1** rank 3 | **gate failed → §5.4** | an unscreened GPU sn-K is 33-240x the exact K and 16x the CPU COSX at TZVPD |

## 15. Phase 4, built (2026-10-14/15): on top of the GPU CASSCF, and the independent tracks

All nine Phase 4 items are built; O1's "hard" kernel turned out not to need
a new kernel (15.6).

| file | item | what |
|---|---|---|
| `electrolites/casscf_grad.py` | M6 | single-state DF-CASSCF gradient (`mc.nuc_grad_method()`) |
| `electrolites/sacasscf_grad.py` | M6 | SA-CASSCF gradients and DF non-adiabatic couplings (`mc.nac_method()`) |
| `electrolites/mcpdft_gpu.py` | M8 | MC-PDFT (`MCPDFT(gpu_mc, 'tPBE')`, `CASSCF`, `CASCI`) |
| `electrolites/nevpt2_gpu.py` | M7 | SC-NEVPT2 (`NEVPT(gpu_mc)`) |
| `electrolites/rpa_gpu.py` | P8 | direct RPA (`RPA(gpu_mf)`) |
| `electrolites/gw_gpu.py` | P9 | G0W0-AC (`GWAC(gpu_mf)`) |
| `electrolites/pbc_tdscf.py` | X1 | Γ-point periodic TDA, and the corrected periodic response (D10) |
| `electrolites/ssc_gpu.py` | O2 | NMR spin–spin coupling (`SSC(gpu_mf)`) |
| `electrolites/nmr_uks.py`, `electrolites/giao_jk.py` | O1 | UHF/UKS GIAO shielding; the GIAO two-electron term on the GPU (also used by the RKS path through `fastnmr`) |
| `tests/test_{casscf_gpu,mcpdft_gpu,nevpt2_gpu,rpa_gpu,gw_gpu,pbc_tdscf,ssc_gpu,nmr_uks,giao_jk,nmr}.py` | | 96 checks (17 of them Phase 2's CASSCF), all pass on the login GPU |
| `benchmarks/phase4_bench.py`, `pbc_tda_bench.py`, `ssc_bench.py`, `nmr_uks_bench.py` | | GPU (one warm-up run first) or `--cpu` (PySCF / pyscf-properties) |

Timings: one A100-SXM4-80GB per process, four processes per node sharing its
64 host cores (16 OpenMP threads each), after a warm-up run of the same step
(the cold run is in each log as `*_cold`). The CPU side is the §11 node
(2× EPYC 7763): 32 threads for the CAS-based methods as §13, 128 for the
rest. pyscf-properties (the 2024-11-07 commit `4eee5a4`) is the reference
for the tests and the CPU timings; it is installed in `barw-dev` and pinned
as the `properties` extra in `pyproject.toml` (2026-10-15; during the runs
above it was reached through `PYSCF_EXT_PATH`, the same commit).

### 15.1 M6 — DF-CASSCF gradients, SA gradients and non-adiabatic couplings

**What it is.** `mc.nuc_grad_method()` on a GPU DF-CASSCF from
`casscf_gpu` (single state, or state-averaged with `kernel(state=i)`), and
`mc.nac_method().kernel(state=(i, j))` on a GPU DF-SA-CASSCF.

- **Single state** (`casscf_grad`) is PySCF's `df/grad/casscf.py` term by
  term: the generalised Fock from the CASSCF's own fitted tensor and J/K; h¹
  and S¹ through GPU4PySCF's `_hcore_energy`; the core–core and core–active
  J/K derivative as E_G(D_c + D_a) − E_G(D_a) through its DF
  `jk_energy_per_atom` on the CASSCF's auxiliary basis; the active–active
  ½ Σ Γ_uvwx (uv|wx)_DF through `dfmp2_grad`'s three-index derivative kernel
  with Γ^P_uv = ½ Σ Γ_uvwx c^P_wx. No response: the CASSCF is variational.
- **State-averaged** (`sacasscf_grad`): PySCF's Lagrangian
  (`grad/sacasscf.py`) unchanged as an algorithm, run on CASSCF objects that
  carry the GPU mixin, so its Hessian-vector products, J/K and σ are the
  GPU ones; the three derivative contractions (`grad_elec` with the
  generalised Fock over all rows, `Lorb_dot_dgorb_dx`, `Lci_dot_dgci_dx`)
  are GPU ports of PySCF's DF ones, the bilinear J/K terms by polarisation.
- **NACs**: **PySCF has none with density fitting** (`nac/sacasscf.py` is
  exact-integral only). Here: PySCF's NAC Lagrangian on the DF objects, the
  transition-density "core" term and the CSF term (`use_etfs`,
  `mult_ediff` as PySCF).
- Found on the way `[X]`: the GPU CASSCF's `get_fock` (used by NEVPT2 and
  the gradients) went through the host mean field's exact J/K, not the
  CASSCF's DF one: 2e-5 Eh off a DF-NEVPT2. Fixed (`casscf_gpu._get_fock`).
  GPU4PySCF's `factorize_dm` fails on an exactly zero transition density
  (symmetry-forbidden pairs): the J/K derivative of a ~0 density is now 0.

**Correctness** (`tests/test_casscf_gpu.py`, 9 new checks):

| check | worst |
|---|---|
| N2 CAS(6,6), O2 triplet CAS(6,8): gradient against PySCF DF-CASSCF on the same orbitals/CI | 7.0e-11 |
| N2 SA-3 CAS(6,6), states 0 and 1, against PySCF's DF-SA gradient | 8.3e-11 |
| LiH SA-2 NAC ⟨1\|d0/dR⟩, with and without ETFs, against PySCF's NAC Lagrangian evaluated with the DF pieces (the reference PySCF cannot run directly) | 8.7e-11 relative |
| N2 CAS(6,6) dE/dz against a Richardson finite difference of the GPU energy | 1.9e-7 (the CASSCF's own convergence) |
| CASCI and exact-integral CASSCF gradients raise (not built) | — |

**Timed** (DF, def2-SVP; CPU: PySCF `df/grad/casscf` / `grad/sacasscf` /
`nac/sacasscf`, 32 threads; single-state CPU runs start from the GPU's
converged orbitals, so only the gradient is compared):

| system, CAS | nao | GPU CASSCF | **GPU gradient** | CPU gradient | ratio |
|---|---|---|---|---|---|
| p-benzyne (10,10) | 104 | 8.1 s | **0.46 s** | 0.78 s | 1.7x |
| Ni dithiolene⁻ (10,9) | 327 | 494 s | **2.86 s** | 20.7 s | 7.2x |
| Cu macrocycle²⁺ (10,9) | 515 | 109 s | **5.71 s** | 51.7 s | 9.1x |
| p-benzyne (10,10) SA-2, state 0 | 104 | 7.9 s | **2.54 s** | 20.4 s | 8.0x |
| Ni dithiolene⁻ (10,9) SA-3, state 0 | 327 | 125 s | **29–39 s** | — | — |
| p-benzyne (10,10) SA-2 NAC ⟨1\|d0/dR⟩ | 104 | 35.7 s | **9.5 s** | 45.4 s | 4.8x |

Reading:

- The single-state gradient is 7–9x the CPU node on the two TMCs and
  1.7x on the 104-AO organic (where both sides take under a second), and
  cheap next to the CASSCF it follows (0.6–6 % of it).
- The SA gradient and the NAC are PySCF's Lagrange CG on the host (its
  orbital/CI Hessian-vector products call the GPU J/K and σ per iteration),
  hence the smaller gain and the run-to-run spread on a node whose host
  cores are shared by four processes (Ni SA-3: 29 s cold, 39 s warm).
  Moving `lagrange.Gradients`' CG and `gen_g_hop` to the device is §13.5's
  "M4 proper", which these inherit.

### 15.2 M8 — MC-PDFT

**What it is.** PySCF 2.13's `mcpdft` class put on top of a GPU
CASSCF/CASCI (`MCPDFT(gpu_mc, 'tPBE')`; `mcpdft_gpu.CASSCF/CASCI(gpu_mf,
ot, ncas, nelecas)`), with its two host pieces replaced:

- `energy_mcwfn`: PySCF's expression with J and K from the CASSCF's own GPU
  J/K;
- `energy_dft`: the on-top energy on the device on the very grid PySCF
  would use: AO values per block, ρ_α/β and their gradients, the on-top pair
  density Π from one GEMM per block over the active pairs, the translation
  ρ_α,β = ρ/2 (1 ± ζ), ζ = (1 − 4Π/ρ²)^½ (with its gradient for GGAs),
  and GPU4PySCF's libxc evaluation. Translated LDA/GGA functionals and
  their global hybrids (`tPBE0`); fully translated (`ft`) and meta-GGA
  on-top functionals fall back to PySCF's host loop.
- State averaging is PySCF's (`state_average_` on the MC-PDFT object).

**Correctness** (`tests/test_mcpdft_gpu.py`, 7 checks): tLDA, tPBE,
tBLYP, tPBE0 on N2 CAS(6,6), tPBE on O2 triplet from ROHF orbitals, every
state of an SA-3: all ≤ 9.1e-13 Eh from PySCF on the same orbitals and CI;
`CASSCF(...).run()` makes no host E_ot call.

**Timed** (one MC-PDFT energy on CASCI orbitals; CPU 32 threads):

| system, CAS | nao | **GPU** | CPU | ratio |
|---|---|---|---|---|
| Ni dithiolene⁻ (10,9), tPBE | 327 | **0.15 s** | 1.55 s | 10x |
| Cu macrocycle²⁺ (10,9), tPBE | 515 | **0.58 s** | 4.72 s | 8.1x |

The first timings were 2.0–2.8x: two thirds of the GPU energy was PySCF's
host grid build, which its `energy_tot` repeats on every call (it resets
the on-top functional). The device grid is now cached per molecule and grid
setting (0.69 → 0.23 s on the login node at Ni). MC-PDFT is one J/K and one
grid pass, so the absolute saving is seconds; what matters more is that the
energy no longer sends the CASSCF back to the host.

### 15.3 M7 — SC-NEVPT2

**What it is.** `NEVPT(gpu_mc)` is PySCF's `mrpt.NEVPT` with its heavy
pieces swapped for device ones:

- **The 3-RDM and the 4-RDM×ERI contractions**, PySCF's host C kernels
  `make_dm123('FCI3pdm_kern_sf')` and `_contract4pdm('NEVPTkern_*')`. The
  4-RDM is never formed. Identified numerically against PySCF:
  f3ca[0..5] = Σ (ki|5j) ⟨E01 E23 E4j Eki⟩, f3ac[0..5] = Σ (ik|j4)
  ⟨E01 E23 Ej5 Eik⟩. All three six-index tensors are ⟨T_10| E_23 |V_45⟩ =
  ⟨E_32 T_10|V_45⟩ with T_pq = E_pq|c⟩ and V ∈ {T, Σ_j E_4j W_aj,
  Σ_j E_j5 W_aj}, W_aj = Σ_ki (ki|aj) T_ki. E_rs is applied by its α and β
  excitation lists (two raw kernels, no atomics: each map is injective),
  once per (r, s) to blocks of T, then one GEMM against each V set.
  N_det·n²·(1 + 2) vectors are held at once: at CAS(14,14) (11.8 M
  determinants) 55 GB, which fits an 80 GB card since W is built one column
  at a time and the V sets are not stacked into a copy (the first build ran
  out of memory there).
- **The integrals** on a GPU DF CASSCF/CASCI (ppaa, papa, pacv, the core
  Fock) from its fitted tensor, and **every subspace's core/virtual
  contraction** (S_r, S_i, S_ijrs from the fitted (cv|Q), S_ijr, S_rsi,
  S_rs, S_ij, S_ir) as device GEMMs/einsums; the active-space
  intermediates (a3…a25, ncas⁴–⁶) stay PySCF's. The first version left the
  last five spaces on the host: 3.2 of 3.8 s at ferrocene (10,10); now
  0.75 s in all.

**Correctness** (`tests/test_nevpt2_gpu.py`, 8 checks): dm1/dm2/dm3/f3ca/f3ac
against PySCF's kernels on random CI vectors and ERIs, CAS(4,(2,2)) to
CAS(8,(4,4)), ≤ 8e-16; NEVPT2 energies of a CPU CASCI with exact
integrals, of GPU DF CASCI (6,6)/(10,10) and DF CASSCF (6,6) against PySCF's
DF-NEVPT2 on the same orbitals and CI: ≤ 1.5e-13 Eh.

**Timed** (CASCI on RHF orbitals; CPU PySCF 32 threads):

| system, CAS | N_det | **GPU** | CPU | ratio |
|---|---|---|---|---|
| p-benzyne (10,10) | 63 504 | **0.35 s** | 8.0 s | 23x |
| p-benzyne (12,12) | 853 776 | **7.2 s** | 143.3 s | 20x |
| p-benzyne (14,14) | 11.8 M | **209 s** | 3201 s | 15x |
| ferrocene (10,10) | 63 504 | **0.51 s** | 12.4 s | 24x |

The (14,14) step is the 4-RDM contraction: 2·n⁶·N_det·3 ≈ 5e14 flops of
GEMM plus n⁴ excitation sweeps over 18 GB of T vectors.

### 15.4 P8 → P9 — direct RPA and G0W0

**RPA** (`rpa_gpu.RPA(gpu_mf)`): PySCF's `gw.rpa.RPA` re-reads the (ov|P)
tensor from HDF5 at every one of its 40 imaginary frequencies. Here the
fitted B^P_ia (GPU4PySCF's bdiv integrals, Cholesky-fitted metric) stays on
the device; per frequency one SYRK (1 − Π = 1 + XᵀX with
X = |χ0|^½ B, positive definite) and a Cholesky log-determinant. E_HF is
the exact-exchange energy of the reference orbitals with the same fitting.
The auxiliary basis is PySCF's choice: the SCF's own on a density-fitted
reference, mp2fit otherwise (the first build always used mp2fit, so a DF
reference gave a different number from PySCF's; fixed, and tested).

**G0W0-AC** (`gw_gpu.GWAC(gpu_mf)`) is PySCF's `gw.gw_ac.GWAC` with three
host pieces on the device: L^P_pq (GPU integrals and fitting), the
frequency loop of `get_sigma` (per point one SYRK for Π, one (1 − Π)⁻¹, one
GEMM with the requested orbitals' L, two small GEMMs into Σ), and V_xc /
Σ_x from the GPU SCF's own J/K/XC. The Padé continuation and the
quasiparticle solve are PySCF's.

**Correctness**: RPA E_corr and E_HF to ≤ 2.7e-12 Eh against PySCF on the
same orbitals (water PBE/HF, glycine PBE, with and without frozen core, a
DF reference) (`tests/test_rpa_gpu.py`, 8 checks). Σ_c(iω) to 9.8e-17;
HOMO−2…LUMO+2 quasiparticle energies to ≤ 5.8e-7 Eh (`tests/test_gw_gpu.py`,
4 checks). The QP gate is 1e-6 because the Padé continuation is
ill-conditioned: rotating PySCF's own auxiliary basis by a random
orthogonal matrix, an exact invariance, moves its water QP energies by
1.7e-7.

**Timed** (PBE/def2-SVP reference, DF; CPU PySCF 128 threads):

| system / basis | nao | **GPU** | CPU | ratio |
|---|---|---|---|---|
| RPA penicillin V / SVP | 430 | **1.53 s** | 22.6 s | 15x |
| RPA penicillin V / TZVP | 858 | **4.96 s** | 30.9 s | 6.2x |
| RPA taxol / SVP | 1123 | **41.5 s** | — | — |
| G0W0 alanine dipeptide / SVP (6 orbitals) | 200 | **0.73 s** | 5.6 s | 7.7x |
| G0W0 penicillin V / SVP (6 orbitals) | 430 | **4.05 s** | 51.3 s | 12.7x |

### 15.5 X1 — Γ-point periodic TDA, and D10

**What it is.** `pbc_tdscf.TDA(gpu_cell_mf)` for a GPU4PySCF Γ-point RKS or
RHF, singlet and triplet: PySCF's `pbc.tdscf.rhf.TDA` operator — the
molecular TDA with the exchange evaluated at `exxdiv=None` and the orbital
energies from that Fock — built on the GPU periodic SCF's own pieces,
A z = (ε_a − ε_i) z + C_oᵀ v¹[D] C_v with D = 2 C_o z C_vᵀ and
v¹ = f_xc,singlet|triplet[D/2] + (J[D] if singlet) − ½ a_x K[D].

- `pbc_tdscf.gen_response(mf, singlet, hermi)` takes any number of
  densities: the J and f_xc see the symmetric part, K the full density
  (FFT exchange in groups that fit memory). The Γ-point f_xc is batched:
  per grid block one GEMM for every density's ρ¹ and one batched GEMM for
  the potentials (GPU4PySCF's `nr_rks_fxc` loops densities and einsums per
  block).
- The Davidson is `stability._davidson` with PySCF's residual criterion
  (√conv_tol) and starting vectors on every e_ia degenerate with the
  nstates-th lowest. Converging to 1e-6 residual instead took 70 products
  where 24 do (C16 PBE: 25.7 → 3.7 s on the login GPU); converging loosely
  from nstates + 1 unit vectors missed one of diamond's triply degenerate
  roots (0.43 eV wrong) — hence the degenerate-aware start.
- **D10** (§3.3) is fixed in `electrolites.fixes`: GPU4PySCF's Γ-point
  `RKS.gen_response(singlet=True)` passed `singlet` into `nr_rks_fxc`'s
  `fxc` slot, `singlet=False` dropped the triplet f_xc altogether, and both
  took one density. Both now go to `pbc_tdscf.gen_response` (PySCF's
  response to ≤ 4.4e-12 relative). The k-point `KRKS` version has the same
  argument bug and now raises for `singlet` not None (X2 is not built);
  `singlet=None` (SOSCF) is upstream's in both.

**Correctness** (`tests/test_pbc_tdscf.py`, 12 checks): diamond/GTH-DZV,
LDA, PBE, PBE0 and HF, singlet and triplet, lowest four roots against
`pyscf.pbc.tdscf.TDA(mf.to_cpu())`: ≤ 2.8e-7 eV. D10's response against
PySCF's for PBE and PBE0, singlet and triplet: ≤ 4.4e-12.

**Timed** (diamond supercells, GTH-DZVP, PySCF's default mesh unless noted,
five roots, conv_tol 1e-5; CPU PySCF 128 threads):

| cell, functional | nao | mesh | GPU SCF | **GPU TDA** | CPU TDA |
|---|---|---|---|---|---|
| C2, PBE0 | 26 | default | 3.3 s | **2.0 s** | 4.7 s |
| C16, PBE | 208 | 94³ | 10.5 s | **5.0 s** | killed (out of memory, 512 GB node) |
| C16, PBE0 | 208 | 60³ | 107 s | **78 s** | killed (out of memory) |
| C54, PBE | 702 | 141³ | 47.9 s | **63.5 s** | stopped after 34 min |

- The PBE0 cost is GPU4PySCF's FFT exchange (its SCF takes 107 s on the
  same cell); the C16 PBE0 run needed a reduced mesh because GPU4PySCF's
  FFT K for that cell runs out of memory in the SCF itself at the default
  94³ mesh.
- There is no CPU number beyond C2: PySCF's own periodic TDA was killed by
  the out-of-memory handler on C16 (both functionals) and was stopped after
  34 minutes on C54.

### 15.6 O1 — the GIAO two-electron term on the GPU, and UKS NMR

**The GIAO two-electron term needs no new kernel.** GPU4PySCF (and
pyscf-properties) form the first-order GIAO Coulomb and exchange from
libcint's `int2e_ig1` on the host. That term is what §5.1 measured as the
NMR remainder after `fastnmr`, and here it was 98 % of a GPU UKS NMR run at
42 atoms and 914 of 930 s at taxol. Two facts make it a plain J/K problem:

- libcint's operator is (g_x i j|k l) = −½ [(R_i − R_j) × (i r j|k l)]_x
  (checked on `int1e_igovlp` to 3e-16, and on the result below);
- r χ_j = (r − R_j) χ_j + R_j χ_j, and (r − R_j)_k χ_j is a Cartesian
  Gaussian of angular momentum l+1 on the same centre with the same
  exponents and coefficients (rescaled by libcint's s/p factors, and once
  per shared coefficient block).

So `giao_jk` builds a **shifted basis** (every shell's l + 1), concatenates
it with the (Cartesian) original, and takes the GIAO J and K as blocks of
ordinary GPU4PySCF direct J/K builds with the density on the original block:
J^g = −½[(R_i − R_j) × M + (R_i × R_j) J] with M_k = (i, x_k j|D); K^g from
one four-density K build (D and D·R_a, a = x, y, z), see the module
docstring. It equals `int2e_ig1` to ≤ 1.4e-13 relative for s…f bases
(`tests/test_giao_jk.py`: cc-pVDZ, def2-SVP d→f, def2-TZVP f→g, one and two
spin densities), and the shieldings to ≤ 4.2e-12 ppm
(`tests/test_nmr.py`). It is used by:

- **the RKS shielding**: `fastnmr` now also patches `shielding.get_vxc`
  (K only for hybrids; `FASTNMR_HOST2E=1` keeps the host term, J-only for
  pure functionals, which alone saves 30 % of that term);
- **UKS NMR** (`nmr_uks.NMR(gpu_uks)`): pyscf-properties' `nmr.uhf/uks`
  (GIAO gauge). GPU4PySCF's shielding is closed-shell only (a ValueError on
  UKS). Here: the spin-resolved GIAO XC matrix on the device (`fastnmr`'s
  regrouped GEMM with the spin-polarised kernel, one grid pass for both
  spins), the GIAO J of the total density once and K per spin
  (`giao_jk`), and the coupled equations with S¹ (pyscf's `ucphf`
  `solve_withs1`: occupied–occupied −S¹/2, Krylov in the virtual–occupied
  block) on the device with `mf.gen_response(hermi=2)`. Pure functionals
  are uncoupled, as in pyscf-properties.

**Found on the way** `[X]`:

- **pyscf-properties' UHF/UKS NMR fails for every open-shell hybrid or HF
  reference**: its `uhf.gen_vind` `hstack`s (nset, nmo, nocc_α) with
  (nset, nmo, nocc_β), which raises whenever nocc_α ≠ nocc_β. The test
  reference is the same function with the blocks flattened first.
- **GPU4PySCF's Krylov solver stops near a 1e-6 relative residual whatever
  `tol`**: it ends when a new vector's squared norm falls below its absolute
  `lindep` (1e-13). The UHF water CPHF residual was 2.6e-5 against
  pyscf's 2.3e-7. `nmr_uks.krylov_refined` adds iterative refinement
  (re-solve for the residual scaled to unit norm): 4e-13. SSC uses it too.
- `cupy.einsum` with three operands materialises the full outer product
  (no pairwise path): 'xpq,pi,qj->xij' over (3, nao, nao) ran out of memory
  at 42 atoms. All such contractions here are matmul chains.

**Correctness** (`tests/test_nmr_uks.py`, 8 checks): OH radical (UHF, LDA,
PBE, B3LYP), CH3 radical (PBE, B3LYP) against pyscf-properties: uncoupled
cases ≤ 2.7e-13 relative, coupled ≤ 4.5e-7 (the reference's own CPHF
residual); closed-shell water UKS against GPU4PySCF's RKS shielding:
4.2e-13 (PBE), 5.8e-7 (B3LYP, GPU4PySCF's CPHF).

**Timed** (def2-SVP; GPU: whole shielding, all nuclei, the GIAO 2e term on
the device, against the same GPU run with the host term (16 threads, the
GPU node's share); CPU: pyscf-properties, 128 threads):

| | system | nao | **GPU** | GPU, host 2e term | CPU | ratio to CPU |
|---|---|---|---|---|---|---|
| RKS PBE | glycine | 95 | **1.36 s** (host term: < 150 AOs) | 1.31 s | 2.48 s | 1.8x |
| RKS PBE | alanine dipeptide | 200 | **1.81 s** | 4.46 s | 5.96 s | 3.3x |
| RKS PBE | penicillin V | 430 | **11.8 s** | 31.9 s | 17.1 s | 1.4x |
| RKS PBE | taxol | 1123 | **87.5 s** | 885 s | — | — |
| RKS B3LYP | alanine dipeptide | 200 | **3.17 s** | 5.41 s | 7.41 s | 2.3x |
| RKS B3LYP | penicillin V | 430 | **19.2 s** | 38.1 s | 27.2 s | 1.4x |
| RKS B3LYP | taxol | 1123 | **199 s** | — | — | — |
| UKS PBE (cation radical) | glycine⁺ | 95 | **1.29 s** (host term) | 1.26 s | 2.59 s | 2.0x |
| UKS PBE | alanine dipeptide⁺ | 200 | **1.88 s** | 4.50 s | 7.77 s | 4.1x |
| UKS PBE | penicillin V⁺ | 430 | **11.0 s** | 32.5 s | 24.6 s | 2.2x |
| UKS PBE | taxol⁺ | 1123 | **79.6 s** | — | — | — |
| UKS B3LYP | alanine dipeptide⁺ | 200 | **4.01 s** | 6.55 s | 11.0 s | 2.7x |
| UKS B3LYP | penicillin V⁺ | 430 | **27.9 s** | 47.0 s | 45.7 s | 1.6x |
| UKS B3LYP | taxol⁺ | 1123 | **352 s** | — | — | — |

Reading:

- **Against the GPU node's own host term** (what GPU4PySCF does today),
  the device GIAO term is 2.5–2.9x at penicillin V and **10x at taxol**
  (RKS PBE: 885 → 87.5 s); below 150 AOs the host term is kept (the
  shifted-basis J has a fixed per-class overhead, glycine 1.7 s against
  1.3 s on the host).
- **Against a whole CPU node** (pyscf-properties at 128 threads) the GPU
  shielding is 1.4–4.1x: the GIAO J/K remain direct-integral builds on a
  3.3x larger basis with l + 1, the costliest integrals GPU4PySCF's
  engine evaluates. The (shifted, shifted) pairs are already dropped
  (23 → 13.6 s for the penicillin V J on the login GPU); a J/K kernel
  specialised to the (original, shifted) bra pairs, or a DF route for the
  GIAO J, would be the next step.
- UKS B3LYP at taxol spends 89 s in the coupled solve (two spins, a
  four-density GIAO K per spin, and the K response).

### 15.7 O2 — NMR spin–spin coupling

**What it is.** `ssc_gpu.SSC(gpu_mf)`: pyscf-properties' RHF/RKS
`SpinSpinCoupling` (non-relativistic, Chem. Rev. 99, 293) with its options
(`nuc_pair`, `with_fc`, `with_fcsd`, `cphf`), returning the reduced
couplings and the isotropic K and J (Hz). GPU4PySCF has none. Per nucleus
pair: DSO, PSO, and FC or FC+SD.

- **DSO**: −tr D ⟨r_A r_B / r_A³ r_B³⟩ for **all pairs from one GEMM** over
  the Becke grid, F^T diag(ρw) F with F_g,(A,x) = (r − R_A)_x/|r − R_A|³
  (`dso='grid'`, default). It agrees with pyscf-properties' 30-point radial
  quadrature (one 3c1e integral per pair on the host, `dso='exact'`, also
  available) to that quadrature's own ~1e-5 relative error: grid levels 3,
  5 and 7 all land at 1.0–1.2e-5 of it, i.e. 3e-5 Hz.
- **PSO**: the singlet imaginary CPHF (`hermi=2`, only −a_x/2 K survives)
  for 3·N right-hand sides at once; **FC**: the triplet CPHF for N
  right-hand sides (h¹ from the AO values at the nuclei); **FC+SD**: the
  triplet CPHF for 9·N components of `int1e_sa01sp`. All through
  `mf.gen_response` (J/K and the triplet f_xc on the device), densities in
  groups of 48 (GPU4PySCF's K failed in cuTENSOR with 339 at once), and
  `krylov_refined` to a 1e-6 relative residual (pyscf's own level; a third
  of the cost of 1e-9). The one-electron operators are host libcint, one
  set per nucleus.

**Found on the way** `[X]`: pyscf-properties' `make_pso` reshapes the PSO
response by the first atoms of `nuc_pair` while it was solved for the
second: a pair list whose two atom sets differ in size raises.

**Correctness** (`tests/test_ssc_gpu.py`, 12 checks): water/cc-pVDZ HF,
B3LYP, PBE and a 3-pair glycine/def2-SVP DF-B3LYP subset, FC and FC+SD,
against pyscf-properties on the same SCF: ≤ 3.1e-6 relative with the exact
DSO, ≤ 3.6e-6 with the grid DSO. The 2e-6 is pyscf's: a dense solve of the
same FC response puts its CPHF at 1.1e-6 and this code's at 2.6e-7.

**Timed** (B3LYP/def2-SVP, all pairs, FC; CPU pyscf-properties 128 threads):

| system | atoms / pairs | nao | **GPU** | CPU | ratio |
|---|---|---|---|---|---|
| glycine | 10 / 45 | 95 | **0.47 s** | 7.6 s | 16x |
| alanine dipeptide | 22 / 231 | 200 | **2.06 s** | 61.5 s | 30x |
| penicillin V | 42 / 861 | 430 | **22.5 s** | 1507 s | 67x |
| penicillin V, FC+SD | 42 / 861 | 430 | **99.6 s** | stopped after 57 min | > 34x |
| taxol | 113 / 6328 | 1123 | **1102 s** | — | — |

The GPU time is the two CPHF solves (penicillin V: PSO 13.9 s, FC
8.5 s; DSO 0.1 s); per iteration they are 3·N (PSO) and N (FC)
direct K builds, plus the triplet f_xc for FC. With a DF reference they
are slower, not faster (penicillin V: 63 s against 22.5 s), as GPU4PySCF's
DF K costs nocc·nao²·naux per density. The taxol run refines both solves
once (the first ends above 3e-6); without refinement it was 722 s.

### 15.8 What is left

- **M6/M7/M8 inherit §13.5's host loops.** The SA gradient's and the NAC's
  Lagrange CG (PySCF's `lagrange.Gradients` with `gen_g_hop` products) is
  host Python around GPU J/K and σ, hence 5–8x where the single-state
  gradient is a GPU-only path. CASCI gradients (a Z-vector) and
  exact-integral CASSCF gradients raise.
- **NEVPT2** at CAS(14,14) holds 3·n²·N_det vectors (55 GB); CAS(16,16)
  (N_det 1.6e8) would need the T/V sets blocked over the second index and
  re-applied, not built. QD-NEVPT2 and the PT2 of a state-averaged CASSCF
  per root are PySCF's code on the same pieces (not timed).
- **MC-PDFT**: fully translated (`ft`) and meta-GGA on-top functionals use
  PySCF's host loop; MC-PDFT gradients are not built.
- **GW**: only the diagonal analytic-continuation route
  (`fullsigma=False`, closed shell) is on the device; the Padé fit and QP
  solve are PySCF's; the contour-deformation and full-frequency GW are not.
- **X1**: Γ point only, RKS/RHF only (UKS TDA, TDDFT/RPA, oscillator
  strengths with the GTH velocity-gauge commutator and range-separated
  hybrids are not built). **X2** (k-points) not started; D10's k-point
  half now raises instead of returning a wrong response.
- **O1**: the shifted-basis J costs about 13x a plain J build of the same
  molecule (penicillin V, login GPU: 23 s against 1.8 s; the concatenated
  basis is 3.3x larger and carries l + 1); dropping the (shifted, shifted)
  pairs brought it to 13.6 s, and against a whole CPU node the GPU
  shielding gains 1.4–2.2x at 42 atoms. A J/K specialised to the
  (original, shifted) bra pairs, or a fitted GIAO J, is the next step.
  Range-separated hybrids raise (as GPU4PySCF's RKS path).
- **O2**: the CPHF solves are 3·N + N direct K builds per iteration; at
  taxol (339 + 113 right-hand sides) that is the whole 1102 s — a
  low-rank (occupied-factorised) K for transition densities would be the
  next step. Spin-dipole-only, UHF/UKS SSC and relativistic SSC are not
  built.

### 15.9 What §5 takes from Phase 4

| entry | status | measured |
|---|---|---|
| **O1** rank 5 | **built** (UKS NMR; the GIAO two-electron term on the GPU without a new kernel) | GIAO J/K equal to `int2e_ig1` to 1e-13; NMR shielding 10x the GPU node's host-term path at taxol, 1.4–4.1x a whole CPU node (pyscf-properties) at 22–42 atoms; UKS shielding (GPU4PySCF has none) |
| **O2** rank 5 | **built** | spin–spin couplings 16–67x pyscf-properties (penicillin V: 22.5 s against 1507 s), its numbers to its own CPHF accuracy |
| **X1** rank 6 | **built** (Γ, RKS/RHF TDA; D10 fixed); X2 open | PySCF's excitation energies to 3e-7 eV; C54 diamond in 64 s where PySCF's CPU TDA does not finish (C16: out of memory) |
| **M6** rank 7 | **built** (single-state, SA, DF NACs PySCF lacks) | 7–9x the CPU node per gradient on the TMCs; SA gradient 8x and NAC 4.8x (host Lagrange CG) |
| **M8, M7** rank 8 | **built** | MC-PDFT 8–10x; NEVPT2 15–24x, CAS(14,14) in 209 s against 3201 s |
| **P8, P9** rank 9 | **built** | RPA 6–15x; G0W0 8–13x; both to PySCF's numbers (1e-12 / its Padé conditioning) |

## 16. Phase 5, built (2026-10-15): the host loops, k-points, and the glue

| file | item | what |
|---|---|---|
| `electrolites/casscf_orb.py` (+ `casscf_gpu.py`, `fci_gpu.py`) | M4 | the CASSCF orbital step on the device; the SA-gradient/NAC Lagrange products; RDM reuse, device FCI diagonal and S² |
| `electrolites/pbc_tdscf.py` (`KTDA`) | X2 | k-point TDA at kshift 0 |
| `electrolites/pbc_stability.py` | X3 | periodic RHF/RKS internal and RHF→UHF stability, Γ and k |
| `electrolites/qmmm_hess.py` (+ `guards.py`) | V2 | the QM/MM Hessian (it raised since Phase 0) |
| `electrolites/fixes.py` | V3 | Gaussian MM charges in the QM/MM energy and gradients |
| `electrolites/polar_gpu.py` | O3 | static and frequency-dependent polarizability, RHF/RKS and UHF/UKS |
| `electrolites/ir_uks.py` | O3 | IR intensities for UHF/UKS |
| `electrolites/cubegen_gpu.py` | T1 | density / orbital / MEP cube files |
| `tests/test_{pbc_ktda,pbc_stability,qmmm_hess,polar_gpu,ir_uks,cubegen_gpu}.py`, additions to `test_fixes`, `test_guards`, `test_casscf_gpu` | | all pass |
| `benchmarks/phase5_bench.py` | | GPU (warm-up first) or `--cpu` |

V5 was built and dropped (16.6). pyscf-properties is now installed in
`barw-dev` and declared as the `properties` extra (`pyproject.toml`, pinned
to `4eee5a4`).

### 16.1 M4 — the CASSCF orbital step on the device

§13 left PySCF's one-step driver's inner work on the host; §15 found the SA
gradient and NACs bound by the same code. Now on the device, term for term
(`casscf_orb`, equal to PySCF's to ≤ 3e-14 relative on the same inputs;
`ELECTROLITES_HOST_ORB=1` restores PySCF's):

- `gen_g_hop`: the 2-RDM-contracted Hessian blocks (hdm2, nmo²·ncas²) from
  two GEMMs over the whole ppaa/papa instead of a Python loop over orbitals;
  the gradient, the diagonal and the AH product `h_op` with every operand
  resident (only PySCF's packed nmo² vectors cross to the host);
- the AH step's two-density J/K from **factored densities**
  (D = X Yᵀ + Y Xᵀ, K = Σ_P (L_P X)(L_P Y)ᵀ + T): the eigen-decomposition
  path's rank-dependent buffers had made every call a fresh device
  allocation — 10.6 of 24 s at Ni dithiolene⁻ (profiled on a compute node);
- `gorb_update`, `update_casdm`, `solve_approx_ci` (the CI response
  subspace on the device);
- `newton_casscf.gen_g_hop` (the coupled orbital–CI products of the SA
  gradient's and the NACs' Lagrange equations);
- the RDMs of the last CI vector are reused: PySCF's driver builds them for
  the same vector in `update_casdm` and again in `gorb_update` (85 builds in
  12 macro-iterations at CAS(14,14), a third of the run);
- the FCI diagonal (`make_hdiag`, occupation-matrix GEMMs) and S² (one
  device CSR matrix built once per space; PySCF's `contract_ss` rebuilds its
  string maps per call and was 3.7 of 7.4 s of a `fix_spin_` NAC).

**Timed** (A100, DF, def2-SVP; s per macro-iteration; CPU node from §13.3):

| system, CAS | §13 GPU | host orbital step (now) | **device orbital step** | CPU node | **ratio** |
|---|---|---|---|---|---|
| p-benzyne (10,10) | 0.35 | 0.33 | **0.17** | 5.47 | **32x** |
| p-benzyne (14,14) | 4.09 | 4.42 | **3.07** | 35.8 | **12x** |
| Ni dithiolene⁻ (10,9) | 2.16 | 2.16 | **1.23** | 42.9 | **35x** |
| Ni dithiolene⁻ (14,13) | 6.27 | 5.78 | **3.81** | 97.4 | **26x** |
| Cu macrocycle²⁺ (10,9) | 4.09 | 4.63 | **2.61** | 155.5 | **60x** |

and the Lagrangian-bound steps of §15.1:

| step | §15 | **now** | CPU (§15) | ratio |
|---|---|---|---|---|
| p-benzyne (10,10) SA-2 gradient | 2.54 s | **2.04 s** | 20.4 s | 10x |
| Ni dithiolene⁻ (10,9) SA-3 gradient | 29–39 s | **18.6 s** | — | — |
| p-benzyne (10,10) SA-2 NAC | 9.5 s | **3.1 s** | 45.4 s | 15x |

The (14,14) macro-iteration is now the FCI itself (σ and the 1-/2-RDMs of
11.8 M determinants). The Ni SA-3 gradient's remainder is GPU4PySCF's DF
J/K gradient (`_jk_energy_per_atom`, 6.9 s) and the Lagrange CG's J/K.

### 16.2 X2 → X3 — k-point TDA and periodic stability

**X2** (`pbc_tdscf.KTDA(gpu_kmf)`): PySCF's `pbc.tdscf.krhf.TDA` at
kshift 0 for a GPU KRKS/KRHF — transition densities k-blocked on the
device, the response with the SCF's `exxdiv` set to None as PySCF does,
one J and one K call for all trial vectors (the k-point FFT exchange
takes a stack: 33.4 → 5.7 s for six densities at 2×2×2), a complex
Hermitian block Davidson.

- The multigrid J takes Hermitian densities only, so J of a transition
  density is J[H₁] + i J[H₂] with D = H₁ + i H₂ (both Hermitian).
- On a Γ-only k-set, GPU4PySCF's fxc matrix cannot mix real AOs with a
  complex density; fxc is linear, so Re and Im go separately.
- The Davidson starts from at least 3·nstates unit vectors and every
  near-degenerate partner: fewer converged PBE0 on a 2-k diamond onto a set
  missing two roots (0.35 eV off).

Correctness (`tests/test_pbc_ktda.py`, 10 checks): diamond/GTH-DZV, 1, 2
and 4 k-points, PBE/PBE0/HF, singlet and triplet, against PySCF's KTDA:
≤ 4.9e-7 eV.

**X3** (`pbc_stability.stability(gpu_mf)`): PySCF's `pbc.scf.stability`
`rhf_internal` / `rhf_external` Hessian products on the device, Γ and
k-points (GPU4PySCF's own SOSCF response for internal, `pbc_tdscf`'s
triplet response for external). The Davidson starts from a random vector
plus the 8 lowest diagonal elements and their degenerate partners: unit
vectors alone converged onto a higher root (Γ RHF→UHF: −0.008 for the
true −0.129; a 2-k internal Hessian whose lowest vector lies in a block
no low-e_ia vector touches). Found on the way `[X]`: **PySCF's k-point KS
external stability fails**: it asks for a hermi=1 response and
`nr_rks_fxc_st` asserts hermi == 0.

Correctness (`tests/test_pbc_stability.py`, 8 checks): the internal and
RHF→UHF Hessians element-wise against PySCF's on the same orbitals (Γ PBE
and HF, 2 k-points PBE0 and HF) ≤ 9e-10 relative, and the drivers' lowest
eigenvalue equal to the dense one; also at 2×2×2 k-points.

**Timed** (diamond primitive cell, GTH-DZVP, 5 roots, conv_tol 1e-5):

| | k-mesh | GPU SCF | **GPU** | CPU (128 thr) |
|---|---|---|---|---|
| KTDA PBE | 2×2×2 | 4.3 s | **2.9 s** | 90.4 s (31x) |
| KTDA PBE | 3×3×3 | 4.3 s | **8.1 s** | — |
| KTDA PBE0 | 2×2×2 | 8.4 s | **8.3 s** | 1112 s (134x) |
| KTDA PBE0 | 3×3×3 | 46 s | **399 s** | — |
| internal stability PBE0 | 2×2×2 | 7.1 s | **68 s** | > 50 min (stopped) |

The PBE0 cost is the k-point FFT exchange (GPU4PySCF's; 27 k-points ×
27 k-points per density at 3×3×3). The 2×2×2 PBE0 run's lowest internal
Hessian eigenvalue is −0.7925: PySCF's own Hessian product
(`newton_ah.gen_g_hop_rhf` on `mf.to_cpu()`) applied to that eigenvector
returns the same Rayleigh quotient with a 1e-11 residual (one product took
282 s on the login node), so it is PySCF's number in PySCF's convention
(real rotations of complex k-point orbitals), not a GPU artefact.

### 16.3 V2, V3 — QM/MM Hessian and Gaussian MM charges

**V3** (`fixes`): GPU4PySCF's QM/MM integrals already took Gaussian MM
charge exponents, but `energy_nuc` and the gradient's `grad_nuc` asserted
point charges, and `grad_nuc_mm` silently used the point kernel. All three
now use PySCF's erf-screened nucleus–MM interaction: energy to 1.5e-12 Eh
and QM/MM-atom gradients to the KS grid response (8e-8) against PySCF's
QM/MM (`tests/test_fixes.py`).

**V2** (`qmmm_hess`, reached by `mf.Hessian()`): PySCF has no QM/MM
Hessian; GPU4PySCF's returned the vacuum one (3e-2 Eh/bohr² off, §3.2;
Phase 0 made it raise). The QM–QM block with fixed MM charges (point or
Gaussian) adds to the vacuum Hessian:

- Σ D d²h^MM/dR_A dR_B from GPU4PySCF's charge-contracted
  `int1e_grids_ipip1`/`ipvip1`;
- the nucleus–MM second derivative (erf-screened for Gaussian charges);
- nothing in the first-order Fock: GPU4PySCF's `make_h1` takes h^(A) from
  the SCF's gradient object, which for a QM/MM SCF already carries dh^MM.
  The first build added it again; a finite-difference Hessian fitted term by
  term (coefficients 1.000, −0.000, 1.000 on the three candidate terms)
  found it.

Correctness (`tests/test_qmmm_hess.py`, 4 checks) against central finite
differences of the QM/MM gradient: RHF ≤ 2.8e-6, PBE 3.8e-4 — the vacuum
PBE Hessian's own distance from its finite difference (no grid response),
where the vacuum Hessian GPU4PySCF returned is 3e-2 off. Timed: alanine
dipeptide/def2-SVP with 200 MM charges 7.0 s against 6.4 s for the vacuum
Hessian.

### 16.4 O3 — polarizability (both spins, any frequency) and UKS IR

**Polarizability** (`polar_gpu.polarizability(mf, freq)`): the
[A−ω B; B A+ω] response for the three field directions at once on the
device (the SCF's own response, refined Krylov with pyscf-properties'
shifted diagonal), RHF/RKS and UHF/UKS. GPU4PySCF has the static
closed-shell one only. Correctness (`tests/test_polar_gpu.py`, 8 checks):
closed shell against pyscf-properties ≤ 1.3e-12 relative; open shell
against a dense solve on PySCF's own TDDFT A/B ≤ 1.3e-11. Found on the
way `[X]`: **pyscf-properties' UHF polarizability is ~3e-5 off** at
ω → 0 (UKS PBE0 OH: 8.419452 from both its `ucphf` and its
`newton_krylov` routes, 8.419484 from the dense solve and from this code;
its ω = 0.001 value even falls below its ω = 0 one).

**UKS IR** (`ir_uks.eval_ir_freq_intensity(mf, mf.Hessian())`):
GPU4PySCF's driver asserts RHF; this one runs both spins (the Hessian
object's own h1 and CPHF per spin, atomic polar tensors, the same
harmonic analysis). Equal to GPU4PySCF's for RHF/RKS (intensities to
9e-11), to pyscf-properties' UHF/UKS within 1e-4 — the 1e-5 relative of
GPU4PySCF's Hessian CPHF stop (its APTs are 6e-6 from a finite-difference
dipole, pyscf-properties' 3e-7).

| | system | **GPU** | CPU (128 thr) |
|---|---|---|---|
| α(0), RKS B3LYP | penicillin V/SVP | **5.8 s** | — |
| α(0.05), RKS B3LYP | penicillin V/SVP | **6.0 s** | 2459 s (pyscf-properties' `newton_krylov`; 410x) |
| α(0.05), UKS B3LYP | penicillin V⁺/SVP | **27.1 s** | fails: pyscf-properties' `ucphf_with_freq` Krylov solver does not converge (9 min) |
| IR, UKS B3LYP (incl. Hessian) | alanine dipeptide⁺/SVP | **16.9 s** | 412.8 s (pyscf-properties, 24x) |

### 16.5 T1 — cube files

`cubegen_gpu.density/orbital/mep`: PySCF's functions and `Cube` format,
AO values from GPU4PySCF's `eval_ao`, the MEP from its density-contracted
`int1e_grids` in one pass (PySCF: a host three-centre integral per 600
points). Equal to PySCF to 3e-14 (`tests/test_cubegen_gpu.py`). MEP on an
80³ box, penicillin V/def2-TZVP: **1.4 s** against 472 s on the CPU
node (345x) (glycine/TZVP, 40³ on the login node: 0.08 against 20.2 s).

### 16.6 V5 — built, measured, dropped

GPU4PySCF's TDDFT-PCM gradient calls `grad_solver` three times and each
call rebuilds the dense surface derivatives (dF/dA, dSii, [3, n, n] dD/dS).
Memoising them for one gradient was exact (2e-13) but bought nothing:
penicillin V/def2-TZVP IEF-PCM TDA gradient 55.3 s against 55.4 s, alanine
dipeptide 2.42 against 2.57 s. A profile says why: the three
`grad_solver` calls together are 0.4 of the 4.9 s of an alanine dipeptide
gradient (login GPU); the time is GPU4PySCF's TDDFT XC-kernel contraction
(`tdrks._contract_xc_kernel`, 2.0 s) and the Z-vector (1.5 s). The patch
was removed; V5 moves to §5.4, and the XC-kernel contraction is the
TDDFT-gradient entry to look at instead.

### 16.7 β and UKS Raman (O3, completed)

**First hyperpolarizability** (`polar_gpu.hyperpolarizability(mf)`): the
static β by the 2n+1 rule from the three first-order orbital sets of the
polarizability solve (pyscf-properties' expression: first-order Fock in
the vv and oo blocks), RHF/RKS and UHF/UKS, plus for LDA/GGA and global
hybrids the term ∫ k_xc ρ_x ρ_y ρ_z (third XC derivative from
`eval_xc_eff(deriv=3)`, contracted on the SCF grid). **pyscf-properties
leaves that term out** `[X]`: 1.6 a.u. of 16 on water/PBE (aug-cc-pVDZ),
and on alanine dipeptide⁺/SVP UKS B3LYP its β is 3559 a.u. where this
code gives 1213 and a finite field of the analytic polarizability 1216.
Correctness (`tests/test_hyperpolar_gpu.py`, 8 checks): RHF against
pyscf-properties 6e-6; RHF, LDA, PBE, B3LYP, UHF, UKS PBE, UKS B3LYP
against the finite field ≤ 1.4e-3 a.u. (H2O, H2O⁺; F = 1e-3, O(F²)).
Range-separated functionals raise. (A first open-shell check on OH failed
for a reason outside the code: the ²Π state's UHF flips π occupation
under the field.)

**UKS Raman** (`raman_uks.eval_raman_intensity(mf)`): GPU4PySCF's Raman
asserts RHF; PySCF and pyscf-properties have none. dα/dR is the second
field difference of analytic gradients, as GPU4PySCF's, for either spin,
on 13 field points instead of 19 (the off-diagonal from the (++, −−) pair
and the diagonals), each field SCF started from dm0 + F·P¹ (P¹ from three
CPHF solves; 30–40% fewer SCF cycles) and converged to an orbital
gradient of 1e-8: the second difference divides SCF noise by F² = 6e-6,
so at GPU4PySCF's default tolerance H2O⁺ UHF's dα/dR is 1e-2 off.
Correctness (`tests/test_raman_uks.py`): RKS against GPU4PySCF's
activities 2e-4 relative; closed-shell UKS against RKS 9e-5; H2O⁺ UHF and
UKS B3LYP dα/dR against central differences of the analytic
polarizability over nuclear displacements ≤ 3e-4 relative. A Newton
(second-order) field SCF was tried and was 3–10x slower.

| | system | **GPU** | CPU (128 thr) |
|---|---|---|---|
| β, RHF | penicillin V/SVP | **4.2 s** | 14.7 s (pyscf-properties, 3.5x) |
| β, RKS B3LYP | penicillin V/SVP | **4.8 s** | 201 s (pyscf-properties without the k_xc term, `max_cycle_cphf` 50 — at its default 20 its Krylov solve fails; 42x) |
| β, UKS B3LYP | alanine dipeptide⁺/SVP | **3.0 s** | 30.8 s (pyscf-properties, 10x, and wrong: see above) |
| Raman dα/dR, RKS B3LYP | alanine dipeptide/SVP | **17.1 s** (+ Hessian 7.3 s) | none; GPU4PySCF's own 19.1 s |
| Raman dα/dR, UKS B3LYP | alanine dipeptide⁺/SVP | **62.6 s** (+ Hessian 8.7 s) | none in PySCF or pyscf-properties |

The UKS field SCFs need 32–58 DIIS cycles each to reach the 1e-8 orbital
gradient; an analytic dα/dR (2n+1 with the Hessian's nuclear U, the
dipole-derivative integrals, (μν|λσ)^A with D^x D^y, and the nuclear
derivative of f_xc) would replace the 13 SCF+gradient points and is the
entry for §5.4.

### 16.8 What §5 takes from Phase 5

| entry | status | measured |
|---|---|---|
| **M4** | **built** | CASSCF macro-iteration 1.3–1.9x faster again: 12–60x the CPU node (was 8.8–38x); SA-2 NAC 3.1x, SA-3 gradient 1.6x faster |
| **X2**, **X3** | **built** (kshift 0; RHF/RKS) | k-TDA 31x (PBE) and 134x (PBE0) PySCF at 2×2×2; stability Hessians to 1e-9 of PySCF's |
| **V2**, **V3** | **built** | the QM/MM Hessian (was wrong, then raised); Gaussian MM charges |
| **O3** | **built** (α(ω) both spins; UKS IR; β with k_xc; UKS Raman) | α(ω) 410x pyscf-properties' route (penicillin V); UKS IR 24x; β 3.5–42x (and correct for KS, which pyscf-properties' is not); Raman both spins (no CPU code) |
| **T1** | **built** | MEP 345x the CPU node (penicillin V/TZVP, 80³) |
| **V5** | **dropped → §5.4** | no measurable gain |

---

## 17. Phase 6, built (2026-10-15/16): §5.1 ranks 10–15

### 17.0 The re-rank

§9 left Phase 6 as ranks 10–15 "re-ranked first against what Phases 4–5
measured".  What those phases measured that bears on the order:

* the host-bound PySCF routes are where the large ratios came from
  (Phase 5: α(ω) 410x, MEP 345x, β 42x), not the GEMM-bound ones the GPU
  merely accelerates (CCSD(T) 7–19x, NEVPT2 15–24x) -- so a host-bound
  entry outranks a GEMM-bound one of similar demand;
* `fastccsd` already holds the CCSD amplitudes and the AO-direct ladder on
  the device, and `fastmp2` gives any (ia|pq) block exactly -- everything an
  EOM or ADC needs except the v⁴ term, which the ladder covers;
* the k-point GDF tensor is already device-resident (`fastpbcdf`) and read
  per momentum transfer by GPU4PySCF's own K build.

| new order | entry | why |
|---|---|---|
| 1 | **S7** localisation | the most host-bound of the six (PySCF rebuilds AO quantities on every CIAH call; ER is nmo direct J/K builds per call; IBO a Python triple loop); broad use (AVAS/CASSCF set-up, local correlation, analysis); easy |
| 2 | **P6** EOM-IP/EA-CCSD | highest demand; the CCSD is on the device; EA stores v⁴ in PySCF |
| 3 | **P10** ADC(2) | photochemistry; no v⁴ at second order; PySCF's code is einsum-only |
| 4 | **X4** k-point MP2 | the cderi is on the device; PySCF loops nk³ host contractions |
| 5 | **S5** sfX2C1e gradient | per-atom (2n)³ linear algebra; moderate demand |
| 6 | **S6** GHF TDA/TDHF | low demand; GHF response is glue on GPU4PySCF's GHF J/K |

EOM-EE and the CCSD Λ equations (rest of P6), ADC(2)-x/ADC(3) (rest of
P10) and GKS TDDFT (rest of S6) stay open; §17.7 lists them.

### 17.1 S7 — orbital localisation (`lo_gpu`)

`lo_gpu.Boys`, `PM` (every PySCF population: meta-Löwdin, Löwdin,
Mulliken, IAO, Becke), `ER`, `ibo`.  Each CIAH localiser's cost function,
gradient and Hessian-vector product depend on the rotation u only through
a congruence of a fixed tensor -- dipole matrices u^T d0 u, atomic
projectors u^T P_A u, DF tensors u^T B^P u -- so the AO work is done once
on the device and every CIAH step is batched orbital-size GEMMs; PySCF's
CIAH driver runs unchanged on top (PySCF recomputes `int1e_r`, all `natm`
projectors with `orth_ao`, or nmo rank-one direct J/K builds on *every*
call).  ER is density-fitted (PySCF's is exact J/K).  IBO's 2×2 sweeps run
as parallel Jacobi rounds (round-robin pairing, all n/2 disjoint pairs at
once, populations from one segmented reduction).

Correctness (`tests/test_lo_gpu.py`, glycine and alanine dipeptide/SVP,
valence occupied space): Boys and the three PM populations land on
PySCF's orbitals to 1e-13; ER equals PySCF's ER with the same DF J/K to
1e-13, and its objective is 8e-5 (7e-6 relative) from the exact one at the
same orbitals; IBO equals PySCF's to 1e-13 (orbitals) with the same IAO⁴
objective.  Found on the way `[X]`: the ER landscape has several maxima --
exact ER and DF-ER from the same start land on different ones, and the
Boys orbitals score higher on the ER objective than either.

| step (valence occupied) | system | **GPU** | CPU node |
|---|---|---|---|
| Boys | penicillin V/SVP | **0.72 s** | 2.72 s (3.8x) |
| PM (meta-Löwdin) | penicillin V/SVP | **0.47 s** | 6.78 s (14x) |
| IBO | penicillin V/SVP | **0.89 s** | 5.39 s (6.1x) |
| ER | penicillin V/SVP | **0.68 s** | 1942 s (2860x) |
| Boys | taxol/SVP | **1.21 s** | 6.91 s (5.7x) |
| PM | taxol/SVP | **1.34 s** | 30.7 s (23x) |
| IBO | taxol/SVP | **2.53 s** | 92.5 s (37x) |
| ER | taxol/SVP | **10.1 s** | not finished in 40 min |

### 17.2 P6 — EOM-IP- and EOM-EA-CCSD (`eom_gpu`)

`eom_gpu.EOMIP(mycc)`, `EOMEA(mycc)` on a GPU4PySCF (`fastccsd`) CCSD.
PySCF's EOM classes keep their Davidson, guesses and vector layout; the MO
integrals come from `fastmp2` (exact), the intermediates of
`rintermediates` are computed term for term in CuPy, and each Davidson
step's trial vectors are applied in one batch.  **No v⁴ array**: PySCF's
EA stores Wvvvv (110 GB at penicillin V/SVP); here sum_cd Wvvvv[abcd] r[jcd]
is applied in pieces -- the (ac|bd) ladder AO-direct through `fastccsd`'s
integral blocks and cache (an exchange-type contraction of C_v X C_v^T),
the τ and t1 parts through `ovov`/`ovvv` -- and Wvvvo's Wvvvv·t1 term uses
(ac|b j̃) with j̃ = C_v t1[j], one more `ovvv`-shaped transformation.

Found on the way `[X]`: **frozen-core CCSD crashes in GPU4PySCF 1.8.1**
(`_direct_ovvv_vvvv` takes `mycc.mo_coeff` whole, so `orbv` is nfrozen too
wide); `fastccsd` now takes the active orbitals, and the frozen-core energy
is 4e-10 from PySCF's.

Correctness (`tests/test_eom_gpu.py`, water/cc-pVDZ and frozen-core
glycine/SVP, 4 roots): IP and EA energies equal PySCF's to 3e-12 Eh;
sigma vectors and diagonals to 1.5e-10 relative (the GPU integrals).

| EOM step (4 roots, frozen core) | system | **GPU** | CPU node |
|---|---|---|---|
| IP | alanine dipeptide/SVP | **2.3 s** | 41.6 s (18x) |
| EA | alanine dipeptide/SVP | **10.7 s** | 407 s (38x) |
| IP | ferrocene/SVP | **9.3 s** | 70.7 s (7.6x) |
| EA | ferrocene/SVP | **41.7 s** | 340 s (8.2x) |
| IP | glycine/TZVP | **2.2 s** | 15.9 s (7.1x) |
| EA | glycine/TZVP | **20.1 s** | 217 s (11x) |

(The CCSD before it: 8.7 / 26 / 4.8 s on the GPU against 190 / 324 / 41.5 s.)
Penicillin V/SVP's CCSD does not fit one A100 in `fastccsd`, and GPU4PySCF's
own driver fails there on a negative memory estimate.

### 17.3 P10 — ADC(2) for EE, IP and EA (`adc_gpu`)

`adc_gpu.RADC(gpu_mf, method_type='ee'|'ip'|'ea')`.  PySCF's restricted
ADC is a few thousand lines of `lib.einsum` over NumPy arrays; its own
source (`radc_amplitudes`, `radc_ee`, `radc_ip`, `radc_ea`) is compiled
again into private namespaces whose `np` is CuPy, whose `lib.einsum` is
`cupy.einsum` and whose `unpack_eri_1` is the identity (unpacked `ovvv`),
so the algebra -- the MP2 amplitudes, M_ab, every sigma term -- is PySCF's
term for term on device arrays; the integrals come from `fastmp2`.

The first build kept PySCF's host Davidson and was hardly faster than the
CPU (alanine dipeptide ADC(2)-EE: 425 s on the GPU node, 873 s on the CPU
node).  A profile `[X]` put 400 of the 425 s in `davidson_nosym1`'s
subspace projections on host vectors of o²v² = 1.8e7 elements, 17 s in the
sigma vectors.  The eigensolver is now a device block Davidson with
PySCF's convergence test and preconditioner.  Two things learned on the
way: PySCF's ADC matrix is **not symmetric** in its spin-adapted doubles
basis (a symmetric Davidson converges to spurious zero roots), so the
projected matrix is diagonalised as a general one on the host, as
`davidson_nosym1` does; and a nonsymmetric Davidson started on exactly
nroots unit vectors can settle on a higher root (water EA, 4th root), so
3 spare guesses stay in the space without being expanded.  The trial space
is capped by free device memory (penicillin V ADC(2)-EE vectors are 3.6 GB
each and do not fit 4 roots).  ADC(2)-x/ADC(3) (the vvvv ladder) and the
transition properties are not enabled.

Correctness (`tests/test_adc_gpu.py`, water/cc-pVDZ and frozen-core
glycine/SVP, 4 roots, EE/IP/EA): MP2 energies 1e-13 from PySCF's;
excitation energies ≤ 3.2e-8 Eh at a residual tolerance of 1e-7.

| ADC(2), 4 roots, frozen core | system | **GPU** | CPU node |
|---|---|---|---|
| EE | alanine dipeptide/SVP | **45.2 s** | 873 s (19x) |
| IP | alanine dipeptide/SVP | **3.4 s** | 7.3 s (2.2x) |
| EA | alanine dipeptide/SVP | **15.2 s** | 69.8 s (4.6x) |
| IP | penicillin V/SVP | **24.5 s** | 168 s (6.9x) |
| EA | penicillin V/SVP | **198 s** | 2731 s (14x) |
| EE | penicillin V/SVP | does not fit (vectors 3.6 GB) | not finished in 60 min |

### 17.4 X4 — k-point MP2 (`kmp2_gpu`)

`kmp2_gpu.kernel(gpu_krhf)` for a GPU4PySCF KRHF with a GPU GDF.  The cderi
is read the way GPU4PySCF's own K build reads it (`GDF.loop`: per
momentum transfer q, the dense L(k, k+q) for every k on the device; the
(q, −q) partner from L(k_a, k_i) = L(k_i, k_a)^H), transformed to
L_ov(k_i, k_a), and for each (k_i, k_j) the integrals of every k_a are one
batched complex contraction; PySCF's expression (direct and exchange)
reduced on the device.  Insulators with the same nocc at every k; no frozen
orbitals.

Correctness (`tests/test_kmp2_gpu.py`, diamond/GTH-DZVP): PySCF's KMP2 on
the same orbitals, with the cderi rebuilt on the host, to 2.2e-8 (2×2×2)
and 2.4e-7 (3×3×3); the two GDF builds already differ by 5–7e-7 in the HF
energy of the same density.

| kMP2 step (after the SCF) | cell, mesh | **GPU** | CPU node |
|---|---|---|---|
| diamond (2 atoms) | 3×3×3 | **1.8 s** | 20.2 s (11x) |
| diamond (2 atoms) | 4×4×4 | **5.6 s** | 221 s (39x) |
| diamond (8 atoms, cubic) | 2×2×2 | **14.9 s** | 46.5 s (3.1x) |

### 17.5 S5 — sfX2C1e nuclear gradients (`x2c_grad`)

`x2c_grad.Gradients(mf)` for a GPU4PySCF `sfx2c1e()` RHF/RKS/UHF/UKS.
Only dh/dR_A of the one-electron Foldy–Wouthuysen Hamiltonian is X2C;
PySCF builds it per atom from the response of the (2n × 2n) one-electron
Dirac problem on the uncontracted basis.  The same algebra (first-order
MO coefficients and X, R^(1), h_FW^(1)) runs on the device batched over
the three directions; the rest of the gradient is GPU4PySCF's.

Found on the way `[X]`: **no sfX2C1e SCF runs in GPU4PySCF 1.8.1 here**
(water/cc-pVDZ included): the one-electron Dirac problem goes through
`gpu4pyscf.lib.cusolver.eigh` (ctypes sygvd), which fails in this
environment for every size, and the fallback catches
`cupy.linalg.LinAlgError`, not the class that is raised.  `fixes` (D14)
now falls back to a Cholesky reduction and CuPy's `eigh`; X2C energies
then match PySCF's to 2e-11 (water), 5e-10 (HBr), 5e-9 (HI, Dyall v2z).

Correctness (`tests/test_x2c_grad.py`, HBr RHF/RKS-PBE, BrO UKS-B3LYP,
cc-pVDZ-DK): gradients 1.7e-10 from PySCF's sfx2c1e gradients; a finite
difference of the GPU X2C energy to 2.7e-7.

| sfX2C1e gradient (after the SCF) | system | **GPU** | CPU node |
|---|---|---|---|
| UKS PBE, triplet | Pt(II) amine complex (PtC₈Cl₂H₁₁N; Dyall v2z on Pt, cc-pVDZ-DK) | **1.33 s** | 28.9 s (22x) |

(SCF 7.6 s against 130 s; the two X2C energies agree to 4e-8.)

### 17.6 S6 — GHF TDA and TDHF (`ghf_td_gpu`)

`ghf_td_gpu.TDA(gpu_ghf)`, `TDHF(gpu_ghf)`.  GPU4PySCF has a GHF SCF but no
GHF response; PySCF's `tdscf.ghf` classes keep their guesses and
eigensolvers here, and the products with A (and B) run on the device in
batches of 32 trial vectors: transition densities by two GEMMs, J − K on
the batch, and the transformation back.  Hartree–Fock only (GKS needs a
non-collinear XC kernel).

Found on the way `[X]`: **GPU4PySCF 1.8.1's GHF J/K is wrong for a batch
of real densities**: its adapter stacks the four spin blocks of all
densities and reads back only the first four exchange matrices, so every
density but the first gets the first one's K (water GHF TDA 0.4 eV off).
A single-density SCF is unaffected.  `ghf_td_gpu` assembles the blocks
itself.

Correctness (`tests/test_ghf_td_gpu.py`, cc-pVDZ): TDA on water and H₂O⁺,
TDHF on H₂O⁺, 6 states, ≤ 1.6e-11 Eh from PySCF's.
Closed-shell GHF TDHF is left out of the test: the three spin-rotation
zero modes make its lowest roots depend on solver noise.

| GHF, 6 states | system | **GPU** | CPU node |
|---|---|---|---|
| TDA | alanine dipeptide⁺/SVP | **13.8 s** | 57.8 s (4.2x) |
| TDHF | alanine dipeptide⁺/SVP | **529 s** | 1067 s (2.0x) |
| TDA | penicillin V⁺/SVP | **130 s** | 759 s (5.8x) |

The TDHF time is PySCF's non-Hermitian solver iterating on near-zero
roots (the lowest are 0.2 eV); the first build, which batched all trial
vectors through `einsum`, ran penicillin V⁺ out of memory and was no
faster than the CPU on alanine dipeptide⁺.

### 17.7 What §5 takes from Phase 6

| entry | status | measured |
|---|---|---|
| **S7** | **built** (Boys, PM, DF-ER, IBO) | PM 14–23x, IBO 6–37x, Boys 4–6x; ER 0.7 s against 32 min |
| **P6** | **built**: IP/EA (right and left), singlet/triplet/spin-flip EE, Λ, CCSD 1-/2-RDMs (§17.2, §17.8, §17.9) | IP 7–18x, EA 8–38x, EE singlet 30–59x, triplet/SF 26–31x, left IP/EA 4–34x, Λ 12–31x, 2-RDM 37–99x; no v⁴ array |
| **P10** | **ADC(2) EE/IP/EA built**; ADC(2)-x, ADC(3), properties open | EE 19x, IP 2–7x, EA 5–14x |
| **X4** | **built** (KRHF, GDF, no frozen orbitals) | 11–39x the CPU node (2-atom diamond), 3x (8-atom, 2×2×2) |
| **S5** | **built** (gradient; Hessian open) | 22x on a Pt(II) complex; GPU4PySCF's X2C SCF fixed (D14) |
| **S6** | **GHF TDA/TDHF built**; GKS open | TDA 4–6x, TDHF 2x |

Left for §5.4 or a later phase (the rest of P6 was built after, §17.8–17.9):
ADC(2)-x/ADC(3) (the ladder on the doubles); ADC transition properties;
the sfX2C1e Hessian; GKS TDDFT (non-collinear f_xc).

### 17.8 P6, completed — singlet EOM-EE-CCSD and the CCSD Λ equations

**EOM-EE** (`eom_gpu.EOMEESinglet(mycc)`, also `mycc.eomee_ccsd_singlet()`
on GPU4PySCF's CCSD): PySCF's singlet equations (`_IMDS.make_ee`,
`eeccsd_matvec_singlet`, the singlet part of `eeccsd_diag`, the same
packed vector) term for term on device arrays, unblocked.  The two
expensive pieces:

* the (ae|bf) ladder on τ₂ = r₂ + r₁t₁ + t₁r₁ for every trial vector, run
  AO-direct through `fastccsd`'s integral blocks.  τ₂ is pair-symmetric
  (τ₂[j,i] = τ₂[i,j]ᵀ) and the ladder of Xᵀ is the transpose of the ladder
  of X, so only the i ≥ j pairs go through the integrals (half the
  GEMMs);
* the integral cache: at ferrocene the CCSD had left its 13 GB of AO
  blocks in host memory (no room beside its amplitudes), and every sigma
  batch copied them to the device -- 93 of 203 s.  The ladder now moves
  the cache to the device once when it fits (ferrocene EOM-EE 203 → 99 s;
  the Λ solver benefits the same way).

The eigensolver is a device non-symmetric block Davidson (batched sigma
over each step's trial vectors, PySCF's convergence test with residual
tolerance √tol, 3 spare guesses), as for ADC.

**Λ** (`ccsd_lambda_gpu.kernel(mycc)`, also `mycc.solve_lambda()`):
PySCF's `make_intermediates` and `update_lambda` term for term, unblocked,
the λ₂ ladder AO-direct with the same pair symmetry, GPU4PySCF's device
DIIS on (λ₁, λ₂).

`ipccsd`, `eaccsd`, `eomee_ccsd_singlet`, `eom*_method` and
`solve_lambda` -- `NotImplemented` on GPU4PySCF's `CCSDBase` -- are bound
when the features are enabled.

Correctness (`tests/test_eomee_lambda_gpu.py`, water/cc-pVDZ and
frozen-core glycine/SVP): λ₁/λ₂ equal PySCF's to 8e-11, one update on the
same λ to 1e-12; EOM-EE sigma vectors to 2e-10 relative, diagonals to
3e-11, 4 singlet roots to ≤ 1.2e-8 Eh (at the √tol residual both solvers
use).

| step (frozen core) | system | **GPU** | CPU node |
|---|---|---|---|
| EOM-EE-CCSD singlet, 4 roots | alanine dipeptide/SVP | **34.9 s** | 2072 s (59x) |
| EOM-EE-CCSD singlet, 4 roots | glycine/TZVP | **21.1 s** | 625 s (30x) |
| EOM-EE-CCSD singlet, 4 roots | ferrocene/SVP | **99.9 s** | not finished in 54 min (> 32x) |
| Λ | alanine dipeptide/SVP | **5.4 s** | 165 s (31x) |
| Λ | glycine/TZVP | **7.8 s** | 93.6 s (12x) |
| Λ | ferrocene/SVP | **27.3 s** | 330 s (12x) |

(The CCSD before them: 6–7 / 5–6 / 26 s on the GPU against 206–209 / 57–67 /
321 s.)  The triplet and spin-flip EOM-EE and the left (Λ-like) EOM
vectors are not built, nor the CCSD density matrices that Λ enables.

### 17.9 P6, rest — triplet and spin-flip EOM-EE, left EOM-IP/EA, CCSD RDMs

* **Triplet and spin-flip EOM-EE** (`eom_gpu.EOMEETriplet`,
  `EOMEESpinFlip`; `mycc.eomee_ccsd_triplet()`, `mycc.eomsf_ccsd()`).  The
  sigma vectors and the EE diagonals are PySCF's own functions
  (`eeccsd_matvec_triplet`, `eeccsd_matvec_sf`, `eeccsd_diag`) compiled
  again with CuPy as the array module, as `adc_gpu` does, with `lib.einsum`,
  `lib.direct_sum` and the HDF5 scratch replaced by device versions; the
  vvvv ladder they call through `_cc._add_vvvv` is the AO-direct one,
  honouring PySCF's `t2sym` ('jiba', '-jiba', '-jiab' go through the i ≥ j
  pairs only).  The packed vector layouts are PySCF's; one of them has a
  trap `[X]`: the triplet ab block is unpacked with PySCF's ANTIHERMI fill,
  whose diagonal is *minus* the packed value, and those (ia, ia) entries
  are not degrees of freedom at all -- the antisymmetrised sigma is zero
  there, so a Davidson that lets them in finds a spurious zero root (water,
  first build).  They are masked out of the trial space.
* **Left EOM-IP/EA** (`EOMIP/EOMEA.kernel(left=True)`, `l_matvec`):
  PySCF's `lipccsd_matvec` / `leaccsd_matvec` batched on the device.  The
  left EA's Σ_ab r[l,a,b] Wvvvv[a,b,c,d] (PySCF stores Wvvvv) is the same
  AO-direct ladder ((ac|bd) = (ca|db)) plus its τ and t₁ pieces through
  `ovov`/`ovvv`.
* **CCSD 1- and 2-RDMs** (`ccsd_rdm_gpu`; `mycc.make_rdm1()`,
  `mycc.make_rdm2()`, solving Λ first if needed): PySCF's `ccsd_rdm`
  (`_gamma1_intermediates`, `_gamma2_outcore`, `_make_rdm1/2`) compiled
  with CuPy, its HDF5 datasets as device arrays; frozen orbitals embedded on
  the device.  Same conventions as PySCF (dm2 in chemists' order, vvvv block
  symmetrised); the 2-RDM is a dense nmo⁴ device array.

Correctness (`tests/test_eom_more_gpu.py`, water/cc-pVDZ and frozen-core
glycine/SVP): triplet and spin-flip energies (4 roots) ≤ 6e-9 Eh from
PySCF's, sigma vectors to 1.3e-10 relative; left IP/EA eigenvalues equal
PySCF's left ones to 3e-12 and the right ones to 4e-9, left sigma vectors
to 1.6e-10; 1-RDM to 8e-11 and 2-RDM to 1.7e-10 of PySCF's; the energy
from the RDMs reproduces the CCSD energy to 5e-10 Eh.  The earlier EOM,
Λ and ADC tests still pass.

| step (frozen core) | system | **GPU** | CPU node |
|---|---|---|---|
| left EOM-IP, 4 roots | alanine dipeptide/SVP | **3.2 s** | 37.6 s (12x) |
| left EOM-IP, 4 roots | glycine/TZVP | **2.8 s** | 12.6 s (4.5x) |
| left EOM-IP, 4 roots | ferrocene/SVP | **9.3 s** | 38.4 s (4.1x) |
| left EOM-EA, 4 roots | alanine dipeptide/SVP | **10.6 s** | 359 s (34x) |
| left EOM-EA, 4 roots | glycine/TZVP | **17.0 s** | 231 s (14x) |
| left EOM-EA, 4 roots | ferrocene/SVP | **31.2 s** | 308 s (9.9x) |
| CCSD 2-RDM (1-RDM) | alanine dipeptide/SVP | **2.5 s** (0.09 s) | 244 s (0.55 s) (99x) |
| CCSD 2-RDM (1-RDM) | glycine/TZVP | **1.8 s** (0.01 s) | 66 s (0.19 s) (37x) |
| CCSD 2-RDM (1-RDM) | ferrocene/SVP | **5.1 s** (0.07 s) | 292 s (0.92 s) (57x) |
| EOM-EE triplet, 4 roots | glycine/TZVP | **22.0 s** | 673 s (31x) |
| EOM-EE spin-flip, 4 roots | glycine/TZVP | **28.7 s** | 750 s (26x) |
| EOM-EE triplet, 4 roots | alanine dipeptide/SVP | **62.6 s** | 1825 s (29x) |
| EOM-EE spin-flip, 4 roots | alanine dipeptide/SVP | **93.5 s** | 2570 s (27x) |
| EOM-EE triplet / spin-flip, 4 roots | ferrocene/SVP | **171 s** / **200 s** | not run (the singlet did not finish in 54 min) |

The triplet and spin-flip sigma run PySCF's per-vector functions (no
batching over a Davidson step), so they take 1.0–2.7x the batched singlet's
time on the same system.

### 17.10 A speed-up pass on the CC response code

A profile of the triplet and spin-flip EOM-EE (alanine dipeptide) split
the time three ways, and each got a fix that applies to every CC response
path here (EOM IP/EA/EE, Λ, RDMs, and the ADC Davidson):

1. **GPU4PySCF's allocator** sends every request above 100 MB to
   cudaMalloc/cudaFree, which synchronise; the o²v² arrays of these
   methods are 80–400 MB, so a third of the triplet run was `_malloc`.
   The kernels now run on CuPy's memory pool (`_on_pool`).
2. **The vvvv ladder in the MO basis.**  With the MO (ac|bd) on the device
   -- built once per CCSD object when v⁴ doubles fit in a sixth of the
   free memory, otherwise (or on an out-of-memory) the AO-direct ladder
   as before -- the ladder is one GEMM over v⁴ instead of the AO
   contraction over nao⁴ (v = 176 against nao = 200 at alanine dipeptide).
3. **Batched ladders for the per-vector triplet/spin-flip functions**: the
   ladder inputs of all trial vectors of a Davidson step are built first
   and contracted in one call, then handed to PySCF's per-vector sigma
   functions in the order they ask for them.  (On its own this changed
   little -- the AO ladder was GEMM-bound, not launch-bound -- but it is
   what lets the MO GEMM see thousands of columns.)

The Davidson subspace is also capped by free device memory (ferrocene
triplet: the first try of the MO path ran out of memory there).

| GPU time, 4 roots | alanine dipeptide/SVP | glycine/TZVP | ferrocene/SVP |
|---|---|---|---|
| EOM-EE singlet | 34.9 → **17.6 s** (118x CPU) | 21.1 → **12.7 s** (49x) | 99.9 → **62.8 s** (> 52x) |
| EOM-EE triplet | 62.6 → **25.1 s** (73x) | 22.0 → **10.9 s** (62x) | 171 → **107 s** |
| EOM-EE spin-flip | 93.5 → **34.8 s** (74x) | 28.7 → **12.7 s** (59x) | 200 → **146 s** |
| EOM-EA | 10.7 → **10.4 s** (39x) | 20.1 → **11.2 s** (19x) | 41.7 → **31.8 s** (11x) |
| Λ | 5.4 → **3.8 s** (43x) | 7.8 → **4.4 s** (21x) | 27.3 → **23.5 s** (14x) |
| CCSD 2-RDM | 2.5 s | 1.8 s | 5.1 → **2.3 s** (128x) |

All CC/EOM/ADC tests pass unchanged.  Note that the MO (ac|bd) stays on
the CCSD object (`mycc._eom_vvvv`, v⁴ doubles) for later EOM/Λ calls;
`del mycc._eom_vvvv` frees it.

### 17.11 Singlet EOM-EE-CCSD on TM complexes: fixes, left vectors, oscillator strengths

Driver: TeraChem RR-EOM-CCSD reference set (Ir/Pt/Rh/Ru singlet complexes,
15–30 atoms, cc-pVDZ + LANL2DZ/ECP, frozen core as in the inputs, 5 roots);
9 of them (nao 154–291) were run here on one A100-80GB.

**Two bugs in the singlet EOM-EE path** `[V]`:

* *Spurious exact-zero root.*  The Davidson collapse orthonormalised the
  Ritz vectors with QR + `solve(r^T, AX)`.  A nearly real complex pair
  (|Im w| < 1e-3) kept both members, whose real parts are the same vector;
  X was rank-deficient and the collapse produced rows with V ≠ 0, AV = 0:
  a root at 0 with residual 1e-15 (Ir PEXRAL, nao 154).  Now one member of
  such a pair is kept, and the collapse uses an SVD of the Ritz
  coefficients (V ← Uᵀ V, AV ← Uᵀ AV).
* *Out of memory at nao ≥ 243.*  The sigma ran 8 trial vectors per batch
  (~16 o²v² arrays each: 9 GB per vector at o = 47, v = 182).  The batch is
  now sized from free memory (`_ee_blk`), the subspace is preallocated and
  sized after the first sigma (which builds the MO vvvv), without `vstack`
  copies.

**Profile of the v ≥ 198 slowdown** (5 roots, A100-80GB, times in s):

| case (o, v) | EOM before | AO-direct ladder share | EOM after | path after |
|---|---|---|---|---|
| Rh QUNBAC (47, 182) | 121 | — (MO vvvv) | 120 | MO |
| Rh SOXYIN01 (45, 198) | 407 | 298 (73 %) | **153** | MO |
| Pt AFAPOM (50, 204) | 554 | 404 (73 %) | **398** | MO |

`_vvvv_mo` asked for 3 v⁴ doubles (array, transposed copy, workspace) in
half the free memory; v ≥ 198 fell back to the AO-direct ladder.  It now
fills the [(a,b),(c,d)] matrix in slices of a straight from
`get_int4c2e_ovpq` (peak v⁴ + one slice) and is used up to 45 % of the
free memory.  After the fix the sigma's three o³v³ contractions
(`mbej,nimea->njiab`, `meaf,nijef->nmaij`, `mbej,nimae->nijab`) run at
~17.6 TFLOP/s, ~90 % of the A100's FP64 tensor-core peak; AFAPOM's
remaining cost is more Davidson vectors (subspace capped by memory). If the
device runs out of memory with the MO vvvv held (Rh EDOYAZ, v = 226: 21 GB
of vvvv + 17 GB of intermediates), `_drop_vvvv_on_oom` frees it and
repeats the solve on the AO-direct ladder.

**Left vectors and transition properties** (PySCF has neither for RCCSD).
The left operator is the λ-linear part of the Λ equations:
`ccsd_lambda_gpu.lambda_rhs` (the update before the division by D) gives
L (H̄ − E) = rhs(L) − rhs(0) − D L, in Λ's representation; pairing
⟨L|R⟩ = 2 Σ l1 r1 + Σ (2 l2[ijab] − l2[ijba]) r2[ijab].  Transition
densities come from the CCSD 1-RDM functional γ(λ; T) (`ccsd_rdm`):

* left ⟨0|L_k Ē|0⟩ = γ(L_k; T) − γ(0; T);
* right ⟨0|(1+Λ) Ē (r0 + R_k)|0⟩ = r0 [γ(Λ;T) − γ(0;T)] + ∂_ε γ(Λ; T+εR_k)
  + γ(ζ, 0; T) − γ(0; T), with ζ_jb = Σ_ia (2 l2[ijab] − l2[ijba]) r1[ia]
  (⟨0|Λ₂R₁) and r0 = −⟨Λ|R_k⟩.  γ is cubic in T, so a 5-point central
  difference gives the derivative exactly.

f = ⅔ ω Σ_x ⟨0|μ_x|k⟩⟨k|μ_x|0⟩.  API: `eom_gpu.eomee_singlet_properties(mycc,
nroots)` (or `_left_kernel` + `transition_properties`).
`tests/test_eomee_props_gpu.py` checks it against a brute-force
determinant-space reference (H̄ = e^-T H e^T and μ̄ as dense matrices from
the converged T, no spin adaptation, no Λ code): H2O (with and without
frozen core), NH3 (both distorted), LiH/6-31G — energies to ≤ 2e-9 Eh,
f to ≤ 1e-8, left roots = right roots to ≤ 2e-9 Eh.  Dropping the ζ term
changes f by ~7 %, dropping r0 by ~4e-5 relative; the test catches both.
Λ-update GEMMs written out (`jibc,ca->jiba` took 0.2 s in cupy.einsum):
1.44 → 0.83 s per left sigma vector at QUNBAC.

Against TeraChem RR-EOM-CCSD (same basis/ECP/frozen core): excitation
energies +0.025 eV mean, ≤ 0.073 eV (canonical − rank-reduced, mostly a
per-molecule shift correlating with D1); oscillator strengths |Δf| ≤ 0.006
apart from one near-degenerate pair whose states swap order, ~3 % median
for f > 0.01.  Scripts, results and profiles: `benchmarks/eom_terachem/`.

### 17.12 Left EOM-EE: batched λ-linear operator, and the missing pool

Profile of the left solve (5 roots, one A100-80GB, alone on the GPU):

| QUNBAC (o 47, v 182) | left | λ update | per vector | pack/unpack | Davidson rest |
|---|---|---|---|---|---|
| e2fd034 (per-vector `lambda_rhs`) | 251 s | 192 s (151 calls) | 1.27 s | 17.5 s | 29 s |
| batched `lambda_linear` | 187 s | 144 s (61 calls) | 0.96 s | 8.8 s | 25 s |
| batched + CuPy pool | **102 s** | 84 s | 0.56 s | 1.5 s | 7 s |

| AFAPOM (o 50, v 204) | left | λ update | Davidson rest |
|---|---|---|---|
| e2fd034 | 378 s | 281 s | 53 s |
| batched + pool | **182 s** | 154 s | 9 s |

Two changes:

* `ccsd_lambda_gpu.lambda_linear(imds, mycc, L1, L2)`: λ (H̄ − E_CC) on a batch
  (leading index on every λ-dependent array), PySCF's update without its
  three constant terms and without the orbital-energy diagonal (raw w1, w2).
  `lambda_rhs` is now assembled from it (+ D λ + η, `_lambda_const`), so the
  Λ tests check it against PySCF; the left Davidson sends all trial vectors
  of a step through it in memory-sized blocks (`_ee_blk`).
* `_left_kernel` and `transition_properties` were not on CuPy's memory pool
  (`_on_pool`): called directly (as a campaign script does), every >100 MB
  temporary went through GPU4PySCF's cudaMalloc/cudaFree path, which
  synchronises — about 85 s of QUNBAC's λ updates and most of the Davidson
  overhead.  The 0.83 s/vector measured earlier for one `lambda_rhs` had
  been on the pool, which is why the in-situ 257 s did not add up.

Left/right EOM time: QUNBAC 2.1 → 0.84, AFAPOM 0.96 → 0.46.  The Λ solver
(one vector per iteration, already on the pool) is unchanged (17 s / 30 s).
Tests: 66 checks pass, plus "batched λ-linear == one vector at a time"
(≤ 2e-16 relative) in `test_eomee_props_gpu.py`.

### 17.13 The largest TM complex on one A100-80GB (Pt EWANIZ, o 66, v 288)

Pt/EWANIZ_comp_0 (29 atoms, nao 394, 40 frozen, o 66, v 288; one singlet
vector 1.45 GB, o²v² 2.9 GB, ov³ 12.6 GB) now runs end to end on one
A100-80GB: CCSD, 5 right roots, Λ, 5 left roots, oscillator strengths.

| stage | time | notes |
|---|---|---|
| SCF | 12 s | |
| CCSD | 548 s | fastccsd, host DIIS |
| right EOM | 8725 s | host-subspace Davidson, 50 iterations from diagonal guesses |
| Λ | 760 s | 17 iterations, host DIIS |
| left EOM | 4120 s | 23 iterations from the right vectors, max \|E_L − E_R\| 2.4e-7 Eh |
| properties | 82 s | |
| total | 14247 s | TeraChem RR-EOM-CCSD, H200: 13286 s |

| root | ω (eV) | TeraChem | f | TeraChem f |
|---|---|---|---|---|
| 1 | 2.6725 | 2.6677 | 9.1e-7 | 9.4e-7 |
| 2 | 2.9179 | 2.8888 | 5.5e-4 | 1.2e-6 |
| 3 | 2.9202 | 2.8958 | 0.1067 | 0.1053 |
| 4 | 3.2842 | 3.2578 | 0.1450 | 0.1369 |
| 5 | 3.2984 | 3.2699 | 3.0e-5 | 4.4e-5 |

Roots 2/3 are 2.3 meV apart and mix differently in the two codes; their
summed f agrees (0.1073 vs 0.1053).  E_corr −3.38401 vs TeraChem −3.38600.
Excitation energies 5–29 meV above TeraChem, the sign and size of the
rank-reduction offset seen across the campaign (§17.11).

Memory fixes, in the order they were hit:

* `fastccsd._fits` counted the nao²o² half-transformed block four times
  instead of two, so EWANIZ fell back to GPU4PySCF's CCSD, which fails with
  a frozen core ("Axis dimension mismatch").  DIIS vectors (packed, lower
  triangle of t2) go to the host when two spaces would exceed 20 % of the
  free device memory; same for the Λ DIIS.
* `_pack_singlet`/`_unpack_singlet`: elementwise kernels with the
  triangular index computed in place, no tril index arrays (2.9 GB at this
  size) and no transposed copies.
* `_davidson_nosym_host`: V and AV in pinned host memory as column blocks;
  the device holds the integrals, one sigma sub-block and one column chunk.
  Chosen automatically when fewer than 2·nwant+4 vectors fit on the device
  (`EOM_DAVIDSON_HOST=1` forces it).  Ritz vectors are written every three
  iterations to `eom.davidson_checkpoint(_left)`, so a run killed by the
  wall clock restarts from them.
* EE intermediates: wvOvV built in slices over its first index (peak one
  ov³ instead of three), the ov³ contractions of the sigma through
  `_ein_o` (slices of the ov³ operand; cupy.einsum otherwise made a full
  12.6 GB transposed copy), tau2 consumed and dropped before the
  end-of-sigma terms, and oovv/oooo/ovoo freed after the singlet build.
* AO ladder: integral group size from the free memory (a fixed nao/4 group
  was a 15.6 GB block here).
* `_on_pool` lifts the CuPy pool limit to 100 % for the EOM/Λ calls, as
  the CCSD does.
* Λ: all ov³ terms of `make_intermediates` and of `lambda_linear` sliced.

Measured left-solve memory (one vector per λ-linear call): Λ intermediates
44.2 GB, pool peak 55 GB per call, 4.9 GB driver local memory for the
(dd|dd) integral launches.  All EOM/Λ/property tests pass both normally and
with `EOM_DAVIDSON_HOST=1 EOM_EIN_SLICE=2 EOM_WVOVV_CHUNK=3`.

The right solve dominates: 50 iterations at ~3 min (one 1.45 GB vector per
sigma, ~35 s each), most of them spent in the 1e-5 → 1e-7 tail of the
energy test.  Starting it from better guesses (e.g. CIS/CC2) or loosening
the energy tolerance for the roots whose residual is already converged
is the obvious next saving.

### 17.14 Rank-reduced CCSD / EOM-CCSD (TeraChem's RR-EOM-CCSD)

`electrolites/rreom_gpu.py` reproduces the method behind the reference
dataset (TeraChem `ccbox_rrccsd` + `ccbox_rreomccsd`, papers in
`papers/RR-CC`: Parrish 2019, Hohenstein 2019, Hohenstein & Martinez 2021):
every doubles quantity — t2, λ2, the right and left EOM doubles — is
U R U^T with an orthonormal hole-particle projector U (ov x N), the
singles are full, and the working equations are the canonical ones
projected on U (x) U.  The residuals and sigma vectors are the existing GPU
kernels (`fastccsd.update_amps`, `eom_gpu._ee_sigma`,
`ccsd_lambda_gpu.lambda_linear`) applied to the reconstructed doubles and
projected back; U is rotated once so that U^T diag(e_a - e_i) U is
diagonal, which turns the papers' Lyapunov update into a division.

Conventions that matter for the projection: PySCF's t2/r2 and its
doubles residual / sigma are the αβ-determinant amplitudes and
projections, i.e. Koch's biorthonormal ones, so the right problem is
U^T σ(U R U^T) U with the identity metric.  PySCF's λ is not: <L|R> =
2 l1.r1 + Σ (2 l2 - l2[..ba]).r2, so the compressed left/Λ doubles are
U L U^T in the biorthonormal convention, l2 = (2X + X[..ba])/3, and the
left operator is P(G λ-linear(G^-1 E(L))) — the adjoint of the right
one in that pairing (checked to 1e-11 against the dense matrices).

Projectors, calibrated against the ranks TeraChem prints:

| | rule | Ir PEXRAL ranks (ours / TC) |
|---|---|---|
| ground (MP2) | eigenvalues of -(ia\|jb)/(Δ_ia+Δ_jb) above 1e-4, (ia\|jb) from the AO pivoted Cholesky truncated at 1e-2, denominator Cholesky 1e-2 | 377 / 389 |
| state-specific | paper II eq. 33 generator from the state's r1 and ω, same thresholds | 332-361 / 329-362 |
| state-averaged | eigenvalues of Σ_n U_n U_n^T above 1e-2 | 747 / 754 |

(An ov-pair Cholesky of the same threshold gave rank 192 and 36 mEh of
correlation energy too little; TeraChem's "Cholesky integral threshold"
is on the AO pair diagonal.  For the union, an SVD threshold of 1e-2 on
the stacked U gave 1144.)

Workflow (TeraChem's): RR-CCSD → RR-Λ → CIS seeds → state-specific
RR-EOM (one state at a time, its projector rebuilt from its singles
until ω moves < 1e-6, earlier states deflated, lowest root of the deflated
problem) → state-averaged right and left in the union space →
transition properties (`eom_gpu.transition_properties` on the
reconstructed vectors).  Two departures, both for robustness: a
state-averaged pre-pass in the union of the CIS-based projectors seeds the
state-specific solves with EOM-like singles in energy order (following
the CIS states lost near-degenerate partners when CIS and EOM order the
states differently: Pt CCENPT01 state 4 was +1.5 eV off), and the final
state-averaged solve is converged to |r| < 1e-5 (TeraChem: 1e-4).

The ladder: for compressed doubles its projection factorises with DF
(all auxiliary functions) as Σ_A y_A R y_A, y_A = Σ_i U_i^T B_A U_i
(naux N^2, built once per projector, device or pinned host), and the
r1 t1 pieces as (U^T ρ)(U^T θ)^T; the left singles' t1 contraction of
the ladder is done with the same factors.  It is used where an estimate
(4 naux N^3 per vector against one timed AO-direct ladder) says it is
cheaper: Pt EWANIZ AO ladder 27.7 s per vector, factorised ~0.5 s at
N ≈ 900 (the whole sigma ~6 s instead of 30 s); on small cases the AO
ladder is kept.  DF error on the excitation energies 0.1-0.3 meV
(PEXRAL, CCENPT01, DOVBEV).  Λ with the factorised ladder: EWANIZ 140 s
(canonical Λ 760 s).

Memory at o 66, v 288: expand/project go occupied block by block (no
(ov x ov) or transposed copies), finished states' doubles wait on the
host, the Cholesky factors are offloaded during the Λ intermediates, the
fastccsd integral cache is dropped after RR-CCSD, and a whole-ov v^3
transposed copy in `lambda_linear` (abkc,nkibc->nia) is gone (cp.dot
with an F-ordered view).  Every stage checkpoints (RR-CCSD, Λ, pre-pass,
each state, the state-averaged right solution).

Tests: `tests/test_rreom_gpu.py` (16 checks: U = 1 reproduces canonical
CCSD, Λ, EOM roots, f; truncated U: projected residual zero, Davidson ==
dense compressed matrix, left == right roots, left == adjoint of right;
projectors reproduce their generators; factorised DF ladder == direct).

Results against TeraChem (22 dataset complexes, nao 154-394, 5 singlet
roots each; one A100-80GB, nodes shared by four jobs; scripts and data in
`$PSCRATCH/eomcc_bench`: `run_rr.py`, `compare_rr.py`,
`summarize_rr.py`, `rr/`, `rr_figs/`):

| | Electrolites RR vs TeraChem RR | canonical EOM-CCSD vs TeraChem RR |
|---|---|---|
| excitation energies, MAE per case | median 3.1 meV | median +12.6 meV (mean of 5 roots) |
| max \|ΔE\| per case | median 4.7 meV | |
| E_corr | -0.36 … +0.72 mEh | +0.5 … +7.2 mEh |
| ranks (ground / union) | 3-10 % below TeraChem's | |
| wall time | median 6.7x faster (1.3-16.7x) | |

Pt EWANIZ (o 66, v 288, the largest): ΔE -0.8, +0.3, -0.6, -0.3,
-2.1 meV, f 0.1047 / 0.1395 against 0.1053 / 0.1369, E_corr -0.19 mEh;
10,500 s against TeraChem's 13,286 s (canonical: 14,247 s).  Its stages:
RR-CCSD 347 s, Λ 140 s, pre-pass 2870 s (rank 3132, y streamed from
the host), state-specific 3380 s, state-averaged right 1293 s / left
2280 s (union rank 2382), properties 102 s.

The outliers are state selection, not the equations: Pt GAWTUU (-212 meV
on root 5) — TeraChem's fifth state is the sixth, it missed one at
3.78 eV that our RR and the canonical run (+207 meV in the campaign) both
find; Ru ZICVAI01 (-59 meV) the same kind; Ir ACRHCO02 (+19/-25 meV on
roots 4-5) and Pt AHIGOP (f of a 4 meV-split pair 0.021 vs 0.041) are the
state-specific stage converging to a different member of a near-degenerate
pair, which changes the union space.  Ir IMIXOR is excluded (our SCF
lands 231 mEh below TeraChem's, as in the canonical campaign).

Where the time goes: against our canonical EOM-CCSD (with left vectors
and properties) the RR run is 1.2-1.9x slower below nao ≈ 290 (the
state-specific stage alone is ~300 sigma vectors at near full-rank cost;
the advantage over TeraChem there is the GPU code, not the compression)
and 0.3-0.9x of it from nao ≈ 290 up (AFAPEC, AHIGOP, EWANIZ), where
the factorised ladder and the factorised Λ pay off.  At EWANIZ the factorised ladder makes the
compressed sigma ~6 s (state-specific spaces, N ≈ 900) to ~15-20 s (union
space, y streamed), against 30 s full rank.  The pre-pass over seven CIS
projectors (rank 3132) is now the largest single stage there; its y
(149 GB) should be built in single precision or the pre-pass run with the
AO ladder.

**The canonical-vs-TeraChem differences are TeraChem's RR error.**  Use
canonical EOM-CCSD as the common reference: the §17.11 campaign, plus
EWANIZ from §17.13.  The comparison covers 22 complexes, with IMIXOR
excluded, and 106 states whose state matches:

| per state | mean | rms | range |
|---|---|---|---|
| TeraChem RR − canonical | −23.9 meV | 33.3 meV | −130 … +13 meV |
| our RR − canonical | −26.0 meV | 35.2 meV | −135 … +12 meV |
| TeraChem RR − our RR | +2.1 meV | 3.6 meV | −4.6 … +15 meV |

- Our RR error tracks TeraChem's (correlation 0.993, slope 0.97). It
  accounts for 98.9 % of Σ(TeraChem − canonical)². RR lowers ~90 % of
  the excitation energies.
- E_corr, TeraChem − canonical: −7.2 … −0.5 mEh. Ours: −7.0 … +0.1 mEh.
  TeraChem − ours: −0.7 … +0.4 mEh (again 98.9 %).
- Bright-state f, median |canonical − TeraChem| / TeraChem: 1.6 %. For
  our RR it is 0.6 %.

So the campaign's +12.6 meV, and its −50 … −130 meV states (KANQAS,
WIYBIR, LUNXAT03, NIYPUG, KEWDOG01), are the truncation error of
TeraChem's RR thresholds. They are not a difference in the canonical
code, SCF, ECP or integrals. The residual +2 meV fits our ranks being
3-10 % smaller, plus TeraChem's Cholesky integrals.

Four states do not match; in each, one code took a different state:
- **GAWTUU r5, ZICVAI01 r5:** TeraChem's state-specific stage took
  another state. Our RR and canonical agree.
- **ACRHCO02 r4/r5:** TeraChem agrees with canonical; ours took the other
  member of the pair.

Figure: `rr_figs/rr_error_decomp.png`.

**Why RR is slower than canonical below nao ≈ 290.**  Measured with
`prof_rr_can.py` (`prof_rrcan/`, one A100 per case), against canonical
sigma with the MO vvvv ladder:

| | PEXRAL (nao 154) | DOVBEV (nao 226) |
|---|---|---|
| canonical sigma, s/vector (single / block of 5) | 0.053 / 0.042 | 0.449 / 0.397 |
| share outside the ladder | 84 % | 82 % |
| RR sigma, state-specific space (N 336 / 474) | 0.055 / 0.044 | 0.410 / 0.383 |
| RR sigma, union space (N 747 / 1146) | 0.056 / 0.045 | 0.467 / 0.440 |
| sigma vectors, canonical (right + left) | 97 + 68 = 165 | 133 + 76 = 209 |
| sigma vectors, our RR (pre + SS + SA right + left) | 71+261+81+134 = 547 | 78+250+93+131 = 552 |
| sigma vectors, TeraChem (SS + SA right + left) | 140+21+36 = 197 | 138+28+41 = 207 |

The compressed sigma reconstructs the doubles, runs the canonical
contractions, and projects. Only the ladder is factorised, and at this
size it is 16-18 % of the sigma. So an RR sigma costs the same as a
canonical one.

The RR workflow needs 2.6-3.3x more sigma vectors. Five single-root
solves restart Davidson at every projector rebuild (~24 macroiterations).
That cost belongs to the method: TeraChem's counts run 181-812 over the
set, median ~380. Ours are larger still, for two reasons:
- the pre-pass (70-140 vectors);
- state-averaged convergence to residual 1e-5 / energy 1e-7, against
  TeraChem's 1e-4. That is ~215 vectors against TeraChem's ~60.

Fixed extras at PEXRAL:
- the CIS guess, 8 s;
- the factors, 1.3 s;
- a separate EE-intermediate build, 9 s;
- projector rebuilds, plus a one-off 15 s stall in the first deflated
  solve (not yet diagnosed).

Above nao ≈ 290 the canonical o²v⁴ ladder dominates. Once MO vvvv no
longer fits, the canonical code switches to the AO-direct ladder:
AFAPEC and AHIGOP canonical right take 2460 and 3090 s. The factorised
DF ladder needs no vvvv, so RR/canonical drops to 0.3-0.6. KEWDOG01
(nao 292, still the MO ladder) gives 0.87.

This matches the papers. The GPU RR-CCSD paper (JCP 155, 184110), with
every term factorised, reports RR-CCSD faster than CCSD "for all but the
smallest molecules". The RR-EOM paper (JCP 151, 164121) used a prototype
and left the O(N⁵) factorised EOM for future work.

To make RR pay off at small sizes:
1. Factorise the remaining doubles-doubles terms in the compressed basis
   (U^T W U per space; the oooo ladder and exchange-type rings via DF, as
   for the vvvv ladder).  Done for the terms where it pays, §17.15; the
   oooo ladder and the crossed ring do not factorise profitably.
2. Test the TeraChem state-averaged tolerance (1e-4). It would cut ~150
   vectors per case.

### 17.15 RR sigma: factorised rings and the T1-dressed ladder

Follow-up to §17.14: put the doubles-doubles terms of the compressed
sigma in the compressed basis where that is cheaper than the canonical
contraction on the reconstructed doubles.

**Where the canonical sigma spends its time** (`rrfac/prof_terms.py`,
5 vectors, one A100; shares of the whole sigma):

| | o, v | ladder | three o³v³ contractions | three o⁴v² |
|---|---|---|---|---|
| PEXRAL right / left | 31, 109 | 19 / 17 % | 34 / 31 % | 10 / 9 % |
| DOVBEV right / left | 49, 155 | 21 / 20 % | 41 / 41 % | 14 / 13 % |
| CARXAU right / left | 45, 183 | 26 / 24 % | 40 / 42 % | 11 / 10 % |
| KANQAS right / left | 48, 201 | 29 / 27 % | 40 / 44 % | 10 / 9 % |

The three o³v³ contractions per side are the T1 dressing of the ladder
(right `meaf,nijef` + `ma,nmbij`; left `l2t1 · ovvv`) and two ring
contractions.

**What factorises.**  Write doubles as ov x ov matrices, M = U R U^T,
X the doubles before the final Hr2 = X + X^T, and E the exchange
(E Y)[ia,jb] = Y[ib,ja].  The output is only needed as U^T X U.

- *Uncrossed rings, Coulomb type* (X = M W): U^T X U = R (U^T W U).
  The N x N matrix is built once per space, then N³ per vector.
- *Uncrossed rings, exchange type* (X = E(M) W): U^T X U = U^T (E(M) V)
  with V = W U (ov x N) built once per space.  That is (ov)²N per vector
  instead of o³v³, a factor ov/N (≈ 7 in the union space).
- *Crossed ring* (X = E(E(M) W)): needs the full o²v² product, so it
  stays o³v³.  TeraChem's RR-CCSD keeps the same term canonical (the "C
  term" of JCP 155, 184110).
- *T1 dressing*: the ladder plus its dressing terms is the ladder in
  T1-transformed integrals, Σ_ef (ae^|bf^) tau2[ijef] with
  a^ = a − Σ_m t1[m,a] m (left: the transpose).  So the dressing costs
  nothing extra inside whichever ladder a space uses:
  - DF: B^ = B − t1·B_ov in the factorised ladder (y_A then
    non-symmetric; left uses Σ y_A^T L y_A);
  - MO (ac|bd): dressed in place once per run (o v⁴);
  - AO-direct: T1-transformed virtual coefficients on the output (right)
    or input (left) side.

  Pair symmetry (ladder of X^T = transpose) still holds, so the i ≥ j
  trick stays.

Per side, three o³v³ contractions become one.

**The left operator in the Koch metric.**  The sigma is
U^T G(σ(G^-1 M)) U with G = 2 − E, which mixes Coulomb and exchange.
- The `lambda_linear` ring (L2[ikac] − L2[ikca]/2)·Wv is exactly M Wv / 2
  for L2 = G^-1 M. After G it is M Wv − E(M Wv)/2: N³ plus (ov)²N, the
  second through Y = U (L K), K = U^T Wv, built block by block.
- The other ring, E(L2)·Wo, after G is 1.5 E(E(G^-1 M) Wo). It contains
  the crossed E(E(M) Wo), so it stays canonical.
- G commutes with the dressed transposed ladder, as it did with the bare
  one.

**What does not pay** (estimated, not implemented):
- The oooo ladder and the o⁴v² tau2·ovov → tau term: in the compressed
  basis they become o²N² storage or naux(o²N² + o⁴N) work, against o⁴v²
  canonical.
- The DF vvvv ladder in the union space: 4 naux N³ per vector, with
  naux ≈ 1000 and N 1150-1580, is about twice o²v⁴/2. The cost model
  keeps the MO/AO ladder there, now dressed.

**Code.**
- `eom_gpu._ee_sigma(..., skip=('ring', 'dress'))`; `ladder` may be a
  callable.
- `ccsd_lambda_gpu.lambda_linear(..., skip=..., ladder=...)`.
- In `rreom_gpu`: `Rings` (per-space factors), `T1Ladder` (dressed
  canonical ladder, MO or AO), `dressed_vv` + `DFLadder(...,
  dressed=True)` with `project(..., trans=True)`.
- `Ops(rings=True, dress=...)`; `run(rings=True, dress=True)` is the
  default.
- The DF/AO cost model counts the dressing as free on both sides.
- `Ops.right/left` apply the DF ladder to all vectors of a call in one
  pass over y. Before, it was once per sigma block, and that is one
  vector at o 66, v 288. Where y does not fit on the device, every pass
  streams it from pinned host memory: 73 GB in Pt EWANIZ's union space.

**Tests.** `tests/test_rreom_gpu.py` now has 36 checks. The 20 new ones:
- right/left sigma with factorised rings == canonical (≤ 1e-15
  relative);
- ladder + dressing terms of `_ee_sigma` / `lambda_linear` == the T1
  ladder built from exact (ac|bd), ovvv, ovov (3e-12; singles 3e-14);
- the dressed DF ladder: projection, transposed projection under the Koch
  metric, and singles, against direct contraction (≤ 3e-15);
- left == adjoint of right with the dressed DF ladder + rings (1.5e-11);
- the T1 ladder on both the MO and the AO-direct path == direct, and the
  full right/left sigma with rings + T1 ladder == canonical (≤ 1.5e-15).

`test_eomee_props_gpu.py`, `test_eomee_lambda_gpu.py` and
`test_eom_gpu.py` (canonical paths, defaults unchanged) still pass.

**Per-sigma cost** (`rrfac/prof_sig.py`, s per vector in blocks of 5,
in the stored spaces of each case's RR run; ss0 = first state-specific
space, union = state-averaged space):

| | ss0 N | right | left | union N | right | left |
|---|---|---|---|---|---|---|
| PEXRAL (154) | 336 | 0.041 → 0.031 | 0.046 → 0.035 | 747 | 0.042 → 0.033 | 0.047 → 0.038 |
| DOVBEV (226) | 474 | 0.321 → 0.219 | 0.357 → 0.244 | 1146 | 0.373 → 0.276 | 0.397 → 0.302 |
| CARXAU (252) | 455 | 0.387 → 0.256 | 0.426 → 0.276 | 1336 | 0.492 → 0.371 | 0.528 → 0.401 |
| KANQAS (275) | 462 | 0.610 → 0.400 | 0.658 → 0.410 | 1583 | 0.816 → 0.623 | 0.847 → 0.643 |

That is 0.62-0.77x in the state-specific spaces and 0.74-0.81x in the
union space.

Where the same ladder runs, before and after agree to 1e-13. The
DF-dressed vs canonically dressed ss0 differ by DF error, ~1e-5
relative. Per-space factors are cheap: the union `Rings` take
0.02-0.04 s, and dressing the MO (ac|bd) and the DF factors takes
0.7-3.2 s once.

**End to end** (EOM stages re-run from the same RR-CCSD/Λ checkpoints,
old and new configuration on the same node, `rrfac/e2e.sh`,
`rrfac/cmp_e2e.py`):

| | EOM stages, s (before → after) | sigma vectors | ΔE (state-avg / state-specific) | total RR / canonical, before → after |
|---|---|---|---|---|
| PEXRAL (154) | 58.9 → 53.9 (0.92) | 547, unchanged | 0 / 0 | 2.10 → 1.99 |
| DOVBEV (226) | 284.5 → 228.3 (0.80) | 552, unchanged | 0 / ≤ 0.001 meV | 1.39 → 1.16 |
| CARXAU (252) | 454.0 → 369.7 (0.81) | 676, unchanged | 0 / ≤ 0.001 meV | 1.52 → 1.27 |
| KANQAS (275) | 616.5 → 492.1 (0.80) | 628, unchanged | 0 / ≤ 0.006 meV | 1.16 → 0.97 |

Oscillator strengths agree to 2e-8. "Total RR" is the earlier full run
(§17.14) minus the measured EOM saving; "canonical" is the campaign's
CCSD + right + Λ + left + properties.

So the crossover against canonical moves from nao ≈ 290 to ≈ 275.

**Pt EWANIZ** (o 66, v 288, union N 2382; the DF ladder streams 73 GB
of y from the host per pass):
- Controlled benchmark, one GPU, 5 right vectors (`rrfac/prof_big*.py`):
  - the non-ladder part goes 4.96 → 3.48 s per vector;
  - the whole sigma goes 12.5 → 8.9 s per vector. The rest of the gain
    is the one-pass ladder.
- The state-averaged stages, re-run from the stored state-specific
  checkpoints, alone on the node (`rr/Pt__EWANIZ_comp_0/fac2.json`):
  - right 1293 → 1090 s;
  - left 2280 → 1367 s;
  - properties 102 → 83 s.

  Sigma counts are the same (100 / 155). ΔE ≤ 0.003 meV, |Δf| ≤ 4e-7.
  The DF ladder is now 64 % of these stages: `t_ladder` is 1574 s of
  2457 s, and the rings take 56 s.

  An earlier run of the same stages, sharing the node with other GPU
  jobs and still streaming y once per vector, gave right 1310 s and
  left 1692 s. The likely cause is that the other jobs competed for
  host-to-device bandwidth, which hid the right side's gain. Time large
  cases alone.

The pre-pass (rank 3132) and the state-specific stage (2870 + 3380 s in
§17.14) run the same sigma and were not re-run, which would take ~2 h.

Below nao ≈ 275, RR still loses, now only on the sigma count (≈ 3x, §17.14).
At PEXRAL the sigma is no longer even the main cost: the state-specific
stage spends ~8-10 s of its 21 s in sigma vectors, and the rest in projector
builds, CIS and the Davidson. The remaining levers are the sigma count
(TeraChem's state-averaged tolerance 1e-4, a cheaper pre-pass) and that
fixed overhead.

The T1-dressed ladder is not specific to RR. The canonical EOM-EE and Λ
code could drop its dressing contraction the same way: one o³v³ per
sigma, 10-19 % of it at these sizes. Not done here.
