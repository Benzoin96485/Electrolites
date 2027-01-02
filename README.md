# Electrolites

GPU electronic-structure methods built on
[GPU4PySCF](https://github.com/pyscf/gpu4pyscf) and
[PySCF](https://github.com/pyscf/pyscf).

Electrolites began as drop-in replacements for GPU4PySCF's slowest kernels. It
now covers much more, and all of it is reached from `import electrolites`:

1. **A faster and more reliable GPU4PySCF.** `patch_all()` replaces the J/K,
   XC, VV10, density-fitting, gradient, Hessian and response kernels that
   GPU4PySCF already has. A patched run computes the same quantity (energies to
   7.3e-12 Eh) and fits calculations that GPU4PySCF cannot fit on one card. On
   GPU4PySCF 1.8.1, entry points that return wrong answers now raise an error,
   and the crashes and silent errors found along the way are fixed.
2. **Methods that GPU4PySCF does not have.** `enable()` adds coupled cluster
   up to DF-CCSD(T) analytic gradients and open-shell UCCSD(T), EOM-CCSD and
   rank-reduced EOM-CCSD, ADC(2), and DLPNO-MP2/CCSD(T) with analytic gradients
   across the GPUs of a node. It also adds CASSCF with gradients and couplings,
   MC-PDFT, NEVPT2 and multistate CASPT2, double hybrids, RPA and GW, magnetic,
   vibrational and response properties, and periodic correlation and excited
   states. All of these run on the GPU.
3. **End-to-end workflows.** Electrolites computes spin-forbidden reaction
   kinetics from a starting geometry (`electrolites.isc`) and runs
   DLPNO-CCSD(T) on proteins on one node. For high-throughput dataset labeling
   it adds SCF recovery and a JIT warm-up.

Every method is checked against an independent reference: PySCF or
pyscf-properties on the CPU, ORCA 6.1.1, Psi4 1.11, TeraChem, NAST, a
determinant-space brute force, or finite differences. Every number in this
file was measured in this repository, and `docs/` has the write-up behind
each one.

---

## Highlights

| | |
|---|---|
| **DLPNO-CCSD(T0) on proteins and long chains** | Crambin (642 atoms, 6177 basis functions, def2-SVP) runs on one 4×A100-80GB node. C300H602/def2-TZVP (12 912 functions) takes 2291 s after the SCF on 4 GPUs. Trp-cage (304 atoms) takes 1939 s on 4 GPUs. ORCA 6.1.1 takes about 2290 s on 64 cores and runs out of memory on 128 |
| **DLPNO-CCSD(T) analytic gradients** | LMP2, CCSD, (T0) and iterative (T). The closed-shell gradient of a 120-atom water cluster takes 47 min on 4 GPUs, with two components checked against finite differences to 1.1e-7 Eh/bohr. [High-spin ROHF and UHF/QRO gradients](docs/DLPNO_OPEN_GRADIENT.md) have a dense CPU reference and experimental local RI and multi-GPU options. |
| **Canonical coupled cluster with gradients** | DF-CCSD(T) analytic gradients (RHF) and DF-UCCSD(T) analytic gradients (UHF and high-spin ROHF). DF-UCCSD(T) energies on UHF and high-spin ROHF references; the DF-UCCSD is 48x faster than PySCF on 16 threads. EOM-EE-CCSD is up to 118x faster than a 128-core CPU node |
| **Rank-reduced EOM-CCSD** | Reproduces TeraChem's RR-CCSD / RR-EOM-CCSD on 22 transition-metal complexes, with a median deviation of 3.1 meV and a median 6.7x shorter wall time |
| **Multireference** | The GPU CASSCF is 32–60x faster per macro-iteration than PySCF on a CPU node. FIC-CASPT2 agrees with ORCA 6.1.1 to 1e-8 Eh and is 14–50x faster than ORCA's fastest CPU-node run. MS-, XMS-, XDW- and RMS-CASPT2 and QD-NEVPT2 are also available |
| **DFT at scale** | A 284-atom B3LYP SCF is 2.31x faster than GPU4PySCF. Density-fitted Hessians at 113 atoms and density-fitted gradients at 284 atoms run on one card, where GPU4PySCF cannot run them |
| **Spin-forbidden kinetics** | One command runs both minima, the MECP and the analytic Hessians at the crossing. It then computes SOMF spin–orbit coupling between CASCI states and Landau–Zener, weak-coupling and Zhu–Nakamura rates |

## How the package is organised

| layer | entry point | what it does | protection against upstream changes |
|---|---|---|---|
| Kernel replacements | `electrolites.patch_all()`, `patch(name, ...)` | 51 modules. Most replace a GPU4PySCF entry point with a faster kernel that computes the same quantity. The last three are not kernels: `gridresp_on` adds the grid response to DFT Hessians, `guards` makes wrong answers raise, and `fixes` repairs crashes | `check_targets()` refuses to patch if an entry point it replaces has moved |
| Added methods | `electrolites.enable(name)`, `enable_all()`, or the module's class | 90 registered features. Some are bound where PySCF binds its own methods (`mf.CASSCF`, `mf.stability`, `mf.DLPNO_CCSD_T`, `mycc.ipccsd`, …). Others are new classes (`DFCCSD`, `DFUCCSD`, `CASPT2`, `DoubleHybrid`, …) | `check_absent()` refuses to shadow a method that GPU4PySCF has since added |
| Packages and workflows | `electrolites.dlpno`, `electrolites.isc`, `electrolites.rreom_gpu`, `electrolites.warmup` | Multi-stage drivers with checkpoints and restarts | — |
| Opt-in policies | `ELECTROLITES_ADAPTIVE_SCF=1`, `ELECTROLITES_DF_METRIC_GUARD=1` | SCF recovery for labeling runs, and a rank check on the DF metric | Off by default |

If a feature declines a case, it hands the case to PySCF on the CPU and logs a
warning. It never falls back silently and never computes something else
(`electrolites/features.py`).

## Install

```bash
pip install gpu4pyscf-cuda12x      # or gpu4pyscf-cuda11x; 1.7.0 or 1.8.x
pip install git+https://github.com/Benzoin96485/Electrolites.git
# optional: pyscf-properties, the CPU reference of the ssc / nmr_uks tests
pip install "electrolites[properties] @ git+https://github.com/Benzoin96485/Electrolites.git"
```

The spin-crossing workflow also needs geomeTRIC (`pip install geometric`) for
its geometry optimizations, and matplotlib for `--plots`.

Nothing is compiled at install time. NVRTC builds every kernel at run time
through CuPy and caches it on the source hash. Only the angular-momentum
classes that the basis can reach are compiled, so a 6-31G\* job's first run
spends about 36 s on JIT instead of 98 s. `electrolites.warmup` moves that cost
off the first molecule of a dataset run:

```bash
python -m electrolites.warmup --basis def2-tzvp --elements Cu,Cl,C,H,N,O \
    --spin 2 --jobs 8 --cupy-cache /shared/cupy \
    --generated-dir /shared/electrolites/cuda
export CUPY_CACHE_DIR=/shared/cupy ELECTROLITES_GENERATED_DIR=/shared/electrolites/cuda
```

Two optional libraries need relocatable device code, so `nvcc` builds them on
first use (about 25 s, cached): a faster copy of GPU4PySCF's general exchange
kernel, and the Hessian's second-derivative ERI kernels. Without `nvcc`, those
two fall back to GPU4PySCF, which is slower but still correct.
`docs/PRIM_PAIR_AND_JIT.md`.

## Quick start

DFT with the faster kernels:

```python
import electrolites
electrolites.patch_all()          # faster kernels and correctness guards
electrolites.enable_all()         # methods GPU4PySCF does not have

from pyscf import gto
from gpu4pyscf import dft, scf

mol = gto.M(atom='h2o.xyz', basis='def2-tzvpp')
mf = dft.RKS(mol, xc='wb97m-v').run()
de = mf.nuc_grad_method().kernel()
hess = mf.Hessian().kernel()      # grid response included by default
```

Correlated and multireference methods:

```python
from electrolites.dfccsd import DFCCSD
from electrolites.caspt2_gpu import CASPT2

hf = scf.RHF(mol).density_fit().run()
mycc = DFCCSD(hf, frozen=1).run()
g = mycc.Gradients(ccsd_t=True).kernel()      # DF-CCSD(T) analytic gradient

mc = hf.CASSCF(6, 6).run()                    # GPU DF-CASSCF
pt = CASPT2(mc)
pt.ipea = 0.25
pt.kernel()                                   # pt.e_tot
```

DLPNO-CCSD(T):

```python
mf = scf.RHF(mol).run()                       # or ROHF; a UHF goes through QROs
dl = mf.DLPNO_CCSD_T(pno='normal', triples='t0')   # 't0', 't1' or None
e_tot = dl.kernel(); dl.e                     # components: lmp2, ccsd, t0, ...
```

For [multi-level DLPNO energies](docs/M2_MULTILEVEL_DLPNO.md), supply a
zero-based atom partition and pair rules to either `DLPNO_MP2` or
`DLPNO_CCSD_T`. For example, on a water dimer ordered by molecule,

```python
dl = mf.DLPNO_CCSD_T(fragments=[[0, 1, 2], [3, 4, 5]],
                     pair_levels={(0, 1): 'tight'}, pno='normal')
dl.kernel()
print(dl.fragment_energies.pairs)  # both pair orders included
```

[Analytic fragment gradients](docs/DLPNO_FRAGMENT_GRADIENT.md) are available
for closed-shell MP2 and CCSD, high-spin ROHF/QRO MP2 and
[high-spin ROHF/QRO CCSD](docs/DLPNO_FRAGMENT_UCC.md). Closed-shell
direct response also partitions the correlation gradient by fragment
pair. High-spin CCSD separates the reference, unordered fragment pairs
and five correlation components. The total includes global singles.
[Field response](docs/DLPNO_FRAGMENT_FIELD.md) gives relaxed densities
and dipoles for total energies and individual terms of closed-shell
and high-spin DLPNO-MP2 and CCSD. Fragment triples for
[RHF](docs/DLPNO_FRAGMENT_TRIPLES.md) and [high-spin ROHF/QRO](docs/DLPNO_FRAGMENT_UTRIPLES.md)
include gradients and
one-electron response through T0 and iterative triples. These derivatives hold the
choice of discrete pair and orbital domains fixed.

For [local energy decomposition](docs/M2_LED.md) on noncovalent
fragments, request `led=True` on the CC driver. Supply isolated
calculations or specify integer charges to run them at the complex geometry.

```python
from electrolites.dlpno import led

dl = mf.DLPNO_CCSD_T(fragments=[[0, 1, 2], [3, 4, 5]], led=True)
dl.kernel()
x = led.interaction(dl, charges=[0, 0])
print(x.components, x.e_int, x.fp_led().total)
```

For RHF, `cc_convention="gross_unordered"` and `cc_singles_scale=.03`
enable [separate singles spaces](docs/DLPNO_CC_RANKS.md). Use shared
singles for fragment gradients. These options leave the HFLD and
standalone MP2 drivers unchanged.

For a single alpha SOMO, `cc_convention="nev_doublet"` with
`cc_singles_scale=.03` uses [spin-free NEV spaces](docs/DLPNO_NEV_DOUBLET.md)
for CCSD or T0 energies and LED. The
[auxiliary pair denominator](docs/DLPNO_SOMO_SIGN.md) follows the
published convention by default. `nev_somo="removal"` reproduces
the measured ORCA 7 retained fractions in the tested doublets.

For [Hartree–Fock plus London dispersion](docs/M3_HFLD.md), review
the detected fragments or supply your own. The driver projects out
intra-subsystem doubles during CC iterations. For one-SOMO NEV spaces see
the [auxiliary-pair sign controls](docs/HFLD_NEV.md#auxiliary-somo-sign-control).
Some strong-pair energies
differ from ORCA 7.

```python
electrolites.enable('hfld')
ld = mf.HFLD(fragments='auto')
print(ld.fragments)
ld.kernel()
print(ld.e_tot, ld.dispersion, ld.interaction(charges=[0, 0]).e_int)
```

Spin-forbidden kinetics, from a geometry to k(T):

```bash
python -m electrolites.isc.workflow input.json workdir --plots
# input.json: {"xyz": "mn.xyz", "charge": 0, "low": 0, "high": 2,
#              "method": {"xc": "b3lyp5", "basis": "def2-tzvp"}}
```

## Capabilities

Tags in the tables: **[G+E]** means that GPU4PySCF has the method and
Electrolites replaces its kernels or extends it. **[E]** means that the method
is implemented here. Unless a row says otherwise, speed-ups compare one
NVIDIA A100-SXM4-80GB with one full CPU node (2x AMD EPYC 7763, 128 cores).
The CPU reference is PySCF 2.13 or pyscf-properties, with 32 threads for the
CAS-based methods and 128 otherwise, and ORCA 6.1.1 where ORCA is named. The
basis is def2-SVP unless noted. `docs/FEATURE_TARGETS_PYSCF_2.13.md` and
`docs/CPU_BASELINE.md` have the full numbers.

### Derivatives at a glance

| method | references | energy | analytic gradient | Hessian |
|---|---|---|---|---|
| HF / DFT: LDA to meta-GGA, range-separated, VV10, PCM | RHF/RKS, UHF/UKS | [G+E] | [G+E] | [G+E], grid response on by default |
| HF / DFT | ROHF/ROKS | [G] | [E] | GPU4PySCF's is wrong, so it raises |
| sfX2C1e HF / DFT | R, U | [G], repaired | [E] | — |
| QM/MM with point or Gaussian MM charges | RHF/RKS | [G+E] | [G+E] | [E] |
| ΔSCF (MOM / IMOM) | UHF/UKS | [E] | [E] | — |
| TDA / TDDFT, spin-flip TDDFT | R, U | [G+E] | [G+E], with NACs | — |
| DF-MP2, SCS-MP2 | RHF, hybrid RKS, UHF | [G] | [E] | — |
| ROHF-MP2 (RMP2) | high-spin ROHF | [E] | [E] | — |
| Double hybrids (25 named) | RKS, UKS | [E] | [E] | — |
| DF-CCSD, DF-CCSD(T) | RHF | [E] | [E] | — |
| DF-UCCSD, DF-UCCSD(T) | UHF, high-spin ROHF | [E] | [E] DF-UCCSD and DF-UCCSD(T) on UHF and high-spin ROHF | — |
| DLPNO-MP2 | RHF, ROHF / QRO, [UHF / UKS](docs/M5_DLPNO_UMP2.md) | [E] | [E] CPU, optional GPU acceleration | Unrestricted relaxed densities |
| DLPNO-CCSD(T0), DLPNO-CCSD(T) | RHF, ROHF / QRO | [E] | [E] RHF, high-spin ROHF / QRO (CPU, optional GPU acceleration) | — |
| CASSCF, SA-CASSCF (DF) | any spin | [E] | [E], with SA-CASSCF NACs | — |
| MC-PDFT, NEVPT2, CASPT2 and multistate variants | CASSCF / CASCI | [E] | — | — |
| EOM-CCSD, EOM-CCSD(2), RR-EOM-CCSD | RHF | [E] | — | — |
| ADC(2) EE/IP/EA | RHF, UHF | [E] | — | — |
| EOM-IP/EA/EE-CCSD, spin-flip EOM-CCSD (DF) | UHF, high-spin ROHF | [E] | [E], isolated states | — |

### SCF and DFT

| capability | how | validation and timing |
|---|---|---|
| J, K, XC, VV10 and DF builds for RKS/UKS, direct or density-fitted | `patch_all()` [G+E] | Same energy as GPU4PySCF to 7.3e-12 Eh. The 284-atom SCF is 2.31x faster, and the Ni dithiolene UKS SCF is 4.64x faster ([details](docs/GPU4PYSCF_KERNELS.md)) |
| RIJONX (`density_fit(only_dfj=True)`), which GPU4PySCF 1.8.1 cannot run | `patch_all()` (`fastdfj`) | A 284-atom B3LYP SCF takes 64.1 s, against 300.5 s with full DF |
| Stability analysis: RHF/RKS to UHF or complex, UHF/UKS to GHF or complex, ROHF/ROKS internal | `enable('stability')`, `mf.stability()` [E] | 41–66x |
| ROHF/ROKS analytic gradients, direct and DF | `enable('rohf_grad')` [E] | Replaces a CPU fallback |
| sfX2C1e nuclear gradients, RHF/RKS/UHF/UKS | `enable('x2c_grad')` [E] | 22x (Pt(II) complex, UKS PBE, all-electron) |
| SAP initial guess | `enable('sap')` [E] | — |
| Adaptive SCF recovery for RKS/UKS, including DF and C-PCM | `ELECTROLITES_ADAPTIVE_SCF=1` [E] | In a matched labeling pilot, 7/10 runs converge against 2/10 for the native SCF. On 24 historical successes, all 24 are accepted and forces agree to 3.8e-8 Eh/bohr ([guide](docs/ADAPTIVE_SCF.md)) |
| DF metric rank check | `ELECTROLITES_DF_METRIC_GUARD=1` [E] | Detects near dependence that the Cholesky factorization accepts ([guide](docs/DF_METRIC_GUARD.md)) |
| PARI (robust pair-atomic) fitting, a different approximation (energies only) | `electrolites.dflocal.density_fit(mf)` [E] | 2e-5 to 8e-5 Eh per atom from global DF. At 284 atoms, the coefficients take 0.79 GB, where global DF stores 86.4 GB |
| [Point-group symmetry](docs/M4_SYMMETRY.md) in D2h and its subgroups | `symmetry` [E] | Symmetrized geometry, orbital and state labels, occupations per irrep in SCF, CI and CASSCF on CPU or GPU. [Unique shell quartets](docs/M4_SYMMETRY.md#exact-coulomb-and-exchange-from-unique-shell-quartets) for conventional J/K with `symmetry.adapt(mf, petite=True)` |
| [Magnetic picture change](docs/M6_MAGNETIC_PC.md) | `magnetic_pc.magnetic_operators`, `efg_hfc.hfc` [E] | One-electron DKH1, DKH2, X2C and ZORA spin and nucleus-orbit matrices, point or Gaussian magnetization |
| [Spin-free X2C with transformed Coulomb integrals](docs/M6_X2C_COULOMB.md) | `x2c_coulomb.build`, `.solve` [E] | RHF/UHF in the fixed one-electron subspace, analytic forces, dipoles, EFG, contact and spin hyperfine response on CPU and CUDA |
| [Molecular mean-field X2C](docs/M6_X2C_MEAN_FIELD.md) | `x2c_mean_field.solve` [E] | Spin-free Dirac–Coulomb RHF/UHF, Fock decoupling, fields, HFC, EFG and analytic forces |
| [Complex spinor X2C](docs/M6_X2C_SPINOR.md) | `x2c_spinor.solve(mol)`, `x.stability()`, `x.stabilize()` [E] | Dirac–Coulomb HF, unrestricted or paired. CPU/CUDA gradients, dipoles, contact density, EFG and dense local electronic stability. |
| [Four-component electric response](docs/M6_SPINOR_RESPONSE.md) | `x.response(omega)`, `x.quadratic((u,v))` [E] | Damped dipole response and [first hyperpolarizabilities](docs/M6_SPINOR_QUADRATIC.md) with both Dirac sectors |
| [Spinor current](docs/M6_SPINOR_VELOCITY.md) | `x.velocity(omega)` [E] | Coupled Dirac and commutator responses, mixed gauges, signed poles and optional spin direction constraint. |
| [One-electron spectrum](docs/M6_SPINOR_SPECTRUM.md) | `spinor_spectrum.one_electron` [E] | All signed RKB lines, multipoles, scalar moments and regular velocity response. |
| [One-electron magnetic curvature](docs/M6_SPINOR_MAGNETISM.md) | `spinor_magnetism.one_electron` [E] | Mean doublet curvature, signed contributions, point and Gaussian nuclear moments. |
| [London magnetic curvature](docs/M6_SPINOR_MAGNETIC_BALANCE.md) | `spinor_magnetism.one_electron` [E] | Select `gauge='london'` and `balance='rmb'` independently for a Kramers pair. |
| [Self-consistent spinor magnetism](docs/M6_SPINOR_MAGNETIC_RESPONSE.md) | `spinor_magnetic_response.kernel` [E] | Coupled magnetic and nuclear perturbations, both shielding orders and density derivatives. |
| [Self-consistent London magnetism](docs/M6_SPINOR_LONDON_RESPONSE.md) | `spinor_london_response.kernel` [E] | Magnetizability and shielding in moving bases, with a three-field shielding path. |
| [Relativistic rotor constants](docs/M6_SPINOR_ROTATION.md) | `spinor_rotation.kernel` [E] | Resolve orbital and spin currents, isotope factors and mass effects. |
| [Four-component VCD](docs/M6_SPINOR_VCD.md) | `spinor_vcd.kernel` [E] | Predict signed harmonic IR and VCD spectra from a paired Dirac–Coulomb state. |
| [Dirac nuclear couplings](docs/M6_SPINOR_SSC.md) | `spinor_ssc.kernel` [E] | Pair tensors, reduced couplings and signed J from the static magnetic response. |
| [Sternheim approximation](docs/M6_SPINOR_STERNHEIM.md) | `spinor_ssc.sternheim` [E] | Electronic rotations and separate large and small orbital diamagnetic terms. |
| [Spinor multipoles](docs/M6_SPINOR_MULTIPOLE.md) | `x.multipole(omega)`, `spinor_multipole.atomic(x)` [E] | Nine electric fields, coupled complex response, Hirshfeld partitions, gradients and Hessians with a quadratic potential. |
| [Four-component plane integrals](docs/M6_SPINOR_DISPLACEMENT.md) | `spinor_displacement.kernel` [E] | Resolve large and small components and project the induced charge along an arbitrary direction. |
| [Dispersive spinor Raman profiles](docs/M6_SPINOR_SPATIAL_RAMAN.md) | `spinor_spatial_raman.kernel` [E] | Follow complex large and small components on moving planes at a given frequency and polarization. |
| [Spinor EFG slopes](docs/M6_SPINOR_EFG.md) | `x.efg_grad()` [E] | Contact density, quadrupole coupling and Mössbauer derivatives at selected probes. |
| [Spinor vibrations](docs/M6_SPINOR_HESSIAN.md) | `x.nuclear_response()`, `x.hessian()`, `x.raman(omega)` [E] | Analytic Hessian, IR and [dispersive Raman activities](docs/M6_SPINOR_RAMAN.md) |
| [Dirac Kramers doublets](docs/M6_SPINOR_DOUBLET.md) | `spinor_doublet.project(state)`, `.one_electron(mol)` [E] | Pseudospin g and magnetic hyperfine tensors on CPU and CUDA. [London and magnetic balance](docs/M6_SPINOR_LONDON.md) for one or many electrons. |
| [Spinor nonorthogonal CI](docs/M6_SPINOR_NOCI.md) | `spinor_noci.solve(ref, states)` [E] | One common electron space, spin-axis and rotation generators, paired roots, [London and magnetic balance](docs/M6_NOCI_LONDON.md), magnetic tensors and overlap-cutoff checks |
| [Molecular X2C hyperfine response](docs/M6_X2C_MAGNETIC_RESPONSE.md) | `x2c_magnetic_response.analyze` [E] | Linear one- and two-electron spin–orbit terms, signed virtual response and the negative-energy correction |
| [DKH hyperfine response](docs/M6_DKH_HFC.md) | `dkh_hfc.operators`, `dkh_hfc.analyze`, `dkh_hfc.gradients` [E] | DKH1/2 UHF and UKS spin, explicit mixed and orbital tensors with [analytic nuclear derivatives](docs/M6_DKH_HFC_GRAD.md) in vacuum and Gaussian PCM models. Supports RI-J, RI-JK and Dobson current response |
| [Scalar EFG, contact and ⁵⁷Fe spectrum derivatives](docs/M6_ELECTRIC_PC_GRAD.md) | `efg_hfc.efg_grad`, `efg_hfc.gradients`, `mossbauer.gradients` [E] | DKH1/2 and X2C in vacuum or [equilibrium PCM](docs/M6_SCALAR_PCM_GRAD.md). Point and Gaussian nuclei, shared electric and magnetic response on CPU and GPU. Isomer shifts require a matching fit. |
| [Spin hyperfine response with scalar relativity](docs/M6_MAGNETIC_PC_GRAD.md) | `efg_hfc.hfc_grad` [E] | DKH1/2, X2C and ZORA in vacuum or equilibrium PCM with orbital, decoupling and moving-probe response. Cartesian and selected displacement derivatives include the antisymmetric part. |
| [Scalar DKH2, ZORA and sfX2C1e](docs/M6_DKH_ZORA.md) | `scalar_rel` [E] | Finite nuclei and picture-change corrected dipoles, electric field gradients and contact densities. [Scaled ZORA](docs/M6_DKH_ZORA.md#scaled-zora-orbital-energies) reports single-point orbital energies without changing the SCF solution. |
| [Skala 1.1](docs/M6_SKALA.md) | `skala.ks(mol, checkpoint)` [E] | RKS and UKS, energies and analytic gradients with D3(BJ), [Polarizabilities, TDA and Casida response](docs/M6_SKALA_RESPONSE.md), [analytic Hessian and IR](docs/M6_SKALA_HESSIAN.md) and [static hyperpolarizability and Raman response](docs/M6_SKALA_CUBIC.md), [TDA gradients, dipoles and root tracking](docs/M6_SKALA_TDA_GRADIENTS.md) and [full Casida gradients and dipoles](docs/M6_SKALA_CASIDA_GRADIENTS.md). PyTorch CPU or CUDA XC, host SCF and Coulomb integrals. |
| [Skala excited-state densities](docs/M6_SKALA_STATE_DENSITY.md) | `td.state_density(state=1)` [E] | Relaxed total and difference densities, time-even transition and spin components for TDA or Casida roots. |
| [Skala with scalar ECPs](docs/M6_SKALA_ECP.md) | `skala.ks(mol, checkpoint)` [E] | Rb–Xe with the 28-electron def2-ECP, including moving grids, Hessians and infrared derivatives. |
| [SmartSCF finalizers](docs/M1_SMARTSCF.md) | `smartscf.kernel(mf, method='auto')` [E] | Orbital BFGS, augmented Hessian and Newton steps with projected DIIS, constraints and stability checks |
| [SmartSCF AO start](docs/M1_SMARTSCF_START.md) | `smartscf.kernel(mf, start='ao')` [E] | Full diagonalization and AO commutator DIIS, with separate convergence and stability checks. |
| [MO-DIIS and KDIIS](docs/M1_SMARTSCF_KDIIS.md) | `smartscf.kernel(mf, start='mixed')` [E] | AO to MO handoff or explicit MO startup with shared rotation coordinates and recovery steps. |
| [SmartSCF with ordinary SCF startup](docs/M1_SMARTSCF_LEAN.md) | `smartscf.kernel(mf, start='lean2ah', method='ah')` [E] | Handoff to orbital optimization with rejection recovery and shared iteration limits. |
| [Stable SCF selection](docs/M1_SMARTSCF_HARD.md) | `smartscf.multistart` [E] | Try multiple solver routes and starting densities, rank internally stable solutions and report each attempt. |
| [TRAH SCF, frozen orbitals](docs/M1_TRAH_SCF.md) | `trah.kernel(mf)` [E] | Second-order SCF for RHF, UHF, ROHF and KS with a final Hessian check. Slower than DIIS when DIIS converges |
| [ROHF variants, CAHF and SAHF](docs/M1_ROHF_VARIANTS.md) | `rohf_variants` [E] | Nine canonicalizations and averaged open shells |
| [CSF-ROHF](docs/M1_CSF_ROHF.md) | `csf_rohf` [E] | ROHF for one configuration state function of any spin coupling, with gradients and stability |
| [CSF-ROPT2](docs/M5_CSF_ROPT2.md) | `csf_ropt2.kernel(mf, reference)` [E] | Internal CISD or [CEPA(0)](docs/M5_CSF_CEPA0.md) and eight Dyall classes for a single CSF, exact or RI external integrals, [state-tracked numerical gradients](docs/M5_CSF_ROPT2_GRADIENT.md) on CPU or GPU and [analytical gradients](docs/M5_CSF_ROPT2_ANALYTIC.md) on CPU or GPU |
| [Automatic ΔSCF spectra](docs/M3_AUTO_DELTA_SCF.md) | `auto_dscf.spectrum` [E] | Purified, ROHF-CSF (HF) and single-determinant schemes, checks of state character and triplet partner |
| [ΔSCF saddle points](docs/M3_DSCF_SADDLE_POINTS.md) | `dscf_saddle` [E] | Generalized mode following, freeze-and-release and saddle order for RHF, UHF, RKS and UKS, CPU and GPU |
| [Nonorthogonal SCF states](docs/M3_NONORTHOGONAL_STATES.md) | `nonorthogonal` [E] | Transition moments, NOCI and Mulliken–Hush couplings between ΔSCF states |
| [Legacy xTB COSMO](docs/M6_GFN_COSMO.md) | `gfn.GFN(mol, 2, model='xtb-cosmo', solvent='water')` [E] | Native GFN1/2 and spin-polarized variants. Analytic gradients and a versioned external control. |
| [Static pressure on GFN cavities](docs/M6_GFN_PV.md) | `gfn.GFN` [E] | Choose `pv` in GPa for native GFN1/2 and their spin-polarized variants. |
| [Electronic pressure on GFN densities](docs/M6_GFN_GOSTSHYP.md) | `gfn.GFN` [E] | Set `gostshyp` in GPa to include the pressure potential in GFN1/2 and spin-polarized SCF and gradients. |
| [Continuum electrostatics for GFN](docs/M6_GFN_MOIST.md) | `gfn.GFN` [E] | Couple GFN1/2 valence charge densities to eight linear MOIST models with optional simultaneous pressure. |
| [GFN nonlinear solvation](docs/M6_GFN_SLIC.md) | `gfn.GFN` [E] | Couple GFN1/2 to nonlinear SLIC, with pressure terms and implicit solvent response. |
| [GFN fractional occupations](docs/M6_GFN_MOIST_FOD.md) | `gfn.GFN` [E] | Evaluate fractional occupations, reduced orbital populations and fixed-particle thermal response with pressure and continuum solvation. |
| [GFN real-space densities](docs/M6_GFN_FOD_GRID.md) | `gfn.GFN` [E] | Map valence, spin and fractional occupation densities and their temperature response to points or cube files. |
| [GFN electric response](docs/M6_GFN_ELECTRIC.md) | `gfn.GFN` [E] | Calculate finite-field free energies, gradients and canonical polarizabilities with frozen or relaxed solvent response. |
| [GFN quadratic fields](docs/M6_GFN_QFIELD.md) | `gfn.GFN` [E] | Calculate gradients and the full response to three uniform and six quadratic field components. |
| [GFN first hyperpolarizability](docs/M6_GFN_HYPER.md) | `gfn.GFN` [E] | Compute static first hyperpolarizability with thermal occupations and coupled solvent response. |
| [GFN infrared spectra](docs/M6_GFN_IR.md) | `gfn.GFN` [E] | Compute analytic dipole gradients and IR intensities from an input Hessian or finite differences of gradients. |
| [GFN Raman spectra](docs/M6_GFN_RAMAN.md) | `gfn.GFN` [E] | Calculate analytic polarizability derivatives with equilibrated or frozen field response of a solvent. |
| [GFN external point charges](docs/M6_GFN_POINT_CHARGES.md) | `gfn.GFN` [E] | Polarize the shell charges, evaluate nuclear and external forces and differentiate the relaxed state. |
| [GFN-xTB and solvation](docs/M6_XTB.md) | `xtb.run(mol)` [E] | Native GFN, CPU tblite or external xtb, GFN0/1/2 and spGFN1/2, ALPB, ddCOSMO and CPCM-X. Analytic or explicit numerical gradients |
| [GFN parameter exchange](docs/M6_GFN_PARAMETERS.md) | `gfn_parameters.write_parameters(...)` | Read and validate dxtb JSON or explicitly convert fresh ORCA 7.0.0 exports |
| [Native GFN0-xTB](docs/M6_GFN0.md) | `xtb.run(mol, 0, backend="native", grad=True)` [E] | Gas, [ALPB](docs/M6_GFN0_ALPB.md) and [the xTB `--cosmo` P16 model](docs/M6_GFN0_COSMO.md), charge equilibration, EEQ stability diagnostics, orbitals and analytic gradients on CPU and CUDA |
| [Native GFN methods](docs/M6_GFN.md) | `gfn.GFN(mol, 2).run()` [E] | GFN1, GFN2, spGFN1 and spGFN2, spin and charge densities, FOD, [thermal stability and variational SCF](docs/M6_GFN_STABILITY.md), [ALPB](docs/M6_GFN_ALPB.md) and analytic gradients on CPU and CUDA |
| [MNDO, AM1 and PM3](docs/M6_NDDO.md) | `nddo.NDDO(mol, method).run()` [E] | RHF/UHF, OpenMOPAC and ORCA 7 parameter sets, analytic SCF gradients, CIS and MP2 |
| [ZNDDO/1 and /2](docs/M6_ZNDDO.md) | `znddo.ZNDDO(mol, method).run()` [E] | Two-centre Slater Coulomb tensors, RHF/UHF, analytic SCF gradients, stability, CIS and MP2 |
| [CNDO, INDO and ZINDO](docs/M6_NDO.md) | `ndo.NDO(mol, method).run()` [E] | /1, /2 and /S, RHF/UHF, analytic SCF gradients, CIS and MP2, CPU and CUDA |
| [Valence CIS gradients](docs/M6_NDO_CIS_GRAD.md) | `mf.cis_gradient(root=1)` [E] | Relaxed gradients for isolated roots, dense or matrix-free, including truncated orbital windows |
| [Valence MP2 gradients](docs/M6_NDO_MP2_GRAD.md) | `mf.mp2_gradient()` [E] | Analytic RHF/UHF gradients, spin-dependent energy windows, relaxed density, CPU and CUDA |
| [Valence Davidson](docs/M6_NDO_DAVIDSON.md) | `mf.cis(3, solver="davidson")` | Matrix-free CIS and real orbital stability, RHF and UHF, CPU and CUDA |

### Single-reference correlation

| capability | how | validation and timing |
|---|---|---|
| MP2 one-particle density and frozen natural orbitals | `enable('mp2_rdm')` [E] | — |
| DF-MP2 relaxed density and gradient: RHF, hybrid RKS or UHF reference, frozen core, SCS | `enable('dfmp2_grad')` [E] | 12–58x PySCF's DF relaxed density and 18–113x its conventional MP2 gradient. The UHF case is 43x faster |
| [RI-J gradients with direct exchange](docs/M2_MP2_RIJ_GRAD.md) | `patch("fastdfj")` and `enable("dfmp2_grad")` [E] | GPU SCF gradients on bare RHF, UHF, RKS or UKS references, plus RI-MP2 and high-spin ROMP2 derivatives. |
| High-spin ROHF-MP2 (RMP2): energy, relaxed density, gradient | `electrolites.dfromp2` [E] | Energies agree with ORCA 6.1.1 to 1e-9. The Cu macrocycle²⁺/def2-TZVP gradient takes 50.6 s |
| Double hybrids: 25 named functionals with GGA, meta-GGA and range-separated parents, RKS and UKS, with gradients | `electrolites.dhdft.DoubleHybrid` [E] | Energies agree with ORCA 6.1.1. The UKS gradient takes 21–29 s on the Cu macrocycle²⁺ |
| [Direct RPA and σ-functionals](docs/M3_RPA.md) | `rpa.RPA(mf).run()`, `.make_rdm1()`, `.gradient()` [E] | RHF/UHF/RKS/UKS energies, relaxed densities and gradients with [equilibrium PCM and SMD](docs/M3_RPA_PCM.md) and [GPU grid derivatives](docs/M3_RPA_GRID.md). Eleven published σ-functional sets agree with ORCA 7 to 3e-7 Eh |
| [Analytic X-alpha DFT](docs/M6_ADFT.md) | `adft.ADFT(mol).run()`, `mf.RPA()` [E] | Grid-free SCF and response, gradients, TDA/TDDFT, [analytic and numerical Hessians, dipole derivatives](docs/M6_ADFT_HESSIAN.md), [analytic polarizability derivatives and static Raman](docs/M6_ADFT_RAMAN.md) and RI-RPA. Optional GPU exchange fit. |
| Closed-shell direct RPA energy | `enable('rpa')` [E] | 6–15x |
| [Stationary double hybrids](docs/M3_OODH.md) | `oodh.OODH`, `oodh.pbe_qidh` [E] | Optimize GKS and scaled DF-PT2 together. RKS and UKS, analytic gradients and dipoles, CPU and GPU. See [ORCA controls](docs/M3_OODH_ORCA.md) |
| [Orbital-optimized and regularized RI-MP2](docs/M3_OOMP2.md) | `oomp2` [E] | RHF/UHF with SCS, SOS, κ, σ and σ². Densities and gradients for [fixed](docs/M3_REGMP2_RESPONSE.md) and [optimized](docs/M3_OOMP2_REGULARIZATION.md) orbitals. High-spin ROHF supports [fixed energies with optional singles](docs/M3_REGMP2_ROHF.md) and [common-orbital optimization](docs/M3_OOMP2_ROHF.md). |
| [MP2 and double-hybrid polarizabilities](docs/M3_MP2_POLARIZABILITY.md) | `mp2_polar.polarizability` [E] | Static dipole tensors, checked by finite fields. Use `freq=` for [dynamic RI-MP2](docs/M3_MP2_DYNAMIC.md) on RHF/UHF and [adiabatic double hybrids](docs/M3_DH_DYNAMIC.md) on RKS/UKS. |
| [One-electron RI-J response](docs/M3_MULTIPOLE_RESPONSE.md#one-electron-ri-j) | `multipole.polarizability` [E] | Treat a bare HF1e Hamiltonian and a general single-electron UHF functional consistently with their SCF energies. |
| [Scalar ECP multipole response](docs/M3_MULTIPOLE_ECP.md) | `multipole.polarizability` [E] | Choose canonical momentum or a nonlocal velocity operator. Includes dynamic and finite-field controls. |
| [One doubly occupied meta-GGA orbital](docs/M3_PAIRED_MGGA.md) | `multipole` [E] | Constrained kinetic-energy-density derivatives with real and complex rotation checks. |
| [Scalar ECP MP2 polarizability](docs/M3_MP2_ECP_DYNAMIC.md) | `mp2_dynamic.polarizability` [E] | Valence-only static and dynamic RI-MP2 with RHF or UHF and real or imaginary frequencies. |
| [Scalar ECP double hybrids](docs/M3_DH_ECP_DYNAMIC.md) | `dh_dynamic.polarizability` [E] | Static and dynamic valence response for RKS and UKS. Check the low-density grid contribution in diffuse systems. |
| [Fifth-order Møller–Plesset perturbation theory](docs/M5_MP5.md) | `mp5.kernel` [E] | RHF and UHF energies, relaxed densities, dipoles and analytic gradients on CPU or GPU. Exact or fitted integrals and optional frozen core |
| [Determinant triples](docs/M5_PROJECTED_TRIPLES.md) | `projected_triples.ProjectedTriples` [E] | CC3, CCSDT-1a/-1b/-2/-3/-4, CCSDT and CISDT on CPU or CUDA, including UHF and high-spin ROHF. For small systems. |
| [Iterative CCSDTQ](docs/M5_CCSDTQ.md) | `ccsdtq.CCSDTQ` [E] | RHF, UHF and high-spin ROHF energies on CPU or one GPU, exact or fitted integrals and frozen orbitals. Requires the `selected-ci` extra. |
| [External MRCC](docs/M6_MRCC.md) | `mrcc.write_input(mf, path)`, `mrcc.run(mf)` [E] | Experimental RHF single points. Integral and driver checks pass. Live energy tests require a separate MRCC installation. |
| [Parametrized CCSD, Brueckner and optimized doubles](docs/M5_PCCSD.md) | `pccsd.kernel` [E] | pCCSD, BCCD, BCCD(T) and OOCCD energies with RHF or UHF, exact or fitted integrals |
| [Coupled-pair shifts](docs/M5_CC_FAMILY.md) | `cc_family.kernel` [E] | ACPF/2, NACPF and NCEPA/1 energies for RHF and UHF. NCEPA/2 and /3 for RHF |
| [MP3, MP4, CCD, CISD, QCISD(T), CEPA, ACPF, AQCC](docs/M5_CC_FAMILY.md) | `cc_family` [E] | RHF/UHF energies with exact or fitted integrals. [Relaxed densities, dipoles and gradients](docs/M6_CC_FAMILY_GRAD.md) |
| [CC2, CC3, CCSDT-1 through -4, CCSDT and CISDT](docs/M5_CC_TRIPLES.md) | `cc_triples` [E] | RHF energies on CPU and GPU, UHF triples on CPU, singlet excitations with DF-CC2 |
| G0W0 quasiparticle energies (analytic continuation) | `enable('gw')` [E] | 8–13x |
| CCSD on the device, and the (T) correction | `patch_all()` (`fastccsd`), `enable('ccsd_t')` [G+E] | (T) is 7–8x faster, and the whole CCSD(T) is 9–19x faster |
| CCSD Λ, and one- and two-particle density matrices | `enable('cc_lambda', 'cc_rdm')` [E] | Λ is 14–43x faster, and the 2-RDM is 37–128x faster |
| DF-CCSD and DF-CCSD(T) analytic gradients, RHF reference | `electrolites.dfccsd.DFCCSD` [E] | Agrees with PySCF to 1e-13 and with finite differences to 3.7e-10. CCSD + Λ is 38x faster than PySCF on 16 cores. The (T) gradient takes 36 s (alanine dipeptide) and 19 min (ferrocene/def2-TZVP) ([M2_DFCCSD_GRAD](docs/M2_DFCCSD_GRAD.md), [M2_DFCCSD_T_GRAD](docs/M2_DFCCSD_T_GRAD.md)) |
| DF-UCCSD and UCCSD(T), UHF and semicanonical high-spin ROHF | `electrolites.dfuccsd.DFUCCSD` [E] | Agrees with PySCF to 3e-12. It is 48x faster than PySCF on 16 threads. Ferrocenium/def2-TZVP takes 797 s for the CCSD and 642 s for the (T) ([M2_DFUCCSD](docs/M2_DFUCCSD.md)) |
| UCCSD Λ and DF-UCCSD analytic gradients, UHF reference | `DFUCCSD(mf).Gradients()` [E] | Agrees with finite differences to 3.3e-10. Λ is 52–60x faster than PySCF on 16 threads ([M2_DFUCCSD_GRAD](docs/M2_DFUCCSD_GRAD.md)) |
| DF-UCCSD(T) analytic gradients, UHF reference | `DFUCCSD(mf).Gradients(ccsd_t=True)` [E] | Agrees with finite differences to 3.2e-10; PySCF's `grad.uccsd_t` is off by 2.6e-4. The (T) Lagrangian is built from slabs, never o³v³. The (T) gradient takes 148 s ([Fe(H2O)6]³⁺/def2-SVP) and 399 s (ferrocenium/def2-SVP) ([M2_DFUCCSD_T_GRAD](docs/M2_DFUCCSD_T_GRAD.md)) |
| ROHF-CCSD and ROHF-CCSD(T) analytic gradients, semicanonical high-spin ROHF reference | `DFUCCSD(rohf).Gradients(ccsd_t=...)` [E] | Agrees with finite differences to 1.0e-9 ([Fe(H2O)6]³⁺; ≤ 5e-12 on NH2 and CH2); neither PySCF nor ORCA 7 has ROHF-CC gradients. The ROHF orbital response adds under 0.6 s, so the timings match the UHF ones: the (T) gradient takes 148 s ([Fe(H2O)6]³⁺/def2-SVP) and 1946 s (def2-TZVP) ([M2_ROCCSD_GRAD](docs/M2_ROCCSD_GRAD.md)) |
| [Spin-flip EOM-CCSD total spin](docs/M3_UEOM_SF_SPIN.md) | `ueom_sf_spin.kernel` and `ueom_sf_spin.from_pairs` [E] | Signed unrelaxed ⟨S²⟩, ordered matrices and invariant group means for ΔMₛ = ±1 on UHF or high-spin ROHF. Optional correlated parent. |
| [Spin-flip EOM-CCSD densities and spectra](docs/M3_UEOM_SF_DENSITY.md) | `ueom_sf_density.kernel` and `ueom_sf_density.interstate` [E] | Unrelaxed target densities, atomic populations and spin-changing transition orbitals. Dipoles and signed oscillator strengths connect two targets with the same ΔMₛ. |
| Open-shell EOM-IP/EA/EE-CCSD and spin-flip EOM-CCSD on UHF or high-spin ROHF | `DFUCCSD(mf).run()`, then `.ipccsd()`, `.eaccsd()`, `.eomee_ccsd()`, `.eomsf_ccsd()` or `.eeccsd()` [E] | IP and EA include left vectors via `left=True` and [two-sided Dyson orbitals](docs/M3_UEOM_DYSON.md) via `.dyson_orbitals("IP")` or `.dyson_orbitals("EA")`. Spin-conserving EE supports `left=True` and [two-sided transition densities, dipoles and oscillator strengths](docs/M3_UEOM_PROPERTIES.md) via `.eomee_properties()`. [Spin flip](docs/M3_UEOM_SF_LEFT.md) supports `left=True` and `.eomsf_pairs(delta_ms=-1)` for biorthogonal roots in a chosen spin sector or `.eomsf_pairs()` for both sectors. The right sigma vectors agree with PySCF to 7.1e-12 relative across six references. The test requires four converged roots and CPU residuals below 1e-8 Eh. The 19-atom [Fe(H2O)6]³⁺ benchmark takes 384 s from SCF through all four sectors on an A100-40GB ([M2_DFUEOM](docs/M2_DFUEOM.md)). |
| [CVS-EOM-CCSD](docs/M3_CVS.md) for selected core holes | `cvs.solve(mc, core=0, sector="IP")` or `sector="EE"` [E] | RHF, UHF and high-spin ROHF support left and right IP and spin-conserving EE roots, plus absorption via `cvs.absorption`. The RHF EE sector covers singlets. DF-UCCSD supports core Dyson orbitals via `mc.dyson_orbitals(core=0)`. Select active occupied columns in the full MO numbering. |

### Local correlation: DLPNO (`electrolites/dlpno`)

The closed-shell code follows Psi4 1.11's DLPNO-CCSD(T) and agrees with Psi4
to 1e-7 Eh in the CCSD and 3e-8 Eh in the (T) at Normal and Tight PNO. The
open-shell code is high-spin ROHF, or
the quasi-restricted orbitals of a UHF, as in ORCA. Both run at the Loose,
Normal, Tight and VeryTight PNO presets, with semicanonical (T0) or iterative
(T).

| capability | how |
|---|---|
| DLPNO-CCSD(T0) and DLPNO-CCSD(T), closed and open shell | `enable('dlpno')`, `mf.DLPNO_CCSD_T(pno=..., triples='t0' or 't1')` |
| Standalone DLPNO-MP2 energy and gradient, including optional ROHF/QRO singles | `enable('dlpno_mp2')`, `mf.DLPNO_MP2()` |
| [Closed-shell scalar ECP gradients](docs/DLPNO_ECP_GRADIENT.md) | `solver.nuc_grad_method()` [E] | DLPNO-MP2, CCSD, T0 and T1. Includes exact exchange response with RI-J. |
| [Multi-level energies with local RI](docs/DLPNO_FRAGMENT_LOCAL.md) | `integral_backend="local"` [E] | RHF fragment MP2, CCSD, T0 and T1 with matching nuclear and field adjoints. |
| [Standalone RHF DLPNO-MP2 static polarizability](docs/DLPNO_MP2_SECOND.md) | `job.polarizability()` and `dlpno_field.hessian(job, operators)` for real symmetric probes |
| [Fragment-resolved RHF DLPNO-MP2 Hessians](docs/DLPNO_MP2_FRAGMENT_SECOND.md) | `dlpno_field.nuclear_hessian` [E] | Force constants, static response and harmonic IR with optional per-pair derivatives on dense RI parents. |
| [RHF DLPNO-MP2 force constants and IR](docs/DLPNO_MP2_SECOND.md#nuclear-motion-and-infrared-intensities) | `job.hessian()`, `dlpno_field.infrared(job)` and `dlpno_field.nuclear_hessian` for joint coordinate and field directions |
| [RHF](docs/M5_CCSD_F12.md) and [UHF CCSD(2)F12](docs/M5_UCCSD_F12.md) | `ccsd_f12.CCSDF12` and `UCCSDF12` with exact or fitted amplitudes, C or D correction and optional unscaled (T). See the UHF closed-shell control in the linked notes. |
| [UHF clusters with local pair spaces](docs/M5_UCIM_DLPNO.md) | `ucim.UCIM(mf, "dlpno-ump2")`, `"pno-uccsd"` or `"pno-uccsd(t)"` [E] | Independent alpha and beta spaces. The CC residual and optional semicanonical triples still use dense cluster contractions. |
| [Spin-resolved cluster-in-molecule correlation](docs/M5_UCIM.md) | `ucim.UCIM(mf, "uccsd(t)").kernel()` [E] | UHF, UMP2 through UCCSD(T), exact or fitted integrals. Spin pairs and triples, CPU and multi-GPU workers. Check the fit for the chosen method. |
| [CIM coupled-cluster gradients](docs/M5_CIM_CC_GRAD.md) | `cim.CIM(mf, 'ccsd(t)').response()` and `ucim.UCIM(mf, 'uccsd(t)').response()` [E] | RHF and UHF fixed-domain forces, relaxed densities and dipoles for canonical CCSD and central triples. Exact or fitted integrals. |
| [CIM-MP2 gradients](docs/M5_CIM_GRAD.md) | `cim.CIM(mf).response()` and `ucim.UCIM(mf).response()` [E] | Fixed domain memberships, RHF or UHF, analytic forces, relaxed density and dipole, CPU and GPU |
| [Cluster-in-molecule correlation](docs/M5_CIM.md) | `cim.CIM(mf, "mp2").kernel()` [E] | RHF MP2, CCSD, CCSD(T) and DLPNO solvers. Distance or differential-overlap domains, CPU and multi-GPU workers. |
| [High-spin DLPNO-CCSD(2)F12](docs/M5_UDLPNO_CCSD_F12.md), C and D | `udlpno_f12.UDLPNOCCSDF12(solver, cabs=...).run()` on a completed dense ROHF or QRO solver |
| [DLPNO-MP2-F12](docs/M5_DLPNO_F12.md) and [DLPNO-CCSD(T)-F12](docs/M5_DLPNO_CCSD_F12.md) with C and D approximations | `dlpno_f12.DLPNOF12(solver, cabs=..., approximation="D").run()` on a completed dense RHF solver |
| [High-spin ROHF and UHF/QRO analytic gradients](docs/DLPNO_OPEN_GRADIENT.md) with optional local RI, GPU triples derivatives and Jacobian transpose products | `mf.DLPNO_CCSD_T(triples='t1').nuc_grad_method(integral_backend='local', backend='cupy', ri_backend='gpu')` |
| [LED and fragment-pairwise LED](docs/M2_LED.md) for RHF and high-spin ROHF/QRO | `mf.DLPNO_CCSD_T(fragments=..., led=True)`, then `led.interaction`. GPU correlation with host analysis |
| [Doublet HFLD with NEV-PNOs](docs/HFLD_NEV.md) for a single SOMO | `mf.HFLD(fragments=groups, strong_model="pair_domain", pair_density="nev_doublet")`. For UHF add `qro_fock="spin_blocks"` to reproduce the frozen-core controls. |
| [Projected HFLD](docs/M3_HFLD.md) with automatic or explicit noncovalent fragments, subsystem grouping, UHF or QRO reference energy and optional HF/LED | `enable('hfld')`, `mf.HFLD(fragments=..., led=True)` |
| Analytic gradients (RHF) of LMP2, CCSD, (T0) and iterative (T), from a shared energy/gradient forward pass | `electrolites.dlpno.local.LocalDLPNO(...).nuc_grad_method()` |
| All GPUs of a node, with tiers in host memory and scratch, and restarts from the PNO stage or from the CC amplitudes | `DLPNO_NGPU`, `DLPNO_CKPT_PNO`, `DLPNO_CC_AMP` |
| Search for the lowest UHF of a radical by following instabilities | `electrolites.dlpno.uhf_ref.lowest_uhf` |

| system | size | hardware | result |
|---|---|---|---|
| C300H602 / def2-TZVP | 902 atoms, 12 912 functions | 4×A100-80GB | 2291 s after the SCF. The 2016 ORCA paper (Riplinger et al., one 2012 CPU core) reports 31.9 h |
| Crambin / def2-SVP | 642 atoms, 6177 functions | 4×A100-80GB, 4 h allocations with restarts | E_corr = −53.0485 Eh, about 8.6 h. The 2016 paper reports 93.6 h |
| Trp-cage / def2-SVP | 304 atoms, 2906 functions | 4×A100-80GB | 1939 s. ORCA 6.1.1 takes about 2290 s on 64 cores and runs out of memory on 128 |
| Accuracy: TightPNO (T0) error against canonical RI-CCSD(T), aug-cc-pVTZ | benzonitrile, phenyl radical | — | +1.80 / +1.61 mEh. ORCA 6.1 gives +5.80 / +4.29 mEh |
| Gradient: (H2O)40, NormalPNO, iterative (T) | 120 atoms, 960 AOs | 4×A100-80GB | 47.2 min. Two components agree with finite differences to 1.09e-7 Eh/bohr |
| Gradient: C34H70, NormalPNO, iterative (T) | 104 atoms, 826 AOs | 1 or 4×A100-80GB | 5613 s on one GPU and 3050 s on four |

[DLPNO energy guide](docs/README_dlpno.md),
[gradient usage and validation](docs/DLPNO_MULTIGPU_VALIDATED.md),
[shared-forward API](docs/DLPNO_SHARED_FORWARD.md),
[analytic derivation](docs/DLPNO_ANALYTIC_GRADIENT.md),
[open-shell derivation and validation](docs/DLPNO_OPEN_GRADIENT.md),
[local adjoint](docs/DLPNO_LOCAL_ADJOINT.md),
[standalone DLPNO-MP2](docs/M1_DLPNO_MP2.md).

### Excited states

| capability | how | validation and timing |
|---|---|---|
| TDA/TDDFT response kernels (J/K, fxc, VV10) | `patch_all()` [G+E] | TDA is 1.56–1.79x faster than GPU4PySCF |
| TDDFT force and all NACs in one batched solve, and the TDDFT gradient's two-electron term | `patch_all()` (`fastnacms`, `fasttdejk`) [G+E] | — |
| Spin-flip TDA/TDDFT with a multi-collinear XC kernel | `patch_all()` (`fastsfxc`) [G+E] | — |
| GHF TDA and TDHF | `enable('ghf_td')` [E] | TDA is 4–6x faster, and TDHF is 2x faster |
| ΔSCF with MOM/IMOM occupations, singlet spin purification, gradients, and state tracking across geometries | `enable('delta_scf')` [E] | Agrees with PySCF IMOM to 3e-10 Eh and with ORCA DeltaSCF to 5e-9 Eh |
| EOM-IP/EA-CCSD (right and left), and singlet, triplet and spin-flip EOM-EE-CCSD. Singlet left vectors and oscillator strengths | `enable('eom')`, `mycc.ipccsd()`, `eomee_ccsd_singlet()`, `eomsf_ccsd()` [E] | IP is 7–18x, EA 11–39x and EE 49–118x faster. Properties are checked against a determinant-space reference |
| [Spin-flip EOM-CCSD gradients](docs/M3_UEOM_SF_GRAD.md) and [optimization](docs/M3_UEOM_SF_SCANNER.md) | `ueom_sf_grad.kernel`, `ueom_sf_scanner.Scanner` [E] | Isolated roots of either spin polarization on UHF or high-spin ROHF. Relaxed densities and analytic total energy gradients. Frozen occupied orbitals allowed. |
| [Degenerate spin-flip derivatives](docs/M3_UEOM_SF_DEGENERATE.md) | `ueom_sf_degenerate.kernel`, `ueom_sf_degenerate.from_pairs` [E] | Ordered derivative matrices, directional slopes, branch gradients and relaxed spin densities for an isolated cluster with fixed ΔMₛ. |
| [Relaxed spin-flip populations](docs/M3_UEOM_SF_RELAXED.md) | `ueom_sf_relaxed.solve`, `ueom_sf_relaxed.from_pairs` [E] | Mulliken, Löwdin and Hirshfeld charge and spin changes relative to a relaxed DF-UCCSD parent. Total or spin-resolved natural difference orbitals. GPU response and CPU analysis. |
| [Spin-flip EOM-CCSD state tracking](docs/M3_UEOM_SF_TRACKING.md) | `ueom_sf_tracking.SFTracker(index=0)` [E] | Follow an isolated target within one ΔMₛ sector across geometries. Compare both ordered transition densities and check `accepted` before using the new index. |
| [EOM-EE-CCSD state tracking](docs/M3_EOM_TRACKING.md) | `tracker = EETracker(index=0)` [E] | Call `tracker.update(mc, props)` at each geometry. Request `with_density=True` for RHF singlets or spin-conserving DF-UCCSD valence or CVS roots. Inspect `accepted` before using the index. |
| [Local IP and EA EOM-CCSD](docs/M3_LOCAL_EOM.md) | `local_eom`, `local_ueom` [E] | RHF and UHF IP/EA, paired left and right roots, DLPNO back transformation and Dyson orbitals |
| [RHF local RI EOM](docs/M3_LOCAL_EOM_RI.md) | `local_eom_ri.Problem` [E] | Reduced left and right IP/EA, streamed residuals and adaptive virtual domains |
| [Pair-based RHF IP and EA](docs/M3_LOCAL_EOM_PAIR.md) | `local_eom_pair.from_dlpno(solver)` [E] | Direct or cached projected actions on CPU and GPU without a dense ground-state doubles tensor, [projected Λ and Dyson amplitudes](docs/M3_LOCAL_EOM_PAIR_DYSON.md) and [Λ response for charged and neutral singlet properties](docs/M3_LOCAL_EOM_PAIR_RESPONSE.md) |
| [Pair-based UHF IP and EA](docs/M3_LOCAL_UEOM_PAIR.md) | `local_ueom_pair.from_dlpno(solver)` [E] | QRO and ROHF inputs, both spin channels, left and right actions on CPU and GPU, [IP/EA refinement and external estimates](docs/M3_LOCAL_EOM_EXTERNAL.md) |
| [UHF pair EE, Λ and Dyson orbitals](docs/M3_LOCAL_UEE_PAIR.md) | `local_uee_pair.Problem(ref)` [E] | Spin-conserving neutral excitations, [transition densities and oscillator strengths](docs/M3_LOCAL_UEE_PAIR_DENSITY.md), [external residuals, root mixing and refinement](docs/M3_LOCAL_UEE_PAIR_EXTERNAL.md), [near-degenerate root windows and two-sided Ritz refinement](docs/M3_LOCAL_EOM_MULTIPLETS.md) and [open-shell Λ response](docs/M3_LOCAL_UEOM_PAIR_RESPONSE.md) with [property-guided selection](docs/M3_LOCAL_UEOM_PAIR_GOAL.md), fixed-T Λ and spin-resolved IP/EA fields on CPU and GPU |
| [Shared EA factors](docs/M3_LOCAL_EOM_EA_CACHE.md) | `ea_cache="auto"` | RHF and UHF particle attachment, bounded GPU batches and compact storage |
| [UHF local RI EOM](docs/M3_LOCAL_UEOM_RI.md) | `local_ueom_ri.Problem` [E] | Spin-resolved IP/EA with adaptive local spaces, streamed residuals and optional Dyson analysis |
| [Multi-level IP/EA-EOM](docs/M5_MULTILEVEL_EOM.md) | `multilevel_eom.from_dlpno(d)` [E] | Fragment thresholds for RHF, ROHF and QRO, optional HF regions, state character, residuals and refinement by fragment |
| [Local STEOM and bt-PNO excitations](docs/M3_LOCAL_STEOM.md) | `local_steom`, `bt_eom` [E] | Local and back-transformed PNO STEOM and IH-FSMR, [RHF pair implementation](docs/M3_LOCAL_STEOM_PAIR.md), [singlet and triplet EE in RHF pair spaces](docs/M3_LOCAL_EE_PAIR.md), [optional CUDA graphs for RHF and UHF](docs/M3_LOCAL_EE_GRAPH.md), [batched pair contractions](docs/M3_LOCAL_EE_PAIR_LINKS.md) and [two RHF choices of Λ](docs/M3_LOCAL_EE_PAIR_DENSITY.md), [adaptive EE domains and omitted contributions](docs/M3_LOCAL_EE_PAIR_REFINE.md), fixed-amplitude left and right properties |
| [Analytic EOM-EE-CCSD gradients and geometry optimization](docs/M3_EOM_GRAD.md) | `mc.eomee_grad(index=0)` or `eom_grad.Scanner(mf, nroots=3)` [E] | Valence RHF singlets and spin-conserving UHF or high-spin ROHF states. The largest error in 27 gradient components against independent PySCF energy derivatives is 2.0e-9 Eh/Bohr. |
| [IP/EA-EOM-CCSD gradients and root tracking](docs/M3_EOM_CHARGED_GRAD.md) | `mc.ipccsd_grad`, `mc.eaccsd_grad`, `eom_charged_grad.Scanner` [E] | Isolated ionized and attached states, relaxed densities and geometry optimization. RHF, UHF and high-spin ROHF |
| [Core-state EOM-CCSD gradients](docs/M3_CVS_GRAD.md) | `cvs_grad.kernel(mc, core=0, sector='EE')` [E] | Isolated CVS-EE and CVS-IP gradients, relaxed densities and tracked scans with active core orbitals |
| [Degenerate EOM-CCSD gradients](docs/M3_EOM_DEGENERATE.md) | `eom_degenerate.kernel(mc, indices, sector='IP')` [E] | Derivative matrices and directional splittings of isolated EE, IP, EA and CVS-EE/IP clusters. Small systems with a dense subspace search on CPU |
| [EOM-EE-CCSD and EE-ADC(2) state populations](docs/M3_EOM_POPULATION.md) | `eom_population.solve(mc)` or `adc_population.solve(adc)` [E] | Mulliken, Löwdin and Hirshfeld charges and spin, attachment and detachment, natural difference orbitals and both directions of the transition. EOM supports relaxed and fixed orbitals. ADC uses fixed orbitals. |
| [EOM-CCSD(2) gradients](docs/M3_EOM_CCSD2_GRAD.md) | `eom_ccsd2_grad.kernel(mf, 'IP')` [E] | RHF singlet EE, IP and EA. Total and relative forces, relaxed densities and dipoles with exact or fitted integrals, including [directional splittings of degenerate states](docs/M3_EOM_CCSD2_DEGENERATE.md) |
| [EOM-CCSD(2)](docs/M3_EOM_CCSD2.md) with RHF orbitals | `electrolites.eom_ccsd2.EOMCCSD2(mf).solve("EE", nroots=3)` [E] | Singlet EE, IP and EA energies with right vectors or [biorthogonal pairs](docs/M3_EOM_CCSD2_LEFT.md) (`left=True`). One MP2 reference serves all three sectors. Conventional or fitted integrals, with optional frozen orbitals. |
| Rank-reduced CCSD, Λ and EOM-EE-CCSD (TeraChem's scheme), with transition properties | `electrolites.rreom_gpu.run(mycc, nroots)` [E] | On 22 TM complexes, it is 3.1 meV (median) from TeraChem and takes a median 6.7x less wall time. The largest case (o 66, v 288) runs on one A100-80GB |
| [Restricted ADC(2) energies and transition properties](docs/M1_ADC_PROPERTIES_ECD.md) | `enable('adc')`, `adc_gpu.RADC` [E] | Physical singlet and doublet solvers with extra roots to check convergence. [Independent root counts](docs/M1_RADC_LOWEST.md) |
| [Full conventional EE-ADC(2) moments](docs/M1_ADC_EXCHANGE.md) | `adc_gpu.RADC` and `adc_gpu.UADC` with `compute_properties=True` [E] | Batched AO exchange, including frozen and CVS states. No four-virtual integral tensor |
| [Unrestricted ADC(2) energies and transition properties](docs/M1_UADC_GPU.md) | `adc_gpu.UADC` [E] | Spin-conserving EE and spin-resolved IP/EA with Dyson orbitals and unrelaxed state densities. Conventional or fitted correlation integrals. |
| [Density-fitted ADC(2)](docs/M1_ADC_DF.md) | `solver.density_fit(auxbasis)` [E] | RHF and UHF EE, IP and EA, including RHF and UHF CVS. Choose the correlation fit independently of any SCF fit. See the [independent RI-ADC controls](docs/M1_ADC_RI_CONTROL.md). |
| [Spin-adapted core ionization and excitation](docs/M1_RADC_CVS.md) | `radc_cvs.CVSIP`, `radc_cvs.CVSEE` [E] | Doublet XPS and singlet XAS on one GPU for real molecular RHF. Select core holes, core correlation and double-core configurations. |
| [EE-ADC(2) absorption and circular dichroism](docs/M3_ADC_OPS.md) | `adc_ops.analyze`, `adc_ops.polarized` [E] | RHF and UHF valence and CVS in both gauges. Second-order multipoles, plane waves, degenerate manifolds and optional fitted integrals. |
| [Excited-state absorption and ECD from EE-ADC(2)](docs/M3_ADC_ESA.md) | `adc_ops.transient`, `adc_ops.transition_density` [E] | Ordered state pairs, cluster averaging, spin decomposition, polarization and plane waves |
| [ADC(2) between core and valence states](docs/M3_ADC_CORE_VALENCE.md) | `adc_ops.core_states`, `core_valence`, `xes_spectrum` [E] | X-ray absorption and emission within the neutral sector, matched CVS and valence projectors on CPU and GPU |
| [Complete ADC core windows](docs/M3_ADC_CORE_WINDOW.md) | `adc_ops.core_states` [E] | Check orthogonality, isolate the next energy group and count intermediate configurations for mixed transitions. |
| [Dispersive ADC response](docs/M3_ADC_POLARIZABILITY.md) | `adc_polarizability.run` [E] | Evaluate a complex dipole response and absorption without truncating the intermediate manifold, or integrate pair dispersion coefficients. |
| [ADC two-photon absorption](docs/M3_ADC_TWO_PHOTON.md) | `adc_two_photon.analyze` [E] | Resolve equal or unequal photon energies, final-state transition tensors and polarized two-photon strengths. |
| [ADC two-photon circular dichroism](docs/M3_ADC_TPCD.md) | `adc_tpcd.analyze` [E] | Compute origin-independent rotatory strengths with magnetic dipoles and electric quadrupoles. |
| [ADC first hyperpolarizability](docs/M3_ADC_HYPERPOLARIZABILITY.md) | `adc_hyperpolarizability.run` [E] | Calculate real or damped two-frequency nonlinear response in the full singlet space. |
| [ADC elastic and inelastic light scattering](docs/M3_ADC_LIGHT_SCATTERING.md) | `adc_light_scattering.analyze` [E] | Resolve incident and scattered polarization with both photon time orderings or a rotating-wave approximation. |
| [ADC second hyperpolarizability](docs/M3_ADC_SECOND_HYPERPOLARIZABILITY.md) | `adc_second_hyperpolarizability.run` [E] | Evaluate the 81-component cubic electric response, including permutation and normalization terms. |
| [ADC vibrational Raman scattering](docs/M3_ADC_RAMAN.md) | `adc_raman.run` [E] | Predict polarized Raman spectra from derivatives of the static or dynamic ADC polarizability. |
| [Excited-state ADC polarizability](docs/M3_ADC_EXCITED_POLARIZABILITY.md) | `adc_excited_polarizability.analyze` [E] | Include downward transitions and degenerate state groups in the response and Stark shift. |
| [ADC Faraday B terms](docs/M3_ADC_MCD_B.md) | `adc_mcd_b.analyze` [E] | Resolve small denominators in the full singlet space and calculate the signed field derivative of absorption. |
| [ADC finite-field dichroism](docs/M3_ADC_MCD_FIELD.md) | `mcd.from_adc` [E] | Build magnetic circular dichroism spectra from valence or core singlet and triplet roots, spin-orbit coupling and Zeeman mixing. |
| [Resonant ADC(2) X-ray scattering](docs/M3_ADC_RIXS.md) | `adc_rixs.analyze`, `amplitudes`, `spectrum` [E] | Coherent electric-dipole scattering through selected neutral core states. Polarizations, elastic and inelastic terms, energy loss or emission grids. |
| [Vibrationally resolved ADC RIXS](docs/M3_ADC_RIXS_VIBRONIC.md) | `adc_rixs_vibronic.spectrum` [E] | Include coherent intermediate vibrational levels, Stokes and anti-Stokes transitions and thermal populations. |
| [Adaptive valence EE-ADC(2)](docs/M3_ADC_EE.md) | `adc_ee.solve` [E] | RHF singlets or triplets and spin-conserving UHF, full moments, automatic low-root and degenerate group checks. |
| [ADC(2) block Lanczos](docs/M3_ADC_LANCZOS.md) | `adc_ee.solve` [E] | Pass `solver='lanczos'` for thick restarts, full reorthogonalization and independent rank checks. |
| [Rootwise ADC(2)](docs/M3_ADC_ROOTWISE.md) | `adc_ee.solve` [E] | `solver='rootwise'` locks earlier states in the physical metric and checks the final subspace. |
| [CIS-guided ADC(2)](docs/M3_ADC_CIS_HOMING.md) | `adc_cis_homing.select` [E] | Match singles projectors with explicit checks for unresolved character outside the window. |
| [CIS updates in ADC](docs/M3_ADC_CIS_UPDATE.md) | `adc_ee.Davidson` [E] | Control block size, preconditioning, restarts and convergence in neutral spectra. |
| [ADC configuration weights](docs/M3_ADC_CONFIGURATIONS.md) | `adc_configurations.analyze` [E] | Report signed amplitudes and rotation-invariant group weights in physical coordinates. |
| [Charged ADC configurations](docs/M3_ADC_ION_CONFIGURATIONS.md) | `adc_ion_configurations.analyze` [E] | Separate main and satellite character in IP, EA and core ionization, with signed spin configurations. |
| [Open-shell core windows](docs/M3_UADC_CVS_EE_WINDOW.md) | `adc_ee.solve` [E] | Track neutral core states with independent alpha and beta windows, including nonprefix lists. |
| [Charged ADC(2) windows](docs/M3_ADC_CHARGED.md) | `adc_charged.solve` [E] | Resolve IP and EA poles, degenerate groups and Dyson moments for restricted and unrestricted references. |
| [Core ionization windows](docs/M3_ADC_CVS_IP_WINDOW.md) | `adc_charged.solve` [E] | Choose separate core orbitals for each spin and include weak satellites. |
| [GPU Hermite integrals](docs/M1_ERI_HERMITE.md) | `fastmp2.get_int4c2e_ovpq` [E] | Transform high angular momentum Coulomb blocks in bounded tiles. |
| [Spin-resolved ADC(2) counts](docs/M1_UADC_COUNT.md) | `radc_count.audit`, `uadc_count.audit` [E] | Independent rank checks for valence and CVS windows on CPU and GPU, with [core-space controls](docs/M1_RADC_LOWEST.md#core-projections). |
| [Triplet EE-ADC(2)](docs/M3_RADC_TRIPLET.md) | `radc_triplet.solve` [E] | Spin-projected RHF valence and [core triplets](docs/M3_RADC_TRIPLET_CVS.md) with transition orbitals, state densities, gradients and triplet-to-triplet spectra on CPU and GPU. |
| [Splitting of degenerate ADC(2) states](docs/M3_ADC_DEGENERATE.md) | `adc_degenerate.kernel` [E] | Energy gradients, dipole and density matrices in an isolated eigenspace, directional limits and two-state axes, RHF or UHF |
| [State-following EE-ADC(2) vibrations](docs/M3_ADC_VIBRATION.md) | `adc_vibration.Scanner` [E] | Optimizations and semianalytic Hessians for isolated valence states, IR, isotope shifts and phase-aligned Herzberg–Teller derivatives. |
| [Core-excited ADC vibrations](docs/M3_ADC_CVS_VIBRATION.md) | `adc_cvs_vibration.Scanner` [E] | Track a core window, locate stationary points and compute vibrational band observables. |
| [Quadratic core coupling](docs/M3_ADC_CVS_QUADRATIC.md) | `adc_cvs_quadratic.kernel` [E] | Resolve mixed second derivatives, splittings and polarization directions within a core-excited subspace. |
| [Local EE-ADC(2) vibronic couplings](docs/M3_ADC_IC.md) | `adc_ic.blocks`, `.lvc`, `.dynamics` [E] | Valence singlets, a selected triplet component and spin-conserving UHF roots. Orbital-label transport with explicit checks on root isolation. |
| [Full final-state RIXS](docs/M3_ADC_RIXS_FINAL_RESOLVENT.md) | `adc_rixs_final_resolvent.run` [E] | Singlet intermediate and valence propagation, energy-loss and emission axes, spin-adapted ISR. |
| [UADC(2) final-state RIXS](docs/M3_UADC_RIXS_FINAL_RESOLVENT.md) | `uadc_rixs_final_resolvent.run` [E] | Coherent spin channels in both absorption and emission, with moment checks. |
| Complete intermediate spaces | `adc_cvs_resolvent.run`, `uadc_cvs_resolvent.run` [E] | All projected [singlet](docs/M3_ADC_CVS_RESOLVENT.md) or [unrestricted](docs/M3_UADC_CVS_RESOLVENT.md) CVS-EE-ADC(2) intermediates for XAS and resonant RIXS. |
| [Neutral CVS-ADC(2) spin–orbit coupling](docs/M3_ADC_CVS_SOC.md) | `adc_soc.run(mf, ncvs=1)`, `adc_soc_rixs.run` [E] | Core singlets and triplets, [core–valence densities](docs/M3_ADC_CORE_VALENCE.md) and [resonant RIXS](docs/M3_ADC_SOC_RIXS.md) |
| [EE-ADC(2) spin–orbit coupling](docs/M3_ADC_SOC.md) | `adc_soc.run(mf)`, `.mix`, `.densities` [E] | RHF valence singlet and triplet spin densities, effective SOC, interference, polarized and borrowed intensities |
| [Ionic ADC(2) spectra](docs/M3_ADC_ION_VIBRATION.md) | `adc_ion_vibration.Scanner`, `.Band` [E] | Follow isolated IP, EA or CVS-IP surfaces. Includes IR, Franck–Condon envelopes and Dyson amplitudes with mode derivatives |
| [Relaxed UHF ADC(2) densities and gradients](docs/M3_UADC_GRAD.md) | `uadc_grad.kernel`, `uadc_population.solve(adc, relaxed=True)` [E] | Spin-resolved EE, IP, EA, CVS-EE and CVS-IP with conventional or fitted correlation integrals |
| [Relaxed RHF ADC(2) densities and gradients](docs/M3_RADC_GRAD.md) | `radc_grad.kernel` [E] | EE, IP, EA, CVS-EE and CVS-IP, optional fitted integrals and complete degenerate group centroids |
| [RHF ADC(2) doublet populations and tracking](docs/M3_RADC_CHARGED.md) | `adc_population.solve`, `adc_tracking.RADCTracker` [E] | IP, EA and CVS-IP spin components, fixed-orbital changes and Dyson populations. Track either charged roots or EE and CVS-EE singlets. |
| [Unrestricted ADC(2) tracking](docs/M3_UADC_TRACKING.md) | `uadc_tracking.UADCTracker` [E] | Match EE, IP, EA, CVS-EE and CVS-IP states across geometries, including complete degenerate subspaces. |
| [Unrestricted ADC(2) populations](docs/M3_UADC_POPULATION.md) | `uadc_population.solve(adc)` [E] | EE, IP, EA, CVS-IP and CVS-EE fixed-orbital states on CPU or GPU with spin-resolved charge changes, natural difference orbitals, EE transition orbitals and charged-state Dyson weights. |
| [Neutral core excitation and XAS](docs/M1_UADC_XAS.md) | `uadc_xas.CVSEE(mf, ncvs=1)` [E] | UHF CVS-EE-ADC(2) on GPU with selected holes, spin-resolved transition densities, isotropic and polarized absorption. Core correlation and double-core configurations are independent options. |
| [Core ionization and XPS](docs/M1_UADC_CVS.md) | `uadc_cvs.CVSIP(mf, ncvs=1)` [E] | Select occupied core orbitals in each spin, compute Dyson orbitals and broaden the sudden-approximation spectrum. |
| [RI-CIS(D) for RHF singlets and triplets](docs/M3_CIS_D.md) and [UHF references](docs/M3_CIS_D.md#unrestricted-references) with independent scaling of the four spin components | `enable('cis_d')`, `cis_d.analyze`, `cis_d.rescale` [E] | 84 RHF and 90 UHF excitation energies on CPU and GPU agree with ORCA 7 to within 4.56e-7 and 4.88e-7 Eh |
| [UHF RI-CIS(D) gradients and permanent dipoles](docs/M3_UCIS_D_GRAD.md) | `ucis_d_grad.analyze` or `cis_d_grad.kernel` [E] | Spin-conserving CIS with four scale factors, independent spin windows and pair masks |
| [RHF RI-CIS(D) gradients and permanent dipoles](docs/M3_CIS_D_GRAD.md) | `cis_d_grad.kernel`, `cis_d_grad.dipole` [E] | Conventional RHF singlets and triplets in vacuum. Includes the corresponding ground-state MP2 term, independent spin scaling, frozen spaces and pair masks. |
| [Double-hybrid TD gradients and dipoles](docs/M3_DH_TD_GRAD.md) | `dh_td_grad.analyze`, `dh_td_grad.kernel` [E] | 24 global and range-separated models, conventional RKS singlets and triplets or [spin-conserving UKS](docs/M3_UDH_TD_GRAD.md), TDA or full TD |
| [CIS(D) and double-hybrid absorption and ECD](docs/M3_DH_TD_STRENGTH.md) | `dh_td_strength.analyze` [E] | Spectral strengths for both parent and shifted energies. Parent transition densities and root identities are retained. |
| [Nine global double hybrids for TDA and full TDDFT](docs/M3_DH_TD.md), including SCS and SOS singlets and triplets | `enable('dh_td')`, `dh_td.reference`, `dh_td.analyze`, `dh_td.reweight` [E] | 240 corrected excitation energies on CPU and GPU agree with ORCA 7 to within 7.6e-7 Eh |
| [15 long-range corrected double hybrids](docs/M3_DH_TD_LC.md) for singlet and triplet TDA and full TDDFT | `dh_td.reference`, `dh_td.analyze`, `dh_td.reweight` [E] | 768 corrected energies within 4.43e-6 Eh of matched ORCA 7.0.0 NoRI and RIJONX controls, CPU and GPU within 3.48e-9 Eh |
| [Open-shell double-hybrid TDA and TDDFT](docs/M3_DH_TD.md#open-shell-references) for all 24 models through UKS | `dh_td.reference`, `dh_td.analyze`, `dh_td.reweight` [E] | 288 corrected energies of NH₂ and CH₂ within 1.8e-6 Eh of ORCA 7, doubles shifts within 2.2e-7 Eh. CPU and GPU within 1.6e-9 Eh |
| [Gradients of canonical excitation windows](docs/M3_TD_WINDOW_GRAD.md) | `td_window_grad.solve_window`, `td_window_grad.analyze` [E] | Restricted TDA and full TD, frozen occupied or virtual orbitals, pair masks and core windows. Total parent-state gradients and relaxed densities on CPU or GPU, including LR-C-PCM. |
| [Excited-state gradients with scalar ECPs](docs/M3_TD_ECP_GRAD.md) | `td_ecp_grad.analyze` [E] | Full-space TDA or TD, restricted and unrestricted SCF in vacuum. |
| [Scalar ECP excitation windows](docs/M3_TD_WINDOW_ECP_GRAD.md) | `td_window_grad.analyze`, `utd_window_grad.analyze` [E] | Valence and core orbital selections in vacuum with explicit spin channels. |
| [Individual singles pairs](docs/M3_TD_PAIR_MASK.md) | `cis_d.solve_window`, `dh_td.solve_window` [E] | A boolean `pair_mask` in orbital-list order projects X and Y. Doubles retain the full lists on CPU and GPU. |
| [Independent parent and doubles fits](docs/M3_TD_DF.md) | `cis_d.reference`, `dh_td.reference` [E] | Conventional, RI-J or RI-JK SCF and response with a separate doubles basis on CPU or GPU. Includes restricted, unrestricted and long-range models. |
| [Occupied and virtual lists for RI-CIS(D) and double hybrids](docs/M3_TD_WINDOWS.md), separate per spin | `cis_d.solve_window`, `dh_td.solve_window` [E] | CPU and GPU, full response or TDA for double hybrids. 45 corrected primary roots within 3.7e−7 Eh of ORCA. [Unequal-start controls](docs/ORCA7_DISCREPANCIES.md#unequal-occupied-starts-in-unrestricted-doubles) |
| [Frozen occupied cores for CIS(D) and TD double hybrids](docs/M3_FROZEN_TD.md) | `cis_d.solve_frozen`, `dh_td.solve_frozen` [E] | 168 corrected energies within 4.43e-6 Eh of ORCA 7. CPU and GPU agree within 2.55e-9 Eh |
| [Frozen cores for UHF CIS(D) and UKS double hybrids](docs/M3_FROZEN_TD.md#unrestricted-parents) | `cis_d.solve_frozen`, `dh_td.solve_frozen` [E] | 78 corrected energies of NH₂, CH₂ and TiF₃ within 1.8e-6 Eh of ORCA 7. CPU and GPU agree within 2.5e-8 Eh |
| ECD rotatory strengths (length and velocity gauge) for RHF/RKS TDA/TDDFT | `enable('ecd')` [E] | Agrees with exact CIS to 2.4e-10 a.u. |
| [K-edge pre-edge electric dipole spectra](docs/M3_XAS.md) from restricted TDA and full TDHF/TDDFT | `enable('xas')`, `xas.analyze`, `xas.spectrum` [E] | 130 unshifted excitation energies within 9.23e-6 Eh of ORCA 7. Length and velocity oscillator strengths within 5.90e-7 |
| [Core and valence one-photon absorption](docs/M3_OPS.md) with multipoles, second-order interference and full plane waves | `enable('ops')`, `ops.analyze`, `ops.spectrum`, `xas.analyze` [E] | 165 full semiclassical strengths within 3.04e-6 of ORCA 7.0.0. The separate second-order velocity table differs by up to 1.91e-5 |
| [Nonlocal ECP optical currents](docs/M3_ECP_CURRENT.md) | `ops.analyze(td, ecp_path='center')` [E] | Explicit center and straight paths for ECD, velocity and second-order strengths. Available in `stda.analyze` too. |
| [ECP core windows and excited pairs](docs/M3_ECP_TRANSIENT.md) | `xas.analyze` and `ops.transient` with `ecp_path` [E] | Retained core orbitals, localized donors and nonlocal velocity moments. Includes the explicit canonical control. |
| [ECP plane waves](docs/M3_ECP_WAVE.md) | `ops.analyze`, `ops.transient` or `xas.analyze` with `semiclassical=True` [E] | Finite-wavelength center and straight path currents with a separate projector grid. |
| [Natural circular dichroism at finite wavelength](docs/M3_OPS_ECD.md) | `ops.analyze`, `ops.transient` and `xas.analyze` [E] | `semiclassical=True` gives the circular difference and rotatory strength of initial and excited-state lines. |
| [EOM-EE optical spectra](docs/M3_EOM_OPS.md) | `eom_ops.analyze`, `eom_ops.transient` [E] | Paired singlet and open-shell amplitudes, both dipole forms, multipoles and circular plane waves |
| [Localized core holes and CIS/TDA excited-state absorption](docs/M3_TRANSIENT.md) on restricted references | `xas.analyze` with `xasloc` and `transient`, `ops.transient` [E] | 45 localized windows and 340 transient lines. Largest gap difference from ORCA 7.0.0 is 2.13e-7 Eh |
| [Full TD excited-state absorption](docs/M3_TD_ESA.md) | `ops.transient` with `method='quadratic'` [E] | Restricted same-multiplicity and [unrestricted spin-conserving](docs/M3_UTD_ESA.md) transitions on CPU and GPU, with a check for response poles |
| [Spin-conserving UHF and UKS spectra](docs/M3_UXAS.md) with separate spin windows, localized cores and CIS/TDA excited-state absorption | `xas.analyze`, `ops.analyze`, `ops.transient` [E] | 80 ORCA 7.0.0 inputs, 412 roots and 544 upward transitions. Independent determinant and origin checks. ORCA transient length strengths can change with the origin. |
| Natural transition orbitals and transition densities | `enable('nto')` [E] | — |

### Multireference

| capability | how | validation and timing |
|---|---|---|
| CASSCF, CASCI and state-averaged CASSCF: FCI solver, integrals, J/K and orbital step on the GPU | `enable('casscf')`, `mf.CASSCF(ncas, nelecas)` [E] | 32–60x per macro-iteration (p-benzyne CAS(10,10), Ni and Cu complexes) |
| DF-CASSCF gradients (single state and SA) and SA-CASSCF non-adiabatic couplings | `mc.nuc_grad_method()` (`casscf_grad`, `sacasscf_grad`) [E] | The gradient is 7–9x faster, the SA-2 gradient 10x and the SA-2 NAC 15x. PySCF has no DF NACs |
| MC-PDFT: translated and hybrid on-top functionals, state averaging | `enable('mcpdft')`, `mcpdft_gpu.MCPDFT` [E] | 8–10x |
| CASCI spin–orbit state interaction on common orbitals, optional diagonal SC-NEVPT2 | `qdpt.casci(mf, ncas, nelec, roots)` [E] | CPU and GPU CASCI and SOMF. With matched orbitals, CH2 and H2CN SOC levels agree with ORCA 7 to 4.1e-5 cm⁻¹ ([M2_CAS_QDPT](docs/M2_CAS_QDPT.md)). |
| SC-NEVPT2 | `enable('nevpt2')`, `nevpt2_gpu.NEVPT` [E] | 15–24x. CAS(14,14) takes 209 s, against 3201 s on the CPU |
| [DLPNO-NEVPT2](docs/M5_DLPNO_NEVPT2.md) | `dlpno_nevpt2.dlpno_nevpt2(mc)` and [`dlpno_nevpt2_states`](docs/M5_DLPNO_NEVPT2_STATES.md) [E] | Batched active contractions, eight FIC classes, PAO domains, PNO compression, sparse RI storage, [bounded GPU H projection](docs/M5_DLPNO_NEVPT2_H_TILED.md), dipole and strongly contracted screening, [optional neutral D estimate](docs/M5_DLPNO_NEVPT2_D.md), [Fe quintets, exchange screening and Boys refinement](docs/M5_DLPNO_NEVPT2_METALS.md) and [optional DIIS with batched channels](docs/M5_DLPNO_NEVPT2_DIIS.md). [Chemical cores, ECPs and localization checks](docs/M5_DLPNO_NEVPT2_CORE.md) and [dense and local first-order and unrelaxed densities](docs/M5_DLPNO_NEVPT2_DENSITY.md), [signed denominators and imaginary shifts](docs/M5_DLPNO_NEVPT2_DENOMINATORS.md), [B/E screening and orbital phases](docs/M5_DLPNO_NEVPT2_SCREENING.md), [B/E residuals and RI energy intervals](docs/M5_DLPNO_NEVPT2_RI_BOUNDS.md) |
| [CASPT2-K](docs/M5_CASPT2K.md) with fitted attachment and removal operators | `caspt2k.CASPT2K(mc)` [E] | CPU and GPU. Includes diagonal and coupled energies. [Active orbital order](docs/M5_CASPT2K_ITUV.md) affects some native coupled totals. The solver reports a conditional class A lower bound. |
| [CASPT2-K one-electron properties](docs/M5_CASPT2K_RESPONSE.md) | `pt.fixed_reference_properties()` [E] | With fixed orbitals and CAS vector, compare the fitted energy derivative, normalized first-order expectation and reference density. |
| [CASPT2-K transitions](docs/M5_CASPT2K_TRANSITIONS.md) | `caspt2k_transitions.transition` [E] | Evaluate normalized first-order transition densities and SOC between orthogonal states. |
| [CASPT2 and NEVPT2 transitions](docs/M5_MRPT2_TRANSITIONS.md) | `mrpt2_transitions.transition` [E] | Spin-resolved transition densities and state interaction with normalized first-order corrections. |
| [Spin-resolved PT2 transitions](docs/M5_MRPT2_SPIN.md) | `mrpt2_spin.transition`, `somf_block` [E] | CASPT2, CASPT2-K and FIC or strongly contracted NEVPT2 with all spin components, including spin flips. |
| [PT2 spin-orbit state interaction](docs/M5_MRPT2_SPIN_INTERACTION.md) | `mrpt2_spin.state_interaction` [E] | QDPT moments, susceptibility and transition dipoles from internally contracted tensor products. |
| [Spin tensors of mixed PT2 roots](docs/M5_MULTISTATE_PT2_SPIN.md) | `multistate_pt2_spin.spin_tensors` [E] | Hermitian QD-NEVPT2 and multistate CASPT2 with spin mixing between separately contracted roots. |
| [Direct FIC-CI spin tensors](docs/M5_FIC_MRCI_SPIN.md) and [nonorthogonal states](docs/M5_FIC_MRCI_SPIN_PROJECTED.md) | `fic_mrci_spin.transition`, `fic_mrci_spin_projected.project` [E] | MRCI and DDCI3 spin and orbital blocks with optional state interaction. |
| [Spin tensors of joint MS-MR roots](docs/M5_MSMR_PT2_SPIN.md) | `multistate_pt2_spin.spin_tensors` [E] | Coupled MS-MR, diagonal and shifted solutions with all source rotations. |
| [FIC-NEVPT spin transitions](docs/M5_FIC_NEVPT_SPIN.md) | `fic_nevpt_spin.transition` [E] | Contract the retained amplitudes without a full determinant vector. |
| [Mixed-spin CASPT2 and NEVPT2 roots](docs/M5_MRPT2_SPIN_ROOTS.md) | `pt.nelecas` [E] | Resolve the active electron counts from the selected solver block, including equal-sized CI vectors. |
| [CASPT2-K with CASCI relaxation](docs/M5_CASPT2K_CASCI.md) | `pt.casci_properties()` [E] | Differentiate a selected CI eigenstate and the contracted problem at fixed orbitals. |
| [CASPT2-K integral derivatives](docs/M5_CASPT2K_ORBITALS.md) | `pt.integral_derivatives(reference)` [E] | One- and two-electron energy derivatives. Analytic forces for RHF and state-specific CASSCF references. |
| [CASPT2-K on state-averaged orbitals](docs/M5_CASPT2K_STATE_AVERAGE.md) | `pt.integral_derivatives('sa-casscf')` [E] | Selected isolated roots, mixed spin sectors, analytic gradients and gap derivatives with full or fitted integrals. |
| [RI-CASPT2-K gradients](docs/M5_CASPT2K_RI.md) | `pt.integral_derivatives(reference).nuclear_gradient()` [E] | Shared fit and explicit response of the Coulomb metric, auxiliary functions and retained subspace. |
| FIC-CASPT2 with real, imaginary and IPEA shifts and frozen core, with exact or DF integrals | `caspt2_gpu.CASPT2(mc)` [E] | Agrees with ORCA 6.1.1 to 1e-8 Eh (1e-6 with IPEA). 23–50x faster than ORCA's fastest CPU-node run (Fe porphyrin: 14x). Naphthalene CAS(10,10)/cc-pVTZ takes 6.3 s |
| [Spin-adapted DMRG-CI and DMRG-SCF](docs/M4_DMRG.md) | `dmrg.DMRGCI` [E] | C1, multiple roots, state averaging, overlap tracking and transition densities. Optional CPU block2 worker. Orbital optimization on CPU or GPU. |
| [DMRG-NEVPT2](docs/M4_DMRG_NEVPT2.md) | `dmrg_nevpt2.DMRGNEVPT2` and `DMRGQDNEVPT2` [E] | SC, FIC and Van Vleck mixing. Host four-body density, CPU or GPU external contractions. |
| [Sparse DMRG-NEVPT2](docs/M4_DMRG_CSF.md) | `dmrg_csf.project` and `DMRGCSFNEVPT2` [E] | Spin-complete projections, SC and FIC totals at the projected energy, [CPU or GPU metric eigensolvers](docs/M4_MRPT_METRIC.md). Optional block2 and Numba. |
| [DMRG one-body densities](docs/M4_DMRG_DENSITY.md) | `dmrg_density.density` and `state_densities` [E] | Spin-summed SC, FIC and Van Vleck properties, natural orbitals and transition dipoles. |
| [Selected CI and selected CASSCF](docs/M4_SELECTED_CI.md) | `selected_ci.SelectedCI` [E] | Determinant or configuration selection, multiple roots, perturbative extrapolation and natural orbitals. Requires the `selected-ci` extra. |
| [NEVPT2 for selected references](docs/M4_SCI_NEVPT2.md) | `sci_nevpt2.SCINEVPT2` and [`SCIQDNEVPT2`](docs/M4_ORMAS_NEVPT2.md) [E] | SC, FIC and QD with explicit reference residuals, CPU or GPU contractions. See [absolute metric cutoffs and pair normalization](docs/M4_SCI_AUDIT.md). |
| FIC- (= PC-) and SC-NEVPT2 on the same engine | `fic_nevpt2_gpu.FICNEVPT2` [E] | CPU or GPU energies and Van Vleck couplings. The default uses the GPU. |
| MS-, XMS-, XDW- and RMS-CASPT2, XMS-CASPT2 with the MS-MR contraction, and QD-NEVPT2 (SC or FIC) | `mrpt2_multistate.MSCASPT2`, `QDNEVPT2` [E] | MS- and XMS-CASPT2 agree with a determinant-space brute force to 5e-12 Eh. QD-NEVPT2 (SC) agrees with ORCA 6.1.1 to 2e-8 Eh ([plan and results](docs/MRPT2_PLAN.md)) |
| [Rotated CASPT2 energies](docs/M5_MS_CASPT2_REFERENCE.md) | `MSCASPT2.pts` [E] | Inspect each rotated reference energy and corrected total for XMS, XDW and RMS. |
| [Multistate CASPT2 transition densities](docs/M5_MS_CASPT2_TRANSITIONS.md) | `MSCASPT2.state_densities` [E] | Spin-summed state and transition one-body matrices for MS, XMS, XDW, RMS and MS-CASPT2-K with state-specific contraction. |
| [Joint XMS-CASPT2 transition densities](docs/M5_MSMR_CASPT2_TRANSITIONS.md) | `MSCASPT2.state_densities` [E] | MS-MR contraction on GPU with all source roots and [signed iterative steps](docs/M5_MSMR_CASPT2_PCG.md) for indefinite equations. |
| [Bloch QD-NEVPT2](docs/M5_QD_NEVPT_BLOCH.md) | `QDNEVPT2.bloch()` [E] | Solve the nonsymmetric effective Hamiltonian with left and right eigenvectors. The existing `kernel()` retains its symmetrized result. |
| [State-specific inactive orbitals](docs/M5_QD_NEVPT_CORE.md) | `core_orbitals="state"` [E] | Diagonalize the full inactive Fock matrix for each root before freezing. The default subspace stays fixed. |
| [QD-NEVPT2 transition densities](docs/M5_QD_NEVPT_TRANSITIONS.md) | `QDNEVPT2.state_densities` [E] | Form diagonal and transition matrices for Hermitian SC or FIC roots with reference, linear, quadratic and normalized first-order wavefunctions. |
| [DMET-CAS and APC-N active-space selection](docs/M3_ACTIVE_SELECTION.md) | `active_select.dmet_cas`, `active_select.apc` [E] | 12 active spaces checked against PySCF |
| UNO, UCO and QRO orbitals. AVAS that keeps the SOMOs and reports boundary weights, and active-space tracking across geometries | `enable('active_space')` [E] | 0.64 s on a 515-AO Cu complex |
| [Larger AC0, AC0D and NEVPTS spaces](docs/M4_AC0_LARGE.md) | `ac0.analyze(..., active_algorithm="direct")` [E] | Tiles the CI vector. LiH (2,50) on CPU and GPU, water dimer (16,16) AC0 and NEVPTS on one 40 GB A100 |
| [AC0, AC0D and NEVPTS](docs/M4_AC0.md) | `ac0` [E] | CASSCF/CASCI energies for any spin and selected roots, frozen core, exact or fitted integrals, CPU or GPU |
| [CASSCF linear response](docs/M4_MCRPA.md) (MC-RPA, MC-TDA) | `mcrpa.run(mc, nstates=5)`, `mcrpa.polarizability(mc, omega)` [E] | Excitation energies, strengths, transition orbitals, core window and dynamic polarizabilities on CPU or GPU |
| [DCD-CAS(2) analytic gradients, relaxed densities and dipoles](docs/M5_DCDCAS_GRADIENTS.md) | `dcdcas_grad.response(mc, root=1)`, `dcdcas_grad.gradient(mc)` [E] | Isolated ground and excited roots, exact or density-fitted CASSCF, state-specific or fixed weights in one spin sector. CPU or GPU response |
| [DCD-CAS(2)](docs/M5_DCDCAS.md) | `dcdcas` [E] | Energies, SOC, D, g and hyperfine tensors, small active spaces |
| [Analytic CAS-srDFT nuclear gradients](docs/M4_CAS_SRDFT_GRAD.md) | `sr.nuc_grad_method().kernel()` [E] | srLDA, srPBE and srPBE0, direct or RI. For fixed weights this differentiates the state average. Includes moving quadrature and orbital orthonormality terms |
| [Individual CAS-srDFT root derivatives](docs/M4_CAS_SRDFT_ROOTS.md) | `cas_srdft_response.response(sr, state, kind=...)` [E] | Isolated roots at fixed weights. Nuclear gradients, relaxed densities and dipoles for nonlinear root energies and linearized eigenvalues |
| [ct-MC-PDFT gradients, relaxed densities and dipoles](docs/M4_CT_MCPDFT_GRADIENTS.md) | `ct_mcpdft_grad.response(mc)` and `ct_mcpdft_grad.gradient(mc)` [E] | ctLDA, ctPBE and ctPBE0, including individual isolated roots of fixed-weight CASSCF averages. Exact integrals or a [consistent Coulomb fit](docs/M4_CT_MCPDFT_DF.md) on CPU or GPU |
| [Full-space CI-ct gradients, densities and dipoles](docs/M4_CI_CT_MCPDFT.md) | `ct_mcpdft_grad.ci_response(mc, state=2)` [E] | Isolated eigenstates in the target spin sector, including levels outside the CASSCF average. Exact or fitted integrals on CPU or GPU |
| [CAS-srDFT and ct-MC-PDFT](docs/M4_CAS_SRDFT.md) | `cas_srdft, ct_mcpdft` [E] | State-specific and state-averaged energies |
| [NEVPT2 densities](docs/M4_NEVPT2_DENSITY.md) | `nevpt2_density` [E] | Unrelaxed FIC and SC densities and natural orbitals |
| [Ab initio ligand field](docs/M4_AILFT.md) | `ailft` [E] | One d or f shell, CASSCF and NEVPT2 |
| [Multistate ligand field](docs/M4_AILFT_MULTISTATE.md) | `ailft_multistate.multistate` [E] | Coupled QD-NEVPT2 or DCD-CAS(2) in one to three shells with complete roots, optional DF and spin-free X2C |
| [Two-shell ligand field and ESAILFT](docs/M4_AILFT_SHELLS.md) | `ailft_shells` [E] | Slater–Condon parameters between two shells, extended active spaces |
| [Three-shell spin-orbit coupling](docs/M4_AILFT_THREE_SOC.md) | `ailft_three_soc.spectrum`, `fit`, `fit_matrices` [E] | Mixed s, p and d levels, orbital and many-electron fits |
| [Three-shell absorption](docs/M4_AILFT_INTENSITIES.md) | `ailft_intensities.absorption`, `molecular` [E] | Electric dipole and quadrupole lines, multiplet sums, populations and polarization with optional spin-orbit mixing. One coupled block and a specified origin |
| [Three-shell orbital optimization](docs/M4_AILFT_ORBITAL.md) | `ailft_orbital.Problem` [E] | Spin-adapted restricted state averages, analytic gradients and projected curvature with CI response. [Native Ni²⁺ checks](docs/M4_AILFT_CAHF.md) |
| [Three-shell ligand field](docs/M4_AILFT_THREE.md) | `ailft_three` [E] | Spin-free s, p and d shells in supplied orbitals, restricted occupations and identifiable parameter combinations |
| [CAS and RAS core spectra](docs/M4_CAS_XRAY.md) | `cas_xray` [E] | XAS, XES and RIXS with SOC. [Testing the phase of both dipole factors](docs/M4_CAS_XRAY_RIXS.md) |
| [Electric quadrupole X-ray spectra](docs/M4_CAS_XRAY_E2.md) | `cas_xray.couple`, `polarized`, `rixs` [E] | E1 and E2 with SOC, length and velocity forms, both photon legs and orientational averaging |
| [sTDA and sTD-DFT](docs/M6_STDA.md) | `stda.analyze`, `stda.matrices` [E] | Restricted and unrestricted absorption and ECD in vacuum or with [C-PCM or COSMO polarized orbitals](docs/M6_STDA.md#orca-700-solvent-controls). CPU and GPU controls through Se and Br. |
| [sTDA and sTD-DFT gradients](docs/M6_STDA_GRAD.md) | `stda_grad.analyze`, `.kernel` [E] | Isolated roots in vacuum or with static C-PCM or COSMO, restricted and unrestricted orbitals, analytic relaxation of the ground state and PT2 shifts |
| [Simplified optical solvent response](docs/M6_STDA_OPTICAL.md) | `stda.analyze` or `stda_grad.analyze` with `solvent='response'` and `optical_eps` [E] | Explicit reaction field on the retained pairs and its gradient. Static ORCA comparisons use `solvent='orbitals'`. |
| [Scalar ECP spectra and forces](docs/M6_STDA_ECP.md) | `stda.analyze` and `stda_grad.analyze` [E] | Valence sTDA and sTD-DFT with element hardness. Orbital replay across 1100 roots and independent displacement checks. |
| [STEOM and IH-FSMR-CCSD](docs/M3_STEOM.md) | `steom` [E] | RHF singlets and triplets, STEOM dipoles and core excitations, [spin–orbit interaction](docs/M3_STEOM_SOC.md) and [continuum solvation](docs/M3_STEOM_PCM.md) |
| [RAS and ORMAS](docs/M4_ORMAS.md) | `ormas.restrict` [E] | CI and CASSCF with occupation restrictions, [SC, FIC and QD-NEVPT2](docs/M4_ORMAS_NEVPT2.md) |
| [Mixed core diagnosis and CASCI repair](docs/M5_FROZEN_CORE.md) | `frozen_core.check_frozen`, `frozen_core.separate_core` [E] | For full-CI references, recheck roots and energy after separating the frozen shell |
| [CASCI, CASSCF and NEVPT2 in PCM](docs/M3_CAS_CPCM.md) | `cas_pcm` [E] | Variational coupling and vertical excitations, plus [equilibrium C-PCM with point groups](docs/M3_CAS_CPCM_SYMMETRY.md) |
| [FIC-NEVPT3, NEVPT4(SD), NEVPTX](docs/M5_FIC_NEVPT.md) | `fic_nevpt` [E] | Energies, [fixed-reference properties](docs/M5_FIC_NEVPT_PROPERTIES.md), [relaxed densities and integral derivatives](docs/M5_FIC_NEVPT_RELAX.md) and [analytic gradients](docs/M5_FIC_NEVPT_NUCLEAR.md) for isolated roots in small active spaces |
| [RI-FIC-NEVPT](docs/M5_FIC_NEVPT_RI.md) | `fic_nevpt(mc, density_fit=mc.with_df)` [E] | Use the same fit for the CAS, high-order energies and relaxed properties, including auxiliary motion. |
| [Shared pseudocanonical orbitals](docs/M5_FIC_NEVPT_SHARED.md) | `fic_nevpt(mc, external_fock="shared-diagonal")` [E] | Keep common orbitals and take state-specific diagonals, with a check for near-degenerate external spaces. |
| [Shared-orbital NEVPT response](docs/M5_FIC_NEVPT_SHARED_RESPONSE.md) | `r.properties().relaxed("sa-casscf", mc=mc)` [E] | Differentiate both the common orbitals and each state-specific diagonal for fixed ensemble weights. |
| [FIC-NEVPT on state-averaged orbitals](docs/M5_FIC_NEVPT_STATE_AVERAGE.md) | `result.properties().relaxed("sa-casscf", mc=mc)` [E] | Fixed-weight, selected-root dipoles and gradients by order through seventh order in the tests |
| [FIC-DDCI3](docs/M5_FIC_DDCI3.md) | `fic_mrci.fic_ddci3` [E] | CPU and GPU energies, unrelaxed 1-RDM and state selection by reference weight or lowest Ritz energy. |
| [FIC-MRCI, CEPA(0), ACPF, AQCC](docs/M5_FIC_MRCI.md) | `fic_mrci` [E] | Energies, up to eight active orbitals. [HF and N₂ curves](docs/M5_FIC_MRCI.md#hf-and-n₂-spectroscopic-constants) |
| [Fitted FIC-MRCI and DDCI3](docs/M5_FIC_MRCI_RI.md) | `fic_mrci(mc, density_fit=mc.with_df)` [E] | Shared fit for contracted energies and fixed-reference densities, including CEPA(0), ACPF and AQCC. |
| [Contracted CI response](docs/M5_FIC_MRCI_RESPONSE.md) | `r.properties('casci')` [E] | One- and two-electron derivatives with a fixed or relaxed CAS vector and retained-space projector response. |
| [Contracted CI gradients](docs/M5_FIC_MRCI_ORBITALS.md) | `r.properties("rhf", mc=mc)` and `"casscf"` [E] | Relaxed integral derivatives and nuclear forces with conventional or fitted orbitals. |
| [FIC-MRCI+Q response](docs/M5_FIC_MRCI_DAVIDSON.md) | `r.properties(..., davidson=True)` [E] | The derivative includes the reference weight and its variation for an isolated state. |
| [State-averaged orbitals in FIC-CI](docs/M5_FIC_MRCI_STATE_AVERAGE.md) | `r.properties("sa-casscf", mc=mc)` [E] | Energy derivatives for MRCI, +Q, DDCI3, CEPA(0), ACPF and AQCC at fixed weights |
| [FIC-CI transition densities](docs/M5_FIC_MRCI_TRANSITIONS.md) | `a.transition(b)` and `fic_mrci_transitions.state_interaction` [E] | Spin blocks and signed overlaps of normalized MRCI or DDCI3 states. Spin–orbit mixing requires orthogonal states with common orbitals. |
| [FIC-NEVPT transition densities](docs/M5_FIC_NEVPT_TRANSITIONS.md) | `fic_nevpt_transitions.transition` [E] | Normalized truncated wave functions for dipoles and SOC, with perturbation-series energies on the diagonal. |
| [Nonorthogonal FIC-CI states](docs/M5_FIC_MRCI_PROJECTED.md) | `fic_mrci_projected.project` [E] | Shared spin-free Hamiltonian with the full overlap metric, followed by state interaction. |
| [DFT/MRCI](docs/M5_DFT_MRCI.md), [DFT/MRCI(2)](docs/M5_DFT_MRCI2.md) and [p-DFT/MRCI](docs/M5_DFT_MRCI_PRUNED.md) | `dftmrci.kernel`, `dftmrci2.kernel` and `dftmrci_pruned.kernel` [E] | R2016 and R2016-short from BHLYP, sparse CSF matrix, iterative selection, selected spin states, densities, transition moments, spectra and ORCA file exchange |
| [MR-EOM-CC and CCPT](docs/M5_MR_EOM.md) | `mr_eom.kernel(mc, {0: 2})` [E] | Real restricted CAS, direct four-body traces or [spatial contractions through 72 MOs](docs/M5_MR_EOM_SPATIAL.md), [CPU and CUDA direct CI](docs/M5_MR_EOM_DIRECT.md), [matrix-free Newton–Krylov solvers](docs/M5_MR_EOM_KRYLOV.md), [CIS active selection](docs/M5_MR_EOM_CIS.md), [Newton solvers and frozen-core FCI checks](docs/M5_MR_EOM_NEWTON.md), optional EKT selection, T, SXD and U, [spin-specific final CI](docs/M5_MR_EOM_CLASSES.md), [multi-orbital SXD and U options](docs/M5_MR_EOM_WICK.md), unrelaxed spectra and spin–orbit state interaction. |
| [Uncontracted MRCI, DDCI, SORCI, MRMP2](docs/M5_MRCI.md) | `mrci` [E] | Energies, dipoles and SOC of small molecules |

### Properties and analysis

| capability | how | validation and timing |
|---|---|---|
| [X-ray spectra from ground-state orbitals](docs/M3_SGSDFT.md) | `sgsdft.analyze`, `sgsdft.spin_orbit`, `sgsdft.rixs`, `sgsdft.gaussian_rixs` [E] | XAS, XES, resonant coherent or direct RIXS, optional SOMF spinors. No empirical shift. |
| [Spin-forbidden moments and SOC response](docs/M3_SOC_RESPONSE.md) | `soc_response.moments(triplets)`, `soc_response.mix(singlets, triplets)` [E] | Length and velocity, first-order lifetimes and X/Y state interaction with linear-response solvent. Full two-electron Breit–Pauli for RHF in vacuum. |
| [Open-shell TDA multiplets](docs/M3_SOC_MULTIPLETS.md) | `soc_response.multiplet_space(mf).mix(states, lower=lo, higher=hi)` [E] | UHF and UKS, collinear and multicollinear spin flip, every spin projection, SOC, SOCC and electric-dipole strengths. Check the highest-weight tolerance. |
| [Projected TDA multiplets](docs/M3_SOC_PROJECTION.md) | `soc_response.projected_multiplets(mf, **selection)` [E] | Exact spin projection and rank checks. Keep TDA energies or diagonalize the projected UHF Hamiltonian. Thermal and polarized E1 spectra. |
| [Magnetism of projected TDA states](docs/M3_SOC_PROJECTED_MAGNETISM.md) | `soc_response.projected_multiplets(..., magnetic=True)` [E] | Kramers g values, effective spin Hamiltonians, zero-field splitting, magnetization and powder susceptibility on CPU and CUDA [Direct dipolar spin coupling](docs/M3_SOC_PROJECTED_SSC.md) supports separate and joint SOC calculations. |
| Restricted SOC-TDA and SOC-TDHF/TDDFT | `soc_td.run(mf, nroots=4, tda=True)`, `soc_td.mix(singlets, triplets)` [E] | Mixed levels and length-gauge strengths. Projected SOC with two excited-state dipole models for full response. [ORCA 7 tests and weak-line limits](docs/M2_SOC_TD.md) |
| [Magnetic circular dichroism](docs/M3_MCD.md) from restricted TD or CAS spin–orbit states | `mcd.run`, `mcd.from_cas`, `mcd.analyze`, `mcd.spectrum` [E] | Signed fields, Boltzmann weights, oriented and powder spectra in two dipole gauges and with plane waves. 37 ORCA 7 inputs and 24 broadened spectra. Use `convention='orca7'` for the TD comparison. |
| [Correlated CAS magnetism](docs/M5_CAS_MAGNETIC.md) | `cas_magnetic.CASReference.interaction` [E] | Diagonal and multistate scalar Hamiltonians in a common CAS basis. Magnetic operators at CAS level |
| CAS magnetic observables from mixed states | `kramers_g()`, `zfs()`, `magnetic_response()`, `powder_moment()` [E] | Common-origin L + gₑ S, projected ZFS and finite-manifold magnetic response. The fitted SOC-only CH2 D is 0.021041 cm⁻¹. [Scope, field tests and timing](docs/M2_CAS_QDPT.md) |
| Dipolar electron spin–spin coupling in CAS state interaction | `so.with_spin_spin()`, `spin_spin_zfs()` [E] | CPU or GPU integrals. CH2 CAS(2,2) direct D is 0.765052 cm⁻¹ and the joint SOC + SSC D is 0.786093 cm⁻¹. [Conventions and ORCA 7 tests](docs/M2_CAS_SSC.md) |
| GIAO NMR shielding for UHF/UKS, with the GIAO two-electron term on the GPU (also for RKS) | `enable('nmr_uks')` [E], `patch_all()` (`fastnmr`) [G+E] | UKS is 1.6–4.1x faster and RKS 1.4–3.3x faster |
| NMR spin–spin couplings (DSO, PSO, FC, FC+SD), RHF/RKS | `enable('ssc')` [E] | 16–67x |
| [Paramagnetic NMR](docs/M3_PNMR.md) | `pnmr.shielding`, `pnmr.from_tensors`, `pnmr.state_shielding` [E] | Thermal spin response of a split multiplet or specified states. Combine with orbital shielding where appropriate |
| [Paramagnetic nuclear relaxation](docs/M3_PNMR_RELAXATION.md) | `pnmr_relaxation.ElectronicNoise` [E] | Resolve thermal electronic noise and calculate solution relaxation and field dispersion. |
| [NMR spectra](docs/M3_NMR_SPECTRUM.md) | `nmr_spectrum.simulate` [E] | Coherent intensities for coupled spins, equivalent nuclei and isotope satellites. CPU or GPU |
| [Magnetic isotopes](docs/M3_NUCLEAR_ISOTOPES.md) | `nuclear_isotopes.select` [E] | Use one site map for signed hyperfine, indirect coupling and quadrupole tensors. |
| [NMR shieldings, orbital contributions, NICS and spin–spin couplings](docs/M3_NMR.md) | `electrolites.nmr` [E] | RHF/UHF/RKS/UKS including range-separated hybrids and meta-GGA in vacuum and [equilibrium C-PCM](docs/M3_NMR_CPCM.md) |
| [Equilibrium magnetic response](docs/M3_MAGNETIC_DIELECTRICS.md) | `nmr`, `magnetizability` and `magnetizability.spin_rotation` [E] | All-electron COSMO, IEF-PCM and SS(V)PE with Gaussian solute potentials. Includes fitted orbitals. |
| [Fitted NMR](docs/M3_NMR.md#fitted-and-finite-moment-shieldings) and [London g](docs/M3_EPR_RESPONSE.md#fitted-london-g) | `nmr`, `ncs`, `epr_response` [E] | RI-J and RI-JK for the standalone response drivers. Point and Gaussian probes for shielding, NICS and spin couplings |
| [Magnetizability, spin-rotation and rotational g tensors](docs/M3_MAGNETIZABILITY.md) | `magnetizability` [E] | HF through meta-GGA and range separation on CPU/GPU, including [equilibrium C-PCM rotation](docs/M3_SPINROT_PCM.md) for all-electron solutes and [scalar ECP paths](docs/M3_MAGNETIC_ECP.md) for magnetizabilities |
| [Fitted magnetic curvature](docs/M3_MAGNETIZABILITY.md#fitted-reference) | `magnetizability` [E] | All-electron RI-J and RI-JK magnetizabilities and rotational tensors. |
| [EDA-NOCV / ETS](docs/M3_EDA_NOCV.md) | `eda_nocv` [E] | HF, KS and [double hybrids](docs/M3_EDA_DH.md) with two or more fragments, open shells, counterpoise, NOCV pair energies and cube files |
| [EDA fragment optimization](docs/M3_EDA_PREPARATION.md) | `eda_nocv.eda` [E] | Optimize isolated fragments in their own basis with or without counterpoise in the interaction. |
| [EDA fragment populations](docs/M3_EDA_CHANNELS.md) | `eda_channels.analyze` [E] | Resolve spin, orbital, Pauli and MP2 changes on two or more fragments. |
| [Counterpoise angular grids](docs/M3_EDA_GHOST_GRID.md) | `eda_nocv.refine_grid` [E] | Keep the full angular rule on selected elements, including their ghost centers. |
| [Directional charge displacement](docs/M3_EDA_DISPLACEMENT.md) | `eda_displacement.analyze` [E] | Calculate the charge moved across arbitrary planes and locate fragment density crossings. |
| [Vibrating fragment boundaries](docs/M3_EDA_BOUNDARY_MOTION.md) | `eda_boundary_motion.kernel` [E] | Track equal-density dividing planes and quantify the moving-boundary contribution to electron flow. |
| [EDA stage response](docs/M3_EDA_MOTION.md) | `eda_motion.kernel` [E] | Separate the Pauli and orbital components of charge flow, with either spin and moving ghost centers. |
| [NOCV group response](docs/M3_EDA_SUBSPACE_MOTION.md) | `eda_motion.kernel` [E] | Follow paired occupations and charge flow across fixed or moving planes, including degenerate groups. |
| [Effective-core charge displacement](docs/M3_EDA_ECP_MOTION.md) | `eda_boundary_motion.kernel` and `displacement_motion.kernel` [E] | Track valence electron flow and all resolved fragment crossings with moving scalar potentials and ghost centers. |
| [Vibrational charge displacement](docs/M3_DISPLACEMENT_MOTION.md) | `displacement_motion.kernel` [E] | Follow a bond or moving cutoff. Use [`Motion.polarize`](docs/M3_DISPLACEMENT_MOTION.md#moving-incident-polarization) to rotate the light and [`Motion.slabs`](docs/M3_DISPLACEMENT_MOTION.md#electronic-moments-between-planes) for regional amplitudes. |
| [RI-J charge displacement](docs/M3_DISPLACEMENT_MOTION.md#fitted-coulomb-and-direct-exchange) | `displacement_motion.kernel` [E] | Moving planes and dipole derivatives, with separate one-electron and ordinary unrestricted reference checks. |
| [Polar surface area](docs/M1_POLAR_SURFACE.md) | `polar_surface` [E] | Atomic spheres or an isodensity surface |
| [CC3 and CCSDT-1a, -1b, -2, -3 and -4](docs/M6_APPROX_GRAD.md) | `projected_grad.kernel(calc)`, `integral_derivatives` [E] | Analytic gradients and relaxed dipoles for RHF, UHF and high-spin ROHF on CPU and CUDA. The two-electron derivatives need not obey density contraction identities. |
| [CISDT, CCSDT and CCSDTQ ground-state derivatives](docs/M6_PROJECTED_GRAD.md) | `projected_grad.kernel(calc)`, `make_rdm12s` [E] | Analytic nuclear gradients, relaxed AO densities and dipoles, fixed-orbital spin 1- and 2-RDMs. RHF, UHF and high-spin ROHF |
| [CC2 ground-state derivatives](docs/M6_CC2_GRAD.md) | `cc2_grad.kernel` [E] | Analytic gradients and relaxed density and dipole, exact or RI, molecular RHF and UHF |
| [Higher-order electric hyperpolarizability](docs/M6_PROJECTED_QUADRATIC.md) | `projected_quadratic.Quadratic(calc)` [E] | CISDT, CCSDT and CCSDTQ at fixed orbitals. Sparse static and complex-frequency response including analytic derivatives of α and β on CPU and CUDA. |
| [CISDT, CCSDT and CCSDTQ electric response](docs/M3_PROJECTED_RESPONSE.md) | `projected_response.Response(calc)` and [`Krylov`](docs/M3_PROJECTED_KRYLOV.md) [E] | Fixed orbitals, dense or iterative polarizability, dipole, poles, oscillator strengths and C₆ on CPU or CUDA |
| [CC2 linear response](docs/M3_CC2_RESPONSE.md) | `cc2_response.CC2`, `polarizability`, `c6` [E] | Fixed RHF or UHF orbitals, real, imaginary and damped frequencies on CPU or GPU |
| [CCSD polarizabilities](docs/M3_CC_POLARIZABILITY.md) | `cc_polarizability` [E] | Fixed-orbital CCSD and EOM-CCSD response at real, imaginary and damped frequencies. Static orbital relaxation and C₆ |
| [DRACO dynamic cavities](docs/M6_DRACO.md) | `draco.attach` [E] | Native analytic EEQ, [spin-resolved CEH](docs/M6_DRACO_OPEN_CEH.md) with xTB or high-precision tblite charges and numerical response and an optional standalone control. External parameter data. |
| [Native CEH-v2](docs/M6_DRACO_NATIVE_CEH.md) | `ceh.charges` [E] | Spin-resolved charges and nuclear response. Set `charges='native-ceh'` in DRACO for the coupled properties. |
| [DRACO Hessians and IR](docs/M6_DRACO_HESSIAN.md) | `draco_hessian.analyze`, `.vibrational` [E] | Analytic equilibrium EEQ with iSwiG C-PCM and COSMO, plus explicit mixed and numerical options. [GPU meta-GGA response](docs/M3_RKS_HESSIAN_RESPONSE.md) also covers pressure Hessians. |
| [Solvent electric response](docs/M3_MOIST_ELECTRIC.md) | `moist_electric.analyze`, `moist_electric.raman` [E] | Static electric derivatives and Raman response for equilibrium MOIST and [EEQ DRACO](docs/M6_DRACO_ELECTRIC.md). |
| [MOIST boundary solvers](docs/M3_MOIST_KRYLOV.md) | `moist.attach` [E] | Original DPCM, dense or restarted GMRES, stored or streamed, with adjoint gradients. |
| [Fitted MOIST surface potentials](docs/M3_MOIST_RI_ESP.md) | `moist_ri.orca_report` [E] | Use the full-density fit for variational gradients. Replay native incremental updates with a supplied seed. |
| [MOIST iSwiG screening](docs/M3_MOIST_ISWIG.md) | `moist.attach` [E] | Control the exposed surface by area or switching weight, also under pressure. |
| [CFC on DROP grids](docs/M3_CFC_DROP.md) | `moist.attach` [E] | Use atomic and pair pseudo-densities for energies, gradients and Hessians under pressure. |
| [GSOLV thermochemistry](docs/M3_MOIST_GSOLV.md) | `moist_thermo.from_frequencies` [E] | Compute solvation free energies with `moist.gsolv` using separately optimized geometries and vibrational corrections. |
| [MOIST radius tables](docs/M3_MOIST_RADII.md) | `moist_radii.RadiiSet` [E] | Select seven atomic radius sets and override individual elements or sites. |
| [Nonlinear SLIC response](docs/M3_MOIST_SLIC.md) | `moist_slic.parameter_derivatives` [E] | Compute material derivatives with explicit SLIC convergence checks. |
| [Electrolyte response](docs/M3_MOIST_LPB.md) | `moist_lpb.parameter_derivatives` [E] | Apply screening or ionic strength at a chosen temperature and resolve material derivatives. |
| [DROP pruning](docs/M3_DROP_PRUNING.md) | `drop.build` [E] | Set angular weight pruning in solvent and pressure calculations, including moving contours. |
| [Solvent derivatives](docs/M6_COSMORS_GEOMETRY.md) | `cosmors_geometry.segment_response`, `moist_hessian.kernel` [E] | OpenCOSMO-RS segment motion, activities and solvation. [MOIST Hessians and IR](docs/M3_MOIST_HESSIAN.md) at fixed radii |
| [openCOSMO-RS 24a](docs/M6_COSMORS.md), [activity derivatives](docs/M6_COSMORS_RESPONSE.md) and [conformer populations](docs/M6_COSMORS_CONFORMERS.md) | `cosmors.segments`, `ln_gamma`, `activity_response`, `conformer_response`, `gsolv` [E] | Neutral liquids, partial molar enthalpies and equilibrated conformers on CPU and GPU. Pure-solvent ΔG is single-conformer at 298.15 K. |
| [Continuum solvation on smooth cavities](docs/M3_MOIST.md) | `moist.attach`, `moist.gsolv` [E] | LPB, SLIC, nonlocal, area-based DPCM and standard PCM variants, SCF energies and gradients |
| [Cavities, cavitation and dispersion](docs/M3_CAVITY_TERMS.md) | `drop`, `isodensity`, `nonelectrostatic.solvation` [E] | SvdW-DROP and self-consistent density contours. Accessible-area terms for H, C, N and O with explicit nonaqueous number densities |
| [Isodensity Hessians and IR](docs/M3_ISODENSITY_HESSIAN.md) | `isodensity_hessian.analyze`, `.vibrational` [E] | Equilibrium HF/KS solvent and pressure response on a smooth contour branch. Fixed projection identities, CPU and CUDA. |
| [Isodensity electric response](docs/M3_ISODENSITY_ELECTRIC.md) | `isodensity_electric.analyze` [E] | Multipoles, analytic α, first hyperpolarizability and Raman spectra in solvent and pressure models. |
| [Nonlocal dielectric flux and Hessians](docs/M3_NLE_SOURCE.md) | `moist.attach`, `nle_hessian.analyze` [E] | `nle_source="mixed"` includes the solute normal derivative and reaction flux on fixed-radius and isodensity cavities |
| [Nonlocal dielectric parameters](docs/M3_MOIST_NLE.md) | `moist_nle.parameter_derivatives` [E] | Resolve static and optical permittivities, refractive index and correlation length at fixed geometry. |
| [TDA and full TD under pressure](docs/M3_PRESSURE_TD.md) | `pressure_td.solve`, `analyze`, `tait`, `slopes` [E] | Fixed radii, pV, GOSTSHYP, optional LR-C-PCM. Total gradients, dipoles and pressure derivatives on CPU or GPU |
| [Excited-state pressure Hessians](docs/M3_PRESSURE_TD_HESSIAN.md) | `pressure_td_hessian.analyze`, `path`, `vibrational` [E] | RHF, RKS, UHF and UKS. Nuclear, static-field, pressure and dielectric second derivatives, IR and pressure-dependent observables. |
| [Hydrostatic pressure](docs/M3_PRESSURE.md) | `pressure.attach` [E] | pV and GOSTSHYP energies, gradients and [analytic Hessians](docs/M3_PRESSURE_HESSIAN.md) on CPU and GPU. Retain negative amplitudes by default or set `suppress_negative=True` |
| [Canonical CCSD in PCM and SMD](docs/M3_CC_PCM.md) | `cc_pcm.CCSD` [E] | RHF or UHF, PTE through PTED, densities, relaxed dipoles and analytic gradients |
| [DLPNO-CCSD(T) in PCM and SMD](docs/M5_DLPNO_PCM.md) | `dlpno_pcm.kernel` [E] | RHF, ROHF or UHF/QRO, PTE, PTE(S) and PTES, energies only |
| [MP2 in PCM and SMD reference fields](docs/M3_SOLVENT_CORR.md) | `solvent_corr.MP2` [E] | RI-MP2 and double hybrids in the SCF field, including relaxed density for EDA |
| [MP2-F12](docs/M5_MP2_F12.md) | `mp2_f12` [E] | RHF/UHF, approximations C and D, CABS singles |
| [SCF response for EPR](docs/M3_EPR_RESPONSE.md) | `epr_response` [E] | g tensors, hyperfine SOC and gauge terms, zero-field splitting |
| [Current-dependent EPR](docs/M3_EPR_RESPONSE.md#meta-gga-current) | `epr_response.g_tensor`, `hyperfine_soc` and `hyperfine_gauge` [E] | Spin-resolved meta-GGA currents in conventional and fitted UKS |
| [EPR in solution](docs/M3_EPR_RESPONSE.md) | `epr_response` [E] | Reaction-field contributions to the g tensor and hyperfine SOC and gauge terms with common or London origins. |
| [⁵⁷Fe Mössbauer spectra](docs/M3_MOSSBAUER.md) | `mossbauer.analyze`, `mossbauer.fit` [E] | Isomer shifts, signed splittings and oriented or powder spectra. [Aqueous calibration and stability](docs/M3_MOSSBAUER_WATER.md), [held-out shifts and the Fe Coulomb fit](docs/M3_MOSSBAUER_TRANSFER.md) |
| [Dynamic iron spectra](docs/M3_MOSSBAUER_DYNAMICS.md) | `mossbauer_dynamics.Switching` [E] | Resolve classical switching of hyperfine fields with coherent nuclear transitions. |
| [⁵⁷Fe nuclear derivatives](docs/M3_MOSSBAUER_GRAD.md) | `mossbauer.gradients`, `mossbauer.spectrum_gradient` [E] | Analytic Cartesian and mode derivatives of shifts, splittings, internal fields and the full velocity profile, including level degeneracy at finite temperature |
| [CAS and RAS hyperfine gauge corrections](docs/M5_KRAMERS_GAUGE.md) | `kramers.kramers_tensors(si, atoms=[0], gauge_2e=True)` [E] | Opt-in electron-pair contribution from the full transition two-particle density |
| [Magnetic anisotropy](docs/M3_ANISO.md) | `aniso` [E] | Pseudospin Hamiltonians, crystal field, coupled centers |
| [Coupled magnetic centers](docs/M3_POLY_ANISO_LOCAL.md) | `aniso_local.Cluster`, `cluster.states()`, `cluster.response()` [E] | Site moments, correlations and exchange derivatives. |
| [Effective exchange](docs/M3_POLY_ANISO_EXCHANGE.md) | `aniso_exchange.project` [E] | Bilinear and higher-rank projections, with the SOC basis convention identified explicitly. |
| [Magnetic symmetry](docs/M3_POLY_ANISO_SYMMETRY.md) | `aniso.symmetry_centers` [E] | Site expansion under spatial symmetry and all, selected or exchange-bond dipoles. |
| [Magnetocaloric response](docs/M3_ANISO_MAGNETOCALORIC.md) | `aniso_magnetocaloric.thermodynamics` [E] | Isothermal entropy and adiabatic temperature changes for single crystals and powders. |
| [Giant-spin spectra](docs/M3_ANISO_GIANT_SPIN.md) | `aniso_giant_spin.from_pseudospin` [E] | Set separate rank cutoffs for zero-field splittings and magnetic moments. Check the selected multiplet in applied fields. |
| [Virtual magnetic excitations](docs/M3_POLY_ANISO_VIRTUAL.md) | `aniso_virtual.downfold` [E] | Include virtual states in exchange and magnetic probes. Check isolation of the retained product space. |
| [Magnetic tunneling](docs/M3_ANISO_TUNNELING.md) | `aniso_tunneling.crossing` [E] | Resolve tunnel splittings and field sweeps in a finite spin space. |
| [Magnetic neutron scattering](docs/M3_ANISO_INS.md) | `aniso_ins.Scattering` [E] | Calculate single-crystal and powder spectra from local magnetic moments. |
| [Ordered molecular fields](docs/M3_ANISO_WEISS.md) | `aniso_weiss.Weiss` [E] | Trace sublattice order and magnetic susceptibility across instabilities. |
| [Crystal dipole fields](docs/M3_ANISO_DIPOLAR_LATTICE.md) | `aniso_dipolar_lattice.DipolarLattice` [E] | Choose a macroscopic boundary and resolve site responses at a reciprocal wave vector. |
| [Crystal spin waves](docs/M3_ANISO_SPIN_WAVE.md) | `aniso_spin_wave.SpinWave` [E] | Compute dispersions and polarized neutron intensities from periodic exchange and crystal dipole fields. |
| [Magnetic data fits](docs/M3_ANISO_DATA.md) | `aniso_data.fit`, `aniso_data.fit_lines` [E] | Joint susceptibility and magnetization fits at the supplied temperatures, fields and orientations. |
| [Field-induced levels](docs/M3_ANISO_ZEEM_SPECTRUM.md) | `aniso_zeem.spectrum`, `aniso_zeeman.magnetization` [E] | Tracked crossings, [finite-field truncation](docs/M3_ANISO_ZEEMAN.md) and [angular torque](docs/M3_ANISO_TORQUE.md) via `aniso_torque.rotation`. |
| [Continuous-wave EPR](docs/M3_ANISO_CW_EPR.md) | `aniso_cw_epr.spectrum` [E] | Field sweeps, polarization, thermal weights, analytic derivatives and finite modulation. |
| [Electron–nuclear EPR](docs/M3_ANISO_HYPERFINE_EPR.md) | `aniso_hyperfine_epr.from_tensors` [E] | Couple effective spins, explicit multilevel moments or a Dirac doublet to selected nuclei. |
| [Pulsed ENDOR](docs/M3_ANISO_ENDOR.md) | `aniso_endor.Spectrometer` [E] | Resolve Davies and Mims responses, including blind spots and finite RF bandwidth. |
| [Spin echo modulation](docs/M3_ANISO_ESEEM.md) | `aniso_eseem.hyscore` [E] | Compute Hahn, stimulated and HYSCORE spectra from spin tensors or a CAS/RAS doublet. |
| [Pulsed dipolar spectroscopy](docs/M3_ANISO_DEER.md) | `aniso_deer.Experiment` [E] | Compute selective DEER echoes or fit a rigid distance to a phase-corrected signal. |
| [Nuclear spin bath](docs/M3_ANISO_NUCLEAR_BATH.md) | `aniso_nuclear_bath.Bath` [E] | Propagate conditional nuclear clusters from hyperfine and dipolar couplings. |
| [Spin-selective radical pairs](docs/M3_ANISO_RADICAL_PAIR.md) | `aniso_radical_pair.Pair` [E] | Compute transient singlet and triplet populations, product yields and dark fractions. |
| [Muon spectroscopy](docs/M3_ANISO_MUSR.md) | `aniso_musr.Cluster` [E] | Propagate a polarized positive muon in a finite spin cluster with optional external fields. |
| [Nuclear quadrupole resonance](docs/M3_NQR_SPECTRA.md) | `nqr.Nucleus` [E] | Use EFG and shielding tensors to predict single-crystal and powder transitions, pulse signals and isotope shifts. |
| [Solid-effect dynamic nuclear polarization](docs/M3_ANISO_DNP.md) | `aniso_dnp.SolidEffect` [E] | Solve microwave-driven electron and nuclear spin dynamics, including thermal relaxation and powder averages. |
| [Cross-effect dynamic nuclear polarization](docs/M3_ANISO_CROSS_EFFECT.md) | `aniso_cross_effect.CrossEffect` [E] | Propagate a coupled electron pair and nucleus under irradiation and check resonance matching and polarization transfer. |
| [Photochemical nuclear polarization](docs/M3_ANISO_CIDNP.md) | `aniso_cidnp.CIDNP` [E] | Compute singlet and triplet product yields, nuclear polarization and field curves for diffusing biradicals. |
| [Zero- and ultralow-field NMR](docs/M3_ANISO_ZULF.md) | `aniso_zulf.ZULF` [E] | Use isotope-dependent couplings to model strong mixing, field transfer and signed time traces. |
| [Optically detected magnetic resonance](docs/M3_ANISO_ODMR.md) | `aniso_odmr.ODMR` [E] | Predict fluorescence with incoherent pumping, hyperfine structure and a continuous microwave field. |
| [Pulsed ODMR](docs/M3_ANISO_PULSED_ODMR.md) | `aniso_pulsed_odmr.PulsedODMR` [E] | Set the carrier phase and duration of each microwave pulse and integrate fluorescence in a delayed gate. |
| [Optical nuclear polarization](docs/M3_ANISO_OPTICAL_POLARIZATION.md) | `aniso_optical_polarization.Polarizer` [E] | Model nuclear polarization during optical pumping and compare full and electron-conditioned signals. |
| [Optical nuclear free induction](docs/M3_ANISO_OPTICAL_FID.md) | `aniso_optical_fid.OpticalFID` [E] | Simulate preparation, dark evolution and finite optical readout of nitrogen nuclear spins. |
| [Finite-pulse magnetometry](docs/M3_ANISO_DD_SENSING.md) | `aniso_dd_sensing.Magnetometer` [E] | Resolve field phase, pulse duration and harmonic response using a filter and a direct time evolution. |
| [Synchronized spin readout](docs/M3_ANISO_SEQUENTIAL_READOUT.md) | `aniso_sequential_readout.SequentialReadout` [E] | Predict frequency aliases, optical counts, noise and the effect of a finite acquisition window. |
| [Spin locking and rotating-frame relaxation](docs/M3_ANISO_SPIN_LOCK.md) | `aniso_spin_lock.SpinLock` [E] | Predict microwave locking, RF spectra and optical readout with explicit pulse durations. |
| [Hartmann–Hahn exchange](docs/M3_ANISO_HARTMANN_HAHN.md) | `aniso_hartmann_hahn.HartmannHahn` [E] | Propagate a locked triplet and a target nucleus through repeated contacts and optical resets. |
| [Crystal axes](docs/M3_ANISO_CRYSTAL_AXES.md) and [finite-field magnetism](docs/M3_ANISO_XFIE.md) | `aniso.crystal_axes`, `model.field_susceptibility` [E] | Crystal endpoints, single-axis, three-axis and powder averages of magnetization slopes and ratios |
| [AC susceptibility](docs/M3_AC_MAGNETISM.md) | `magrelax.ac_susceptibility`, `soc_phonon.frame` [E] | [Projected spin–phonon coupling](docs/M3_PROJECTED_SPIN_PHONON.md), complex response and phase lag |
| [Magnetic relaxation](docs/M3_MAGRELAX.md) | `magrelax.SpinPhononModel`, `magrelax.rates` [E] | Direct and Raman transitions, displaced CASCI spin–orbit states, population dynamics, secular coherences and magnetic autocorrelations |
| [Magnetic reversal paths](docs/M3_MAGRELAX_PATHWAYS.md) | `magrelax.magnetic_pathways` [E] | Extract reversal currents and first passage times from population rates. |
| [Quadratic spin phonons](docs/M3_MAGRELAX_QUADRATIC.md) | `magrelax.rates` [E] | Use linear and quadratic Hamiltonian derivatives for two-phonon transition rates. |
| [Magnetic hysteresis](docs/M3_MAGRELAX_HYSTERESIS.md) | `magrelax.FieldSweep` [E] | Propagate populations and compute work, heat and magnetic reversal in a field loop. |
| [Resonant phonon bottleneck](docs/M3_MAGRELAX_PHONON_BOTTLENECK.md) | `magrelax.PhononBottleneck` [E] | Simulate energy flow between spins, resonant vibrations and a thermal bath. |
| [Exchange networks](docs/M3_EXCHANGE_ANALYSIS.md) | `exchange_analysis` [E] | Spin levels, projected J and hyperfine tensors, decomposition and recomposition of J, stability checks |
| [Dispersion interaction density and atomic partitioning](docs/M3_ADLD_DID.md), [frozen-core QRO selection](docs/HFLD_QRO.md) | `adld.local`, `adld.interaction_density`, `adld.nonlocal_vv10`, `qro_fock="spin_blocks"` for open LED or HFLD |
| [Atomic dispersion decomposition](docs/M3_ADLD.md) | `adld` [E] | D3 and D4 atomic and group partitions in EDA |
| Excited-state Raman and static first hyperpolarizability with [TDA](docs/M3_TDA_RAMAN.md) or [full TD](docs/M3_TD_RAMAN.md) | `td_response.raman`, `tda_response.raman`, `raman_derivative`, `hyperpolarizability` [E] | Isolated singlet or triplet on CPU or GPU, including LR-C-PCM. Analytic RHF and a fourth-order field derivative of analytic RKS response. |
| [Excited-state harmonic IR](docs/M3_TDA_IR.md) | `tda_response.vibrational`, `vibrations.ir_modes` [E] | Analytic mixed nuclear and field derivatives, normal modes and isotope-dependent IR intensities for isolated restricted CIS/TDA singlets and triplets on CPU or GPU, including LR-C-PCM |
| [Excited-state static response](docs/M3_TDA_RESPONSE.md) | `tda_response.analyze`, `tda_response.polarizability`, `tda_response.operators` [E] | Relaxed dipoles, quadrupoles and their full 9×9 response for closed-shell CIS/TDA singlets and triplets on CPU or GPU, including LR-C-PCM |
| [Dipole polarizability and static first hyperpolarizability](docs/M3_MULTIPOLE_RESPONSE.md) | `enable('polar')` [E] | GPU RHF/RKS and UHF/UKS, including CAM-B3LYP, TPSS and TPSSh with third XC derivatives |
| [Current-dependent dynamic polarizability](docs/M3_VELOCITY_RESPONSE.md#optional-meta-gga-current) | `multipole.polarizability`, `multipole.velocity_polarizability` [E] | Optional `tau="dobson"` for conventional and fitted meta-GGA references |
| IR intensities and Raman activities, UHF/UKS and RHF/RKS | `enable('ir_uks', 'raman_uks')` [E] | IR is 24x faster, including the Hessian. PySCF has no Raman code |
| [Solvent Raman and iron NRVS](docs/M3_VIBRATIONS.md) | `vibrations.raman`, `vibrations.nrvs` [E] | Equilibrium C-PCM on CPU or GPU, relative Stokes intensities and site-resolved zero-temperature ⁵⁷Fe one- and two-phonon spectra |
| [Static dielectric Raman](docs/M3_VIBRATIONS.md#equilibrium-dielectric-checks) | `vibrations.raman_derivative` [E] | Differentiate a moving Gaussian COSMO, IEF-PCM or SS(V)PE cavity with direct or fitted SCF. |
| [Analytic static Raman](docs/M3_SCF_RAMAN.md) | `scf_raman.raman_response`, `scf_raman.raman` [E] | Polarizability derivatives from analytic electric and nuclear responses, including selected PCM and ECP models. |
| [Raman spectra with scalar ECPs](docs/M3_VIBRATIONS.md#scalar-ecp-raman) | `vibrations.raman` [E] | Direct SCF in vacuum or C-PCM with a field-step convergence check. |
| [Point-solute Raman](docs/M3_VIBRATIONS.md#point-solute-c-pcm) | `vibrations.raman` [E] | Equilibrium C-PCM with point-solute integrals and internal or supplied Hessian. |
| [SCF infrared spectra](docs/M3_SCF_IR.md) | `vibrations.ir_tensors`, `ir`, `ir_modes` [E] | Atomic polar tensors and mode intensities with internal or supplied force constants. |
| [Scalar ECP infrared spectra](docs/M3_SCF_IR.md#scalar-ecps-and-partial-isotope-substitution) | `vibrations.ir` [E] | Valence response and isotope masses, including [two-electron RKS meta-GGA checks](docs/M3_SCF_IR.md#two-electron-meta-gga-response). |
| [Vibrational circular dichroism](docs/M3_VCD.md) | `vibrations.vcd`, `vibrations.vcd_tensors` [E] | Analytic GIAO polar and axial tensors, signed rotatory strengths and IR intensities on CPU and GPU |
| [VCD response options](docs/M3_VCD_RESPONSE.md) | `vibrations.vcd` [E] | Choose the kinetic-energy model and moving quadrature, including long-range hybrids and C-PCM. |
| [Fitted VCD](docs/M3_VCD_RESPONSE.md#fitted-scf) | `vibrations.vcd` [E] | RI-J and RI-JK electric and magnetic responses, including moving quadrature and Gaussian C-PCM for all-electron solutes. |
| [VCD in a moving dielectric](docs/M3_VCD_RESPONSE.md#moving-gaussian-continua) | `vibrations.vcd` [E] | All-electron Gaussian COSMO, IEF-PCM and SS(V)PE with direct, RI-J or RI-JK references and internal or supplied force constants. |
| [Scalar ECP vibrational circular dichroism](docs/M3_VCD_ECP.md) | `vibrations.vcd`, `vibrations.vcd_tensors` [E] | Center and straight paths for nonlocal potentials, with explicit valence electrons |
| [MP2 vibrational spectra](docs/M3_MP2_VCD.md) | `mp2_vcd.kernel` [E] | Compute conventional MP2 force constants, polar and axial tensors and three forms of rotatory strength. |
| [RI-MP2 VCD](docs/M3_MP2_RI_VCD.md) | `mp2_vcd.kernel(mf, auxbasis=...)` [E] | Independent correlation and SCF fits with a common magnetic origin or London orbitals. |
| [Scalar ECP MP2 VCD](docs/M3_MP2_ECP_VCD.md) | `mp2_vcd.kernel` [E] | Fixed or London gauge with center and straight paths, including RI and frozen orbital options |
| [MP2 London orbitals](docs/M3_MP2_VCD_LONDON.md) | `mp2_vcd.tensors` [E] | Use a London magnetic field response and the normalized MP2 dipole for origin-invariant VCD. |
| [Analytic MP2 Raman](docs/M3_MP2_RAMAN.md) | `mp2_raman.kernel` [E] | Differentiate the MP2 energy three times for polarizability derivatives and static first hyperpolarizability. |
| [Static MP2 hyper-Raman](docs/M3_MP2_HYPER_RAMAN.md) | `mp2_hyper_raman.kernel` [E] | Compute the second hyperpolarizability, nuclear derivatives of beta and polarized harmonic bands. |
| [Fitted and spin-scaled MP2 spectra](docs/M3_MP2_RI_RAMAN.md) | `mp2_raman` and `mp2_hyper_raman` [E] | Project full tensors with independent SCF and correlation fits and optional SCS or SOS weights onto normal modes. |
| [Scalar ECP MP2 Raman](docs/M3_MP2_ECP_RAMAN.md) | `mp2_raman` and `mp2_hyper_raman` [E] | Valence-only force constants, IR, Raman and hyper-Raman with conventional or fitted, optionally spin-scaled correlation. |
| [Analytic MP2 force constants](docs/M3_MP2_RI_HESSIAN.md) | `mp2_hessian.gradient` and `mp2_hessian.kernel` [E] | RHF with optional frozen core, separate SCF and correlation fits, and spin weights. |
| [UMP2 force constants and IR](docs/M3_UMP2_HESSIAN.md) | `mp2_hessian.directional` and `mp2_hessian.infrared` [E] | UHF gradients, Hessians and electric derivatives with spin-resolved conventional or fitted correlation and isotope substitution. |
| [Scalar ECP force constants and IR](docs/M3_MP2_ECP_NUCLEAR.md) | `mp2_hessian`, `dlpno_field.infrared` [E] | Nuclear and electric derivatives with moving ECP centers for UMP2 and restricted or unrestricted local MP2. |
| [Harmonic MP2 infrared spectra](docs/M3_MP2_IR.md) | `mp2_ir.kernel` [E] | Relaxed dipole derivatives with optional fitting and spin scaling. Reuse the Cartesian tensors for isotope changes. |
| [Relaxed MP2 charge transport](docs/M3_MP2_DENSITY_MOTION.md) | `mp2_density_motion.kernel` [E] | Resolve the nuclear derivative and the first three field derivatives into total or correlation-only charge profiles. |
| [Spatial MP2 Raman profiles](docs/M3_MP2_SPATIAL_RAMAN.md) | `mp2_spatial_raman.kernel` [E] | Map Raman and hyper-Raman derivatives onto planes in the laboratory or along a vibrating bond. |
| [RI-MP2 density response](docs/M3_MP2_RI_MOTION.md) | `mp2_density_motion.nuclear` [E] | Choose an independent correlation fit for charge transport, field response and spatial Raman on conventional, RI-J or RI-JK orbitals. |
| [Spin-scaled MP2 density responses](docs/M3_MP2_SCALED_MOTION.md) | `mp2_density_motion` and `mp2_spatial_raman` [E] | Weight or isolate opposite- and same-spin contributions to charge displacement, static electric response and Raman profiles. |
| [Scalar ECP MP2 density responses](docs/M3_MP2_ECP_MOTION.md) | `mp2_density_motion` and `mp2_spatial_raman` [E] | Differentiate valence charge profiles including motion of the ECP and of the projection plane. |
| [Properties of mixed GVPT2 states](docs/M3_VIBRATIONAL_RESONANCE.md) | `vibrational_resonance.Model` [E] | Fixed-frame scalar or tensor expectations and populations with diagnostics for omitted states. |
| [Quantum rotor correction](docs/M3_VIBRATIONAL_ROTOR.md) | `vibrational_rotor.ensemble`, `vibrational_average.average` [E] | Thermal centrifugal displacements of rigid linear and nonlinear tops, [spin mixtures](docs/M3_ROTOR_SPIN.md) and [diatomic exchange](docs/M3_ROTOR_PAIR.md) |
| [Vibrational averages](docs/M3_VIBRATIONAL_AVERAGE.md) | `vibrational_average.scf_surfaces`, `surfaces`, `moments`, `average` [E] | Zero-point or finite-temperature scalar and tensor properties in a fixed frame. Compact cubic force field or an existing VPT2 field. |
| [RI-MP2 magnetic response](docs/M3_MP2_MAGNETIC.md) and [double hybrids](docs/M3_MP2_MAGNETIC_DH.md) | `mp2_magnetic.shielding`, `relaxed_density`, `efg`, `g_tensor`, `hyperfine`, `hyperfine_gauge` [E] | CPU and GPU. Real canonical orbitals, unrestricted EPR, GIAO or fixed origin, independent spin scaling and frozen cores. |
| [Fitted magnetic shielding](docs/M3_MP2_MAGNETIC.md#fitted-shielding) | `mp2_magnetic.shielding` [E] | RI-J and RI-JK London response on restricted and unrestricted HF and KS references. Point and Gaussian probes. |
| [MP2 orbital magnetizability](docs/M3_MP2_MAGNETIZABILITY.md) | `mp2_magnetizability.kernel` [E] | Closed-shell response at a common origin, including RI, frozen-core and spin-scaled options. |
| [MP2 London orbitals](docs/M3_MP2_LONDON_MAGNETIZABILITY.md) | `mp2_magnetizability.kernel(mf, gauge='london')` [E] | Gauge-origin independent magnetic curvature including moving basis and fit contributions. |
| [Scalar ECP magnetizability](docs/M3_MP2_ECP_MAGNETIZABILITY.md) | `mp2_magnetizability.kernel` [E] | London phases on both nonlocal paths for closed-shell MP2 with conventional or fitted interactions |
| [MP2 rotational tensors](docs/M3_MP2_ROTATION.md) | `mp2_rotation.spin_rotation` and `rotational_g` [E] | London or common origin, optional RI and frozen core, adjustable masses and spin scaling. |
| [MP2 shielding and NICS](docs/M3_MP2_SHIELDING.md) | `mp2_shielding.kernel` and `.nics` [E] | London or common gauge, separate reference and correlation fits, user probes and ring scans. |
| [Finite magnetic moments](docs/M3_MP2_GAUSSIAN_MOMENTS.md#orbital-shielding-and-spin-rotation) | `mp2_shielding`, `mp2_rotation.spin_rotation` [E] | Gaussian magnetic probe in London and common gauges, with a point-nucleus mechanical rotation term. |
| [MP2 electric field gradient](docs/M3_MP2_EFG.md) | `mp2_efg.kernel`, `.gradients` and `.modes` [E] | EFG, contact density and signed quadrupole coupling, with fixed or moving probes and optional spin scaling. |
| [Finite MP2 nuclear probes](docs/M3_MP2_GAUSSIAN_MOMENTS.md) | `mp2_efg` with `probe`, `mp2_ssc` with `magnetization` [E] | Point or Gaussian charge and magnetic distributions with atom-specific exponents. |
| [MP2 indirect spin coupling](docs/M3_MP2_SSC.md) | `mp2_ssc.kernel` [E] | Full pair tensors with orbital, contact, dipolar and mixed terms, including optional density fitting and spin scaling. |
| [CASSCF nuclear spin couplings](docs/M6_CASSCF_RAMSEY.md) | `casscf_ramsey.spin_spin` [E] | Orbital and CI response of stable isolated CASSCF ground singlets for FC, SD, both cross terms, PSO and DSO on CPU or GPU |
| [CAS nuclear spin couplings](docs/M6_CAS_RAMSEY.md) | `cas_ramsey.spin_spin` [E] | FC, SD, cross terms, PSO and DSO for a fixed-orbital isolated multiplet. CPU or GPU. |
| [Second-order spin–orbit splitting](docs/M6_CC_SOC_ZFS.md) | `cc_soc_zfs.zfs` [E] | UHF CCSD on CPU or GPU. Complete two-electron or two-hole triplets, or an explicitly constrained orientation response for truncated CCSD. |
| [Transverse CCSD nuclear spin response](docs/M6_CC_TRANSVERSE.md) | `cc_transverse.spin_spin(st, mode=...)` [E] | Spin-flip FC, SD and both cross terms. Specify a spin bias, a fixed magnetization or a zero-field projection. In truncated UCCSD this projection is a constrained model. |
| [CCSD magnetic circular dichroism](docs/M6_CCSD_MCD.md) | `ccsd_mcd.mcd(cc, omega + 1j*gamma, derivatives=True)` [E] | Orbital Zeeman derivative of the full complex electric tensor and analytic frequency slopes at fixed HF orbitals. Open-shell calculations require explicit opt-in and a fixed spin projection. |
| [CC2 magnetic circular dichroism](docs/M6_CC2_MCD.md) | `cc2_mcd.mcd(q, omega + 1j*gamma, derivatives=True)` [E] | Static orbital magnetic field and two electric dipoles. Fixed HF orbitals, conventional or fitted, CPU and GPU. No spin or thermal term. |
| [CC2 first hyperpolarizability](docs/M6_CC2_QUADRATIC.md) | `cc2_quadratic.hyperpolarizability(model, freq=(u,v), derivatives=True)` [E] | Fixed RHF/UHF orbitals, dipole response and analytic frequency derivatives of α and β on CPU and GPU |
| [CCSD frequency derivatives](docs/M6_CCSD_SLOPES.md) | `derivatives=True` in `polarizability` and `hyperpolarizability` [E] | Analytic slopes of α and both input derivatives of β. Fixed orbitals, complex frequencies, CPU and GPU |
| [CCSD first hyperpolarizability](docs/M6_CCSD_QUADRATIC.md) | `ccsd_quadratic.hyperpolarizability(cc, freq=(u,v))` [E] | Fixed HF orbitals, full static, real and complex frequency tensors, CPU and GPU |
| [CCSD magnetic response](docs/M6_CC_MAGNETIC.md) | `cc_magnetic.solve`, `shielding`, `g_tensor`, `hyperfine`, `zfs_spin_spin`, `spin_spin` [E] | CPU and GPU, canonical RHF or UHF. Closed-shell J tensors include DSO, PSO, FC, SD and FC–SD. Open-shell [longitudinal FC and SD](docs/M6_CC_LONGITUDINAL.md) use a specified spin axis. |
| [High-spin DLPNO-CCSD densities and properties](docs/M5_DLPNO_HFC.md) | `dlpno_hfc.kernel` [E] | QRO and ROHF. Contact and spin-dipolar hyperfine tensors, EFG and spin populations. Ordinary PNO levels, optional GPU. |
| [Unrestricted DLPNO-MP2](docs/M5_DLPNO_UMP2.md) | `dlpno_ump2.DLPNO_UMP2` [E] | UHF, broken symmetry and UKS including moving-grid gradients and relaxed densities. Single-GPU acceleration of integral and pair operations. |
| [Unrestricted local MP2 field derivatives](docs/M5_DLPNO_UMP2.md#analytic-field-derivatives) | `mp.analytic_polarizability` and `mp.field_hessian` [E] | Static UHF response on selected spin domains, with PNO motion diagnostics and a CH₃OO step scan. |
| [UKS local MP2 response](docs/DLPNO_UKS_SECOND.md) | `mp.field_hessian`, `mp.analytic_polarizability` [E] | Local double-hybrid static polarizability, including independent spin-selective fields. |
| [Unrestricted local MP2 harmonic IR](docs/M5_DLPNO_UMP2.md#uhf-force-constants-and-infrared-intensities) | `mp.hessian()` and `mp.infrared()` [E] | Analytic UHF force constants and mixed field response on the selected domains, including RI-J and RI-JK. |
| [RIJCOSX](docs/M6_COSX_AUDIT.md) and [RI-MP2 gradients](docs/M6_COSX_MP2.md) | `cosx.cosx`, `cosx_mp2.cosx_mp2` (CPU), `dfmp2_grad` (GPU) [E] | Screened molecular exchange, symmetric and variational fits, range separation and stationary final-grid gradients. |
| [Molecular HSE-3c](docs/M6_HSE_3C.md) | `composite_3c.composite(mol, 'HSE-3c')` [E] | RKS and UKS energies and analytic gradients. Table S2 benzene electronic energy differs by +119 µEh. |
| [HF-3c, PBEh-3c and B3LYP-3c](docs/M6_COMPOSITE_3C.md) | `composite_3c.composite`, `basis_3c`, `corrections` [E] | Molecular SCF and derivatives on CPU or GPU with host D3, gCP and SRB. Install `.[composite]`. |
| [Heavy-element HF-3c](docs/M6_MINIX_ECP.md) | `composite(mol, 'HF-3c', minix_ecp='orca7')` [E] | H–Rn. The explicit ORCA 7 choice uses a 46-electron core for In–Xe. The default keeps 28. |
| [HF-3c force constants](docs/M6_MINIX_HESSIAN.md) | `mf.Hessian().kernel()` [E] | Scalar ECP response on CPU and GPU. [Moving grid weights](docs/M6_ECP_GRID_RESPONSE.md) use element radii in supported KS forces. |
| [KS-3c force constants and IR](docs/M6_KS_3C_HESSIAN.md) | `composite_3c_hessian.analyze` and `.vibrational` [E] | Moving-grid response and finite differences of gradients for PBEh-3c, B3LYP-3c and HSE-3c, with scalar ECPs and optional full J/K fitting. |
| [Static 3c Raman](docs/M6_3C_RAMAN.md) | `mf.raman_response()` and `mf.raman()` [E] | HF-3c, PBEh-3c, B3LYP-3c and HSE-3c polarizability derivatives, normal modes and activities in vacuum. |
| [Thermal line profiles and gas transmission](docs/M3_ROTOR_PROFILE.md) | `rotor_profile.spectrum` and `bin_transmission` [E] | Doppler, Lorentz and Voigt cross sections. Average transmission over rectangular bins with explicit collision parameters. |
| [Thermal absorption and spontaneous emission](docs/M3_ROTOR_LTE.md) | `rotor_lte.einstein_a(lines)`, `rotor_lte.absorption` [E] | Rotational and isolated rovibrational lines, equilibrium or separate nuclear spin mixtures. Supply a partition function or select a truncated sum. |
| [Rovibrational lines](docs/M3_ROTOR_LINES.md) | `rotor_lines.band`, `rotor_lines.fundamental` [E] | P, Q and R branches for aligned axes and isolated vibrational states, optional quartic distortion |
| [Pure rotational lines](docs/M3_ROTOR_LINES.md) | `rotor_lines.from_scf(mf, max_j)` or `spectrum` [E] | Low-J rotational energies and polarization-summed electric dipole strengths with optional quartic distortion |
| [Watson A and S reductions](docs/M3_WATSON.md) | `rotor_distortion.watson` [E] | Asymmetric tops, three right-handed representations, quartic constants and induced quadratic shifts |
| [Quartic centrifugal distortion](docs/M3_ROTOR_DISTORTION.md) | `rotor_distortion.from_scf`, `from_hessian`, `tensor` and `block` [E] | Linear and nonlinear rotors, principal-axis tensor and rotational Hamiltonian |
| [Anharmonic vibrations and near-IR bands](docs/M3_VPT2.md) | `anharmonic.force_field`, `zero_point`, `vpt2`, `nearir` [E] | Displaced analytic Hessians and polar tensors on CPU or GPU, perturbative and resonance-coupled levels on the host. Supports [checkpointed Hessian sampling](docs/M3_VPT2_RESTART.md), supplied force fields and [GFN2-xTB displacements](docs/M3_NEARIR_XTB.md) via `nearir_xtb.force_field`. |
| [Resonance Raman](docs/M3_RRAMAN.md) and [thermal states](docs/M3_RRAMAN_THERMAL.md) | `rraman.resonance_raman`, `rraman.adiabatic_hessians`, `rraman.spectrum` [E] | Single electronic intermediate, vertical gradients or mixed harmonic surfaces. Linear transition dipoles, Stokes and anti-Stokes branches, CPU and CUDA. |
| [Vibronic spectral integration on CUDA](docs/M3_ESD_GPU.md) | `backend='gpu'` on spectral functions, `spectral_backend='gpu'` on electronic adapters [E] | Thermal absorption, emission, rates and circular spectra with frequency changes and mode mixing. The integrator can use a different device from the electronic solver. |
| [Vibronic absorption and fluorescence](docs/M3_VIBRONIC.md) | `vibronic.from_td`, `vibronic.spectrum` [E] | Thermal spectra and finite-window radiative rates, including Duschinsky mixing and optional phase-tracked Herzberg–Teller derivatives on CPU or GPU |
| [Phosphorescence](docs/M3_PHOSPHORESCENCE.md) | `phosphorescence.run`, `phosphorescence.from_td`, `phosphorescence.spectrum` [E] | Spin–orbit sublevel spectra, thermal radiative rates and optional complex Herzberg–Teller derivatives on CPU or GPU |
| [Vibronic CD and CPL](docs/M3_CHIROPTICAL.md) | `chiroptical.run`, `chiroptical.from_td`, `chiroptical.from_soc`, `chiroptical.spectrum` [E] | Signed circular dichroism, circularly polarized fluorescence and phosphorescence, dissymmetry factors and differential photon rates on CPU or GPU |
| [Absorption and Raman fitting](docs/M3_ASA.md) | `asa.bands`, `asa.fit_bands`, `asa.profiles`, `asa.fit_profiles` [E] | Voigt band deconvolution on CPU and joint absorption and resonance Raman fits with [optional GPU profiles](docs/M3_ASA_GPU.md), including [unequal curvatures and interference](docs/M3_ASA_SURFACES.md), [thermal populations, anti-Stokes lines and mode rotation angles](docs/M3_ASA_MODES.md) and [Herzberg–Teller dipole derivatives](docs/M3_ASA_HT.md) |
| [Thermal nonradiative rates on CUDA](docs/M3_NONRADIATIVE_GPU.md) | `backend='gpu'` on rate models, `spectral_backend='gpu'` with electronic inputs [E] | Golden-rule ISC and IC, grouped channels and finite harmonic basis calculations. The electronic solver and vibrational backend can be chosen separately. |
| [Nonradiative rates](docs/M3_NONRADIATIVE.md) | `nonradiative.run`, `nonradiative.isc`, `nonradiative.ic`, `nonradiative.nacme` [E] | Golden-rule ISC in either direction, singlet IC to S₀ and [same-spin excited-state IC](docs/M3_EXCITED_IC.md), thermal vibrational sums, optional SOC derivatives and Cartesian derivative couplings |
| [IC between electronic groups](docs/M3_IC_SUBSPACE.md) | `nonradiative.ic_blocks`, `ic_transport`, `ic_subspace_from_td`, `ic_subspace`, `ic_vibronic` [E] | Local alignment and derivative couplings for near-degenerate roots, centroid rates and a small-mode linear vibronic model |
| [Finite-mode vibronic dynamics](docs/M3_IC_DYNAMICS.md) | `nonradiative.ic_dynamics`, `.ic_dynamics_from_td` [E] | CPU and CUDA wavepacket propagation through crossings, populations, coherences, mode observables and truncation checks |
| [Electric field gradients and FC + SD hyperfine tensors](docs/M3_EFG_HFC_GRAD.md) | `efg_hfc.efg`, `efg_hfc.hfc`, `efg_hfc.gradients` [E] | EFG, contact densities and hyperfine tensors with analytic HF and KS nuclear derivatives in vacuum or equilibrium PCM for all coordinates or [selected directions](docs/M3_EFG_HFC_GRAD.md#selected-displacement-directions) |
| [RI-J and HF1e nuclear derivatives](docs/M3_EFG_HFC_GRAD.md#one-electron-nuclear-response) | `efg_hfc.gradients` [E] | Fitted Coulomb with direct exchange, and a separate bare-Hamiltonian response for one-electron HF. |
| [Scalar RI-J gradients](docs/M6_SCALAR_PCM_GRAD.md#fitting-only-coulomb) | `efg_hfc.gradients` [E] | DKH1/2, spin-free X2C and ZORA with direct exchange, including supported continuum models. |
| Broken-symmetry exchange couplings J1/J2/J3 | `enable('broken_symmetry')` [E] | Agrees with ORCA 6.1.1 to 2e-4 cm⁻¹ |
| C6 coefficients from the full TDDFT spectrum | `patch_all()` (`fastc6`) [G+E] | — |
| [Natural orbitals and populations](docs/M3_NBO.md), [natural chemical shielding](docs/M3_NCS.md) | `nbo.npa(mf)`, `nbo.nbo(mf)`, `nbo.delete`, `nbo.write_47`, `ncs.ncs(mf)` [E] | Independent NAO, NBO and NLMO analysis. Orbital decompositions run on the CPU with optional GPU SCF and shielding response. |
| [NBO archive import](docs/M3_NBO_ARCHIVE.md) | `nbo.read_47` [E] | Read FILE47 densities and orbitals, match radial functions and analyze populations and bonds on the host. |
| [Hirshfeld and MBIS with spin and multipoles, local spins for SCF and CAS, and UNO compositions](docs/M3_POPULATION.md) | `stockholder.analyze`, `local_spin.from_cas`, `population.uno_populations` [E] | [109 Hirshfeld profiles, effective cores and tail bounds](docs/M3_HIRSHFELD_HEAVY.md). [MBIS with effective cores and coincident shells](docs/M3_MBIS_ECP.md) |
| [Neutral ECP reference atoms](docs/M3_HIRSHFELD_VALENCE.md) | `stockholder.hirshfeld` [E] | Choose `proatoms='valence_hf'` for the neutral HF references in each site's orbital basis and core potential. |
| [CHELPG charges](docs/M3_CHELPG.md) | `chelpg.kernel` [E] | Fit molecular electrostatic potentials in blocks with exact constraints on charge, dipole, fixed sites and equivalent atoms. |
| [Restrained electrostatic charges](docs/M3_RESP.md) | `resp.kernel` [E] | Combine molecular or external ESP data, exact charge constraints and explicit per-site or shared conformer restraints. |
| [Frontier orbital populations](docs/M3_FRONTIER.md) | `frontier.kernel` [E] | Choose the printed orbital cut or spin occupation boundaries and combine degenerate orbitals through their projector. |
| [Atomic moments and electric response](docs/M3_ATOMIC_RESPONSE.md) | `atomic_response.analyze(mf, freq=.04)` [E] | Static and dynamic charge, dipole and quadrupole response on CPU and GPU, with molecular sum checks |
| [Scalar ECP atomic response](docs/M3_ATOMIC_RESPONSE_ECP.md) | `atomic_response.analyze` [E] | Valence moments, charge transfer and dynamic dipole and quadrupole response with two pro-atom choices and bounds on positive tails. |
| [Finite fields, multipole response and static first hyperpolarizability](docs/M3_MULTIPOLE_RESPONSE.md) | `multipole.with_field`, `moments`, `polarizability`, `hyperpolarizability` [E] | CPU and GPU, real and imaginary frequencies, [velocity and mixed gauges](docs/M3_VELOCITY_RESPONSE.md) and ORCA 7 controls |
| [Spin-scalar ROHF CIS/TDA and RPA](docs/M3_ROHF_CIS.md) | `rohf_cis.analyze(mf, nroots=6, tda=False)`, `rohf_cis.matrices` [E] | High-spin determinants, orbital windows and absorption on CPU or GPU. See the [ORCA 7 cross-term analysis](docs/ORCA7_DISCREPANCIES.md#high-spin-rohf-cis-and-rpa). |
| [Spin-adapted ROCIS](docs/M3_ROCIS.md) | `rocis.analyze(mf, nroots=5, higher=3)`, `rocis.matrices` [E] | High-spin ROHF, mixed ground state, coupled open-shell excitations, additional spin blocks and absorption on CPU or GPU. [ORCA controls and lower-spin limits](docs/ORCA7_DISCREPANCIES.md#spin-adapted-rocis). |
| [High-spin DFT/ROCIS](docs/M3_ROCIS_DFT.md) | `rocis.analyze(mf, dftcis='default')` [E] | ROKS, S and S+1 plus [contracted S−1](docs/M3_ROCIS_LOWER.md) with a corrected exchange weight, absorption, SOC and RIXS on CPU or GPU. Check the [driver and orbital dependence](docs/ORCA7_DISCREPANCIES.md#high-spin-dftrocis). |
| [Core PNO-ROCIS](docs/M3_ROCIS_PNO.md) | `rocis.CorePNO(atoms=(0,), cutoff=1.e-11)` [E] | Optional common virtual space for high-spin ROHF and ROKS, SOC and RIXS. Check [threshold and orbital sensitivity](docs/ORCA7_DISCREPANCIES.md#core-pno-rocis) against full windows. |
| [PNO convergence and projection](docs/M3_ROCIS_PROJECTION.md) | `rocis_convergence.analyze(mf, 8, pno=sel)` [E] | Measure changes in gaps and state overlaps. Use `CorePNO(..., project_dft=True)` on ROKS to restrict the original operator to the selected space. |
| [ROCIS spin-orbit coupling and L₂,₃ XAS](docs/M3_ROCIS_SOC.md) | `rocis_soc.analyze(mf, nroots=5, higher=6)`, `rocis_soc.l_edge(mf, (2, 4), nroots=8)` [E] | High-spin ROHF or ROKS, SOMF state interaction, thermal absorption and 2p hole populations on CPU or GPU. Verify the three core MO indices for each reference. |
| [ROCIS root convergence](docs/M3_ROCIS_ROOTS.md) | `rocis_convergence.soc(parent, counts, grid_ev)` [E] | Reuse the SOC Hamiltonian and dipoles to check the effect of spin-free root counts on thermal absorption. Optional completion of degenerate groups. |
| [RIXS root convergence](docs/M3_ROCIS_ROOTS.md#rixs-maps) | `rocis_convergence.rixs(parent, counts, incident, loss, gamma_ev=.4, fwhm_ev=.4)` [E] | Reclassify core-hole and final levels at each cutoff and compare total, direct and interference maps with the parent. Scalar or [core-hole widths](docs/M3_ROCIS_RIXS.md#core-hole-widths) recomputed for each level. |
| [RIXS window convergence](docs/M3_ROCIS_WINDOWS.md) | `rocis_convergence.rixs_windows(parent, windows, incident, loss, fwhm_ev=.4)` [E] | Project one full-window calculation onto smaller donor and acceptor windows. Matches separate solves within 2.1e-11 of the map peak and 22 ORCA 7 windows within 3.6e-4, up to 7336 SOC levels for TiF₃ |
| [RIXS width mixing](docs/M3_ROCIS_RIXS.md#mixing-through-the-widths) | `rocis_rixs.spectrum(r, incident, loss, fwhm_ev=.4, mix_widths=True)` [E] | Keep the core-hole width operator between levels and expand the map in its complex poles. Agrees with direct linear solves within 5.2e-13 of the peak. Also in root and window scans |
| [S−1 with open-shell donors](docs/M3_ROCIS_LOWER.md#open-shell-donors) | `rocis_rixs.analyze(mf, window, lower=n, lower_space='contracted')` [E] | ROHF d→d spin flips in valence spectra, SOC and RIXS. One projected flip per pair, checked against FCI. ROKS takes open donors with `'contracted_external'`, without d→d flips. Compare with `'singles'` or `'complete'` for many open shells |
| [ROCIS RIXS](docs/M3_ROCIS_RIXS.md) | `rocis_rixs.analyze(mf, orbwin)`, `rocis_rixs.spectrum` [E] | Two donor windows, resonant energy-loss or emission maps, optional SOC, polarization and interference on CPU or GPU. Natural [core-hole widths](docs/M3_ROCIS_RIXS.md#core-hole-widths) follow the L₂/L₃ character of each level. [ORCA 7 controls](docs/ORCA7_DISCREPANCIES.md#rocis-rixs). |
| [Full TDHF and TDDFT Hessians, static response and IR](docs/M3_TD_HESSIAN.md) | `td_hessian.kernel`, `td_response.analyze`, `td_response.vibrational` [E] | Isolated stable restricted X/Y states on CPU and GPU. Includes both signs of the TD spectrum, point and Gaussian LR-C-PCM, and mixed nuclear and field derivatives. |
| [Open-shell excited-state Raman and first hyperpolarizability](docs/M3_UTD_RAMAN.md) | `utd_response.raman`, `hyperpolarizability`, `xc_threshold.density_threshold` [E] | Analytic UHF and reoptimized UKS fields, including LR-C-PCM and per-calculation LibXC cutoffs on CPU and GPU |
| [Open-shell TDA and full TD Hessians, spin fields and IR](docs/M3_UTD_HESSIAN.md) | `utd_hessian.kernel`, `utd_response.operators`, `utd_response.vibrational` [E] | Isolated spin-conserving UHF or UKS states in vacuum or LR-C-PCM, including moving grids and cavities |
| [Analytic TDA Hessians](docs/M3_TDA_HESSIAN.md) | `tda_hessian.analyze`, `tda_hessian.kernel`, `tda_hessian.gradient` [E] | Isolated singlets and triplets on CPU and [GPU](docs/M3_TDA_HESSIAN_GPU.md) with RHF, LDA, GGA, global hybrids, [range separation or τ meta-GGAs](docs/M3_TDA_HESSIAN_XC.md) in vacuum or [equilibrium and non-equilibrium LR-C-PCM](docs/M3_TDA_CPCM.md) with Gaussian or [point solute potentials](docs/M3_TDA_POINT_HESSIAN.md). DFT Hessians need fourth XC derivatives. |
| [Point solute potentials in C-PCM](docs/M3_TD_POINT_POTENTIAL.md) | `td_point_potential.attach`, [`scalar_point_potential.attach`](docs/M6_SCALAR_POINT_POTENTIAL.md) [E] | Conventional RHF/RKS or UHF/UKS. Use the first for TD response, the second for scalar ground-state energy derivatives, EFG, spin and contact probes. Both keep Gaussian surface interactions and support [two charge width tables and separate screening](docs/M3_CPCM_WIDTHS.md). |
| [Spin-conserving open-shell LR-C-PCM gradients and relaxed populations](docs/M3_UTD_CPCM.md) | `utd_cpcm.analyze`, `utd_cpcm.kernel`, `excited_population.densities(td, relaxed=True)` [E] | Conventional UHF/UKS TDA and full TDHF/TDDFT on CPU and GPU. Equilibrium or optical transition response and static orbital relaxation. |
| [Singlet and triplet LR-C-PCM gradients and relaxed densities](docs/M3_TD_CPCM.md) | `td_cpcm.analyze`, `td_cpcm.kernel`, `excited_population.densities(td, relaxed=True)` [E] | Conventional RHF/RKS TDA and full TDHF/TDDFT on CPU or GPU. Separate static and optical dielectric response, explicit cavity terms and spin-resolved populations. |
| [Triplet TDA and TDHF/TDDFT analytic gradients](docs/M3_TRIPLET_GRAD.md) | `triplet_grad.analyze`, `triplet_grad.kernel` [E] | Conventional RHF/RKS in vacuum and [LR-C-PCM](docs/M3_TRIPLET_CPCM.md) on CPU or GPU, including grid and cavity response |
| [TDA and TDHF/TDDFT populations and transition densities](docs/M3_EXCITED_POPULATION.md) | `excited_population.analyze`, `excited_population.densities` [E] | Mulliken, Löwdin and Hirshfeld partitions. Optional orbital relaxation for RHF/RKS singlets and triplets and spin-conserving UHF/UKS states |
| [Excited-state populations with scalar ECPs](docs/M3_EXCITED_POPULATION_ECP.md) | `excited_population.analyze` [E] | Valence charges and orbital relaxation for spin-conserving vacuum calculations. |
| [Orbital-window populations](docs/M3_EXCITED_POPULATION_WINDOW.md) | `excited_population.solve_window` [E] | Restricted TDA and full response with individual occupied–virtual pairs and relaxed orbital boundaries. |
| [Spin-specific orbital windows](docs/M3_UTD_POPULATION_WINDOW.md) | `excited_population.solve_window` [E] | Independent alpha and beta selections in unrestricted TDA and full response, including relaxed spin and charge populations. |
| [Unrestricted TD orbital-window gradients](docs/M3_UTD_WINDOW_GRAD.md) | `utd_window_grad.analyze` [E] | Selected canonical pairs, including nonrectangular masks and equilibrium or optical LR-C-PCM. |
| Mulliken, meta-Löwdin, Löwdin and spin populations, Löwdin and Mayer bond orders, and FOD analysis | `enable('population', 'fod')` [E] | Agrees with PySCF to 3e-13 |
| Orbital localisation: Foster–Boys, Pipek–Mezey, density-fitted Edmiston–Ruedenberg, IBO | `enable('lo')` [E] | PM is 14–23x and IBO 6–37x faster. ER takes 0.7 s, against 32 min on the CPU |
| Density, orbital and electrostatic-potential cube files | `enable('cubegen')` [E] | ESP is 345x faster |

### Periodic systems

| capability | how | validation and timing |
|---|---|---|
| Periodic gradients and stress tensors: the local 1e term, and the non-local PP strain term on the device | `patch_all()` (`fastpbcgrad`) [G+E] | — |
| FFTDF k-point exchange that uses time reversal, and the GDF k-point cderi on the device | `patch_all()` (`fastfftk`, `fastpbcdf`) [G+E] | — |
| Periodic TDA at Γ and at k-points (kshift 0), RHF/RKS | `enable('pbc_tda')` [E] | 31x (PBE) and 134x (PBE0) on 2×2×2 diamond |
| Periodic RHF/RKS stability analysis, Γ and k-points | `enable('pbc_stability')` [E] | More than 44x: 68 s, where PySCF had not finished after 50 min |
| k-point MP2 (KRHF, GDF) | `enable('kmp2')` [E] | 11–39x (diamond, 3×3×3 and 4×4×4 meshes) |

### Spin-forbidden reaction kinetics (`electrolites/isc`)

This is the workflow of SPINKS
([JCTC 2026](https://doi.org/10.1021/acs.jctc.6c01615)), rebuilt on
GPU4PySCF and Electrolites; no SPINKS code is used.
ORCA and NAST are not needed. Each step writes a checkpoint keyed by its inputs,
so a rerun repeats only what changed:

1. both spin states are optimized, with analytic Hessians and frequencies;
2. a scan between the two minima gives the guess for the n−1 MECP
   optimization, and saddles on the seam are stepped off;
3. analytic gradients and Hessians of both states are computed at the MECP,
   followed by the seam analysis;
4. SOMF spin–orbit coupling between the CASCI roots of the two multiplicities
   is computed in exact, RI-J + one-centre-exchange or one-electron form, with
   SO-ECPs, and the J/K are on the GPU;
5. Landau–Zener, weak-coupling (Airy) and Zhu–Nakamura probabilities give k(E)
   and k(T). The step also handles Zeeman-split crossings, kinetic isotope
   effects from the stored Hessians, and a product-level floor for uphill
   crossings.

Single-point corrections can be added at SC-NEVPT2, FIC-NEVPT2 or CASPT2, or
from any external program, for example DLPNO-CCSD(T0). The MECP can also be
located on refine-shifted surfaces.

Validation: on CH₂, the MECP is within 5e-5 Å of ORCA's `SurfCrossOpt`. The
SOC matrix elements agree with ORCA 6.1.1 to 1e-3 cm⁻¹ (the precision ORCA
prints). k(E) and k(T) agree with NAST to 1e-11 in its conventions. Where
NAST's vibrational density of states is not a multimode direct count,
Electrolites uses direct counting by default and keeps a NAST-parity mode.
`docs/SPIN_CROSSING_PLAN.md`.

### High-throughput labeling

* **Adaptive SCF** recovers GPU RKS/UKS runs that stall
  ([guide](docs/ADAPTIVE_SCF.md)).
* **`electrolites.warmup`** and `ELECTROLITES_GENERATED_DIR` compile the
  kernels once per basis and element set and share them across a cluster.
* **`benchmarks/coverage_probe.py`** confirms which patch modules the
  labeling calculation actually reaches (see [Benchmarks](#benchmarks)).

## Accelerating GPU4PySCF

A patched run computes the same quantity as an unpatched one. Over the
suites in `tests/`, the energies agree to 7.3e-12 Eh, the gradient components
to 3.1e-12 and a whole analytic Hessian to 6.2e-11. Selected results follow,
on one A100-SXM4-40GB unless noted, with GPU4PySCF 1.8.1:

| workload | GPU4PySCF | + Electrolites | |
|---|---|---|---|
| 284-atom cluster, B3LYP-D3(BJ)/6-31G\* SCF | 127.2 s | **55.1 s** | **2.31x** |
| ↳ its gradient | 19.4 s | **12.5 s** | **1.55x** |
| 42-atom B3LYP/def2-SVP Hessian, whole run | 84.3 s | **53.9 s** | **1.56x** |
| 42-atom DF Hessian, whole run (80 GB card) | 34.7 s | **15.5 s** | **2.23x** |
| 113-atom DF Hessian | **cannot be run** | **701 s** | — |
| taxol (113 atoms) DF gradient | 8.172 s | **3.604 s** | **2.27x** |
| PfPMT (284 atoms) DF gradient | **cannot be run** | **68.8 s** | — |
| `df_jk.get_j`, Ni dithiolene, open shell, two densities | 317.7 ms | **11.7 ms** | **27.2x** |
| 21-atom Ni dithiolene (UKS doublet) SCF | 101.9 s | **22.0 s** | **4.64x** |
| penicillin V B3LYP polarizability | 16.77 s | **8.06 s** | **2.08x** |

The "cannot be run" rows are capacity results. GPU4PySCF asks a 40 GB card for
75.5 GB in the 284-atom DF gradient, and it sizes a cuTENSOR contraction in the
DF Hessian's CPHF build that cuTENSOR then refuses. On GPU4PySCF 1.8.1 the
patch layer also does the following:

* `guards` makes the ROHF/ROKS and QM/MM Hessians raise instead of returning a
  wrong answer, and replaces the QM/MM one with a correct RHF/RKS Hessian;
* `fixes` repairs five crashes on legal inputs and D16, a silently wrong ω in
  composed range-separated functionals (a 0.24 Eh error);
* `fastxchess` repairs the restricted meta-GGA Hessian, which is wrong and
  irreproducible upstream;
* `gridresp_on` makes DFT Hessians include the grid response, so the
  translational sum rule holds to 1e-9;
* `planguard` splits a contraction that cuTENSOR would refuse.

[docs/GPU4PYSCF_KERNELS.md](docs/GPU4PYSCF_KERNELS.md) has every results table:
SCF, Hessian, DF gradient, DF SCF, response and open-shell transition-metal
complexes. It also lists the GPU4PySCF entry points that each of the 51
modules replaces.

## Validation and tests

[ORCA 7 discrepancy log](docs/ORCA7_DISCREPANCIES.md) records reproducible
inconsistencies, sensitivity to model conventions and remaining open cases.

* **Patch modules** are compared with unpatched GPU4PySCF, in separate
  processes because the patches are global.
* **Added methods** are compared with the CPU code they replace (PySCF 2.13,
  pyscf-properties). Where there is none, they are compared with ORCA 6.1.1,
  Psi4 1.11, TeraChem, NAST, a determinant-space brute force, or finite
  differences. Analytic gradients are checked against finite differences.
* `benchmarks/capability_probe_m0.py` records which GPU entry points exist and
  which fail, across references, derivatives and properties
  (`docs/CAPABILITY_PROBE_M0.md`).

```bash
python tests/test_full.py --patch all   # energy and gradient, patched vs not
python tests/test_patch_aliases.py      # no GPU: does every reference to a
                                        # patched function see the patch
python tests/test_dfccsd_grad.py quick  # one script per module or feature
python -c "import electrolites; print(electrolites.check_targets()); print(electrolites.check_absent())"
```

The `test_full.py` cases span six basis sets up to cc-pVQZ and twelve
functionals, including three meta-GGAs and `omega < 0`. They also include
third-row elements, a cation, an open-shell radical, and six open-shell
transition-metal complexes with 3d, 4d and 5d metals.
Several suites need a GPU, and some need more than one. A suite that is
skipped on a login node has not passed.

## Benchmarks

`benchmarks/` holds the harness behind every table, and each write-up in
`docs/` names the scripts it used. Read these before measuring anything:

* `benchmarks/coverage_probe.py` reports which modules are on the code path
  of a given calculation **at all**. Three rounds here shipped a module that
  was loaded and correct but never called, and only this probe found them.
* `benchmarks/scf_anatomy.py`, `benchmarks/hessian_anatomy.py` and
  `benchmarks/df_anatomy.py` show where the wall time goes, stage by stage,
  with a synchronisation point on both sides of each stage.
* `docs/DF_WORK_LIST.md` §5 lists the ways a measurement on the
  density-fitting path goes silently wrong. The same pitfalls apply
  elsewhere.

## Environment switches

The switches of each module are listed at the top of its file in
`electrolites/`. The ablation columns in `docs/` are measured with them. The
DLPNO switches (`DLPNO_*`) are in `docs/README_dlpno.md`. The general ones:

| variable | effect |
|---|---|
| `ELECTROLITES_NVCC`, `ELECTROLITES_ARCH` | compiler and compute capability for the two `nvcc`-built libraries |
| `ELECTROLITES_LIBMYKG`, `ELECTROLITES_LIBMYEJK2` | use prebuilt copies instead of building |
| `ELECTROLITES_CACHE` | where to cache the build (default `~/.cache/electrolites`) |
| `ELECTROLITES_GENERATED_DIR` | a pre-generated tree of the written CUDA, used as is. It serves an offline or read-only install, or one copy shared across a cluster |
| `ELECTROLITES_FULL_MODULE` | compile every angular-momentum class rather than the ones the basis reaches |
| `ELECTROLITES_MAX_PRIM_PAIR` | largest bra primitive pair a second kernel module is compiled for (default 100, which covers def2-QZVP); **0 is the ablation** |
| `ELECTROLITES_ADAPTIVE_SCF`, `ELECTROLITES_DF_METRIC_GUARD` | `1` adds the opt-in policy to `patch_all()` |
| `ELECTROLITES_GRID_RESPONSE` | `0` restores GPU4PySCF's default (no grid response) in DFT Hessians |

Two switches change the answer rather than the speed and are off by default:
`FASTDF_FP32=1` (the cderi in single precision) and `FASTEJK2_KERNELS=1` (the
lifted ip2 kernels, which are correct but were measured not to pay off).

## Scope and status

* **Tested against** GPU4PySCF 1.7.0 and 1.8.1 (`electrolites.TESTED_GPU4PYSCF`)
  and PySCF 2.13. The measurements here were made on NVIDIA A100 nodes
  (40 GB and 80 GB cards, four per node).
* **Devices.** Every patch module except `fast1e` asserts a single device.
  DLPNO energies and local closed-shell gradients use all GPUs of a node.
  High-spin gradients can distribute CCSD and iterative triples work across
  [independent GPU lists](docs/DLPNO_OPEN_GRADIENT.md#distributing-mixed-rings-and-triples-sources).
* **Roadmap.**
  [docs/Electrolites_Next_Development_Plan.md](docs/Electrolites_Next_Development_Plan.md)
  plans the work in milestones M0–M6. M1 is merged (PR #4): analysis, active
  spaces, standalone DLPNO-MP2, EFG/HFC and broken-symmetry J, ΔSCF, and ADC
  properties with ECD. The M2 correlation track, items 1–10, is merged (PRs
  #5, #6, #8–#13, #15 and #16): open-shell MP2 gradients, open-shell, meta-GGA and range-separated
  double hybrids, DF-CCSD(T) gradients, DF-UCCSD(T), and DF-UCCSD and DF-UCCSD(T)
  gradients on UHF and ROHF references. [PR #17](https://github.com/Benzoin96485/Electrolites/pull/17)
  merged item 11, open-shell EOM-CCSD, along with
  [CAS spin–orbit state interaction](docs/M2_CAS_QDPT.md),
  [dipolar spin–spin coupling](docs/M2_CAS_SSC.md), and
  [restricted SOC-TDA and SOC-TDHF/TDDFT](docs/M2_SOC_TD.md).
  The local correlation track adds
  [multi-level ground-state DLPNO](docs/M2_MULTILEVEL_DLPNO.md).
* **Against ORCA 7.0.**
  [Part 1](docs/ORCA7_COMPARISON_ELECTROLITES_ONLY.md) lists what
  Electrolites has and ORCA does not, and
  [Part 2](docs/ORCA7_COMPARISON_ORCA_ONLY.md) lists the reverse. Both were
  written at `0f13575`, before M1 and M2. The roadmap's status tables record
  which Part 2 rows have shipped since.
* **Remaining limitations** include COSX26, COS-BUPO/J, fragment-dependent DLPNO gradients,
  same-sector spin-flip gradient matrices at degeneracy, open-shell SOC between different
  multiplicities and open-shell local CC-F12.

## Documentation map

| topic | documents |
|---|---|
| Kernel replacements | [GPU4PYSCF_KERNELS](docs/GPU4PYSCF_KERNELS.md), the `README_fast*.md` rounds, `README_gridresp_on`, `README_mgga_repro`, PARI fitting (`README_dflocal*`), `DIRECT_SURVEY`, `UPGRADE_1.8.1`, `ROUND2_1.8.1`, `ROUND3_B4A`, `ROUND4_B4B`, `HESSIAN_1.8.1`, `RESPONSE_1.8.1`, `DF_WORK_LIST`, `OPENSHELL_*`, `VV10_OPENSHELL`, `KERNEL_TARGETS_1.8.1`, `CATALOGUE_06_STATUS`, `PRIM_PAIR_AND_JIT` |
| Added methods | [FEATURE_TARGETS_PYSCF_2.13](docs/FEATURE_TARGETS_PYSCF_2.13.md) (the catalogue and the write-up of each phase), `CPU_BASELINE`, `M1_*` to `M6_*` |
| Local correlation | `README_dlpno`, `DLPNO_MULTIGPU_VALIDATED`, `DLPNO_SHARED_FORWARD`, `DLPNO_ANALYTIC_GRADIENT`, `DLPNO_OPEN_GRADIENT`, `DLPNO_LOCAL_ADJOINT`, `DLPNO_MULTIGPU_HISTORY`, `M1_DLPNO_MP2`, `M2_MULTILEVEL_DLPNO`, `M2_LED`, `M3_HFLD` |
| Multireference | [MRPT2_PLAN](docs/MRPT2_PLAN.md) |
| Spin-crossing kinetics | [SPIN_CROSSING_PLAN](docs/SPIN_CROSSING_PLAN.md) |
| SCF policies | `ADAPTIVE_SCF`, `SCF_STALL_VALIDATION`, `SCF_POSITIVE_REGRESSION`, `DF_METRIC_GUARD` |
| Planning and coverage | [Electrolites_Next_Development_Plan](docs/Electrolites_Next_Development_Plan.md), `ORCA7_COMPARISON_*`, `CAPABILITY_PROBE_M0` |

## License

Apache-2.0. Substantial parts of the CUDA are derived from GPU4PySCF, also
Apache-2.0. `NOTICE` lists exactly which files and how.
