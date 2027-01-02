# Orbital BFGS and local AH/NR for SCF

`electrolites.smartscf.kernel` is an opt-in orbital optimizer. It works with
molecular PySCF and GPU4PySCF objects and leaves the last accepted result on
`mf`. It makes no changes to ordinary `mf.kernel()` calls.

```python
from pyscf import gto, dft
from electrolites import smartscf

mol = gto.M(atom="O 0 0 0; H 0 .8 .6; H .1 -.75 .62", basis="def2-svp", verbose=0)
mf = dft.RKS(mol, xc="pbe0")
mf.grids.level = 4
mf.small_rho_cutoff = 0
# mf = mf.to_gpu()             # optional, before the optimization
r = smartscf.kernel(mf, method="bfgs", conv_tol_grad=1e-6)
print(r["status"], r["e_tot"], r["gradient_norm"], r["fallback"])
if r["converged"]:
    final = smartscf.kernel(mf, method="ah", start="local", mo_coeff=mf.mo_coeff,
                            mo_occ=mf.mo_occ, conv_tol_grad=1e-9)
    print(final["status"], final["gradient_norm"], final["eigenvalues"])
```

If different starts find different solutions, [compare routes and named
initial densities](M1_SMARTSCF_HARD.md) with `smartscf.multistart`.
It retains the lowest internally stable result and reports the
outcome of every attempt.

## Choosing a solver

| `method` | Action after the selected opening |
|---|---|
| `'diis'` | Remain in the selected first-order solver without a local finalizer. |
| `'bfgs'` | Collect curvature pairs, take inverse BFGS steps and optionally extrapolate them with BDIIS. |
| `'ah'` | Finish with the unscaled augmented Hessian. Skip BFGS. |
| `'nr'` | Solve the Newton equation directly in a Krylov space. Skip BFGS. |
| `'auto'` (default) | Try BFGS and allow AH on a plateau, after BFGS fails or after five accepted quasi-Newton steps. |

* `start='diis'` uses orbitals from one initial Fock diagonalization, from a
  supplied `dm0`, or from `mo_coeff` and `mo_occ` together. For a handover from
  an existing solver pass the two orbital arrays explicitly. The solver keeps
  integer occupations and the identities of frozen orbitals throughout.
* `start='ao'` uses full Fock diagonalization with an automatic level
  shift, then AO-commutator DIIS. It supports RHF, UHF, RKS and UKS.
  See [AO startup and recovery](M1_SMARTSCF_START.md) for the coefficient
  safeguard, Camp–King path, independent saddle tests and FeO roots.
* `start='mixed'` collects MO-DIIS vectors during AO-DIIS and keeps AO-DIIS
  available for recovery. `start='mo'` takes a physical diagonalization
  step and then uses MO-DIIS alone as the first-order solver. Both support
  RHF, UHF, RKS and UKS. See [Kollmar updates and ORCA 7.0.0 failure
  controls](M1_SMARTSCF_KDIIS.md).
* `start='lean'` lets PySCF or GPU4PySCF prepare the orbitals before
  switching to the mixed route. Use `method='bfgs'` for LeanSCFStart.
  `start='lean2ah', method='ah'` hands the orbitals directly to AH.
  Both support unconstrained RHF, RKS, UHF and UKS. The [handover
  guide](M1_SMARTSCF_LEAN.md) gives the recovery policy, ORCA 7.0.0
  comparison and orbital stability checks.
* `start='local'` starts the specified BFGS, AH or NR correction immediately
  from explicit orbitals. A failed proposal returns `local_rejected` at the
  saved point. This mode never calls DIIS or TRAH to replace a failed local
  solver. BDIIS remains available within BFGS.
* `frozen=[0, 1]` excludes these zero-based orbital indices on both sides of a
  rotation. `frozen=([0, 2], [0])` is spin specific for UHF/UKS.
  `window=(4, 8)` limits rotations to an inclusive zero-based interval.
  Constraints follow [TRAH](M1_TRAH_SCF.md). A constrained minimum can still
  have a large gradient in the full space.
* The local stationarity test is `gradient_norm <= conv_tol_grad`, in the
  convention below. With no explicit tolerance, use `mf.conv_tol_grad` or
  `min(1e-6, sqrt(conv_tol))`. `conv_tol` defaults to `mf.conv_tol` and is also
  passed to TRAH. A small energy change alone cannot declare convergence.
* By default `check=True` performs an internal stability check over allowed
  rotations. `stable=True` requires a resolved lowest Ritz value with physical
  curvature at least −10⁻⁵ Eh. A value below that threshold gives `unstable`.
  A poorly resolved value gives `stability_unresolved` and `converged=False`.
  With `check=False`, stationarity alone suffices and `stable` is unset.
  This check covers the current spin and occupation ansatz. It cannot certify
  the global minimum or stability to a larger orbital space such as RHF → UHF.
* All openings except `start='local'` may hand a confirmed saddle, stagnation or a failed descent
  search to the existing [TRAH solver](M1_TRAH_SCF.md) within the remaining
  accepted-step budget. Set `fallback=False` to disable this handover.
  `fallback='trah'` identifies the final TRAH continuation. After handover
  the solver can also restart ordinary SCF (`fallback='lean'`). The
  `events` array preserves both transitions when they occur in sequence.
* `history` records trial energies, acceptance, gradient norms and step
  lengths. `callback(record)` receives a copy on each trial. `events` records
  launches, model failures, retries and handovers. `macro` counts accepted
  steps, `rejected` counts discarded trials and `products` counts orbital
  Hessian products including the stability check. `fock_builds` counts
  orbital energy evaluations including rejections and restorations, excluding
  the initial guess diagonalization.

CPU tests cover RHF/UHF/ROHF and RKS/UKS/ROKS, with selected density-fitting
and relaxed PCM cases. The A100 checks below cover RHF/UHF/RKS/UKS. The rules
for real integer occupations, molecular symmetry disabled, and response-capable
mean fields are inherited from `trah`. This API does not implement periodic,
spinor or finite-temperature SCF. A frozen solvent field is unsupported.

## Public rules and implementation choices

The reference is the [ORCA 7.0 manual, section 2.8.2](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html),
printed pp. 56–62 (PDF pp. 76–82). Tables 2.21, 2.24–25 and 2.27–29 give
the presets, convergence modes and thresholds. Equations 2.19 and 2.21–22
describe the secants and local second-order models.

* ORCA's bare `SmartSCF` selects AO-DIIS. Its `BFGS` and `AH` presets use
  AO-DIIS before the finalizer. `NR` allows MO-DIIS as well. `AUTO` permits
  BFGS and automatic AH. The block threshold for AH/NR is 5×10⁻⁴,
  overridden by the explicit AH and NR presets to 3.33×10⁻⁴. ORCA also
  documents rollback and a single later attempt with tenfold tighter launch
  thresholds. A pure AH handover can return directly to the caller.
* The default `start='diis'` uses a projected orbital opening. A
  diagonal Fock-gap predictor and Pulay extrapolation act on the allowed
  rotation pairs. Each direction is capped at 0.1 per component and 0.4 in
  norm. Launch tests use the largest absolute free component of `g`. The code
  offers an [AO-DIIS route](M1_SMARTSCF_START.md) with explicit
  stabilization and recovery, plus two [MO-DIIS routes](M1_SMARTSCF_KDIIS.md)
  with separate first-order histories. No ORCA input parser or exact
  iteration-sequence match is implied.

### Orbital coordinates and secants

The orbital map, Fock gradient, response and curvature products are shared
with `trah`. For a real antisymmetric generator `K(x)` we apply the Cayley
transform `(I − K/2)⁻¹(I + K/2)` and correct roundoff in the overlap metric.
For fixed occupations the local expansion is

$$
E(x) = E(0) + 2g^T x + x^T H x + O(\|x\|^3).
$$

Thus `g` and `H` are half the physical first and second derivatives.
Hessian products include the induced mean field and off-stationary Fock
terms. We diagonalize within free equal-occupation blocks at the boundaries
of the local solve. Between these endpoints the orbital labels move with
the accepted rotations. Additive recentering of nearby proposed endpoints
is a local tangent-space approximation. It avoids mixing independently
canonicalized frames. Pulay history is discarded after a step longer than
0.2.

A secant consists of the accepted step `s` and `y = g_new − g_old`.
In the mixed opening both endpoints must lie within `collect=3.33e-3`.
BFGS takes control from iteration three at the earliest, with at least two
accepted pairs and a peak gradient at most `bfgs_start=1e-4`. We discard
pairs unless `sᵀy > 1e-8 ||s|| ||y||`. The stored inverse action is the
limited-memory BFGS recursion with `memory=15`, following
[J. Nocedal, Math. Comput. 35 (1980) 773–782, pp. 774–776](https://courses.grainger.illinois.edu/ece544na/fa2014/nocedal80.pdf).
The initial inverse is diagonal with an optional active block. No full
orbital-pair inverse is stored.

BDIIS extrapolates proposed quasi-Newton endpoints with their originating
gradients as residuals. It has a separate history, which is disabled by
`bdiis=False`. A rejected extrapolation is discarded before testing the
plain BFGS direction and up to `max_searches=3` halvings. We retain the
first-order safety history through two accepted BFGS steps, retire it on
the third and retire a failed BFGS model for the rest of the run. This
probation length and the precise Pulay safeguards are local choices.

### AH, NR and rejection

In an orthonormal subspace with projected gradient `b` and half-Hessian
`A` the two equations are

$$
\begin{pmatrix}0 & b^T \\ b & A\end{pmatrix}
\binom{1}{y} = \lambda \binom{1}{y},
\qquad A y_\mathrm{NR} = -b .
$$

For AH we use the lowest root, dividing its orbital block by its reference
weight. A weight below 10⁻¹⁰ in magnitude is rejected. NR rejects eigenvalues
at or below `1e-12 max(1, λmax)`. Both reject a projected physical curvature
below −10⁻⁵ Eh. The unscaled AH uses one fixed local Hessian per trial model.
[Q. Sun, arXiv:1610.08423v2, p. 2](https://arxiv.org/pdf/1610.08423) discusses
the general AH equations and co-iteration approach. This implementation
re-evaluates the physical energy and gradient on each proposed orbital point.

* An optional active block uses the `active=8` smallest absolute diagonal
  estimates over all free pairs. The preconditioner floors its eigenvalues
  at 0.01 and the remaining diagonal at 0.05 Eh. `active=0` gives diagonal
  preconditioning. ORCA describes a separate 20 occupied by 50 virtual
  window and RI startup. Our block uses available Hessian products and is
  capped by the micro-iteration budget.
* The Krylov expansion adds preconditioned residuals with repeated
  orthogonalization. The **full** residual `||g + Hx − λx||`, with `λ=0`
  for NR, must reach `max(0.1 grad_tol, ||g|| min(0.02, sqrt(||g||)))`
  within `max_micro=32` products. Step-size control happens after that solve.
  The stability search has a separate budget of `max(64, 2 max_micro)`.
* Each local trial must reduce the gradient and satisfy a physical Armijo
  energy test. A precision floor of `max(1e-11, 2e-13 |E|)` Eh accommodates
  roundoff only for very small predicted changes. `radius=0.005` caps the
  rotation norm. AH/NR can try up to `max_so_steps=3` lengths at the same
  reference. A failed local model never enters the secant history. The
  driver restores the accepted density and solvent state on return.
* After an AH/NR failure a mixed run takes a first-order step before
  reconsidering the model at one tenth of the threshold. A second failure
  disables it. A singular NR system is never silently replaced by a
  pseudoinverse solve.
* GPU4PySCF builds the Fock matrices and supplies response products. CuPy
  holds orbital coefficients, gradients, history vectors, rotations and
  Krylov bases. Small Gram matrices and projected eigenproblems, scalar
  decisions and occupation indices are handled on the host. The driver
  never calls `mf.to_cpu()`. The underlying mean-field backend may itself
  use host code.

## Numerical checks

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_smartscf.py tests/test_trah.py tests/test_smartscf_gpu.py
python -m benchmarks.smartscf
python -m benchmarks.smartscf --gpu --fastjk
python -m benchmarks.smartscf --rough
python -m benchmarks.smartscf_orca
```

PySCF 2.13.0, GPU4PySCF 1.8.1 and CuPy 14.0.1 on an NVIDIA A100-SXM4-80GB.
71 CPU checks with the existing TRAH suite and 8 GPU checks passed. The GPU
tests use density fitting and ordinary GPU4PySCF objects. The exact-integral
GPU benchmark above explicitly enables the Electrolites fast J/K patches for
that process. The CPU and GPU starts are generated separately.

* Independent exponential rotations of nonstationary RHF, UHF, RKS and UKS
  orbitals with a frozen core include fitted UHF and UKS/PCM. Central
  differences at 0.004 and 0.002 radians with Richardson extrapolation
  agree with `2 gᵀx` to 2×10⁻⁸ and `2 xᵀHx` to 3×10⁻⁷ Eh.
  AH and NR corrections meet a separately recomputed full residual of
  1.01×10⁻¹⁰ or less. A scalar Schur complement checks the AH root.
* Tests compare the inverse recursion with explicit BFGS matrices and a
  one-pair constrained minimum with independent scalar minimization. They
  exercise a zero reference weight, a singular NR system, negative curvature,
  a deliberately bad BFGS model, two failed finalizer launches, and three
  rejected PCM steps followed by density and solvent restoration.
* All 32 exact-integral solves on the two backends converged without TRAH.
  The table uses water and its cation at the geometry below with def2-SVP
  and PBE0 level-4 grids for KS. Each row reports maxima over all four
  routes per backend against a fresh ordinary PySCF SCF calculation. The
  maximum absolute density matrix error was 5.15×10⁻⁹. The largest final
  `||g||` was 9.56×10⁻⁹.

| Reference | Energy (Eh) | CPU max abs ΔE | GPU max abs ΔE | CPU / GPU accepted steps for NR |
|---|---:|---:|---:|---:|
| RHF | −75.957229516762 | 2.0e−13 | 3.6e−13 | 7 / 7 |
| UHF | −75.563382939264 | 1.5e−13 | 5.7e−13 | 8 / 8 |
| RKS | −76.274845358984 | 1.6e−13 | 5.5e−13 | 7 / 7 |
| UKS | −75.827664311720 | 3.7e−13 | 7.6e−13 | 7 / 7 |

Single-run wall times for NR in the same order were 0.050, 0.082, 1.623
and 2.647 seconds with one host thread and 0.764, 0.763, 1.158 and 1.524
seconds on the A100. These follow prior solves in the same process. The
first GPU BFGS runs for RHF and UHF took 67.391 and 13.561 seconds with
startup overhead. Small HF cases favored the CPU. Timings include the
final stability check and exclude the control SCF.

The original rough CPU tests use the default projected opening with
def2-SVP UHF and fixed spin. All four routes for
each case required a TRAH continuation. H₂ at 2.5 Å reached −0.999362218334
Eh, N₂ at 2.2 Å reached −108.664374301728 Eh and quintet FeO at 1.62 Å
reached −1336.994889042174 Eh. All twelve passed internal stability.
Separate CPU and GPU tests start H₂ at a spin-symmetric saddle and verify
escape. The rough cases demonstrate the handover, without establishing a
unique global solution or the ordering of different spin states.

## ORCA 7.0.0 comparison and reproducible RKS discrepancy

The [archive](../benchmarks/data/smartscf_orca7.json) contains the 28 input
decks, selected step traces, energies, diagnostic fields and two sets of
occupied MOs in PySCF AO order. A fresh second run reproduced the archive
byte for byte. The replay above uses the archive locally. With ORCA 7 and
`orca_2json` available, the following command builds and runs all the decks
in a new directory and replays the newly exported orbitals.

```sh
python -m benchmarks.smartscf_orca --run /path/to/orca \
  --directory "$SCRATCH/new-smartscf-check" --save "$SCRATCH/new-smartscf-check.json"
```

A minimal input for the discrepancy in ORCA **7.0.0** (build `a31a3a38`) is

```text
! PBE0 def2-SVP VeryTightSCF NoRI NoCOSX DefGrid3 NoAutoStart SmartSCF(NR)
%scf
 MaxIter 100
 TolE 1e-12
 TolG 1e-8
end
* xyz 0 1
O 0 0 0
H 0 .8 .6
H .1 -.75 .62
*
```

All four ORCA routes agree within 10⁻¹² Eh on RHF, UHF and UKS for this
water geometry (charge +1 and multiplicity 2 for UHF/UKS). Absolute DFT
energies differ across programs by about 10⁻⁵ Eh on their respective
grids even for agreeing solutions. The following comparisons **within
ORCA** and **within one independent quadrature** separate this grid offset
from a much larger discrepancy in neutral restricted PBE0.

| NR compared with AH | NR (Eh) | AH (Eh) | NR − AH (Eh) |
|---|---:|---:|---:|
| Reported ORCA final energy | −76.273643820042 | −76.274855834098 | +1.212014056e−3 |
| First ordinary ORCA SCF iteration reading respective GBWs | −76.274855736105 | −76.274855834098 | +9.79921708e−8 |
| Fixed exported orbitals in PySCF, level 4 | −76.274845261101 | −76.274845358984 | +9.78822357e−8 |

* ORCA's NR preset rejected **both** NR proposals. The run then printed
  convergence after 12 macroiterations with orbital gradient 1.3589×10⁻⁹
  and last DIIS error 1.3406×10⁻⁴. The default convergence criterion is
  the orbital gradient. Lines 3 and 4 give an energy increase of
  0.0012104191 Eh and a printed change of −1.55302×10⁻⁶ Eh. Their difference
  exceeds the 1.05×10⁻¹⁰ Eh rounding bound. Rollbacks can change the
  comparison point, so this diagnostic alone cannot establish a final
  energy discrepancy.
* BFGS, AUTO, AH and conventional SCF give −76.274855834098 Eh within
  10⁻¹² Eh. Repeating NR, requesting `SmartDirectResetFreq 1`, or disabling
  `SmartSubMatrixSO` reproduces the higher energy. Setting `SmartSOStart
  1e-12` prevents the local launch and recovers the lower energy. With
  `SmartMODIIS false` the initial shift also occurs, then a step marked
  `FDMP` at iteration 15 returns to the lower branch. Switching to DefGrid2
  leaves an NR–AH difference of +0.001212005285 Eh. Substituting B3LYP
  gives +0.002605030698 Eh.
* The restart uses `Moread NoSmartSCF NoTrah NoSOSCF` and a copy of each
  GBW as `seed.gbw`. Both conventional runs converge to the lower energy.
  Their first printed iterations and the independent fixed-orbital test
  are separate checks. `NoIter` with zero iterations skipped the SCF
  energy evaluation here and was excluded.

### Grid-independent decomposition

The saved five occupied columns have maximum `|Cₒᵀ S Cₒ − I|` below
3.18×10⁻¹¹. A complete QR factorization in the Cholesky overlap frame
removes text rounding and supplies a virtual complement. The check builds
`D = 2 Cₒ Cₒᵀ` once and uses analytical AO integrals. For PBE0 the exact
exchange fraction is 1/4. The spin-summed exchange coefficient in the
restricted Fock is consequently −1/8. Compare ORCA's one-electron term
to `Tr(Dh)` and its two-electron term less `E(XC)` to
`½ Tr[D (J(D) − K(D)/8)]`.

| ORCA decomposition minus direct evaluation (Eh) | AH orbitals | NR orbitals |
|---|---:|---:|
| One-electron term | −5.52e−10 | −5.51e−10 |
| Coulomb plus exact exchange | +7.71e−10 | **+1.56020336e−3** |

The second row compares a printed energy component with the direct value
for the **same** determinant. The +1.212014056e−3 Eh above compares total
energies of two runs. The orbital export reproduces both one-electron
terms, while the NR Coulomb plus exact exchange term cannot be reproduced
to comparable precision. No numerical XC grid enters this component test.

### Independent orbital slopes

On each unpruned PySCF grid the benchmark rotates the saved orbitals by
`exp(tK)` along the normalized negative gradient `−4 Cᵥᵀ F Cₒ`. Central
differences at ±10⁻⁴ and ±5×10⁻⁵ radians give the following Richardson
extrapolations. This uses the **physical** derivative `2g`.

| Radial × angular points per atom | AH slope (Eh) | NR slope (Eh) | NR energy decrease at +5×10⁻⁵ (Eh) |
|---|---:|---:|---:|
| 60 × 302 | −3.21e−6 | −1.4471125e−3 | 5.2832e−8 |
| 100 × 590 | −3.50e−6 | −1.4469903e−3 | 5.2825e−8 |

On both grids the NR determinant admits a small downhill rotation.
Together with the restart and exact-integral checks this isolates a
reproducible inconsistency in the reported result for this input after
rejected NR steps. The evidence does not identify the internal cause or
extend to every NR calculation. For this case use AH or reconverge the
saved orbitals with conventional SCF before comparing energies. The
Electrolites solvers use the energy and gradient of the same accepted
density throughout.
