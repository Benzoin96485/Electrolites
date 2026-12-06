# Automatic SCF recovery for molecular labeling

Adaptive SCF is off by default. Enable it once at worker startup for ordinary
integer-occupation GPU4PySCF molecular RKS and UKS, including their density-fitted
and C-PCM wrappers. For an existing worker that calls `electrolites.patch_all()`,
set `ELECTROLITES_ADAPTIVE_SCF=1` in the job environment. For a Python worker
the equivalent explicit selection is shown below.

```python
import electrolites

electrolites.patch('adaptive_scf')
# Build the normal production mean-field object, with its target and tolerances.
energy = mf.kernel()                     # also accepts dm0
report = mf.adaptive_scf_report
if mf.converged:
    gradient = mf.nuc_grad_method().kernel()
```

The caller supplies its usual charge, spin, functional, basis, grids, solvent,
requested tolerances and outer-iteration budget. Each invocation begins with
fresh controller history. A process can also enable the usual kernel
replacements with `patch_all()`. Applications that install their own occupation
rule (e.g. MOM or smearing), a custom convergence function, or request a
non-iterative evaluation use the native path and get a `bypassed` report.

## How the controller uses the iterations

| Observation | Automatic action |
| --- | --- |
| Ordinary SCF continues to improve | Keep the caller's initial guess and native solver. The first segment reserves part of the iteration budget for recovery. |
| Energy stalls under incremental direct J/K while the orbital gradient is small | Rebuild J/K from the full density on every step of a strict restart. DF calculations skip this direct-specific step. |
| Gradients stop falling near convergence, or the fresh check fails | Restart without the previous DIIS vectors. Normalize the Pulay error Gram matrix by a common factor so that shrinking errors retain their relative weights in the rank test. |
| Progress stalls while the occupied frontier changes, or the best orbital gradient stays large | For UKS, rotate one occupied and one virtual orbital in the same spin channel and restart with temporary damping and a level shift. Both spin-channel electron counts are preserved. |
| First-order recovery stalls | Use the GPU co-iterative augmented Hessian solver (CIAH). Its trial-vector rank cutoff scales with the requested orbital gradient. The remaining first-order steps can refine the determinant at the full target. |
| The final internal Hessian has a resolved negative mode | Rotate along it and reconverge, with a maximum of two such restarts within the shared budget. |

The stall detector compares the minima of two successive eight-step windows.
It also measures how much of the preceding two frontier occupied orbitals per
spin remains in the current occupied space. The same thresholds select stages
for every element and multiplicity. A rank-rescaled restart can use up to 32
steps while its residual keeps improving. At a small residual the controller
preserves the current occupied space when switching methods.
`mf.max_cycle` counts all ordinary iterations
and CIAH macroiterations. CIAH inner response products, stability Davidson
products and fresh checks add wall time. The caller's numerical settings and
callback are restored when the calculation returns.

The Pulay objective minimizes a quadratic form subject to the coefficient sum
being one. Multiplying its Gram matrix by a positive scalar preserves the exact
coefficients. This matters in GPU4PySCF 1.8.1 because its DIIS implementation
uses an absolute eigenvalue cutoff of `1e-14` while the Gram matrix is
quadratic in the orbital residual. The rescaling applies during recovery.
The second-order method uses GPU4PySCF's existing orbital optimizer.
[Pulay, 1982](https://doi.org/10.1002/jcc.540030413) and
[Sun, 2016](https://arxiv.org/abs/1610.08423).

## Conditions for accepting a label

* Rebuild the target Fock and energy from the returned density, including
  solvent and VV10 when requested. Both the reported-to-fresh energy error and
  the last energy change must satisfy `conv_tol`. The fresh orbital-gradient
  norm must satisfy `conv_tol_grad` (or its native default).
* Check integer occupations and `Tr(DS)` to within `1e-6` electrons, separately
  for alpha and beta in UKS.
* Resolve the lowest internal orbital-Hessian Ritz value under the supplied
  RKS/UKS constraints. This check includes the VV10 kernel when the functional
  uses NLC and the equilibrium solvent response for unfrozen PCM. The policy
  refines a Ritz value whose residual overlaps the PySCF stability boundary
  of `-1e-5`. It records the eigenvalue, residual and convergence flag.
  CIAH can use a cheaper Hessian model in its intermediate steps.

The report records each stage and its stop reason. `accepted` sets
`mf.converged=True`. Exhausted budgets, unresolved stability and failed
stationarity checks with no remaining recovery leave `mf.converged=False`.
The returned energy in that case is diagnostic. Stability is local to the
chosen determinant and spin constraints. The input multiplicity remains the
state specification across the batch. Selecting among spin multiplicities or
comparing competing stable determinants requires a separate state-selection
protocol. [Seeger and Pople, 1977](https://doi.org/10.1063/1.434318).

## Validation

`python tests/test_adaptive_scf.py` exercises a closed-shell control, a warm
restart, the cycle budget, the direct versus density-fitted plateau trigger,
Pulay weights for tiny errors and an internally
unstable stretched H₂ UKS singlet. On H₂O⁺ it checks the solvent-inclusive
orbital derivative by central energy differences and an element of the full
ωB97M-V + PCM orbital Hessian by central differences of that derivative.
`python tests/test_stability.py` compares the existing stability operations
with CPU PySCF.

### Matched OMol labeling pilot

The ordinary and adaptive arms used Electrolites `5298f0a` and `9457a2b`,
GPU4PySCF 1.8.1, PySCF 2.13.0 and one A100-SXM4-80GB per calculation.
Each pair read the same hashed input through the labeling worker, with
ωB97M-V/def2-TZVPD, its original auxiliary basis and ECP, density fitting,
level-3 XC and VV10 grids, and the production energy and orbital-gradient
tolerances of `1e-12` and `1e-8` in atomic units. The dataset supplied C-PCM
at ε = 4 for the eight challenging metal structures and vacuum for the two
controls. The outer-iteration cap was 200 except for the Tl control's original
cap of 600. The adaptive arm used the same batch setting for every sample.
V and Cr were added after the controller was frozen.

| System | AO | Baseline cycles | Adaptive cycles | Fresh orbital gradient | Baseline / adaptive seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Closed-shell control | 370 | 25 | 25 | 6.56e-09 | 13.2 / 23.9 |
| Tl doublet control | 314 | 66 | 66 | 7.48e-09 | 21.9 / 30.4 |
| Fe quintet | 444 | 200 (failed) | 111 | 9.79e-09 | 88.0 / 189.3 |
| Fe sextet | 637 | 200 (failed) | 85 | 3.81e-09 | 177.6 / 138.1 |
| Co quintet | 703 | 200 (failed) | 200 (failed) | — | 176.5 / 210.6 |
| Ni triplet | 115 | 200 (failed) | 98 | 6.96e-09 | 27.4 / 21.0 |
| Ti₂Br⁺ septet | 153 | 200 (failed) | 200 (failed) | — | 26.6 / 67.1 |
| Cu triplet | 199 | 200 (failed) | 77 | 7.89e-09 | 30.1 / 19.1 |
| V triplet | 233 | 200 (failed) | 200 (failed) | — | 36.9 / 126.4 |
| Cr quintet | 292 | 200 (failed) | 64 | 8.96e-09 | 57.6 / 47.6 |

The baseline passed 2/10 and the adaptive policy passed 7/10. Each
accepted result also passed the labeling worker's independent fresh-gradient
check and produced a finite Cartesian gradient. Across the two controls,
the largest absolute energy difference was 3.41e-13 Eh and the largest
Cartesian gradient component difference was 1.23e-08 Eh/Bohr. Wall times cover
the synchronized labeling call, including analytic gradients on successful
runs. They are single observations. The targeted historical failures and
controls measure recovery on this particular selection.

The Ti and V cases reached the strict stationarity gate but had lowest internal
curvatures of -0.07556 and -0.0001048, respectively. Both used up their budgets
after automatic rotations. Co's best final-stage orbital gradient was
1.60e-8. All three runs returned a failed label and omitted the nuclear gradient.

The largest Cartesian gradient component of the recovered Ni label was atom
1 (x), -0.040636834 Eh/Bohr. Two-sided nuclear displacements of
0.002 and 0.001 Bohr gave absolute errors of
7.90e-08 and 1.69e-08 Eh/Bohr. Each of the four displaced
solutions passed the same SCF and stability gates, starting from the central
density. The smallest occupied-space singular value across the two spin
channels and four cross-geometry AO overlaps was 0.999488.

For the remaining metal cases the next comparisons are an automatic two-sided
energy search along a negative mode (Ti, V) and a high-accuracy local orbital
solve when the gradient stalls near tolerance (Co). Two literature alternatives
for early persistent occupation changes are energy DIIS and a second, atom-based
initial guess. These are candidates for a subsequent controlled experiment.
[Kudin, Scuseria and Cancès, 2002](https://doi.org/10.1063/1.1470195) and
[Lehtola, 2019](https://doi.org/10.1021/acs.jctc.8b01089).

### Further plateau validation

On eight additional geometries selected from stalled gradients, the native
worker accepted 0/8 and the frozen adaptive worker accepted 4/8. Matched
checkpoint continuations tested a full-response local orbital solve, and
two nuclear displacement sizes checked the recovered Fe quintet gradient.
[Stall classification, per-geometry outcomes and follow-up experiments](SCF_STALL_VALIDATION.md).

### Independent regression on successful labels

On 24 additional geometries with historical production labels, main and the
research branch with the policy disabled or enabled each accepted 24/24.
The largest main-to-adaptive force-component difference was 3.84e-8 Eh/Bohr.
Targeted cold repeats on a solvated Cu singlet also tested how the native
solver behaves at the production orbital-gradient threshold.
[Three-way regression, electronic-state comparisons and GPU timings](SCF_POSITIVE_REGRESSION.md).
