# SCF stagnation on a second OMol labeling panel

On eight new geometries selected from historical orbital-gradient plateaus,
the native worker accepted 0/8 and the frozen adaptive worker accepted 4/8.
Both used 200 outer iterations per input. Three recoveries were in the
near-threshold group and one was in the higher-residual group. These are
paired results on deliberately selected failures. A campaign-wide recovery
rate requires a representative sample.

## Historical traces and selection

The OMol foundation inventory contained 6,045 jobs and 1,788 recorded
failures. Of these failures, 1,636 had a complete 200-cycle SCF trace at
the target settings after excluding 107 other failures and 45 jobs on
geometries from the first pilot. An inventory job specifies a geometry
and dielectric, so a geometry can occur more than once.

For cycles 169–200, let `g` be the median orbital-gradient norm and `d` the
median norm of the density step. A plateau required `d < 1e-4` and the ratio
of median gradients in cycles 185–200 and 169–184 to lie in [0.8, 1.25].
There were 373 near-threshold plateaus (`1e-8 < g <= 1e-7`, 145 geometries)
and 238 higher plateaus (`1e-7 < g <= 1e-5`, 111 geometries), covering
202 distinct geometries in total. The other 1,025 traces fell outside these
definitions. In zero traces did at least 24 of 32 printed gradients pass
`1e-8` while at least 24 absolute energy changes reached or exceeded `1e-12`.
That last observation is specific to rounded logs and density-fitted jobs.

The rerun sample came from jobs with at most 800 AOs. That subset contained
264 near and 165 higher plateaus. Four geometries were chosen from each
class before rerunning, spanning charge, multiplicity, AO size and solvent.
Atomic numbers and coordinates distinguished all eight from each other and
from the first pilot. The three controls below were declared separately.

## Matched cold starts

Both arms used Electrolites `a96a53a`, GPU4PySCF 1.8.1 and PySCF 2.13.0.
The production labeling entry point read the same SHA-256-verified input
in each pair, starting with the input's ordinary guess. The only solver
switch between arms was `ELECTROLITES_ADAPTIVE_SCF`. Each calculation
had one A100-SXM4-80GB. Inputs specified ωB97M-V/def2-TZVPD, density
fitting, level-3 XC and VV10 grids, their original ECP, auxiliary basis
and solvent. The energy gate was `1e-12` Eh and the fresh orbital-gradient
gate was `1e-8` a.u. Within the prescribed spin sector, adaptive acceptance
also required integer electron occupations and a resolved stable internal
Hessian including VV10 and the equilibrium response of any unfrozen PCM.
Every accepted worker call returned a finite Cartesian gradient.

The last two columns give orbital-gradient norms from a full Fock rebuild
on the returned density, including for failed calls. All eight native runs
exhausted 200 cycles. The IDs are prefixes of the archive inventory IDs.

| Plateau | System | ID | Charge, multiplicity | AO | Dielectric | Adaptive cycles and result | Native norm | Adaptive norm |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| Near | H/N radical | 51df1d11c629 | 0, 2 | 73 | 80 | 42, accepted | 1.40e-8 | 9.16e-9 |
| Near | Organic dication | 9b4e3eb67761 | +2, 1 | 209 | 200 | 200, failed | 5.89e-7 | 9.00e-7 |
| Near | Cu complex | 1aaec939d103 | +3, 3 | 388 | vacuum | 96, accepted | 1.35e-8 | 8.53e-9 |
| Near | Co/Se/Sb complex | 1b92afdfb983 | −2, 2 | 580 | 200 | 90, accepted | 8.42e-8 | 2.34e-9 |
| Higher | C₂⁻ | 005e86780aa8 | −1, 2 | 74 | 200 | 200, failed | 1.33e-6 | 8.35e-3 |
| Higher | Fe mixed halide | 4bc7e0048a53 | −1, 5 | 174 | 1.5 | 66, accepted | 1.15e-6 | 5.82e-9 |
| Higher | Co complex | 523b35522a31 | +2, 5 | 248 | vacuum | 200, failed | 2.79e-6 | 2.11e-6 |
| Higher | Y complex | 8411e88752cd | +3, 2 | 263 | 200 | 200, failed | 1.02e-5 | 1.71e-6 |

Across these eight calls the native and adaptive workers took 393 and 540
GPU-seconds, respectively. The totals include analytic gradients on
successful jobs. Per-job timings are single observations.

* The ordinary Zn doublet control passed in both arms (46 and 48 cycles).
  Its energies agreed to stored precision, and its largest gradient
  component difference was `5.03e-9` Eh/Bohr.
* The Yb triplet had a historical median density step of 0.657 and a
  median gradient of 50.05. It exhausted 200 native cycles. The adaptive
  run accepted it in 90 cycles with a fresh gradient of `8.38e-9`.
* The 703-AO Co quintet from the first pilot exhausted 200 cycles in
  both reruns. The native and adaptive gradients were `1.00e-7` and
  `1.86e-8`. Two fresh Fock builds at the same final adaptive density
  differed by `7.66e-12` in orbital-gradient vector norm. One floating-point
  spacing of its total energy was `1.82e-12` Eh, also observed in the
  successful Co/Se/Sb case. These measurements distinguish repeated-build
  variation from the change across iterations.

The organic dication reached two stationary RKS determinants with internal
curvatures of −0.1730 and −0.003643. The gas-phase Co quintet reached a
stationary UKS determinant with curvature −0.0001159. The controller
followed unstable modes and exhausted the budget. C₂⁻ showed a different
failure. Its occupied frontier retention was 0.999999999998 when the first
stage stopped at a best gradient of `1.44e-6`. After the default 20-degree
frontier rotation the best gradient in that stage was 0.0144. Its terminal
residual was over three orders of magnitude larger than in the native run.
The Y complex also exhausted its budget, without reaching a stability check.

## Does a local orbital solve rescue the same determinant?

Two continuations read the identical saved orbitals, occupations and orbital
energies for each geometry. Four snapshots came from the first restart or
polishing iteration with `1e-8 < |g| <= 1e-6`. C₂⁻ and Y used the first
ordinary DIIS, restart or polishing step at or after cycle 12 with
`1e-8 < |g| <= 1e-5` on a replay. The Y checkpoint left only 35 cycles.

One arm restarted directly from that density. The other performed up to
three inexact Newton steps on the occupied–virtual orbital gradient, using
the full VV10 and solvent Hessian response. Right-preconditioned GMRES used
a diagonal magnitude floor of 0.02 Eh, a normalized right-hand side, a
relative linear residual target of 0.05, and up to two blocks of 16 vectors.
The maximum rotation amplitude was 0.01 radians per matrix element. For
step lengths 1, 1/2 and 1/4, the first finite trial lowering the rebuilt
gradient norm by more than 10% was retained. Both arms then canonicalized
within occupied and virtual spaces and returned to the frozen worker.
All attempted rotations and subsequent macroiterations shared the remaining
200-cycle budget. Hessian products add time. A centered directional check
at ±2e-5 radians tested the first Hessian product in each case. Its relative
errors spanned 2.36e-8 to 2.67e-4. The relative linear residual is the
standard inexact Newton diagnostic. [Dembo, Eisenstat and Steihaug, 1982](https://doi.org/10.1137/0719025).

| System | Checkpoint cycle | Starting norm | Norm after local solve | Warm restart | Local solve then restart |
| --- | ---: | ---: | ---: | --- | --- |
| C₂⁻ | 12 | 1.56e-6 | 1.56e-6 | Failed, 200 | Accepted, 183 |
| Organic dication | 46 | 1.52e-7 | 7.14e-9 | Failed, 200 | Failed, 200 |
| Gas-phase Co quintet | 56 | 2.15e-7 | 5.54e-8 | Failed, 200 | Failed, 200 |
| Y doublet | 165 | 9.84e-6 | 9.84e-6 | Failed, 200 | Failed, 200 |
| Earlier Co quintet | 98 | 3.78e-7 | 3.80e-8 | Failed, 200 | Failed, 200 |
| Fe quintet control | 63 | 5.88e-8 | 1.91e-9 | Accepted, 66 | Accepted, 66 |

For the Fe control a single local step reached the gradient gate. The
plain warm restart reached the same label in the same total cycles. The
organic dication also crossed the gradient gate in one local step, then
reproduced both negative curvatures. Each Co calculation used 105
matrix-free Hessian products in the linear solves. On the earlier Co
quintet the three achieved relative residuals were 0.168, 0.739 and
0.807. The local route cost 282 seconds, including the directional check,
versus 114 seconds for the warm continuation, and still exhausted its budget.

C₂⁻ warrants a separate interpretation. All three trial rotations were
rejected. The continuation later passed through a saddle (curvature
−0.02579) and reached a stable UKS determinant (curvature +0.02333). Its
`<S²>` was 2.624 for a specified doublet (pure-spin value 0.75).
A third restart from the same checkpoint reserved the same three iterations
without applying a rotation and failed at the budget limit. These outcomes
show sensitivity of the subsequent trajectory. They provide no demonstrated
recovery attributable to a retained Newton step. A spin-pure label for C₂⁻
requires additional state qualification.

## Cold-start test of preserving the occupied frontier

The C₂⁻ trace motivated an exploratory rule. If the initial DIIS stage
reported a gradient plateau with frontier retention of at least 0.99 and
a best gradient within 1,000 times the requested tolerance, the experimental
worker tried a rescaled DIIS restart and deferred the 20-degree frontier
rotation. Protection lasted until an internal-instability rotation. The rule
read only solver diagnostics. It was tested on two independent cold-start
pairs for C₂⁻ and two further open-shell geometries chosen from the higher
plateau class. For the latter we chose the smallest AO count in each of two
groups, breaking ties by inventory ID. One group contained only H, C, N, O,
F, P, S or Cl. The other contained a 3d metal. The two additional geometries
were absent from the first pilot and the primary eight-geometry panel.

| System | Cold starts per arm | Frozen result | Experimental result |
| --- | ---: | --- | --- |
| C₂⁻ | 2 | Failed at 200, norms 8.89e-3 and 8.00e-3 | Failed at 200, norms 9.90e-7 and 6.62e-7 |
| H/O/F doublet, 308 AO, vacuum, 53895c83d8dc | 1 | Accepted at 49, norm 5.30e-9 | Accepted at 49, norm 5.30e-9 |
| V quintet, 302 AO, ε = 16, a8af84a60121 | 1 | Accepted at 176, norm 9.68e-9 | Accepted at 176, norm 9.68e-9 |

For C₂⁻, preserving the frontier reproducibly kept the final residual about
four orders of magnitude smaller. Both protected runs still missed the
target. The rule did not trigger on the other two geometries. Independent
native cold starts on those inputs both exhausted 200 cycles, with norms
of 1.54e-8 (H/O/F) and 1.02e-7 (V). The two additional recoveries therefore
extend the evidence for the frozen policy. The frontier rule contributed
no additional accepted cold-start label in this comparison.

## Independent check of a recovered nuclear gradient

For the Fe quintet, the largest absolute Cartesian component was the z
derivative on Cl, atom 4 (one-based), −0.1746334205 Eh/Bohr. Central energy
differences at ±0.002 and ±0.001 Bohr gave absolute errors of
`4.22e-7` and `1.02e-7` Eh/Bohr. All four displaced calculations passed
the same stationarity and stability gates. The minimum cross-geometry
occupied-space singular value was 0.999813 across both spins and all four
displacements.

## Implications for automatic recovery

All four primary recoveries ended in a rescaled DIIS restart. The
internal-stability gate exposed saddles in two other primary cases.
The tested local linear solver and frontier rule produced no reproducible
additional qualified label. For small residuals with
a retained occupied space, a targeted next experiment is to keep the
pre-rotation density as a second starting point and compare the fully
qualified determinants. For resolved negative curvature, test both signs
of the unstable mode at the fixed input spin and compare energies after
reconvergence. Record spin contamination when multiple UKS roots compete.
These follow-ups can use the same budget and thresholds across the batch.

Input hashes, per-arm measurements, stability eigenvalues, checkpoint
hashes and nuclear finite differences are preserved in the
[machine-readable study data](../benchmarks/data/scf_stall_validation_20261205.json).
