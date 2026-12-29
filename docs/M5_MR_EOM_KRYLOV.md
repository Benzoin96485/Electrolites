# Matrix-free Newton steps in MR-EOM

[H09](M5_MR_EOM.md) can solve the T, SXD and U amplitude equations
by contracting their analytic derivative with trial directions. This
avoids the dense Jacobian in [Newton's method](M5_MR_EOM_NEWTON.md).
DIIS remains the default. The final [direct CI](M5_MR_EOM_DIRECT.md)
can run on a different backend from the amplitude solver.

```python
from electrolites import mr_eom

# mc is a converged restricted CASCI or CASSCF.
out = mr_eom.kernel(
    mc, {0: 3, 1: 1}, level="U", frozen=1, algebra="spatial",
    solver="newton-krylov", krylov_space=48, tol=1e-9,
    ci_solver="direct", ci_tol=1e-9,
)
for s in out.steps:
    print(s.name, s.solver, s.iterations, s.residual, s.unprojected_residual)
    print(s.linear_iterations, s.linear_residuals, s.step_lengths)
```

Set `solver` per stage, e.g.
`{"T":"newton-krylov-graph","SXD":"newton-krylov","U":"newton-line"}`.
Unspecified iterative stages use DIIS. Noniterative CCPT stages have
no linear solves. A stage that cannot reach the requested residual
raises an error. No spectrum is returned after a failed inner solve.

## Linear and nonlinear tolerances

The T coordinates comprise the singles and one per simultaneous
exchange pair of doubles. SXD and U have their own independent double
coordinates. The same scaling, singles cumulant and inverse density
enter as for dense Newton. For each retained spatial product, replace
one occurrence of the generator by a trial vector and sum over possible
replacements. The tangent includes the optional ORCA SXD subtraction.
Contractions independent of the trial vector are reused along the
binary contraction path. A size budget bounds these cached factors.
Repeated indices or excess storage fall back to individual contractions.

Write $P$ for the projector onto the retained pair modes. The tangent
on the complementary modes is the identity, as in the dense system.
The right preconditioner is $P D^{-1} P + I-P$ in the same scaled
coordinates. Here $D$ uses the particle and hole energy sums with
the orbital rotations already used to initialize the step. The
correction on the fixed modes is removed before evaluating the slope.
For a packed residual $r$, the requested relative linear tolerance is

$$
\eta = \min(\eta_{\max},\max(10^{-5}, \sqrt{\|r\|_\infty},
                         0.8\,\mathrm{tol}/\|r\|_2)).
$$

`krylov_rtol` sets $\eta_{\max}$ in $(0,0.1]$ (default 0.1).
For example, `krylov_rtol={"SXD": 1e-6}` limits just the SXD solve.
A tight cap can change which nonlinear solution is reached.

GMRES can use up to four cycles of `krylov_space` directions, limited
by the number of unknowns. The reported linear residuals are recomputed
as $\|r+Jd\|_2/\|r\|_2$ before accepting the direction $d$. The
implementation allows 1% slack on this check after the inner solver
has reported convergence. With $s=Jd$ and $q=r(x+d)-r(x)-s$, minimize
$\|r(x)+t(s+tq)\|_2^2$ for $t\geq0$. The cubic for stationary points
uses the computed slope, including the error in the linear solve.
A zero length is a stall. A full nonlinear evaluation checks the final
amplitudes against `tol`. When modes are held, inspect
`unprojected_residual` separately.

## Device paths

* `newton-krylov` uses SciPy GMRES and NumPy contractions.
* `newton-krylov-cuda` uses double-precision CuPy products and Arnoldi
  vectors. It moves small Hessenberg columns to the host for Givens
  rotations and the triangular solve.
* `newton-krylov-graph` uses CUDA PyTorch. For T and SXD it captures
  the fixed right-preconditioned product for each solve after warmup.
  It rebuilds the graph at the next set of amplitudes. U uses eager
  device contractions. Both device solvers reorthogonalize twice,
  sum the two pair orientations without duplicate scatter assignments
  and check the final slope outside the graph.

The nonlinear residual, line search and reference construction remain
on the CPU. `ci_solver="direct-cuda"` requires CuPy separately. All
three Krylov solvers reserve for spatial index maps, partial contractions,
$O(mk)$ direction storage and $O(k^2)$ Hessenberg arrays for $m$
unknowns and $k$ directions. `mc.max_memory` is an estimate in decimal
MB. CUDA library workspaces, the graph pool and host copies can also
consume memory. A larger restart can avoid stagnation at a considerable
memory and orthogonalization cost.

## Checks

Single-generator substitutions, all three stages, the two SXD rules,
the fixed-coordinate constraint, cache fallback, restarted Arnoldi,
the quartic minimum and stalled solves have focused tests.
[Device tests](../tests/test_mr_eom_krylov_gpu.py) compare converged
spectra and amplitudes to host results. For def2-SVP water with the
[CIS-selected](M5_MR_EOM_CIS.md) CAS(6,6), frozen O 1s and three
singlets plus one triplet, independent DIIS and Newton–Krylov
energies agreed within $2.94\times10^{-11}$ Eh. CuPy and host
Krylov results differed by at most $8.53\times10^{-14}$ Eh.
The largest absolute error relative to the [FCI archive](M5_MR_EOM_NEWTON.md)
was 1.162 mEh with unprojected T and 2.045 mEh with `singular_pt=.01`.
Both use the default U threshold.

### Formaldehyde with 72 correlated orbitals

Use the def2-TZVP input of the [spatial benchmark](M5_MR_EOM_SPATIAL.md)
with two frozen orbitals and no virtual truncation. Construct the
CIS virtual natural orbitals and solve an equally weighted CASCI.
The final problem always requests six singlets and six triplets.
All results below use the KM equations, outgoing U and `tol=ci_tol=1e-9`
unless indicated. The independent dimensions in CAS(6,6) are 161,595
for T, 17,010 for SXD and 171 for U. Just one double-precision dense
T matrix would require 209 GB. The final CI dimensions are 14,035
and 19,593. These controls change the reference used in the ORCA
manual example. They measure solver and reference sensitivity.

#### A converged solution can depend on the linear solve

With three CIS and three state-average roots per spin in CAS(6,6),
DIIS left a T residual of 0.0167 after 180 iterations. Holding
T modes with `singular_pt=.01` moved the DIIS failure to SXD
(0.00668). Without that projection, a 320-vector Krylov restart
also failed in T after 1,280 directions at a relative residual
of 0.0356 for a target of 0.0106.

With `singular_pt=.01`, `u_threshold=.05` and 640 directions, the
host Krylov solve gave the following maximum residuals.

| Stage | Evaluations | Held modes | Solved coordinates | Including held modes |
| --- | ---: | ---: | ---: | ---: |
| T | 6 | 18 | 9.67e-10 | 0.05266 |
| SXD | 7 | 0 | 1.96e-10 | 1.96e-10 |
| U | 5 | 10 | 8.79e-11 | 0.11819 |

The minimum final reference weight was only 0.01204. The CuPy and
CUDA graph runs reproduced the host energies within $7.54\times10^{-13}$
and $4.98\times10^{-13}$ Eh respectively. The host run used four
threads and took 386 s. The graph run on an A100 used six host threads
and took 72 s. Times exclude preparation of the CAS reference.

Keeping the projection and changing SXD and U to dense Newton with
line search gave a first SXD length of 0.843365 versus 0.967458.
SXD converged to $1.80\times10^{-11}$, and the minimum final reference
weight was 0.01176 (fifth triplet). The largest weight change was
0.66991 for the sixth singlet in energy order, from 0.72166 to
0.05175. The largest absolute energy difference was 0.00871032 Eh
for the first singlet. Capping the relative SXD linear tolerance
at $10^{-6}$ recovered this dense solution on the A100 within
$1.79\times10^{-11}$ Eh. The dense hybrid took 2,543 s with seven
host threads and the tighter graph run took 82 s. Reproduce with

```bash
python -m benchmarks.mr_eom_krylov formaldehyde --solver newton-krylov \
    --space 640 --memory 28000 --singular-pt .01
python -m benchmarks.mr_eom_krylov formaldehyde --solver hybrid \
    --space 128 --memory 35500 --singular-pt .01 --save "$SCRATCH/hybrid.npz"
python -m benchmarks.mr_eom_krylov formaldehyde --solver newton-krylov-graph \
    --ci-solver direct-cuda --space 1536 --memory 28000 --singular-pt .01 \
    --sxd-rtol 1e-6 --compare "$SCRATCH/hybrid.npz"
```

The [formaldehyde archive](../benchmarks/data/mr_eom_krylov.json)
contains ten converged runs. Its [regression checks](../tests/test_mr_eom_krylov_archive.py)
separate projected residuals from the full equations and compare solver
and reference changes. Each run has six singlets followed by six
triplets in energy order within each spin. The following checks
compare ordered lists. They do not establish a one-to-one physical
state assignment across solutions.

```python
import json
from pathlib import Path
import numpy as np

runs = json.loads(Path("benchmarks/data/mr_eom_krylov.json").read_text())["runs"]
for name in ("projected_cpu", "tight_sxd"):
    for key in ("energy", "weight"):
        delta = np.abs(np.subtract(runs[name][key], runs["hybrid"][key]))
        print(name, key, delta.argmax() + 1, delta.max())
```

The small projected residuals alone cannot select the physically
appropriate solution. Check the raw residuals, state character,
dependence on the reference and stability to changes in solver settings.

#### Reference sensitivity without held modes

Set `singular_pt=0` and `u_threshold=1e-10`. The first column gives
the number of active orbitals, the second and third the numbers
of CIS and state-average roots **per spin**. Tight comparisons
use `--tol 1e-10` and retain `ci_tol=1e-9`.

| Active | CIS | SA | Minimum final reference weight | Max ordered energy difference (Eh) |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 3 | 3 | 0.07181 | 8.92e-11, graph vs tight graph |
| 6 | 6 | 6 | 0.42710 | 1.27e-11, host vs tight graph |
| 7 | 6 | 6 | 0.89952 | 1.47e-10, host vs tight graph |

For the first row, the T, SXD and U residuals reached $9.46\times10^{-11}$,
$6.78\times10^{-10}$ and $4.83\times10^{-10}$ in 8, 7 and 5 evaluations.
Returning to the default U threshold held ten modes, left a raw
residual of 0.11829 and changed an energy by 0.012053 Eh.

For six CIS and six average roots per spin, adding the seventh orbital
raised the sixth triplet CIS projection from 0.00379 to 0.95907.
All twelve CIS projections then exceeded 0.9227. The final singlet
and triplet dimensions grew to 33,222 and 48,384 and the maximum
change in ordered energies was 0.04028 Eh. Neither agreement of
solvers nor larger projections establish absolute spectral accuracy.

```bash
python -m benchmarks.mr_eom_krylov formaldehyde --solver newton-krylov \
    --space 96 --memory 28000 --ncas 7 --cis 6 --sa 6 \
    --u-threshold 1e-10 --save "$SCRATCH/cas766.npz"
python -m benchmarks.mr_eom_krylov formaldehyde --solver newton-krylov-graph \
    --ci-solver direct-cuda --space 64 --memory 28000 --ncas 7 --cis 6 --sa 6 \
    --u-threshold 1e-10 --tol 1e-10 --compare "$SCRATCH/cas766.npz"
```

Use `--ncas 6` and host `--space 256` for the middle row. For the
first row use the graph solver with `--space 4096 --ncas 6 --cis 3 --sa 3`
at both tolerances. Varying CIS and SA independently also produced
failures. With three CIS and six average roots per spin or the reverse,
T stalled for six orbitals (0.00171 and 0.00446 respectively).
SXD stalled for seven orbitals (0.0094 and 0.033).
The seven-orbital calculation with three roots in both selections
previously hit a wall-time limit. A bounded rerun with the graph
solver, `--space 4096 --ncas 7 --cis 3 --sa 3 --u-threshold 1e-10` and
`--cycles 12`, failed in T at 0.00928. Individual relative linear
residuals met their targets, but the nonlinear maximum first fell
from 0.556 to 0.00802 and then increased. The rerun establishes
nonconvergence within that budget only. No failed calculation
contributes a spectrum.
