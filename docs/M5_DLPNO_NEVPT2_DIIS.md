# F07. Local DIIS and the interpretation of ORCA iteration limits

The [local FIC solver](M5_DLPNO_NEVPT2.md) supports optional residual
DIIS. The default remains preconditioned conjugate gradients (CG), also
with named PNO presets. Neither the PNO spaces nor the final Dyall
operator depend on the solver settings.

**Check the convergence of every local equation.** On three controls
ORCA 7.0.0 terminated normally and printed a total energy correction
even though one or more local solves had exhausted the iteration limit
above the requested tolerances. The largest difference from a converged
rerun was 1.748 mEh. These controls are excluded from the reference
energies.

## Example

The reference below is rebuilt from the
[quintet metal archive](M5_DLPNO_NEVPT2_METALS.md). Any supported
converged real restricted CASCI or CASSCF root can be used.

```python
from benchmarks import dlpno_nevpt2_metals as metal
from electrolites.dlpno_nevpt2 import DIISConvergenceError, DIISOptions, dlpno_nevpt2

case = metal.origins.load(metal.DATA)["FeO"]
mc = metal.archive.reference(case)
opts = metal.options(case, "Default")
solver = DIISOptions(energy_tol=1e-11)
result = dlpno_nevpt2(mc, **opts, diis=solver, conv_tol=1e-10, max_cycle=100)
report = result.diis_reports["H", 0]
assert report.converged
print(result.e_corr, report.trace[-1], report.history_bytes)
try:
    dlpno_nevpt2(mc, **opts, diis=DIISOptions(max_diis=1, energy_tol=1e-11),
                 conv_tol=1e-10, max_cycle=30)
except DIISConvergenceError as exc:
    print(exc.report.label, exc.report.trace[-1])
else:
    raise AssertionError("expected the FeO iteration limit")
```

`DIISConvergenceError` carries the failing equation's complete trace.
The caller receives no partial energy result. For FeO the first failing
class here is D. CG, seven-vector DIIS and one-vector updates requiring
a larger limit all agree at convergence.

## Numerical method

We use [Pulay extrapolation](https://doi.org/10.1016/0009-2614(80)80396-4)
on the projected, unshifted equation $A x=-v$. At iteration $i$ the
true residual is $r_i=-v-Ax_i$. The starting vector is the projection
of the diagonal PAO amplitudes, e.g. for a two-particle block

```math
x_0=U^T[-v_\mathrm{PAO}/\mathrm{diag}(A_\mathrm{PAO})]U.
```

Here the division is elementwise. A block without further truncation
starts at its own diagonal solution. `projected_start=False` recomputes
that diagonal solution directly in every retained space. In FeH₂ this
changes the first H energy by $2.83\times10^{-8}$ Eh.

For each update we minimize the squared residual of an affine combination
of the most recent amplitudes. With $B_{ij}=r_i^T W r_j$, the objective
is $c^T B c$ subject to $\sum c_i=1$, with the optional diagonal bias
described below. The update is

```math
x_\mathrm{new} = \sum_i c_i x_i +
 \eta [\mathrm{diag}(A)+s]^{-1} \sum_i c_i r_i.
```

The level shift $s$ only preconditions this step. Each trial is checked
by applying the original operator. If the true residual grows beyond
four times the larger of the previous norm and its tolerance, the solver
discards the extrapolation history and performs an exact line search
along the preconditioned residual. A nonpositive denominator, detected
nonpositive curvature or a nonfinite action raises an error.

For H the two channel residuals $r_+,r_-$ are symmetric and antisymmetric
in the two virtual indices. The direct residual for one unique hole pair
is

```math
R_{ij}=(r_++r_-/\sqrt{3})/\sqrt{2-\delta_{ij}} .
```

The exchange cross term vanishes in the Frobenius inner product.
Consequently $W$ has diagonal factors $1,1/3$ divided by the unique
pair multiplicity. G has one hole, with multiplicity one. The
`pair_metric=False` control uses $W=I$ throughout. The **stopping**
test always uses the Euclidean norm of the full packed residual.

The default `bias=1.05` multiplies the diagonal of $B$ by 1.05 except
for the entry having the lowest linear contraction $v^T x_i$ in the
current window. Ordered E uses its distinct left source for the energy.
Setting `bias=1` gives the unmodified residual objective. The
[ORCA SCF manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html)
describes a preference for the lowest energy in SCF. We tested the same
idea here. The value 1.05, its use for local FIC and the pair metric
are an empirical explanation of the trajectories. They are not a claim
about internal ORCA implementation details.

### Conditioning and memory

The implementation stores consecutive differences $\Delta x_i,\Delta r_i$
in a ring. Each pair of differences is scaled by the same weighted
residual norm $s_i=\|\Delta r_i\|_W$. Write the affine coefficients as
$e_\mathrm{last}+Tz$ where column $i$ of $T$ is
$(e_i-e_{i+1})/s_i$. If $P$ is the diagonal bias increment on the
original residuals, we add $T^T P T$ to the normalized secant Gram matrix
and subtract $T^T P e_\mathrm{last}$ from its right-hand side. This
also works when the minimum is an older vector. The symmetric,
diagonally scaled solve drops eigenvalues below
$64\,\epsilon\,m\lambda_\mathrm{max}$ for $m$ differences. A separate
test solves the full affine constrained system with a Lagrange multiplier,
including multiple wraps of the ring.

For an equation of length $N$, the persistent history costs exactly
$8(2Nm+m^2+3m)$ numerical bytes. `history_mb` (default 128 decimal MB)
limits this storage. The solver decreases $m$ from
$\min(N,\mathrm{max\_diis}-1)$ as needed. A positive request that cannot
fit even one difference raises `MemoryError`. `max_diis=1` uses no
history. The returned `capacity` counts differences. Equations are
solved in sequence, so use the largest `history_bytes` across reports.
The optional metric needs an additional $8N$ bytes for H or G.
`diis_seed_bytes` measures the total projected amplitude arrays retained
at pair assembly. They are released as each group finishes.

This is a history budget. Other storage includes the parent solver,
current vectors, trial and residual work arrays, $O(m^2)$ eigensolver
temporaries, traces, and any GPU projection workspace. All DIIS
coefficients, histories and vectors reside on the host, including when
`h_backend="gpu"` executes the H matrix action. The [H projection
budget](M5_DLPNO_NEVPT2_H_TILED.md) is independent.

## Controls and diagnostics

The [ORCA 7 manual, §3.18.3](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html)
lists the PTSettings controls. The table distinguishes their use here
from the settings chosen for the benchmark.

| Local option | Default | Role |
|---|---:|---|
| `max_cycle` | 100 | Maximum updates, set on `dlpno_nevpt2` |
| `conv_tol` | 1e−10 | Absolute Euclidean residual bound per class |
| `DIISOptions.energy_tol` | 1e−7 | Absolute linear energy change per class in Eh |
| `max_diis` | 7 | Current vector plus history |
| `level_shift` | 0.2 | Update denominator shift in Eh |
| `diis_damp2` | 0 | After activation, $\eta=1-\mathrm{diis\_damp2}$ |
| `start` | 0 | Number of initial plain updates, an Electrolites option |
| `diis_damp1` | 0.5 | Before activation, $\eta=\mathrm{lmp2\_damp}(1-\mathrm{diis\_damp1})$ |
| `lmp2_damp` | 1 | Scale on the initial plain updates |

The ORCA benchmark sets `LMP2TolE 1e-11`, `LMP2TolR 1e-10` and
`MaxIter 100` unless testing a shorter limit. ORCA's displayed start
is zero. Changing only `DIISDamp1` or `LMP2Damp` leaves the tested
trajectories unchanged. The pre-activation formula at positive `start`
is a local extension. The trial names `DIISStart` and `StartDIIS` were
rejected by the ORCA 7.0.0 parser in `CASSCF::PTSettings`.

The two stopping conditions must hold simultaneously. For $g$ G groups
their tolerances are divided by $\sqrt{g}$ and $g$ respectively. The
combined G norm and absolute energy change then obey the class limits.
`diis_reports[(class_name, group_index)]` records every nonempty solve.
The initial record has index zero and a zero energy change. ORCA's
`LMP2-Iter=0` shows the *first updated* energy and the *initial* maximum
component. Compare ORCA line $i$ to `trace[i+1].energy` and
`trace[i].h_max`. The linear energy excludes screened terms and tails.
Final packed energies use the same stationary functional as CG.
For ordered E the linear contraction includes the left exchange term.

## Iteration-limit evidence in ORCA 7.0.0

The [archive](../benchmarks/data/dlpno_nevpt2_diis_orca7.json)
contains fixed-geometry RIJK, def2-SVP, def2/JK, frozen-core quintet
CAS(6,5) calculations. All reference CASSCFs converged. Shortening
`PTSettings MaxIter` leaves the CASSCF limit at 100. For each short
run the initial H trajectory equals the corresponding longer run to
all printed digits. Reference energies agree to the output precision.
The largest occupied-span singular-value deviation in the archive is
$7.50\times10^{-11}$. No local convergence warning was found between
the printed PT iteration settings and normal termination in these
three runs.

| Case | MaxDIIS | PT limit | Local traces without a convergence mark | Last H RMAX | Reported E₂ (Eh) | E₂ with 100 updates allowed (Eh) |
|---|---:|---:|---:|---:|---:|---:|
| FeH₂ | 7 | 1 | 51/51 | 7.1e−3 | −0.26670351406165 | −0.26845104879362 |
| FeF₂ | 7 | 3 | 51/51 | 9.3e−4 | −0.62128163478405 | −0.62143003297228 |
| FeO | 1 | 30 | 4/51 | 2.6e−8 | −0.48126671340924 | −0.48126671618411 |

For FeH₂ the last H projected energy is −0.055319553382 Eh and the
reported PAO to PNO correction is −0.000001463201 Eh. Their sum agrees
with the printed H energy −0.055321016582 Eh within rounding. Extending
the limit gives −0.055935146292 Eh in H. The difference in total E₂
is 1.747535 mEh. In FeF₂ the total difference is 0.148398 mEh. In
FeO the unmarked traces are H and three D channels. The small total
error (2.775 nEh) still accompanies local residuals above threshold.
A normal exit alone is insufficient evidence for converged local
amplitudes on this version. This observation concerns reporting and
termination at the specified limits. It does not establish an error
in converged DLPNO-NEVPT2 energies.

## Reproduction and bounds

```bash
python benchmarks/dlpno_nevpt2_diis.py
python benchmarks/dlpno_nevpt2_diis.py --gpu
python benchmarks/dlpno_nevpt2_diis.py --run-orca NEW_SCRATCH_DIRECTORY
python -m pytest -q tests/test_dlpno_nevpt2_diis.py
```

Regeneration requires `orca` and `orca_2mkl` on PATH. Only the fresh
scratch directory receives raw outputs and `diis.json`. Use `--extract`
on an existing raw directory. `--metals` with `--extract` can supply the
`Default` and `Iter` jobs from the metal benchmark directory.

The 31 records include 11 shared metal controls, 18 additional numerical
jobs and two parser probes. The 26 fully converged cases give a maximum
absolute difference of $1.14\times10^{-10}$ Eh in E₂ and the eight
classes. The maximum difference from CG over energies and first-order
norms is $3.44\times10^{-11}$. For all 29 numerical jobs, including
the short prefixes, the CPU and A100 replays recover all 481 H and
1,752 G printed energy updates within $3.94\times10^{-11}$ Eh. This
includes FeH₂ and FeF₂ with a 0.9 post-activation damping factor and
36 and 43 H updates respectively. The stricter Euclidean stopping
criterion requires 39 and 48 updates locally. The comparison uses
every printed ORCA point. A, B, D and E currently solve all active
channels together. Their final class energies are checked, without
assuming that their individual iteration paths agree.

For FeO, H requires 20 CG, 23 default DIIS and 42 one-vector updates.
The seven-vector H history uses 3,971,184 bytes, the H metric uses
330,896 bytes, and projected seeds total 434,976 bytes over the
entire calculation. The benchmark also makes a deterministic 12-by-12
positive definite matrix with condition number $10^5$. A seven-vector
history misses the $10^{-10}$ residual target after 100 updates.
With 13 vectors and `bias=1` the solve takes 21 updates on the tested
CPU and agrees with direct inversion to a relative error below
$4\times10^{-13}$. The default bias still misses the target with 13
vectors. This illustrates a conditioning limit and the value of checking
the actual residual. The recommended starting solver remains CG.
