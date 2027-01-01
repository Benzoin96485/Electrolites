# Sequential EE-ADC(2) roots with hard locking

Choose `solver="rootwise"` in [`adc_ee.solve`](M3_ADC_EE.md) to
target one lowest remaining root at a time. The default search for
each root is Davidson. `adc_ee.Rootwise(method="lanczos")` uses
[block Lanczos](M3_ADC_LANCZOS.md) in that same complement. Both
support CPU and CUDA, RHF singlets and triplets in the valence or
neutral CVS space, and spin-conserving UHF valence and
[core](M3_UADC_CVS_EE_WINDOW.md) excitations.
The usual simultaneous solver remains the default.

```python
from pyscf import gto, scf
from electrolites import adc_ee

mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
ctl = adc_ee.Rootwise(method="davidson", max_space=12)
a = adc_ee.solve(mf, nroots=2, solver=ctl)
print(a.window_sizes, a.E)           # (2, 3) includes the Pi pair
print(a.rank_check["observed"][-1])   # [1 3]
print(a.P[1:3].sum())
for h in a.rootwise_history:
    print(h["roots"], h["restarts"], h["max_residual"])
```

The search orders roots by energy. It does not follow the character
of a selected CIS guess. Keep `verify_count=True` to detect missed
states and complete the final degenerate group. The
[independent count](M3_ADC_EE.md#why-ask-for-additional-roots)
triggers a fresh, larger window on a rank mismatch. With
`verify_count=False`, a low residual alone cannot certify the lowest
roots. Full second-order ISR transition moments are built from the
refined eigenvectors. Use a new solve to change the requested window.

## What gets projected

All vectors live in orthonormal physical coordinates, with the
[RHF spatial metric](M1_RADC_LOWEST.md) or the appropriate spin
and [core](M3_ADC_CVS_SOC.md) projection applied first. Let $Q$
contain previous locks as columns. The active search is restricted
to the range of $P=I-QQ^T$. We compute the original actions $Av$
and diagonalize the small Ritz projection of $A$ on this active
space. The convergence test within a search uses
$\|P(Ax-\theta x)\|$. Every new block is orthogonalized against the
locks and the entire active basis. Only the projector of the locked
span matters, so rotating a locked degenerate pair leaves the next
search space invariant. See
[Stathopoulos, pp. 2–3](https://www.cs.wm.edu/~axstat/publications/locking.pdf#page=2)
for hard locking and the effects of approximate locks.

Both searches use two starting directions with low diagonal hints and
small independent probes. Each step optimizes one Ritz vector. Davidson
expands with its diagonal correction and its raw projected residual.
Lanczos expands with the images of the latest block. Numerical rank
loss triggers orthogonal replacement probes. A restart keeps up to
four low active Ritz vectors and their images, reserving room for the
next block. All previous locks survive the restart.

The calculation retains singles and doubles throughout. With
$A=\left(\begin{smallmatrix}S&C^T\\C&D\end{smallmatrix}\right)$,
an eigenvector $(x,z)$ away from the doubles poles would satisfy
$z=(\omega I-D)^{-1}Cx$. Two such vectors are orthogonal when
$x_i^T x_j+z_i^T z_j=0$. Their singles alone can have a nonzero
overlap. The energy in the eliminated doubles term would have to
change with each root. An independent test with two singles and
four doubles checks both facts. The production projection requires
no folded denominator or explicit dense projector.

### Residual control

Let $k$ include all guard roots. Each lock must converge to a
projected residual below $\tau/(2\sqrt{k})$ for
$\tau=$ `tol_residual`. In exact arithmetic, projecting its residual
onto the complement of the final locked span can only decrease its
norm. The Frobenius norm of $(I-QQ^T)AQ$ after the last lock is
therefore bounded by $\tau/2$. This norm is invariant to an
orthogonal rotation within the span. We build $Q^T A Q$ again with
fresh actions and diagonalize it, following the
[final Rayleigh–Ritz step](https://www.cs.wm.edu/~axstat/publications/locking.pdf#page=19).
We then reapply the original operator to every rotated vector.
All full residuals must fall below $\tau$ and the maximum absolute
Gram matrix error below $10^{-8}$. A contaminated lock that solves
only a projected equation fails this check. The test suite also
rotates a degenerate subspace and checks the next state and summed
intensity.

### Costs and limits

`max_cycle` (default 500) limits steps per root including restarts.
`max_space` (default 40) caps active rows, excluding the locks. At
least $\min(N,3)$ active rows must fit for dimension $N$.
`max_memory` limits estimated solver workspace in decimal MB. The
[block estimate](M3_ADC_LANCZOS.md#limits-and-diagnostics) uses
target 1 and width $\min(N,2)$, with an additional
$8(2kN+12k^2)$ bytes for locks, refinement and small matrices.
Integral and sigma work arrays, rank checks and library scratch
fall outside this estimate. A window can fail if it grows too
large for the requested budget.

Each attempted window has one `rootwise_history` record. It
reports the effective space, peak active rows, workspace estimate
and actual allocated bank sizes. The search allocates $(k+2m)N$
doubles for the locks, active vectors and active images at capacity
$m$. `locks` lists provisional energies, projected and full residuals
before the joint refinement, steps, restarts and action counts per
lock. `max_residual` refers to the final unprojected check.
`matvecs` includes the two additional actions per lock used for
the final projection and validation. The independent rank audit
and full-spin check for triplets are separate.

## CPU controls

Water, formaldehyde and LiH use the
[same conventional RHF references and independent correlation fit](M3_ADC_LANCZOS.md#numerical-checks)
as the simultaneous comparison. We checked the whole first five
singlets of formaldehyde, including the state missed by one native
search below. For each adcc 0.17.0 reference we transformed all MO
blocks from a separately reconstructed fitted AO tensor and asked
for two additional roots. We sum both LiH Π intensities. For the
[water cation](M1_UADC_COUNT.md#the-water-cation) we compare the
lowest four spin-conserving states with the first four of a refined
five-root PySCF reference checked by Schur inertia.

| System | Roots requested | Dimension | Davidson actions / restarts | Lanczos actions / restarts |
|---|---:|---:|---:|---:|
| H₂O/cc-pVDZ | 3 | 4,655 | 236 / 3 | 1,424 / 36 |
| CH₂O/6-31G* | 5 | 18,720 | 512 / 8 | 4,118 / 109 |
| LiH/cc-pVDZ | 3 | 629 | 180 / 0 | 780 / 18 |
| H₂O⁺/cc-pVDZ | 4 | 6,292 | 320 / 4 | 1,044 / 25 |

The maximum differences for both methods against adcc were below
2.7e−15 Eh and 7.0e−11 in group strength. The LiH Π splitting was
below 5e−16 Eh. For H₂O⁺ the fourth root was 0.548774721147 Eh,
with counts 3 and 4. Errors against the expanded PySCF window were
below 1.5e−15 Eh and 1.8e−11 in strength. Separate determinant tests
compare signed transition matrices for RHF and UHF, and independent
spin projections of nonprefix core selections.

| H₂O CPU | Active rows | Allocated arrays, MB | Estimate, MB | Actions | Restarts |
|---|---:|---:|---:|---:|---:|
| Simultaneous Lanczos | 100 | 7.448 | 11.499 | 550 | 5 |
| Sequential Davidson | 40 | 3.165 | 4.737 | 236 | 3 |
| Sequential Lanczos | 40 | 3.165 | 4.737 | 1,424 | 36 |
| Sequential Davidson, 3 MB | 18 | 1.527 | 2.975 | 302 | 16 |
| Sequential Lanczos, 3 MB | 18 | 1.527 | 2.975 | 2,162 | 150 |

Reducing the sequential workspace changed the energies by less than
1.3e−15 Eh and strengths by less than 1.9e−12. The memory saving
costs additional actions in both methods.

## A100 checks

On a Perlmutter A100, the three neutral references and both
search methods agreed with adcc within 2.1e−13 Eh and 3.7e−11
in grouped strength. The LiH Π splitting was below 8e−16 Eh.
The unrestricted water cation matched the five-root PySCF control
within 7.4e−14 Eh and 1.1e−11 in strength. CUDA UHF reached its
fourth state directly without guard roots. The largest full residual
over the eight windows was below 2.4e−10.

With 3 MB available, water used the same 18-row capacity as on CPU.
Separate Davidson took 310 actions and 17 restarts. Separate Lanczos
took 2,176 actions and 151 restarts. Relative to 40 active rows,
the changes were below 1.0e−15 Eh and 3.6e−12 in strength.

## ORCA 7.0.0 batch controls

[ORCA §5.5.4.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
documents `DoRootwise`, `DoLanczos` and `RootHoming`. The
[26 control inputs](../benchmarks/adc_rootwise_orca.py) exercise
these switches with the same orbitals and auxiliary bases within
each case. We check the echoed input, the actual solver, separate
versus simultaneous dispatch, the printed homing flag, batch order
and each termination marker. The
[archive](../benchmarks/data/adc_rootwise_orca7.json)
retains partial convergence and rejected properties.

| Check | Cases passing |
|---|---:|
| Process status zero | 26 |
| Printed normal termination | 18 |
| All requested batches converged | 17 |
| Matched the same native simultaneous low-energy prefix | 13 |

The last check compares each energy within 0.1 meV against a
same-system simultaneous Davidson control, retaining all matching
indices for a degenerate pair. It is an empirical comparison between
native calculations. Our production code audits ranks by inertia.

- **H₂O.** With both switches enabled, the first Lanczos batch
  converged in 54 iterations. The second ended after 37 rows with
  an SVD compression error. The process returned zero.
- **LiH.** Separate Davidson with `NDav 3` reached the 150-step
  limit on batch two at residual 0.001274499390. The first and
  third batches converged. The executable still printed normal
  termination. Its second and third printed energies, 4.514410621
  and 4.753143024 eV, split by 0.238732404 eV. These data are
  quarantined under `rejected`. With the default space both separate
  Davidson and separate Lanczos reproduced the twofold Π group.
- **CH₂O.** The simultaneous Davidson five-root control gives
  4.2381935, 9.2640510, 9.7436710, 10.6535448 and 11.6067401 eV.
  With homing on, separate Davidson converged to ranks 1, 3, 4
  for three requested roots and 1, 3, 4, 5 for four. The fifth
  batch of the five-root request stopped at SVD compression.
  With homing off, the three- and five-root requests each repeated
  the first level within 1e−7 eV. The magnitude of the dominant
  printed `7 → 8` amplitude was 0.67575 within 1e−5 throughout.
  Simultaneous searches with homing off preserved the low roots.

For the repeated CH₂O states, the spectra list batch labels
`3,1,2` and `3,4,1,2,5` in energy order. The final total energy
matched batch one, which appears in the second and third sorted
positions, respectively. The parser cross-checks that permutation
in all three length tables and the high-precision property record.
The original simultaneous controls retain their stricter first-row
test. The observations establish the reported branches and numerical
behavior for these inputs. They do not identify ORCA's internal
projection or locking algorithm.

### Separate energy diagnostic

The fourth simultaneous CH₂O energy is 119.261 µEh above the
Hermitian ISR result. Extending the
[ordered-product diagnostic](M1_ADC_RI_CONTROL.md) to five roots
predicts 119.145 µEh of this shift. The residual is 0.116 µEh.
For five printed singles-amplitude ratios the maximum absolute
difference is 9.2e−6 for that order and 0.0267 for its transpose.
This numerical comparison does not change the production Hermitian
operator. It also does not explain the skipped second state.

## Reproduction

```sh
python -m benchmarks.adc_rootwise_orca --audit
python -m benchmarks.adc_rootwise_orca --run NEW_DIRECTORY --orca /absolute/path/to/orca
python -m benchmarks.adc_rootwise_orca --read NEW_DIRECTORY --save new.json
python -m benchmarks.adc_rootwise --memory --adcc
python -m benchmarks.adc_rootwise --gpu --memory --adcc
python -m benchmarks.adc_rootwise --ordered
python -m pytest -q tests/test_adc_rootwise.py tests/test_adc_rootwise_gpu.py
```
