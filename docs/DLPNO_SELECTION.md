# Reference screening for DLPNO derivatives

An analytic gradient differentiates a local correlation energy with a specific
set of discrete choices. If a displacement changes a retained rank, a central
energy difference can pick up a term of order ΔE/(2h). Use the same reference
at the center and on **both sides of every displacement**. Orbitals, PAO
orthogonalization, natural orbital projectors, integral values, amplitudes and
continuous energy corrections still respond to the geometry.

## Energy checks and Hessian columns

```python
from pyscf import gto, scf
from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.selection import Selection, evaluate

mol = gto.M(atom='O 0 0 0; H 0 .76 .59; H .07 -.75 .57', basis='6-31g', verbose=0)

def driver(delta):
    x = mol.atom_coords()
    x[1, 1] += delta
    moved = mol.set_geom_(x, unit='Bohr', inplace=False)
    mf = scf.RHF(moved).density_fit().run(conv_tol=1e-13, conv_tol_grad=1e-10)
    return LocalDLPNO(mf, triples='t1', E_CONVERGENCE=1e-11,
                      R_CONVERGENCE=1e-10, MAXITER=150, T_CUT_ITER=0.)

center = evaluate(driver(0.), gradient=True)
center.selection.save('center.json')
ref = Selection.load('center.json')
h = 0.0005
plus = evaluate(driver(h), ref, gradient=True)
minus = evaluate(driver(-h), ref, gradient=True)
print(center.gradient[1, 1], (plus.energy-minus.energy)/(2*h))
column = (plus.gradient-minus.gradient)/(2*h)
print(plus.changes, plus.min_overlap, plus.min_subspace_overlap)
```

`evaluate` works on a private copy of a fresh driver. Energy alone is the
default. The joint calculation calls `energy_and_gradient` and accepts
`gradient_options` for the local adjoint. The level follows the driver.
For the preparatory LMP2 energy set `solver.stop_after = 'mp2'` with
`triples=None`. All triples are iterated throughout the solve
(`T_CUT_ITER=0`), as in the analytic adjoint. The ordinary solver API is
unchanged. Energies are in Eh, gradients in Eh/bohr and the Hessian column
above in Eh/bohr².

A snapshot stores the reference geometry and Boys coefficients for orbital
identification, compatibility settings and discrete choices in versioned
JSON. It contains no solver graph or amplitudes. Use identical atom order,
basis, charge, core, localization and correlation settings. Keep the same
orientation and origin. The snapshot may contain molecular data.

## What is fixed

- AO supports of LMO and PAO coefficients, PAO integral masks, dipole,
  PAO and fitting domains, and pivoted Cholesky column choices.
- Initial and refined pairs, strong pairs, MP2 and CC PNO ranks, and
  screened occupied Fock couplings.
- Triplet membership and importance classification, plus the separate
  prescreen, final (T0) and iterative (T1) TNO ranks. Triplet candidates
  follow from the retained pair and strong-pair lists.

Rank replay keeps the specified number of leading eigenvectors in the
**current** density. The same decisions are used by the energy and
differentiable forward, including subspace checkpoint recomputation.
The keys in `changes` identify differences conditional on earlier replayed
choices. For example, fixing an MP2 rank can prevent a later TNO crossing.
To see the full sequence of current choices, make a separate evaluation
at the same coordinates with `refresh=True`.

## Tracking and refresh

The default `tracking='project'` transports the reference occupied orbitals
into the current RHF space by a polar factor, polishes Boys stationarity,
and checks minimum curvature. Outside the Newton basin it starts Jacobi
descent at the projection. The independent `tracking='match'` mode localizes
from scratch. Both modes use a maximum absolute overlap assignment and
align signs. The smallest occupied-space singular value and the smallest
matched orbital overlap must both reach `min_overlap` (default 0.98).
This is a local safeguard. It cannot certify uniqueness of a Boys minimum.

An incompatible reference, lost orbital match, unavailable rank, degenerate
rank boundary, missing decision or singular reference pivot set raises
`SelectionError`. Reduce the displacement or rebuild the **whole** stencil
from a suitable new reference. Mixing a fresh point into an otherwise
frozen stencil can reintroduce the jump.

For an optimizer, compare a trial endpoint on both branches before declaring
convergence.

```python
locked = evaluate(driver(h), ref, gradient=True)
fresh = evaluate(driver(h), ref, gradient=True, refresh=True)
print(fresh.energy-locked.energy, abs(fresh.gradient).max())
next_reference = fresh.selection
```

If choices changed, avoid carrying BFGS gradient differences across that
change. Use the refreshed gradient for the stopping test. A small gradient
alone does not establish positive curvature.

## Scope

The implementation targets closed-shell, nonrelativistic all-electron RHF
with optional frozen core, dense screening, Boys localization, iterative MP2
and pivoted PAOs. It supports `LocalDLPNO` and the batched energy of
`LocalGPUDLPNO`. The shared local adjoint uses the ordinary subspace builders.
Separate batched or resident gradient workers, fragment/multilevel rules,
the hierarchical dipole tail and open shells are outside this interface.
Use a single GPU and leave `DLPNO_{PNO_BATCH,TNO_BATCH,GRADIENT,RESIDENT_REGION,TRIPLES_RESIDENT}_DEVICES`
unset for the gradient. No global hook or default production setting is
installed by the selection API.

## Tracking and optimization experiments

With the checkout on PYTHONPATH, use the following commands for small,
standalone diagnostics.

```bash
python benchmarks/dlpno_selection_tracking.py molecule.xyz --axis 0
python benchmarks/dlpno_selection_opt.py water dynamic
python benchmarks/dlpno_selection_opt.py formaldehyde adaptive
python benchmarks/dlpno_selection_opt.py methanol dynamic --torsion
python benchmarks/dlpno_selection_opt.py eclipsed dynamic --torsion
```

The tracking scan displaces one Cartesian coordinate in both directions
at six step lengths. It times orbital transport or independent localization
after SCF. It does not run a correlated step. The reported agreement compares
the two sets of aligned Boys orbitals in the displaced AO metric.

The optimization script is a diagnostic BFGS trajectory with a fixed
translation/rotation-free frame, an RHF Hessian preconditioner and a
0.04 bohr per-atom step cap. It resets the approximate Hessian on a
change of screening. Each output line reports a joint evaluation, including
coordinates in bohr, energy, maximum absolute Cartesian gradient, matched
overlap and the observed choices that changed. Every endpoint must pass
a fresh screening with a maximum gradient below 3×10⁻⁷ Eh/bohr.

| Mode | When to make a fresh selection |
| --- | --- |
| `dynamic` | Every geometry |
| `terminal` | When the frozen-branch stopping test passes |
| `radius` | Also recompute at a trial geometry when any atom has moved at least 0.025 bohr from the reference |
| `adaptive` | Rescreen before evaluating an out-of-radius step or the step after an observed change. Recheck a frozen endpoint as usual. |

### Observations

The following small tests use NormalPNO DLPNO-CCSD(T1), cc-pVDZ for
water and formaldehyde and 6-31G for staggered methanol. Counts include
same-coordinate checks. The last two columns show the maximum gradient
in Eh/bohr just before and after the **first** terminal check in
`terminal` mode.

| Case | Dynamic | Terminal | Radius | Adaptive | Frozen endpoint | Rescreened |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Water | 6 | 10 | 8 | 7 | 2.83e-8 | 8.99e-6 |
| Formaldehyde | 5 | 9 | 10 | 7 | 1.51e-7 | 2.16e-5 |
| Methanol | 9 | 13 | 15 | 10 | 1.13e-7 | 9.86e-6 |

All three first terminal checks would have accepted a geometry outside
the requested tolerance on the freshly screened potential. In these
trajectories, refreshing on observed changes reduced the number of calls
relative to terminal-only refresh. Dynamic rescreening still needed the
fewest calls. These small examples do not establish a general speedup
or a recommended universal refresh radius.

The optional `--torsion` check takes a second energy difference on a
fixed selection along the unit Cartesian tangent to methyl rotation
around C–O. At the dynamically converged eclipsed geometry it gives
−6.10×10⁻⁴ Eh/bohr² at both 0.001 and 0.003 bohr. At the staggered
geometry the corresponding values are +8.82×10⁻⁴ Eh/bohr². The negative
curvature excludes the eclipsed stationary point as a minimum.
A single positive directional curvature does not certify a minimum.

## Experimental common strong pairs

A displaced geometry can promote a weak pair into the CC space. This also
changes which triplets can exist, so taking a maximum over TNO ranks alone
cannot represent the new branch. Use the same LMP2 reference for the
**whole** finite-difference stencil, including all coordinates of a Hessian.

```python
from electrolites.dlpno.selection import probe_pairs, promote_pairs

# Reuse driver, ref and h from the first example.
points = [probe_pairs(driver(d), ref) for d in (-h, h)]
print([p.promotions() for p in points])
common = promote_pairs(driver(0.), ref, *points)
print(common.promoted_pairs)
branch = common.selection
center = evaluate(driver(0.), branch, gradient=True)
minus, plus = [evaluate(driver(d), branch, gradient=True) for d in (-h, h)]
column = (plus.gradient - minus.gradient) / (2*h)
```

Each probe tracks the occupied orbitals, replays the upstream domains,
pair list and MP2 ranks, solves iterative local MP2, then stops before CC.
It stores directed occupied-pair labels, signed energies in Eh and overlap
diagnostics. `probe.promotions(margin=0.)` reports the unordered, zero-based
pairs requested at that point. For an ordinary freshly screened reference,
if all probes request nothing at zero margin, the reference can be reused.

`promote_pairs` runs one full center energy calculation. It keeps every
strong pair and adds both orders of a retained pair if either absolute
LMP2 pair energy reaches `(1 - margin) * T_CUT_PAIRS` at the center or any
probe. A positive margin also permits a center-only buffer with no probes.
The margin is fractional, so `.005` denotes 0.5%. Other cutoffs and the
caller's driver are unchanged. No discarded MP2 pairs can be recovered.

Changed membership requires new downstream CC and triples decisions. With
no additions the original choices are replayed. Use the returned selection
for **every** energy and gradient, including the center. Build any common
ranks on that branch afterwards. This experiment uses the ordinary hard
T0 selection and the same local adjoint restrictions as above. A fresh
screen drops the promotions. When changing branches in an optimization,
evaluate both at the same geometry before comparing energies or gradients.
A fixed branch can still differ from a canonical gradient.

Run `python benchmarks/dlpno_selection_pairs.py` for a deliberately tuned
water crossing, or supply `--xyz molecule.xyz --atom 1 --axis x` for normal
screening. Each output row compares a finite difference with the analytic
gradient of its own center. For the water example the dynamic residual is
about 0.666 Eh/bohr. Both fixed branches give about 3.4e-8 Eh/bohr in
absolute value, even though their center gradients differ. With
`--hessian`, the pilot set spans all Cartesian directions. Each branch
then costs another 6N analytic gradients. The reported defect is
H − Hᵀ before any symmetrization, in Eh/bohr².

In the built-in example the largest absolute entry of that defect was

| Step (bohr) | Fresh screening | Center replay | Common strong pairs |
| --- | ---: | ---: | ---: |
| 0.0005 | 0.552 | 9.41e-8 | 9.41e-8 |
| 0.00025 | 1.10 | 2.37e-8 | 2.37e-8 |
| 0.000125 | 2.57 | 1.28e-8 | 1.28e-8 |

At the smallest step even the fresh energy difference for the chosen H
coordinate agrees with its gradient to 2.3e-9 Eh/bohr. A different axis
still crosses the cutoff. This deliberately constructed case illustrates
why checking a single column can miss an inconsistent Hessian.

## Experimental common ranks on a finite stencil

Replaying a low-rank center may omit an orbital retained at one end of
a displacement. Use frozen evaluations as pilot calculations to discover
the requested ranks on the center's branch. Each entry of
`rank_increases` is a key and the larger *absolute* rank proposed there.
Recompute energies and derivatives after any enlargement.

```python
# at(x) returns a fresh driver with a converged reference at displacement x.
h = 5.e-4
ref = evaluate(at(0.)).selection
for _ in range(4):
    points = [evaluate(at(x), ref) for x in (-h, 0., h)]
    if not any(p.rank_increases for p in points):
        break
    ref = ref.common_ranks(*points)
else:
    raise RuntimeError("Ranks still growing on this stencil")
center = evaluate(at(0.), ref, gradient=True)
fd = (points[2].energy - points[0].energy)/(2*h)
```

The maximum includes the original rank. All probes in a pass must have
replayed the same snapshot. Independent localizations, fresh screening,
and probes from an earlier pass are rejected. The new snapshot retains
the center coordinates and orbital labels, domains, PAO pivots, pair and
triplet membership, and strong/weak classifications. These choices can
also cause energy jumps. This procedure makes no attempt to combine them.

The natural orbitals are recomputed at each geometry. This yields a common
dimension for each labeled block, with no guarantee of an identical
projector or an optimal subspace. A change to an upstream rank can affect
downstream occupations. Check the whole stencil again, including the
center, and bound the number of passes. Replay can still fail e.g. at a
degeneracy or if an enlarged rank is unavailable. Use the same final
snapshot for all columns of a numerical Hessian.

## Common PAO pivots on a finite stencil

A fixed PAO column set can become nearly singular on a displacement.
Check the full stencil before running expensive gradients. Supply fresh
drivers with converged RHF references, starting at the snapshot geometry.

```python
from electrolites.dlpno.pao_stencil import common_pivots
from electrolites.dlpno.selection import evaluate

center = at(0.)
ref = evaluate(center).selection
neighbors = [at(-h), at(h)]
plan = common_pivots(center, ref, *neighbors, minimum=1.e-10)
print(len(plan.changed), plan.worst_before, plan.worst_after)
ref = plan.selection
g = evaluate(center, ref, gradient=True).gradient
energies = [evaluate(d, ref).energy for d in neighbors]
```

For each reference domain the score is the smallest eigenvalue of the
normalized PAO overlap block, minimized over the supplied geometries.
Keep the original columns when their score exceeds the requested floor.
Otherwise try the pivoted Cholesky proposals from all samples, using the
driver's `S_CUT`. Among proposals with the original rank take the one with
the highest score. Raise `SelectionError` if no such proposal clears the
floor. The floor must be at least 1e-12. Ordinary replay retains its own
linear-dependence check.

The planner checks orbital tracking and constructs PAO metrics without
running the correlation solver. It changes only the selected pivot lists.
A column change can alter the approximate subspace even at fixed rank.
Recompute the center and **every** displacement with the returned selection.
After any downstream rebuild check the new domains and ranks again. The
candidate list is finite and gives no conditioning guarantee at untested
geometries. For a Hessian, include displacements for every column in one
plan.

## Experimental interpolation of one CC PNO rank

Use this diagnostic to isolate a known CC rank change between `low` and
`low + 1`. Supply a CC selection containing one of the two ranks. The pair
uses zero-based occupied labels in increasing order, including equal labels.
Other discrete choices, including the upstream MP2 ranks, pair classes and
triples selections, remain frozen.

```python
from electrolites.dlpno.pno_window import cc_pno_weight, interpolate_cc_pno

# Example for the tuned H2 case in benchmarks/dlpno_selection_window.py
opts = dict(reference=ref, pair=(0, 0), low=1, width=.02)
probe = cc_pno_weight(center, **opts)
print(probe.margins, probe.value)
point = interpolate_cc_pno(center, gradient=True, **opts)
a, b = [interpolate_cc_pno(d, **opts) for d in neighbors]
fd = (b.energy - a.energy) / (2*h)
```

The probe stops after iterative local MP2. It recomputes the CC pair density
and evaluates three dimensionless margins for keeping the next PNO. Here
`r = low`, occupations are in decreasing order, `cut` includes diagonal and
core scaling, and the retained fractions are evaluated in the leading
`r`-dimensional space. The energy fraction uses the absolute projected pair
energy divided by the absolute full pair energy.

```text
m_occ    = abs(occ[r]) / cut - 1
m_trace  = (T_CUT_TRACE  - retained_trace_fraction)  / (1 - T_CUT_TRACE)
m_energy = (T_CUT_ENERGY - retained_energy_fraction) / (1 - T_CUT_ENERGY)
x(m)     = clip(0.5 + m / (2 width), 0, 1)
q(m)     = x(m)^3 (10 - 15 x(m) + 6 x(m)^2)
w        = 1 - product(1 - q(m))
```

A positive margin favors retention. Disabled fraction criteria are omitted.
The occupation cutoff must be positive, fraction targets lie in [0, 1),
and the relative half-width lies in (0, 1). The lower rank must satisfy
`MIN_PNOS` and both ranks must be available without splitting a degenerate
subspace. A 1% half-width on a retained-energy target of 0.99 corresponds
to 0.0001 in the retained fraction.

Inside the window the code solves **two complete coupled problems**,
each at a fixed rank. At saturation only the active branch is solved and
the unused endpoint energy is `None`. The gradient includes the response
of the weight through the MP2 amplitudes, orbitals and integrals. Its
adjoint uses a constant seed scaling that is undone on the result.

```text
E = E_low + w (E_high - E_low)
g = (1 - w) g_low + w g_high + (E_high - E_low) grad(w)
```

Omitting the final term generally breaks the energy derivative. Keeping
it can produce a large gradient contribution that scales inversely with
the width at a crossing. Check against an independent accuracy reference
as well as finite differences. A change in the upstream MP2 rank can
take the weight directly from zero to one. This conditional interpolation
does not smooth that change or resolve simultaneous switches. For routine
finite differences prefer a common selection for the full stencil.

Run the small CPU example with the package on the Python path. The first
step spans the tuned hard boundary. The second resolves the derivative
near the center of the window.

```bash
python benchmarks/dlpno_selection_window.py
python benchmarks/dlpno_selection_window.py --step 5e-6
```

For a neutral closed-shell XYZ geometry, use
`--xyz molecule.xyz --basis cc-pvdz --atom 2 --axis y --pivots-only`
to plan columns on one three-point stencil. The example computes an initial
CCSD(T1) energy to obtain the reference selection. Replace `--pivots-only`
with `--pair I J --low R` to evaluate a known adjacent rank boundary.
Atom numbers start at one and pair labels start at zero.

## Experimental MP2 PNO interpolation

`mp2_pno_weight` builds the semicanonical pair in the refined PAO and
fitting domains of a replayed selection. This probe needs no iterative
amplitudes. It uses the MP2 cutoffs and the same diagonal and core factors
as the hard screen. For a lower rank `r`, the occupation and trace tests
use the next occupation and the first `r` occupations. The iterative MP2
energy test in `RefDLPNO._lmp2_pno_pair` lags by one orbital, so use the
projected energy of the first `r-1` orbitals (zero at `r=1`). The probe
checks the additional subspace boundary when this test is enabled.

`interpolate_mp2_pno` evaluates complete coupled energies on the two
MP2 branches. By default it freezes the CC rank. If changing the MP2
rank causes a known change in the CC rank of the **same pair**, specify
`cc_ranks=(r0, r1)` for the two endpoints. One of those ranks must be the
reference CC rank and each must fit inside the corresponding MP2 space.
The joint option weights this pair of branches with the MP2 gate alone.
It does not independently rescreen the downstream CC rank. Pair and
triplet membership and all unrelated choices stay fixed.

```python
from electrolites.dlpno.pno_window import interpolate_mp2_pno, mp2_pno_weight

# Example labels for a known 36 -> 37 MP2 switch in a CC selection.
opts = dict(reference=ref, pair=(8, 9), low=36, width=.01)
probe = mp2_pno_weight(center, **opts)
fixed_cc = interpolate_mp2_pno(center, **opts)
joint = dict(opts, cc_ranks=(20, 21))
anchor = interpolate_mp2_pno(center, gradient=True, **joint)
```

### Spreading the gap over a wider interval

A quintic gate on [-b, b] has peak slope 15/(16 b) in margin units.
Every differentiable gate connecting zero to one across the same interval
has peak slope at least 1/(2 b) by the mean value theorem. Changing only
the gate shape leaves this inverse-width dependence. A second width can
distribute a specified part of the **energy difference** over a broader
interval. This changes the energy surface and retains both endpoints.

Let `D = E_high - E_low`, `w` be the gate at `width` and `W` the gate at
`gap_width`, where `0 < width <= gap_width < 1`. For a model `A` of the gap,
both interpolation functions evaluate

```text
E = E_low + w D + (W - w) A
g = (1 - w) g_low + w g_high
    + (D - A) grad(w) + A grad(W) + (W - w) grad(A)
```

For a constant gap in Eh use the difference at one fixed anchor. A
`LinearizedGap` also fits the gradient difference once, by a least-squares
projection onto all interatomic distance derivatives. Its energy is
linear in distance changes from the anchor. It preserves translation and
rotation invariance. Use a calibration point with both branches active.

```python
# At the same geometry used for the uncorrected anchor solve above.
constant = anchor.high_energy - anchor.low_energy
model = anchor.linearize_gap(center.mol)
print(model.residual_rms)  # Eh/bohr
for gap in (constant, model):
    settings = dict(joint, gap=gap, gap_width=.05)
    z = interpolate_mp2_pno(center, gradient=True, **settings)
    a, b = [interpolate_mp2_pno(d, **settings) for d in neighbors]
    print(z.energy, (b.energy - a.energy)/(2*h))
```

Use the same model, atom order, pair, ranks, reference and widths across
the stencil. Recalibrating at each point would omit derivatives of that
calibration. The constant version only needs the anchor energies.
`linearize_gap` needs both anchor gradients and the matching geometry.
Inspect the fit residual, especially for planar or linear geometries.
The fit discards singular values below `rcond` times the largest singular
value and uses a dense distance Jacobian. Treat it as a local diagnostic
for small systems.

Against ordinary interpolation at the broad width, the energy difference
is `(w - W) (D - A)`. At an isolated crossing with both weights equal
to 1/2, matching the gap reproduces the broad gradient. Matching its
gradient as well reproduces the broad Hessian there, up to projection
and solver errors. This identity gives no accuracy guarantee relative to
a canonical calculation or at other geometries.

In the region where only the narrow weight has saturated, one CC solve
suffices. The gap correction and its derivative still contribute. For two
different widths the gradient path runs two weight adjoints. The energy
path reuses the margins. Compare the cost and accuracy against simply
widening the gate and against both fixed branches.

```bash
python benchmarks/dlpno_selection_window.py --stage mp2 --width .01 --gap-width .05 --step 5e-6
python benchmarks/dlpno_selection_window.py --stage cc --width .01 --gap-width .05 --step 5e-6
```

The tuned MP2 example couples the two CC ranks to the MP2 switch.
With an XYZ file specify `--stage mp2 --pair I J --low R` for a fixed CC
rank, or add `--cc-ranks R0 R1` for a joint switch.

## Experimental regular T0 interpolation

```python
width = .01
center = evaluate(at(0.), gradient=True, t0_width=width)
left, right = [evaluate(at(x), center.selection, t0_width=width) for x in (-h, h)]
```

A positive relative half-width `b = t0_width < 1` changes the energy model.
The default is zero. This experiment covers the regular T0 sum in closed-shell
CPU `LocalDLPNO` T0 and T1 calculations. For T1 the prescreen, iterative
subspace, crude T0 subtraction and iterative correction retain their ordinary
rules. Replay freezes their discrete choices. Fresh screening can still
switch any of them, including the strong-triplet mask that depends on the
T0 energies. In the interpolated stage the snapshot records the nominal
hard rank for diagnostics. Actual weights and spaces always follow the
current occupations. A different width requires a new snapshot.

For a triplet, let `E(r)` be the energy evaluated with its leading `r`
natural orbitals, canonicalized anew at each rank. Respect the minimum
rank, keep occupations above `(1+b) cutoff` and discard those below
`(1-b) cutoff`. Starting at the resulting lower rank `L`, add increments
through the upper rank `H`. With zero-based occupation indices,

```text
x(j) = clip(0.5 + (occ(j)/cutoff - 1)/(2 b), 0, 1)
w(j) = x(j)^3 (10 - 15 x(j) + 6 x(j)^2)
E    = E(L) + sum_{j=L}^{H-1} w(j) [E(j+1) - E(j)]
```

Each increment costs one extra triplet evaluation. The reverse sweep
differentiates both the energies and the weights. The latter contribute
`w'(j) [E(j+1) - E(j)]` and can dominate at small widths. The scalar switch
has zero first and second derivatives at its endpoints. Degenerate
subspaces, changing masks and orbital rearrangements preclude a general
smoothness guarantee. PNO checkpointing, response checkpoints and GPU
triples sources are unsupported in this experiment. The default CPU
triples checkpoint and an uncheckpointed CPU gradient are both tested.

Run the small crossing experiment from the repository root with the
package on the Python path.

```bash
python benchmarks/dlpno_selection_ranks.py
python benchmarks/dlpno_selection_ranks.py --offset=-0.0005 --width
```

The built-in water geometry uses a deliberately tuned TNO cutoff. The
second run starts on the lower-rank side. For other systems supply
`--xyz molecule.xyz --basis cc-pvdz --atom 1 --axis x`. The benchmark
reports a directional energy difference and a curvature in atomic units.
Check the gradient against the energy on each method's own branch, then
compare with a separate accuracy reference. Agreement in the first test
does not establish accuracy in the second.

## Optimization and full harmonic spectra

Run the small-system diagnostic from the repository root with the checkout on
the Python path. The built-in example is neutral water in 6-31G.

```bash
python benchmarks/dlpno_selection_spectrum.py
python benchmarks/dlpno_selection_spectrum.py --freeze-below .0005 --steps .0002 .001 .002
python benchmarks/dlpno_selection_spectrum.py --xyz molecule.xyz --basis cc-pvdz --mode replay
```

The default trajectory uses a fixed translation/rotation-free slice,
an RHF Hessian preconditioner, BFGS and a 0.05 bohr maximum atom displacement.
A new set of screening decisions resets the BFGS model. Each orbital
projection starts from the preceding geometry. Both the largest gradient
component and the predicted displacement must meet the stopping test.

- `--mode dynamic` refreshes at each step. With `--freeze-below`, once the
  maximum absolute gradient component falls below the specified value in
  Eh/bohr, the trajectory reuses the current choices. At each proposed
  minimum, repeat the gradient at the same geometry with fresh screening.
  If it fails, reset the preconditioner and take a new block of replay steps.
  The output flags these repeated evaluations with `verification`.
- `--mode replay` keeps the initial choices for the entire run. The final
  fresh gradient is reported independently. A large residual means the
  branch minimum fails the fresh-screen stopping test.
- `--mode mp2` or `--mode cc` holds the other choices fixed at the initial
  geometry and follows one specified pair. Example arguments are
  `--pair 0 1 --low 23 --width .05` if that boundary exists. Use
  `--cc-ranks R0 R1` to couple a downstream CC change to MP2. To compare a
  first-order gap model use `--width .01 --gap-width .05 --anchor crossing.xyz`
  with a separate, aligned geometry inside the narrow window. The anchor
  requires both endpoint gradients. Sum the two endpoint solves wherever
  the narrow weight is strictly between zero and one when comparing costs.

For a labelled four-atom branch, `--signed-volume` additionally projects the
distance-fit residual onto the derivative of the signed triple product of
three edges from atom zero. At a planar geometry, distances cannot represent
a linear response normal to the plane. Selecting just one of several
symmetry-related pairs can produce such a response. This optional test is
sensitive to atom order and reverses the sign of the volume term under
reflection. It is a diagnostic for the selected branch only. The solver and
the distance-only model are unchanged.

Each accepted branch gets a complete vibrational Hessian for a nonlinear
molecule. The default masses are the most common isotope masses in PySCF.
Specify `--masses` in u for a particular isotopologue. The Cartesian
displacements along each mass-normalized direction have Euclidean norm
equal to the specified step in bohr. The gradient difference is scaled
back to the mass-normalized coordinate before projection. Each step size
uses 2(3N−6) nuclear gradients per spectrum. The dynamic case compares
fresh screening with replay **at the same confirmed geometry**. The
remaining modes use their own energy definition throughout the stencil.
For replay, `changed_points` counts geometries with rejected proposals.

Read the JSON lines for geometry, rigid rotational constants (MHz), fresh
residuals, signed harmonic frequencies (cm⁻¹, negative for imaginary modes)
and the antisymmetry before diagonalizing the symmetric part. The relative
defect is ‖H−Hᵀ‖F/‖H‖F in the internal mass-weighted basis. A small defect
does not establish frequency accuracy. Check at multiple steps and against
a separate reference. Harmonic wavenumbers alone do not provide the full
vibrational correction to a ground-state rotational constant.

## Locating a large curvature error

Use the energy-only benchmark to distinguish errors in the local energy
surface from errors in differentiating it. Supply a neutral closed-shell
geometry in angstrom and one Cartesian displacement vector (three numbers
per atom, same order). For an eigenvector of the mass-weighted Hessian,
divide each atom's three components by the square root of its mass first.
The input direction is normalized internally. It should already be free
of rigid translations and rotations for a vibrational comparison.

```bash
python benchmarks/dlpno_selection_curvature.py molecule.xyz vector.txt \
    --basis cc-pvdz --steps .0005 .001 --levels normal tight very_tight
```

The RHF solution at each point, frozen core, RI basis convention, isotope
masses, step and direction are shared. The first level supplies the center
Boys orbitals. An optional `--anchor` is a selection compatible with that
level for tracking those orbitals. All levels screen freshly at the center
and replay their own choices at both displacements. The canonical control
uses PySCF DF-CCSD(T). Local calculations use iterative DLPNO-CCSD(T1).
This benchmark targets small systems where the canonical comparison fits.

For unit Cartesian direction **v**, the effective mass is
Σᵢ mᵢ ‖**v**ᵢ‖². The second central energy difference divided by this mass
and by the squared step gives the directional curvature in atomic energy
and length units per u. The JSON output reports the following quantities.

- `terms_cm2` contains signed contributions from RHF, MP2 correlation,
  CCSD correlation minus MP2 correlation, and triples. Their sum is
  `total_cm2`. The corresponding local minus canonical differences in
  `error_cm2` are additive. A change to the CC pair space can also change
  the triples contribution.
- `projected_cm` is the signed square root of the sum. A fixed direction
  need not be an eigenmode of other levels or geometries.
- `slope_hartree_per_bohr` measures the total energy derivative along the
  Cartesian unit vector. Recheck stationarity whenever a control changes
  the energy definition. Check multiple steps for cancellation and
  finite-displacement errors.

Two optional controls isolate occupied-orbital response while retaining
the changing RHF occupied subspace. `--transport` uses its closest
orthonormal frame to the center orbitals, without the additional Boys
rotation. The regular localization and overlap checks still run.
`--isolate-soft` also takes the matrix logarithm of the rotation from that
frame to the polished Boys orbitals. Project the skew generator onto the
center's lowest diagonally scaled Boys Hessian mode in unscaled rotation
coordinates. Exponentiating this component alone gives `_soft` and
exponentiating the remaining component alone gives `_rest`. The two
energies need not be additive. The sign of the selected eigenvector has
no effect. At a degenerate lowest curvature a single direction is
basis-dependent.

The `boys` record reports the scaled curvature, norm of the occupied
rotation derivative per bohr (one independent entry per orbital pair),
its squared projection fraction, and the normalized orbital shares in
the selected generator. A negligible derivative has no reported fraction.
These controls only characterize the local energy near one center. They
do not provide a path-independent optimization energy or a replacement
for the analytic Boys response.

## Planning CC PNO ranks from the center Boys curvature

`plan_cc_pnos` is an opt-in experiment for closed-shell iterative local MP2
and CC. Start with a center selection as in the first example. The driver
passed to the planner must have the same settings, atom order and coordinates.
The planner reuses the ordinary selection format and leaves its inputs intact.

```python
from electrolites.dlpno.adaptive_pno import plan_cc_pnos

plan = plan_cc_pnos(driver(0.), ref)
print(plan.scaled_curvature, plan.orbitals, plan.extra_rank)
print(plan.increases)  # ((i, j), old rank, new rank) per unique pair
branch = plan.selection
center = evaluate(driver(0.), branch, gradient=True)
plus = evaluate(driver(h), branch, gradient=True)
minus = evaluate(driver(-h), branch, gradient=True)
column = (plus.gradient - minus.gradient) / (2*h)
```

The trigger is a lowest diagonally scaled Boys Hessian eigenvalue below
`curvature_cutoff` (default 0.05). A single active occupied orbital has no
rotation and never triggers. Map the lowest mode back to a skew generator
A normalized to unit norm over independent entries. Assign orbital i
weight ½ Σⱼ Aᵢⱼ². Take the heaviest orbitals up to cumulative `coverage`
(default 0.95), including ties. The sign of the mode cancels. In a
degenerate lowest eigenspace this ranking can depend on the chosen vector.

A triggered plan replays iterative local MP2 once. It applies the existing
CC rank rule with `pno_cutoff=1e-8`, `trace=.999`, `energy=.997` to each
retained pair touching the selected orbitals. It keeps the larger of this
rank and the original CC rank within the existing MP2 space. Pair domains,
strong masks, MP2 ranks, PAO pivots and downstream TNO choices are fixed.
The ordinary replay guards still apply. Untriggered plans skip the MP2
solve. With `coverage=1.`, the same trigger includes every retained pair.
Extra rank counts dimensions summed over unique pairs. Measure cost separately.

Use the same plan for a complete stencil. An enlarged space changes the
energy and can move a minimum. For an endpoint check, call
`evaluate(endpoint_solver, ref, refresh=True)` to track the original Boys
orbitals and rescreen the original method, then call `plan_cc_pnos` on that
new selection at the endpoint and check the new gradient. Plain refresh
alone drops the plan. Changes reported by a frozen evaluation compare
proposed and retained choices, so intentional expansions can appear there
even when the evaluated ranks are identical across displacements.

The thresholds are exploratory. The trigger does not estimate a frequency
error or guarantee that switching between plans will be smooth. Append
`--adaptive` to the directional curvature benchmark to compare the first
requested level with `adaptive` and `all_pairs` at identical geometries.
The JSON `plans` field records the weights and individual increases.
Unchanged cases reuse the baseline. Reference energies, frequencies and
the displacement direction play no role in selecting the ranks.

### Checking the response of omitted pairs

With `plan_cc_pnos(driver(0.), ref, response_step=.001)`, a triggered
plan also runs two MP2 pilots at the same geometry. Rotate the occupied
frame by exp(±δA) with δ in radians. Replay the original ranks in each
pilot and measure the change of each CC PNO subspace. For AO columns U
and V orthonormal in overlap S, the speed estimate is

```text
R = V - U (Uᵀ S V)
v = sqrt(trace(Rᵀ S R)) / (2δ)
```

This estimate is invariant to internal rotations and signs of either
frame. The pilots use nonstationary rotations only for screening. All
energy and gradient evaluations use the usual stationary Boys response.
The pilots store both sets of AO columns and can be expensive in large
bases.

First count the squared speeds covered by the incident pairs. If coverage
is below 95%, include the remaining pairs with highest speeds up to 95%
of the total, including ties within 1e-6 relative speed. Inspect
`response_speeds`, `additional_pairs` and the actual `increases`. A
selected pair can already be at the target rank. Compare at least two
steps before interpreting a new system.

For the same comparison in the benchmark, pass `--response-step .001`.
This enables `--adaptive` and adds `joint` (supplement) and `response`
(projector criterion alone). Identical selections reuse the same
energies. A large subspace speed can come from a small occupation gap
and need not translate into a large energy error. Treat these settings
as diagnostic controls. Verify convergence against broader spaces and
check downstream rank compatibility. A split degeneracy still stops
replay.
