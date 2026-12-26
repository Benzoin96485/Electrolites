# External determinants of spin-conserving pair EE-EOM-UCCSD

See [orbital multiplets](M3_LOCAL_EOM_MULTIPLETS.md) for the optional
root window check, interaction matrix, subspace overlaps and coverage ties.

The [open-shell neutral solver](M3_LOCAL_UEE_PAIR.md) can evaluate
omitted-pair residuals, a diagonal Fock estimate and a small effective
matrix for the requested roots. These diagnostics and a corresponding
amplitude-based expansion are optional. The underlying Jacobian uses
the original fixed ground amplitudes, including the chosen weak-pair
completion. This is an Electrolites model. Equivalence to an ORCA or
published domain or energy correction has not been established.

```python
from electrolites import local_ueom_pair as pair, local_uee_pair as ee

ref = pair.from_dlpno(solver, missing='mp2')
p = ee.Problem(ref, mode='projected', batch_mb=128.)
sp = p.local_space()
x = p.solve(sp, 2, estimate=True)
z = x.external
print(x.energies, x.full_residual, z.right_residual, z.left_residual)
print(z.shift, z.bound, z.minimum_gap, z.warnings)
print(z.pair_shifts[:, z.strong].sum(axis=1))
print(z.effective, z.spectrum)

path = p.refine(sp, 2, weight='amplitude', add=3, coverage=.9,
                max_steps=16, target=1e-4)
print(path.converged, path.warnings)
for step, match in zip(path.steps[1:], path.matches):
    print(step.space.size, step.energies, match.order, match.scores, match.accepted)
```

* `estimate=True` requests both sides, complete residual checks
  and the separate estimate. With existing paired roots on the same
  reference, use `p.estimate(roots)`. The default `solve` does no
  external work. Estimated shifts never enter `energies`,
  `total_energies`, transition properties or stopping conditions.
* `weight='residual'` keeps the existing domain ranking.
  `weight='amplitude'` in `refine` enables the estimate at each step
  and ranks omitted first-order amplitudes on the right and left.
  Both sides must meet the raw complete residual tolerance.
* The second axis of every pair table follows `space.pairs`.
  A key `(s,t,i,j)` labels independent occupied spin pairs with
  alpha 0 and beta 1. `strong` identifies pairs classified as strong
  in the ground reference, even after enlargement. `pair_shifts`
  includes omitted virtuals of those pairs as well as contributions
  from entire missing blocks. Particle domains may differ on the two
  legs of an unlike-spin pair.
* `pair_gaps` and `minimum_gap` use Hartree. A complete block has
  infinite separation and zero contributions. Any omitted denominator
  at or below `min_gap` (default 0.01 Eh) raises with the spin pair
  and one-based root label. No shift or clipping is applied. Unweighted
  enlargement without estimation remains available.
* `path.matches` keeps energy order and reports zero-based candidate
  indices. A large cosine alone does not identify a member of a
  degenerate multiplet. To compare root groups, call
  `x.subspace_cosines(y, [0, 1], [2, 3], left=True)`. Use equal-size
  spans on one reference and omit the second index list for identical
  positions. The function reports the singular values of the overlap
  between orthonormalized determinant spans, using reduced projections.
  The minimum tests whether the entire span is represented.

## Model in the independent determinant metric

Write \(P\) for the isometric embedding of the retained space and
\(Q\) for orthonormal columns spanning the complement. All active
singles are retained. For right and left columns of \(P^TJP\) with
\(L^TR=I\), the external residuals and approximate amplitudes are

\[
 Y_k=Q^TJP R_k,\qquad Z_k=Q^TJ^TP L_k,
 \qquad U_k=(\omega_k I-D)^{-1}Y_k,\qquad
 V_k=(\omega_k I-D)^{-1}Z_k .
\]

\(D\) approximates \(Q^TJQ\) by a symmetric spin Fock sum. For an
occupied spin pair \(i_s,j_t\) keep the localized occupied diagonal
\(h_i^s,h_j^t\). Diagonalize the virtual Fock matrix separately in
each retained span and its orthogonal complement. In that basis,

\[
 D_{ab}=\epsilon_a^s+\epsilon_b^t-h_i^s-h_j^t .
\]

Retain in \(Q\) every combination except the retained–retained block.
For \(s=t\) work only with \(i>j\) and \(a>b\). A zero- or one-vector
equal-spin frame contains no doubles. For \(s\ne t\) use the full
alpha–beta rectangle. There are no extra spin or pair multiplicities.
The raw complete checks include the small retained residual.
`right_residual` and `left_residual` report \(\|Y_k\|/\|R_k\|\)
and \(\|Z_k\|/\|L_k\|\) on the omitted subspace. `right_norm`
and `left_norm` are the analogous first-order amplitude norms.

For pair \(p\), the diagonal shift and model bound are

\[
 \delta_{kp}=Z_{kp}^T U_{kp},\qquad
 b_{kp}=\sqrt{(-Y_{kp}^T U_{kp})(-Z_{kp}^T V_{kp})}.
\]

The positive denominator test enables Cauchy–Schwarz in the inverse
gap metric. This bounds \(|\delta_{kp}|\) for the specified model
only. Summing the two pair arrays gives `shift` and `bound`. The
implementation unit-normalizes each residual before contraction and
restores the biorthogonal product in the shifts and bounds.

## Couplings in a near-degenerate window

Eliminating the external block perturbatively gives a right wave
operator with columns \(U_k\). Its second-order effective matrix is

\[
 H^{\rm eff}_{ik}=\omega_k\delta_{ik}+Z_i^T U_k .
\]

Each column uses its own unperturbed energy. On an exact degenerate
span a basis change \(R\mapsto RC,\ L\mapsto LC^{-T}\) transforms
the matrix by \(C^{-1}H^{\rm eff}C\). The spectrum is invariant,
while individual diagonal shifts can change. For unequal roots
this is a state-dependent approximation to the Schur complement.
The matrix omits interactions with other retained roots outside the
requested window and omits higher-order terms. A crossing or a level
near a window boundary warrants a wider solve.

`effective` is real but generally nonsymmetric. `spectrum` keeps
complex values in ascending order of real part and does not assign
root identities. `warnings` identifies imaginary parts above
\(10^{-9}\) Eh, near-degenerate input pairs within \(10^{-7}\) Eh,
overlap of diagonal shift bounds, and exchanges of the ordering
indicated by the diagonal estimates. The projected eigensolver
itself requires real roots. The full-space limit gives a diagonal
matrix of the solved energies.

### Selection and memory

For amplitude selection, assemble the estimated amplitudes of one
pair, unpack the antisymmetric particle wedge if needed, rotate the
two legs back, and pass the stack to the
[usual residual SVD](M3_LOCAL_UEE_PAIR.md#numerical-and-memory-controls).
Each tied group within \(10^{-9}\) Eh of its lowest member first
receives separate orthonormalizations of the unit-normalized right
and left rows. Apply the same row transforms to their estimated
amplitudes during selection only. For exact ties this removes changes
of candidate weights caused by a nonorthogonal root basis. An exact
tie cut by the per-leg rank cap can still leave a nonunique particle
span. Root degeneracy and individual-vector acceptance are separate
from the raw residual stopping test.

Only one target pair enters the Fock model at once. Its workspace
scales as \(O(n_r v^2)\) for \(n_r\) roots and maximum spin virtual
dimension \(v\). The model keeps \(O(n_r n_{\rm pair}+n_r^2)\)
scalars, plus at most one complete Fock rotation per spin for empty
or full frames. The tie orthonormalization uses an SVD of a short
stack of retained vectors. Adaptive selection additionally stores
shortlisted virtual directions. The full target sweep, Fock model,
diagnostics and selection run on the host, including when retained
actions are on the GPU.

## Degeneracy and a crossing in NH

NH at 1.035 Å, with a triplet QRO reference and six spin-conserving
roots, gives two degenerate orbital doublets in a single \(M_s\)
sector. Use `tie_tol` to keep candidate weights within a relative
tolerance of the coverage threshold, after the per-leg cap. It does
not change the criterion used to identify tied eigenvalues. The
default \(10^{-12}\) preserves the existing selection rule.

With `weight='amplitude'`, `add=3` and `coverage=.9`, the first two
enlargements take 136 to 163 to 246 dimensions. At the third
coverage boundary, the next directions for equal-spin alpha
pairs \((3,0)\) and \((2,0)\) had squared weights
0.00015138933331694025 and 0.0001513893332980931 on replaying
the complete action. Their relative difference is about
\(1.24\times10^{-10}\). Selecting the higher one alone temporarily
splits both doublets. `tie_tol=1e-8` retains one extra direction,
adding three determinants. The change leaves all ground amplitudes,
root tolerances and the per-leg cap fixed.

| Third enlargement | Size | Splitting of first doublet | Splitting of second doublet | Maximum full residual |
|---|---:|---:|---:|---:|
| Default | 379 | 1.78e−7 | 1.23e−4 | 0.0406363 |
| `tie_tol=1e-8` | 382 | 6.54e−13 | 2.89e−14 | 0.0406304 |

All energies and residuals are in Eh. The tracked groups are the
initial roots 1–2 and 4–5. Group membership was obtained from
maximum-overlap assignments to the initial roots. No individual label
within a doublet was assumed reliable. The smallest principal cosine
over both sides and groups stayed above 0.978 throughout. The larger
tolerance kept both splittings below \(7\times10^{-13}\) Eh over
all eight projections of this run. The result is conditional on
basis, root window, rank cap, convergence and floating-point details.
A cap or a truncated window can still cut a symmetry group.

The initial third level is 0.39741003 Eh and levels 4–5 are
0.40627088 Eh. Their respective diagonal shifts are −0.02096065
and −0.03736090 Eh, which reverse the order. The estimated coupled
spectrum also places the doublet first. On the first enlargement
root 3 matches root 5 with a score of 0.987. At the complete limit,
the original isolated state is again third at 0.34114273 Eh and
the doublet lies at 0.35466032 Eh. The isolated state has a direct
initial-to-complete overlap score of 0.816. The sixth root has only
0.521, so the initial assignment to that full-space level is
unresolved. The model is a diagnostic for possible exchanges, with
no guarantee of the final ordering.

## Full-space and strong-pair controls

Run `python -m benchmarks.local_uee_pair_external --all-dense`
to reproduce the [canonical controls](../benchmarks/data/local_uee_pair_external.json).
Omitting `--all-dense` skips the two 6292-column matrix constructions
while still evaluating the independent right action. The
[benchmark](../benchmarks/local_uee_pair_external.py) uses PySCF
2.13.0, two CPU threads, def2-SVP-RI factors, one frozen core,
`T_CUT_PAIRS=0.004`, `T_CUT_PNO=1e-4` and MP2 weak-pair completion.
All differences are in Eh at identical fixed \(T\) within each row.
The following two-root cases compare maximum absolute energy errors
against a complete active determinant projection. All individual
initial-to-complete matches are accepted.

| Reference | Local / full | Local error | Error of estimated spectrum |
|---|---:|---:|---:|
| NH₂ QRO, 6-31G | 655 / 1199 | 0.016019 | 0.005089 |
| CH₂ triplet QRO, 6-31G | 148 / 905 | 0.038455 | 0.017404 |
| NH₂ QRO, def2-SVP | 2352 / 6292 | 0.013110 | 0.003240 |
| NH₂ ROHF, def2-SVP | 2352 / 6292 | 0.013108 | 0.003243 |

In NH₂/6-31G, 15 of 21 independent spin pairs are strong.
On the second root, omitted virtuals of those pairs account for
−0.003963 of the −0.010930 Eh diagonal estimate. On the first root
they account for −0.000726 of −0.007287 Eh. Both def2-SVP cases
classify **all** 21 pairs as strong. Omitting whole weak blocks cannot
explain either def2-SVP error. On the second QRO root the norms of
the omitted right and left residuals are 0.180009 and 0.202300 Eh.
The model bound of 0.009980 Eh for that root is smaller than its
actual local error of 0.013110 Eh.

After two enlargements with `add=3` and `coverage=.9` the measured
retained-space results are as follows. Errors below use the actual
solved energies throughout.

| Reference | Residual size | Error | Amplitude size | Error |
|---|---:|---:|---:|---:|
| NH₂ QRO, 6-31G | 737 | 6.60e−4 | 742 | 3.74e−4 |
| CH₂ triplet QRO, 6-31G | 298 | 3.93e−3 | 278 | 2.09e−3 |
| NH₂ QRO, def2-SVP | 3504 | 4.92e−4 | 3351 | 4.49e−4 |
| NH₂ ROHF, def2-SVP | 3504 | 4.92e−4 | 3354 | 4.47e−4 |

The two rankings can reach a given accuracy at different sizes.
The first enlargement of triplet CH₂ has 179 determinants either
way. Amplitude selection lowers the largest energy error there
from 0.01405 to 0.01092 Eh, while the maximum full residual increases
from 0.12965 to 0.13582 Eh. All runs continued until both raw
residuals were below \(10^{-4}\) Eh. In the NH₂ QRO def2-SVP run the
two paths both reached the complete 6292 coordinates in nine
enlargements. Timings for the paths including estimates were
23.3 s with residual ranking and 24.2 s with amplitude ranking.
The first 2352-coordinate check cost 0.348 s for the raw sweep and
0.358 s with the model, using median times over three prepared calls.
The incremental traced host peaks were 890872 and 898453 bytes,
excluding projected setup, native workspaces outside the Python
allocator and the independent dense control.

## Validation

The [small determinant tests](../tests/test_local_uee_pair_external.py)
construct the H₅ Jacobian in a 1024-dimensional Fock space and an
independent split-Fock Kronecker sum, project both with an explicit
null-space basis, and vary the coupling to check the curvature.
They include scaled nonstationary \(T_2\), empty and partial particle
frames, a controlled exactly tied root block, a nonorthogonal basis
change, a synthetic pair of imaginary effective levels, a zero-overlap
guard and rejection at the gap threshold.

For all five molecules and reference choices the archived controls
apply PySCF's canonical spin-conserving operator to every basis vector.
They diagonalize the resulting matrix and independently form both
omitted residuals and the effective matrix by direct pair solves in
the unsplit particle coordinates. The largest absolute differences
were \(1.12\times10^{-12}\) Eh for the complete-space roots,
\(1.64\times10^{-15}\) Eh for the initial omitted residual norms,
\(9.11\times10^{-17}\) Eh for individual pair shifts and
\(3.34\times10^{-16}\) Eh for the effective matrix elements.

The [A100 checks](../tests/test_local_uee_pair_external_gpu.py)
use projected CuPy or PyTorch graph actions. The NH₂/6-31G
amplitude path gave dimensions 655, 680 and 717 in each backend
with `add=2`. On NH with `tie_tol=1e-8` both devices and the host
selected the same first four spaces, 136, 163, 246 and 382, including
checks of the actual retained projectors. Maximum differences in
the effective eigenvalues were below \(4\times10^{-14}\) Eh across
these comparisons. One-thread and two-thread replays of NH and both
NH₂ def2-SVP references recover the same initial estimated spectra
and complete spectra to \(10^{-8}\) Eh.
