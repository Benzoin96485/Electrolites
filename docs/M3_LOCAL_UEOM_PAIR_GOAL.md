# Choosing Lambda domains for a fixed EOM observable

[Public interface](../electrolites/local_ueom_pair_goal.py) ·
[Derivatives and selection](../electrolites/_local_ueom_pair_goal.py) ·
[Independent tests](../tests/test_local_ueom_pair_goal.py) ·
[Archive](../benchmarks/data/local_ueom_pair_goal.json)

A small error in the ground-state bra can matter much more to one
spectral line than to another. `local_ueom_pair_goal` estimates
which omitted virtual directions affect a specified observable.
The EOM roots and the paired ground-state amplitudes stay fixed.
The target may be a single signed Dyson residue, a signed neutral
oscillator strength or a weighted sum of observables on one root set.

```python
from electrolites import local_ueom_pair as pair, local_uee_pair as ee
from electrolites import local_ueom_pair_dyson as dy
from electrolites import local_ueom_pair_goal as goal

ref = pair.from_dlpno(solver)
p = pair.Problem(ref, 'EA', mode='projected')
roots = p.solve_local(ref.local_space('beta', sector='EA'), 2,
                      check_full=True, window_gap=1e-7)
bra = dy.solve_lambda(ref, mode='projected')
step = goal.estimate(bra, roots, weights=[1., 0.], mode='projected')
print(step.value, step.linear_shift, step.linear_bound, step.full_residual)

neutral = ee.Problem(ref, mode='projected')
x = neutral.solve(neutral.local_space(), 3, left=True,
                  check_full=True, window_gap=1e-7)
path = goal.refine(ref, x, weights=[1., 1., 0.], target=1e-8, add=3,
                   coverage=.9, max_steps=8, max_size=2*bra.space.size,
                   warm_start=True, mode='projected')
for item in path.steps:
    print(item.bra.space.size, item.full_residual, item.dual_residual,
          item.value, item.linear_shift)
print(path.converged, path.warnings)
```

The first example weights the lowest beta attachment. The second
follows the sum of the first two neutral strengths. Use
`weights=None` to sum over all supplied roots. Use the same
occupied and active virtual frames for all steps. The optional
`space` specifies the initial Lambda space. By default it inherits
the strong-pair frames. Charged roots can be reduced or expanded.
Both left and right roots must be present and biorthogonal.

`Step.values` and `Step.value` are the uncorrected per-root values
and their weighted sum. `linear_shift` estimates the change in the
sum from one [external Fock step](M3_LOCAL_UEOM_PAIR_RESPONSE.md).
The convergence flag requires the full physical Lambda residual
to meet `target`. Assess the EOM full residual separately. Neither
the shift nor the selection score tests convergence.

## Retained dual equation

Use the physical fixed-\(T\) operator \(K=\bar H-E\) in the
active singles and doubles determinants. The unrestricted pair
frames define an isometry \(P\) into the complete active basis.
Let \(Q\) span its orthogonal complement. The retained solution
\(x\), omitted residual step \(u\) and induced solution \(z\)
satisfy

\[
 A=P^T K^T P,\quad A x=-P^T b,\quad
 u=-Q\,{\rm diag}(d)^{-1}Q^T(b+K^TPx),\quad
 A z=-P^T K^T u .
\]

The denominators \(d\) use the same split virtual Fock blocks,
localized occupied diagonal elements, independent spin wedges and
rectangles as the [external model](M3_LOCAL_UEOM_PAIR_RESPONSE.md).
A gap at or below `min_gap` (default 0.01 Eh) is an error.

For \(J=\sum_k w_k J_k\), evaluate \(g=\partial J/\partial\lambda\)
at \(\lambda=Px\). Solve the dual system once and define

\[
 A^T v=P^Tg,\quad h=g-KPv,\quad
 \Delta J_{\rm lin}=g^T(u+Pz)=h^Tu .
\]

The retained projection of \(h\) vanishes to the dual solve
tolerance. The forward action includes the product of dual singles
with the reference singles residual. Omitting that disconnected
product would change \(v\) and \(h\) at nonstationary \(T\).
The actual solver scales the dual right-hand side by \(1/\|g\|\)
before GMRES, then returns the unscaled `dual`. `dual_residual`
refers to the normalized solve.

For each independent spin pair \(p\), `pair_shifts` stores
\(h_p^T u_p\) and `pair_bounds` stores
\(\|Q_p^T h_p\|\,\|u_p\|\). The sum of the latter is
`linear_bound`. It bounds the magnitude of the linear Fock
prediction only. The true truncation error can exceed it.
`pair_sensitivity`, `pair_residual` and `pair_external` report the
omitted dual, bra residual and external amplitude norms. `pair_gaps`
and `strong` report the minimum omitted denominator and reference
classification. All arrays follow `step.bra.space.pairs`. Norms
count each independent determinant once.

## Analytic sources

For charged roots only the ground-bra Dyson field varies with
\(\lambda\). The source is the derivative of this field contracted
with the other Dyson amplitude. The IP contraction replaces the
charged virtual probe by \(c_a-\sum_i c_i t_i^a\), while EA uses
\(c_i+\sum_a c_a t_i^a\) on the occupied leg. Differentiating the
[spin-pair fields](M3_LOCAL_UEE_PAIR.md#fixed-t-bra-and-fields)
contracts the right singles, spectator amplitudes and one ground
doubles strip at a time. The signed residue is affine in \(\lambda\),
so the dual prediction equals the combined external and induced
residue change for the model.

For a neutral root define \(O=(2\omega/3)\sum_\alpha
\mu_{k0,\alpha}\hat\mu_\alpha\), using the fixed reverse transition
dipole, and let \(G\) be the active singles and doubles column of
\(\bar O|0\rangle\). The [forward transition](M3_LOCAL_UEE_PAIR_DENSITY.md)
uses \(r_0=-\lambda^T R\). With dots denoting differentiation of
\(G(T+\eta R)\) at \(\eta=0\), the two source blocks are

\[
 g_1=\dot G_1+r_0 G_1-(\lambda^T G)R_1,\qquad
 g_2=\dot G_2+r_0 G_2-(\lambda^T G)R_2+(R_1G_1)_2 .
\]

Here \((R_1G_1)_2\) is the antisymmetrized doubles part of the
operator product. The implementation first transforms \(O\) with
\(T_1\). Its occupied-virtual block contracts one strip of \(T_2\)
in \(G_1\), and its particle and hole blocks act on both legs of
\(T_2\) in \(G_2\). Differentiating those terms gives the action
on \(R_1,R_2\). For a finite \(\delta\lambda=u+Pz\), the exact
additional quadratic term is
\(-(\delta\lambda^TR)(\delta\lambda^TG)\). Use
`local_ueom_pair_response.estimate` for the finite change.

## Selection and safeguards

Split each omitted amplitude and dual block into three rectangles
by retained and discarded particle legs. These correspond to the
first leg outside, the second leg outside and both outside. For
one rectangle let \(U\Sigma V^T\) be the SVD of the external Lambda
step and let \(H\) be the corresponding rectangle of \(h/\|g\|\).
Assign a nonnegative directional weight

\[
 s_j=\sigma_j\bigl(|(U^THV)_{jj}|+\eta\sigma_j\bigr),
 \qquad \eta=\text{floor}.
\]

The first term follows the absolute contribution of a singular
direction to the normalized objective. The positive amplitude
term (default 0.01) keeps directions that carry little observable
weight. A zero gradient selects by amplitude alone. The reported
signed shift and bound do not include that floor.

* In a repeated singular subspace \(I\), use
  \(\|(U^THV)_{II}\|_F/\sqrt{|I|}\) in place of the diagonal probe.
  This yields the same score under an arbitrary rotation of a
  degenerate singular basis. Adjacent singular values are grouped
  within relative \(10^{-10}\) or matrix roundoff.
* Replace \(\Sigma\) by \({\rm diag}(\sqrt{s})\) for the direction
  search. Scale a doubly discarded rectangle by \(1/\sqrt{2}\)
  because it contributes on both missing legs. Restore equal-spin
  skew symmetry. On each leg, project out the retained frame and
  take the leading particle singular vectors of this weighted block.
* Before forming scores and before retaining ties, discard numerical
  zero modes at or below
  \(\max(10^{-13},32\,\epsilon_{\rm mach}\,n\,\sigma_{\max})\),
  where \(n\) is the larger dimension of the corresponding matrix.
  Candidate weights are squared singular values after projection.
* `add` gives the nominal per-leg increment. An empty equal-spin
  block needs two directions. An empty opposite-spin block needs
  both legs. Activation and the per-leg boundary include all tied
  directions within relative `tie_tol`, default \(10^{-8}\).
  Combine candidates over pairs in descending weight until reaching
  `coverage` of the candidate weight, including boundary ties.
* `max_size` is a hard limit on the number of independent Lambda
  determinants, including singles. The algorithm keeps the longest
  leading sequence of complete weight groups that fits. It may
  leave unused space. An undersized starting budget raises an error.
  The existing `dy.refine_lambda` supports the same budget.
  Pass `keep_multiplets=True` there for the same treatment of
  per-leg ties. Its original strict per-leg cap remains the default.
* If two supplied energies are within `resolution` (default
  \(10^{-7}\) Eh) and have different weights, the target depends
  on the root basis. The solver rejects it by default. It also
  rejects an unresolved selected upper boundary reported by the
  EOM probe or a selected oblique root projector norm above \(10^6\).
  `allow_sensitive=True` returns the corresponding warnings.
  Equal-weight unresolved groups report the ambiguity of individual
  components. For an exact degeneracy the group sum is invariant
  under reciprocal changes of basis.
* `selection_gap` measures separation from differently weighted
  supplied roots, and includes the upper window gap when available
  and selected. `root_condition` gives the product of Euclidean left
  and right norms for each supplied root. A missing upper probe
  triggers a warning if the highest root carries weight. A check
  within a computed window cannot exclude missing roots elsewhere.

## Cost

A step solves the retained physical Lambda system and its dual,
then streams omitted blocks of both actions. The right-hand sides
for all nonzero weights in the specified sum are combined before
the dual solve. The projected mode reuses the neutral links across
the two systems. With `warm_start=True` each solve starts from the
previous solution projected into the enlarged space. The dual guess
uses the previous normalized convention.

The projected CuPy or Torch backend accelerates the connected
retained matrix products. GMRES, the disconnected term, source
assembly, full residuals, omitted blocks and SVD selection run
on the host. Selection adds dense virtual block decompositions
with cubic cost in the local virtual matrix dimension per pair.
Only the retained vectors, property data and selected frames
are kept across streamed pairs. Host scratch includes an occupied
amplitude strip and virtual matrices. No full omitted or canonical
doubles vector is needed for a reduced input. The optional
`max_size` controls vector length. Projected link memory also
depends on the retained pair shapes. Use `cache_mb` to bound it.

This approach is useful when a particular transition matters.
Every additional independently targeted line entails a separate
trajectory. Ordinary residual or amplitude selection can share
one bra across all observables and may be cheaper.

## Verification

The [H₅ tests](../tests/test_local_ueom_pair_goal.py) form the
1,024-dimensional Fock space and apply \(e^{\pm T}\), field
operators and the dipole explicitly. They differentiate all
observables with respect to every Lambda component, including at
an arbitrary nonstationary Lambda. The same checks run with
\(T_2\) scaled by 0.8. Direct and projected actions of \(K\), source
components, dense dual solves and contributions from an independent
orthogonal complement agree within \(3\times10^{-12}\). Other tests
exercise origin shifts, reciprocal left and right scalings,
singular directions, hard budget boundaries, empty blocks,
zero gradients, incompatible roots, small denominators and a ban
on global coordinate expansion.

### Fixed determinant budgets

The [benchmark](../benchmarks/local_ueom_pair_goal.py) freezes
one core orbital and uses def2-SVP-RI, identical initial frames
and identical double-precision EOM vectors for all selectors.
For each of the four
[fixed-amplitude references](M3_LOCAL_UEOM_PAIR_RESPONSE.md)
there are eleven targets. They comprise two roots of IP and EA in
each spin channel and three neutral roots. An extra EOM root probes
the upper gap. The reference properties use PySCF 2.13.0 full
Lambda at the same \(T\), independent dense Dyson products and
polarization of the UCCSD density. The [archive checks](../tests/test_local_ueom_pair_goal_archive.py)
compare these targets with a separate calculation and the charged
dual shifts with the independent induced-response route.

All selectors use `add=3`, `coverage=.9`, `tie_tol=1e-8`, tied
directions, warm starts, at most eight solves and the same hard
determinant budget within a row. Dimensions can differ slightly
because only complete candidate groups fit. Each targeted line
uses its own choice of retained frames. The last two columns
count how many of the eleven lines have a smaller absolute error
than each common-bra baseline.

| System | Cap | Targeted dimensions | Residual dimension | Amplitude dimension | Better than residual | Better than amplitude |
|---|---:|---:|---:|---:|---:|---:|
| NH₂ 6-31G QRO | 800 | 796–800 | 793 | 797 | 9 | 8 |
| CH₂ 6-31G QRO triplet | 440 | 434–440 | 434 | 435 | 8 | 7 |
| NH₂ def2-SVP QRO | 4,500 | 4,484–4,499 | 4,488 | 4,490 | 10 | 8 |
| NH₂ def2-SVP ROHF | 4,500 | 4,486–4,499 | 4,488 | 4,492 | 10 | 10 |

Over the 44 comparisons the median absolute error ratio of targeted
to amplitude selection is 0.456. The median relative to residual
selection is 0.138. These are repeated lines from a small number
of references. The ratios are sensitive to extremely small baseline
errors. With NH₂ 6-31G, the third neutral strength error falls
from \(3.00\times10^{-5}\) to \(2.08\times10^{-7}\) against the
amplitude selector. In the same molecule the first alpha-IP residue
error grows from \(2.64\times10^{-6}\) to \(2.65\times10^{-5}\),
both at dimension 797. The initial second alpha-IP model bound
is 0.00558 while the actual error is 0.00732.

None of the capped calculations meets the \(10^{-8}\) Eh
Lambda target. Their retained equations do satisfy the
\(10^{-10}\) Eh tolerance. The following table reports actual
full residuals in Eh. CPU times are single two-thread measurements
in seconds, excluding fixed EOM roots and reference controls. The
amplitude time includes property checks for all eleven lines at
every step. The targeted time is the median per line, including
the dual solves and scoring. The targeted calculations leave
larger full residuals in all four cases.

| System | Amplitude residual | Targeted range | Amplitude time | Targeted time |
|---|---:|---:|---:|---:|
| NH₂ 6-31G | .00828 | .01230–.03979 | 2.22 | 3.14 |
| CH₂ 6-31G | .01826 | .02495–.08148 | 1.72 | 2.11 |
| NH₂ def2-SVP QRO | .01217 | .02019–.03036 | 3.09 | 4.12 |
| NH₂ def2-SVP ROHF | .01223 | .02029–.03373 | 2.91 | 4.16 |

Three uncapped controls continue until the full equation passes.
NH₂ 6-31G beta-EA root 1 reaches 1,169 / 1,199 determinants,
\(4.11\times10^{-9}\) Eh residual and \(5.02\times10^{-14}\)
absolute residue error. CH₂ neutral root 3 reaches 891 / 905,
\(7.08\times10^{-10}\) Eh and \(5.62\times10^{-13}\) absolute
strength error. NH₂ def2-SVP QRO beta-IP root 1 needs all 6,292
determinants, with residual \(2.11\times10^{-11}\) Eh and residue
error \(7.91\times10^{-13}\). Tight full convergence can eliminate
most of the compression. These comparisons isolate Lambda error.
The inherited EOM vectors themselves have significant full residuals.

### Degenerate states and tied virtuals

In triplet NH at 1.035 Å, 6-31G, the first two neutral roots have
energy 0.1590538487 Eh. Roots 4 and 5 have energy 0.4062708823 Eh.
Each pair is transformed by the nonorthogonal matrix
\(\left(\begin{smallmatrix}1.5&-0.8\\0.1&0.65\end{smallmatrix}\right)\)
on the right rows and its inverse transpose on the left. The
objective sums the two strengths with equal weights.

A development control imposed a hard per-leg cut at three modes
even for ties. For the first cluster the alpha-beta block with
zero-based holes (1, 0) had third and fourth singular values both
0.00991088, equal in squared weight to within \(2\times10^{-15}\)
relative. Keeping just one changed a virtual projector by 0.110
in maximum absolute entry under the root transformation. Including
the tied boundary increases the second space from 183 to 190
determinants. In the archived five steps the first cluster uses
136, 190, 247, 330 and 362 determinants. The second uses
136, 163, 223, 286 and 319. All transformed projectors agree within
\(3.1\times10^{-11}\). The checks compare subspaces and sums,
since individual vectors in a degenerate eigenspace can rotate.

The [A100 tests](../tests/test_local_ueom_pair_goal_gpu.py) compare
projected CuPy and Torch actions with the host. Four NH₂ solves
per spin channel reproduce dimensions 655, 664, 690, 712 for the
second alpha-IP residue and 655, 667, 762, 798 for the first beta-EA
residue. The largest absolute projector discrepancy is
\(3.06\times10^{-14}\), with observable differences at most
\(1.12\times10^{-16}\). Using the transformed NH root basis on
the device and the original basis on the host gives the same
five dimensions for the first cluster. The maximum projector and
strength-sum differences are \(1.53\times10^{-12}\) and
\(2.69\times10^{-15}\), respectively.

These are independent fixed-root diagnostics and a selection
heuristic in Electrolites. Their validation uses the equations
above. Any identification with a published or ORCA internal
DLPNO, bt-PNO or STEOM selection procedure would require the
corresponding method definitions and separate external controls.

## Reproduction

```sh
python -m benchmarks.local_ueom_pair_goal --out /tmp/spin-goal.json
python -m pytest -q tests/test_local_ueom_pair_goal{,_archive}.py
python -m pytest -q tests/test_local_ueom_pair_goal_gpu.py
```

Entries under `residual` and `amplitude` contain one error row per
step in the order of `labels`. The remaining line names use
one-based indices. Errors are signed retained values minus the
full-Lambda reference. Shifts predict the change towards that
reference, so a successful prediction cancels the signed error.
The recorded `full` arrays are absolute Lambda residual norms.
`eom_residual` and `window_gaps` pertain to the separate fixed-root
calculations. `complete` records uncapped checks. The `nh` record
stores equal-weight cluster results separately.
