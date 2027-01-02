# Skala 1.1 adiabatic Casida gradients and permanent dipoles (A04)

The [molecular Skala driver](M6_SKALA.md) can differentiate isolated
roots of the [full Casida equations](M6_SKALA_RESPONSE.md#full-casida-equations-and-dynamic-polarizability)
for RKS singlets, RKS triplets and spin-conserving UKS. The reported
derivatives include orbital relaxation and the de-excitation amplitudes.
They test the response equations of the given functional. They provide
no assessment of its accuracy against measured spectra.

[Relaxed AO densities](M6_SKALA_STATE_DENSITY.md) give the response to
general one-electron operators and separate orbital relaxation from
the change of populations.

## API

```python
import os
from pyscf import gto
from electrolites import skala

mol = gto.M(atom="O 0 0 0; H .961 0 .015; H -.251 .927 -.06", basis="def2-svp")
mf = skala.ks(mol, os.environ["ELECTROLITES_SKALA_CPU"], level=3)
mf.conv_tol_grad = 1.e-7
mf.kernel()
assert mf.converged

td = mf.TDDFT()                     # also mf.CasidaTDDFT()
td.singlet = True                   # False for a triplet. Leave unset for UKS.
td.conv_tol = 3.e-7
td.kernel(nstates=3)
driver = td.nuc_grad_method()       # also td.Gradients()
result = driver.kernel(state=1, with_dipole=True, return_info=True)
print(result["gradient"], result["excitation_gradient"])
print(result["dipole"], result["difference_dipole"], result["deexcitation"])
```

Indices are one-based. `driver.kernel(state=i)` returns the gradient
of $E_0+\omega_i$ in Eh/bohr. `td.relaxed_dipole(state=i)` computes
the permanent dipole of that excited state in atomic units without a
nuclear perturbation. Use `td.transition_dipole()` for the optical
transition moment. All components use the same origin at zero external
field. The result dictionary includes the positive de-excitation weight
`deexcitation`, $\sum_s\|Y_s\|^2$, and the same energy, residual and
gradient diagnostics as the [TDA driver](M6_SKALA_TDA_GRADIENTS.md).
Reuse one derivative driver for several roots to share the orbital
response solves.

## Derivative

For the real, density-only Skala kernel let $A=\Delta+B$ where
$\Delta$ is diagonal in canonical virtual–occupied energy differences.
The positive-frequency eigenvector $u=(X,Y)^T$ satisfies

$$
H u=\omega M u,\qquad
H=\begin{pmatrix} A&B\\B&A\end{pmatrix},\qquad
M=\begin{pmatrix} I&0\\0&-I\end{pmatrix},\qquad
u^T M u=1 .
$$

The vectors here contain both spins. For RKS, each of the stored
PySCF blocks is copied to both spins, with an opposite sign on the
second spin for triplets. The real symmetric generalized eigenproblem
makes $u^T H u$ stationary with respect to variations preserving the
indefinite metric. In a transported orthonormal MO frame $M$ is
constant, hence $\omega'=u^T H' u$ for a simple isolated root.

For each spin with occupied and virtual orbitals $O,V$, define
$W(C)=VC^T$ and $L(C)=OC$. The two AO densities for the stationary
Rayleigh quotient are

$$
\begin{aligned}
T &= \tfrac12\left[W(X+Y) O^T+O W(X+Y)^T\right],\\
Q &= W(X)W(X)^T-L(X)L(X)^T+W(Y)W(Y)^T-L(Y)L(Y)^T.
\end{aligned}
$$

The off-diagonal block $B$ couples $X$ and $Y$ in the transition
density. The diagonal orbital-gap term is $X^T\Delta X+Y^T\Delta Y$.
Consequently $Q$ has **no** cross terms. With the ground density $P$,
the [differentiated scalar](../electrolites/skala_tda_grad.py) is

$$
\omega = F[P]:Q + T:K[P]:T =
\left.\partial_z^2 E[P+zT+z^2Q/2]\right|_{z=0}.
$$

The derivatives of the orbitals, AO basis, moving grid, one-electron
integrals and Coulomb operator follow the
[TDA derivation](M6_SKALA_TDA_GRADIENTS.md#derivation). The verified
functional is differentiated through the full nonlocal computation.
All density-independent terms, including optional two-body D3(BJ),
contribute to $E_0$ alone and cancel from $\omega$. The implementation
checks the value of the scalar against the original frequency in Eh
before accepting a derivative.

## Root similarity

Full Casida amplitudes contain both forward and backward components.
They do not define a normalized single-excitation wavefunction.
`td.state_overlap(other)` therefore rejects full Casida roots. For
a second independently solved spectrum on the same ordered atoms,
use the following diagnostics.

```python
similarity, metric = td.state_similarity(other, return_metric=True)
match = td.follow_state(other, state=2, return_info=True)
print(match["state"], match["similarity"], match["margin"], match["metric"])
```

Let $D$ denote the matrix of [single-substitution determinant
overlaps](M6_SKALA_TDA_GRADIENTS.md#root-identity-and-safeguards)
including both spins, and primes label the second calculation. The
two signed matrices have components

$$
C_{ij}=\frac{X_i^T D X'_j+Y_i^T D Y'_j}
  {\sqrt{\left(\|X_i\|^2+\|Y_i\|^2\right)
               \left(\|X'_j\|^2+\|Y'_j\|^2\right)}},\qquad
G_{ij}= X_i^T D X'_j-Y_i^T D Y'_j .
$$

$C$ is a cosine in the direct sum of two determinant spaces, so
$|C_{ij}|\leq 1$. Its diagonal is unity within one calculation but
off-diagonal elements may be nonzero. $G$ is the identity within a
single solved spectrum. Its entries between spectra need not be
bounded by one. For example, take a unit vector $x$ and the two
unit-metric vectors $(x,0)$ and $(\cosh(t)x,\sinh(t)x)$. With $D=I$
and $t=0.6$ their $G$ entry exceeds 1.18, whereas $C$ is between 0.85
and 0.9. [The test](../tests/test_skala_response.py) exercises this
case as well as explicit determinant products between geometries.

The match uses $|C|$ and reports the signed $G$ for the selected pair
as `metric`. It enforces a unique match in both directions with
`min_overlap=0.8` and `min_margin=0.1` by default. Neither diagnostic
is a probability or a claim about nonadiabatic couplings. Include
neighbouring states, compare consecutive solutions and check the
actual gap. A match between endpoints alone cannot detect all
intermediate changes of character.

## Scope and failures

The [TDA guards](M6_SKALA_TDA_GRADIENTS.md#limits) on stale inputs,
rank, orbital gaps, translation, residuals and root ordering apply to
Casida as well. The root solver checks both $AX+BY-\omega X$ and
$BX+AY+\omega Y$. With the chosen normalization the corresponding left
eigenvector of $MH$ is $(X,-Y)^T$. The isolation check therefore scales
each residual norm by $\sqrt{\|X\|^2+\|Y\|^2}$ to account for increased
sensitivity near an instability. It rejects gaps at or below `min_gap`
or ten times the sum of the two scaled residuals. This is a local
diagnostic. It cannot guarantee the absence of missing roots in an
iterative solve. For dimensions up to 24, `min_static` uses the full
$A+B$ reconstructed by dividing the squared-frequency matrix by both
square-root gap factors. Unstable or singular spectra are rejected.

The full excitation space, an isolated positive root, and a converged,
stable zero-field ground state are required. There is no spin-flip
or frozen orbital window. Monitor spin contamination in UKS and check
the [angular grid](M6_SKALA_TDA_GRADIENTS.md#nh₂-orientation-dependence)
independently, as the third density derivatives can be much more
sensitive than the energy.

## Independent derivatives

The [displacement driver](../benchmarks/skala_tda_check.py) uses the
Microsoft CPU model at every geometry and electric field, diagonalizes
the doubled dense response matrix and evaluates overlaps from
determinants. Ground, excited total and excitation energy slopes are
compared separately. With grid level 0, two roots each for water
singlets, water triplets and unrestricted NH₂, and two basis sets, the
12 analytic results on CPU and A100 differed by at most
$3.52\times10^{-7}$ Eh/bohr in gradients and $1.58\times10^{-6}$ au
in dipoles, including excitation differences.

For each displacement use both signs and three step sizes. STO-3G uses
all three field and nine Cartesian directions, with $h=0.004$ au or
bohr. The def2-SVP run uses one normalized field and one normalized
geometry direction per molecule with $h=0.001$. The table gives maximum
absolute discrepancies across both devices and all three energy slopes.
The coarse Richardson estimate uses $h,h/2$ and the fine estimate uses
$h/2,h/4$.

| Basis | Displaced points | Min similarity | Gradient coarse / fine (Eh/bohr) | Dipole coarse / fine (au) |
| --- | ---: | ---: | ---: | ---: |
| STO-3G | 144 | .99953 | 1.92e-5 / 7.49e-5 | 1.30e-4 / 3.43e-5 |
| def2-SVP | 24 | .99915 | 1.09e-4 / 2.18e-4 | 1.84e-4 / 1.32e-4 |

Smaller steps can amplify numerical noise. The def2-SVP archive
also keeps two water field points at $\pm0.004$ au outside the
slope comparison. The second singlet's similarities near 0.990 and
0.988 fall below the 0.99 cut used for this check.

In the [water scan](../benchmarks/skala_tda_track.py) the field
increases in twelve equal steps to three times the crossing field
estimated from the initial dipoles. Consecutive assignments of states
2 and 3 stay in energy order with similarity above 0.97. Matching
directly to the initial states is ambiguous from factors 1 through
2, accepts only one at 2.25 and reverses both assignments at 2.5
through 3. Independent determinant contractions reproduce both the
similarity and signed metric to within $2\times10^{-14}$.

[ORCA 7.0.0](../benchmarks/data/skala_casida_grad_orca7.json) rejected
both `EnGrad` requests with `TDA false` and `IRoot 1` as incompatible
with Skala (status 25). Neither produced a gradient. This establishes
an input limitation for those runs and gives no numerical comparison.

## Reproduction

Use the [separate environments](M6_SKALA_HESSIAN.md#reproduction).
Run the first command with the Microsoft CPU package. Repeat the
first three commands with `--basis def2-svp --directional` and
distinct output names for the larger basis.

```bash
python -m benchmarks.skala_tda_check --casida --reference \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out microsoft.json
python -m benchmarks.skala_tda_check --casida \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out cpu.json
python -m benchmarks.skala_tda_check --casida --device cuda \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out cuda.json
python -m benchmarks.skala_tda_track --casida --device cuda \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out track.json
python -m benchmarks.skala_orca_tda_gradient --casida --orca "$ORCA_PATH/orca" \
    --work "$SCRATCH/skala-orca-casida" --out orca7.json
python -m pytest -q tests/test_skala_tda.py tests/test_skala_response.py
```

The [archive tests](../tests/test_skala_tda.py) use the
`skala_casida_grad_*.json` files under `benchmarks/data`. The live
derivative tests use the two checkpoint environment variables.
