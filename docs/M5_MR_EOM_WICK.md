# Multi-orbital SXD and the U exchange block

Use `sxd_equations="orca7"` in [MR-EOM](M5_MR_EOM.md) to select two
empirical conventions. They reproduce the ORCA 7.0.0 observables below.
The default still evaluates the explicit Kutzelnigg–Mukherjee (KM)
expression. Neither agreement with a second program nor a small residual
measures the physical error of the truncated effective Hamiltonian.

```python
from electrolites import mr_eom

# mc holds a solved real, restricted CAS reference.
opts = dict(level="U", ccpt=True, sxd_equations="orca7", tol=1e-10)
spec = mr_eom.kernel(mc, {0: 3, 1: 1}, **opts)
s = spec.steps[1]
print(s.residual, s.km_residual, spec.u_vertex, spec.e_tot)
# Hold every amplitude fixed and change only the outgoing exchange block.
comparison = mr_eom.kernel(mc, {0: 3, 1: 1}, u_vertex="outgoing", **opts)
print(comparison.e_tot - spec.e_tot)
```

## Which term changed

Use spin orbitals in this argument. Let $H$ be the retained KM
Hamiltonian after T and T†, with the two-virtual de-excitation block
zero. $Y=S+X+D$ has one virtual and one active creation and at least
one inactive annihilation. Braces denote KM normal ordering. At
quadratic order the expansion of $W^{-1}HW$ with
$W=1+Y+\{Y^2\}/2+\ldots$ is

$$
 K_2 = \tfrac12[H,\{Y^2\}]-Y[H,Y].
$$

Consider the normal-ordered two-body coefficient with one virtual
creation and three nonvirtual indices. In this sector the virtual
annihilation of $H$ has to contract with a virtual creation to its
right. Consequently $Y^2 H$ and $\{Y^2\}H$ cannot contribute. The
difference below lies wholly in the signed $-Y_L H Y_R$ term.

1. Expand the product of the three normal-ordered vertices. Include
   the fermionic permutation sign and the minus sign on the product.
   Contract the virtual annihilation of $H$ with the virtual creation
   of $Y_R$. The remaining external virtual is on $Y_L$.
2. Retain terms with at least one link between the two $Y$ vertices.
   Each contraction, including a cumulant, may touch at most **one**
   of $Y_L$ and $H$. A cumulant touching all three vertices is
   excluded. A four-leg link with three slots on $H$ and one on
   $Y_R$ is allowed.
3. The sum of these signed terms is $Q$. Use $K_2-Q$ for this
   block and its simultaneous exchange partner. Apply it for **all**
   nonvirtual creation labels, including the closed labels that do
   not belong to the projected amplitude equations.

For a one-electron $H$ vertex two further pair contractions or one
two-body cumulant remain. For a two-electron vertex the possibilities
are three pairs, or a pair and a two-body cumulant. A rank-three link
cannot meet the separation condition with the remaining vertex sizes.
The implementation uses spin sums over the per-spin one-body density
$d$, the hole metric $I-d$ and the opposite-spin connected two-body
density. The intermediate tensors in
[`SXDQuadratic`](../electrolites/_mr_eom_sxd.py) have at most four
indices. The [one-active-orbital reduction](M5_MR_EOM_SXD.md) remains
a fast path for a singly occupied spatial orbital.

The [independent spin-orbital test](../tests/test_mr_eom_wick.py)
enumerates contractions and signs before spin summation. It checks
both the **full** quadratic contribution against explicit particle
sectors and the **selected** terms against the spatial implementation.
It tests one, two and three active orbitals with nonzero cumulants and checks
the closed and active parts of the one-orbital reduction separately.
Other tests rotate the inactive, active and virtual orbitals and change
the algebra used to form the effective Hamiltonian.

At iterative SXD the modified coefficient enters every solve. The
reported `km_residual` is the maximum original residual at those same
amplitudes. In CCPT the estimate is fixed, so changing the coefficient
affects the subsequent operator only. None of these choices modifies
T, T† or the EKT denominators. The inverse expansion cited by
[Huntington, chapter 3](https://uwspace.uwaterloo.ca/items/8e294187-eb41-43f8-8468-a1e8781952fd)
can be checked directly in
[Demel, Datta and Nooijen, Appendix A](https://doi.org/10.1063/1.4796523).
Equations (A1)–(A5) give the recursion from $WG=HW$. Expanding
(A6)–(A9) to second order with the notation above gives

$
 \tfrac12 H\{Y^2\}-YHY+YYH-\tfrac12\{Y^2\}H=K_2.
$

This supports the full coefficient used by default. The simplification
after (A9) to an ordinary nested commutator relies on the absence of
contractions between the particular generators discussed there.
[Nooijen (1996), Eqs. (19)–(20)](https://doi.org/10.1063/1.470988)
also gives a projected equation consistent with this construction.
Neither derivation establishes the extra subtraction used in our
ORCA compatibility option. The numerical comparison constrains its
effect on these observables and leaves the internal ORCA derivation open.

## Isolating the U contribution

Let $v$ denote a virtual, $x,y$ active orbitals and $i$ a correlated
closed orbital. Use creation-first tensor indices. The input $V^-$ is
the Hermitian, vertex-symmetrized SXD operator. $V^+$ is the result
of the converged U transform before final symmetrization.
`u_vertex="midpoint"` replaces $V^+_{vxyi}$ by
$(V^-_{vxyi}+V^+_{vxyi})/2$ and sets the simultaneous exchange
partner $V^+_{xviy}$ accordingly. Hermitization and vertex averaging
then proceed as before. The block couples the 1h and 1p classes.
`u_vertex="outgoing"` leaves it alone. At U the default is midpoint
with `"orca7"` and outgoing with `"km"`. The switch is invalid for
sequences ending earlier.

The two choices have identical T, SXD and U amplitudes. On
state-averaged H₆/6-31G the outgoing block still leaves as much as
74.879 μEh in a CCPT root and 42.517 μEh in a CC root after adjusting
SXD. The midpoint gives maximum differences of 0.49 and 1.05 nEh.
This distinguishes a change at the final operator from a change of
the converged amplitudes. Other representations with identical
matrix elements in this restricted CI space cannot be ruled out.

## Numerical checks

The [direct-trace inputs](../benchmarks/mr_eom_traces.py) include
state-averaged H₆/6-31G with twelve correlated MOs. Its first CC
SXD residual is 0.023501698 Eh. The final SXD CC discrepancy falls
from 515.307 μEh with the default transformation to 1.19 nEh with
the selected rule. The CCPT discrepancy drops from 77.315 μEh to
below 0.6 nEh with no change in amplitudes. In the [spin and class
scan](M5_MR_EOM_CLASSES.md) the 32 multi-active SXD inputs give 128
roots within $9.30\times10^{-10}$ Eh, CAS roots within
$5.08\times10^{-10}$ Eh and reference weights within $4.94\times10^{-5}$.

[Multi-active archive](../benchmarks/data/mr_eom_wick_orca7.json) ·
The 88 principal decks cross 22 systems with CC and CCPT at SXD and U.
They include charged and neutral chains, singlet and doublet references,
both frozen and all-electron populations and CAS(2,3), (3,4), (4,3),
(2,4) and (5,4). Another 15 decks probe stopping thresholds in LiH
and H₈ CAS(2,2). The archive stores one common orbital frame per
successful system, verified against all its successful calculations.
A fresh PySCF CASCI calculation must reproduce the reference energy
before each series. The units are hartree for energies and residuals.

| ORCA 7.0.0 outcome | Inputs | Treatment |
|---|---:|---|
| Normal termination | 65 | 260 final roots and the corresponding CAS roots |
| CASSCF iteration limit | 4 | H₇ CAS(5,4), no MR-EOM reference |
| T iteration limit | 6 | LiH at `STol` of $10^{-11}$ and $10^{-12}$ |
| S iteration limit | 4 | H₈ CAS(4,4) and (4,3) |
| BLAS diagnostic at T iteration 0 | 24 | All twelve single-virtual cases, at SXD and U |

The maximum final-root difference is $3.815\times10^{-9}$ Eh. The T
energy differs by at most $4.20\times10^{-10}$ Eh. All 1,032 T, 992 S
and 408 U printed magnitudes agree within $5.01\times10^{-7}$, including
T singles. S residuals at iteration zero agree within
$1.75\times10^{-9}$ Eh and reference weights within $5.0\times10^{-5}$.
For S, the line `i -> w j -> a` corresponds to $Y_{awij}$.
The two U creation labels already follow tensor order. The printed
U pair count is triangular before the metric projection.

| CC reference | ORCA `STol` | Max CAS difference, nEh | Max final difference, nEh |
|---|---|---:|---:|
| H₈ CAS(2,2), SXD and U | 1e−9 | 5.326 | 3.815 |
| H₈ CAS(2,2), SXD and U | 1e−10 | 0.326 | 0.553 |
| LiH, T through U | 1e−9 | 17.167 | 1.837 |
| LiH, T through U | 1e−10 | 2.168 | 0.624 |

Using the tighter references for those duplicate inputs, the maximum
over all remaining CI comparisons is 0.923 nEh. The original rows and
the six unsuccessful attempts to tighten LiH further remain in the data.

## The single-virtual control and numerical convergence

[Additional data](../benchmarks/data/mr_eom_convergence_orca7.json) ·
In all twelve single-virtual references, ORCA 7.0.0 AVX2 stops at
iteration 0 of T with an incompatible-matrices BLAS error in both
iterative sequences. All the corresponding CCPT decks finish. The
table reports additional SXD CC runs at `STol 1e-9`. The first row
is already present in the primary archive.

| Virtual MOs | SingularPT | BLAS error in T | T limit | S limit | Success |
|---:|---|---:|---:|---:|---:|
| 1 | off | 12 | 0 | 0 | 0 |
| 1 | 0.01 | 12 | 0 | 0 | 0 |
| 2 | off | 0 | 10 | 0 | 2 |
| 2 | 0.01 | 0 | 3 | 5 | 4 |

To add one virtual, change only the basis of the first H in each input
from STO-3G to 6-31G. This changes the reference along with the virtual
count. It is a control on the failure stage, not an energy comparison
between bases. The log parser checks the printed virtual count. All
successful calculations are compared in their own orbitals. The four
projected successes have 20 additional inputs for the T-only and SXD
endpoints at tighter tolerances. Clean termination, an unambiguous
failure stage or a rejected incomplete record are distinct outcomes.

The extra `diis_space` argument in Electrolites controls the number
of stored Jacobi updates. The default is 14 and 1 gives unmixed
Jacobi. The memory check includes the largest iterative amplitude
space and its history. `max_cycle` continues to bound the number of
residual evaluations at each step.

In [the local replay](../benchmarks/mr_eom_convergence.py) 14 different
molecular inputs have a converged CCPT reference and an unsuccessful
ORCA CC calculation. Use the reference from the matching CCPT run
to solve the CC equations with `diis_space=50` and `tol=1e-10`.
Thirteen converge without a T projection. In H₆ CAS(4,4) the SXD step
takes 52 evaluations, down from 141 with a 14-vector history. In H₈
CAS(4,4) the respective counts are 53 and 174. Eleven models permit
a comparison of explicit and traced rank-four coefficients in both
full solves. All final spectra agree between those two algebras within
$4.42\times10^{-11}$ Eh. These are internal checks. In the absence
of an ORCA spectrum, none is counted as a successful external comparison.

### The H₈ CAS(2,4) turning point

This last single-virtual case needs special care. At `singular_pt=0.01`,
15 of the 16 active opposite-spin pair modes are held at the projected
perturbative estimate. The T residual in the iterated space is
$3.95\times10^{-11}$ Eh. The unprojected residual is **0.02342 Eh**.
`Step.unprojected_residual` exposes the latter for T or U steps with
discarded modes. The projected spectrum is an approximation with a
different amplitude equation.

[The continuation calculation](../benchmarks/mr_eom_fold.py) examines
the connection between that solution and the full T equations. There
are seven singles and 28 independent doubles because only one virtual
orbital is present. Pack the symmetric doubles with a factor of $\sqrt2$
on off-diagonal entries. The implemented quadratic commutator gives a
35-component residual $r(x)=f+Jx+B(x,x)$. The diagnostic obtains this
polynomial by polarization and verifies it away from the interpolation
points. Singles are left-scaled by the inverse occupied density. The
smallest occupied per-spin eigenvalue is $5.57\times10^{-6}$.

Let $P$ retain the iterated equations, $N=I-P$, $x_0$ be the projected
solution and $D$ be the positive EKT denominator operator. Only nine
symmetric coordinates lie in $N$. Follow the real root of

$$
 R(x,t)=(P+tN)r(x)+(1-t)NDN(x-x_0)=0
$$

from $t=0$ towards $t=1$. Repeat with $D=I$. The diagnostic solves
$R=0$, $R_x v=0$ and $v^T v=1$ jointly. For the unit left null vector
$u$, set $b=u^T R_t$ and $c=u^T R_{xx}[v,v]/2$. At a simple fold,
$t-t_* = -(c/b)s^2+O(s^3)$ in a local coordinate $s$ along $v$.

| Path | $t_*$ | Smallest singular values | $\lvert b\rvert$ | $\lvert c\rvert$ | $c/b$ |
|---|---:|---|---:|---:|---:|
| EKT | 0.98684613 | 2.36e−14, 0.10161 | 0.65487 | 0.11225 | 0.17141 |
| Identity | 0.94045030 | 2.36e−14, 0.09840 | 0.15064 | 0.10689 | 0.70957 |

Both ratios are positive. The real branch locally turns towards
smaller $t$. Continuing the complex pair to $t=1$ on either path gives
the same solution up to conjugation, with imaginary norm 0.2538722
and maximum unscaled residual below $2\times10^{-16}$ Eh. Five isolated
eight-orbital checks in explicit particle sectors agree with the
traced polynomial within $1.17\times10^{-14}$ Eh. The production
iterative solver still limits the explicit backend to seven MOs.
This exercise concerns two paths from a particular solution. Other
real solutions elsewhere are possible. It gives no explanation for
the external BLAS termination at iteration 0.

## T and U retain different pair spaces

Let $A_{ij,kl}$ denote the opposite-spin active particle density in
creation-first order and $d$ the per-spin one-body density. Write
$A'_{ij,kl}=A_{ij,lk}$. The T test uses half of the spin-summed pair
density, $\Gamma/2=2A-A'$. This leaves symmetric spatial modes unchanged
and triples the antisymmetric eigenvalues. The operator for U is the
opposite-spin hole density $A+I\otimes I-d\otimes I-I\otimes d$.
Both retain eigenvalues greater than or equal to the cutoff. Use
`Step.unprojected_residual` for the largest coefficient before
projection. The solver tests the projected residual for convergence.

**Particle-pair control.** The [convergence archive](../benchmarks/mr_eom_convergence.py)
also includes 34 T-only inputs with `DoSingularPT true`. In the first
22, H₅ CAS(3,3) has 6-31G on the first H and STO-3G elsewhere. There
are two virtual orbitals, so the antisymmetric virtual pair is available.
The numerical changes in the ORCA 7.0.0 spectrum resolve the metric.

| Opposite-spin eigenvalue | Spatial parity | Predicted T eigenvalue | Thresholds straddling the change |
|---:|:---:|---:|---:|
| 0.00793606 | + | 0.00793606 | 0.0079–0.0080 |
| 0.00851672 | − | 0.02555015 | 0.02554–0.02556 |
| 0.02429127 | − | 0.07287382 | 0.07286–0.07289 |
| 0.54248275 | + | 0.54248275 | 0.54248–0.54249 |

There is no such change between 0.0085 and 0.0086 or between 0.04857
and 0.04860. Using $A$ for T at cutoff 0.01 introduced errors up to
0.240 μEh at T and 0.131 μEh at SXD, even though the printed amplitude
magnitudes matched within their rounding. Using $\Gamma/2$, the 22
T spectra agree to 0.503 nEh. Moving the 6-31G basis to each of the
other four H atoms, three cutoffs each, gives at most 0.464 nEh.
The test obtains the eigenvalues independently from the spin-summed
CASCI two-body density.

In total the convergence archive has 90 inputs, with 56 spectra
(224 roots), 12 BLAS errors and 17 T and 5 S iteration limits.
At `SingularPTThresh 0.01`, tightening `STol` from $10^{-9}$ through
$10^{-10}$ to $10^{-11}$ reduces the frozen-core water SXD differences
from 8.538 to 3.538 to 0.463 nEh. The corresponding CAS differences
are 170.53, 60.53 and 3.47 nEh. For all-electron water, the largest
SXD and CAS differences at $10^{-9}$ are 19.33 and 323.72 nEh.
T hits the 100-iteration limit with residual $1.706\times10^{-10}$
at both tighter thresholds. The all-electron comparison remains
limited by the available reference.

**Hole-pair control.** [An independent H₇ scan](../benchmarks/mr_eom_u.py)
scales all coordinates of a doublet CAS(3,3) by 70–160% in U-CCPT.
The threshold crossing is especially narrow for two hole-pair modes.

| Scale | Fifth eigenvalue | Sixth eigenvalue | Modes below 0.05 |
|---:|---:|---:|---:|
| 115.62% | 0.0499014404 | 0.0499969578 | 6 |
| 115.64% | 0.0499346827 | 0.0500300630 | 5 |
| 115.68% | 0.0500012051 | 0.0500963120 | 4 |

With `u_threshold=0.05` all 124 roots from 31 distinct geometries
agree within 0.503 nEh. At 115.62%, choosing 0.04999 instead leaves
a $1.10\times10^{-6}$ discrepancy in printed U magnitudes. At
115.68%, choosing 0.05001 leaves $8.82\times10^{-5}$ and 2.35 μEh.
These cases bracket a compatible cutoff in
$(0.0499969578,0.0500012051]$ in the indicated metric. The spin-summed
hole metric would leave an amplitude error of $2.26\times10^{-4}$ at
90%. Twelve further runs change only `SingularPTThresh` between
0.0001 and 1.0 with the T projection off. All the recorded CCPT data
are identical to their corresponding controls at 80%, 100% and 120%.

The [archive](../benchmarks/data/mr_eom_u_orca7.json) preserves the
printed U guess norm and first residual as separate diagnostics.
The projected EKT initialization in Electrolites does not reproduce
the external guess. For example, on state-averaged H₆/6-31G U-CCPT
the first residuals are 0.0118770 and 0.00895485 Eh. The U comparisons
above concern the converged amplitudes and final operator.

## Reproduction

Run from the source checkout with one BLAS/OpenMP thread. The archive
replays need PySCF and no ORCA installation.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_mr_eom*.py
python -m benchmarks.mr_eom --sxd-equations orca7
python -m benchmarks.mr_eom_traces --sxd-equations orca7
python -m benchmarks.mr_eom_classes --multi orca7
python -m benchmarks.mr_eom_wick
python -m benchmarks.mr_eom_convergence
python -m benchmarks.mr_eom_convergence --local
python -m benchmarks.mr_eom_fold --explicit
python -m benchmarks.mr_eom_u
```

For each of `mr_eom_wick`, `mr_eom_convergence` and `mr_eom_u`,
use `python -m benchmarks.NAME --inputs DIR` to create a separate
directory tree. In each generated subdirectory run the full path to
ORCA 7.0.0 with `case.inp` and redirect output to `case.out`.
Keep failed logs. For normal terminations run `orca_2mkl case -molden`.
Then use `python -m benchmarks.NAME --extract DIR --data RUN.json`
and `python -m benchmarks.NAME --data RUN.json`. The convergence
generator reads the single-virtual cases from the shipped Wick archive.
