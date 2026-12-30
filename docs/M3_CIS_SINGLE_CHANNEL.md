# One-configuration singlet CIS curvatures

The [ORCA 7.0.0 singlet Hessian discrepancy](ORCA7_DISCREPANCIES.md#singlet-cis-and-tda-hessians)
persists with just **two electrons, two orbitals and one excitation**.
An orbital rotation can still respond to a perturbation. This allows
separate checks of a moving basis, a fixed basis and the special case
of vanishing orbital relaxation in the CIS gradient.

The [ORCA archive](../benchmarks/data/cis_single_channel_orca7.json)
contains final energies, unweighted Hessians (flattened in row-major
order) or gradients from 215 jobs. All numbers below refer to total
energies in Hartree and distances in bohr. Curvatures are in Eh/bohr².
The comparison uses Cartesian derivatives before any mode projection.
None of the reported residual formulas enter Electrolites.
See the [multiorbital tests](M3_CIS_CHARGE_CONTROL.md) for failed
extensions and an independent test of sensitivity to added charges.

## Two-center experiment

The right center is H with one normalized s primitive of exponent 0.8.
The left center is H or He, also with one primitive. The charge is 0
or +1, respectively. The nuclei lie at the origin and $(0,0,R)$.
The `NewGTO` specifications replace the initial basis. Every excited
job reports two basis functions, an orbital window of `0...0 -> 1...1`,
a CIS dimension of one and one singlet root. This fixes the normalized
configuration amplitude up to sign. No root interchange, change in
active space or mixing of excited configurations can occur.

Use `Z_Solver DIIS` for the [response equations](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/cpscf.html)
in **all** jobs. In preliminary HeH⁺ tests at 1.4 bohr the default
Pople solver failed to converge and CG completed the gradient but
aborted during the analytic SCF response. The numerical comparisons
use only normally terminated DIIS jobs.

For each of eleven geometries, run `Freq` with and without the TD block.
Run excited `EnGrad` at the center and at displacements ±0.001, ±0.002
and ±0.004 of the second nucleus along z. At 1.4 also run `NumFreq` for
each electronic state with an increment of 0.002. These 107 calculations
give the following checks on the axial diagonal. The energy and gradient
columns are central differences of independent ORCA single points at
step 0.002. The final column uses the direct two-orbital calculation below.

| Left nucleus | Left exponent | R | Freq | NumFreq | From energy | From gradient | Direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| H | 0.8 | 1.4 | 0.88269881 | 0.88270162 | 0.88269975 | 0.88270162 | 0.88269881 |
| H | 1.6 | 1.4 | 0.96958680 | 1.00894434 | 1.00894250 | 1.00894434 | 1.00894143 |
| He | 0.8 | 1.4 | 1.02915444 | 1.34505041 | 1.34504625 | 1.34505041 | 1.34504392 |
| He | 1.6 | 1.4 | 1.38372508 | 1.48007092 | 1.48006775 | 1.48007092 | 1.48006469 |
| He | 1.6 | 2.6 | +0.02479525 | — | −0.04598575 | −0.04598576 | −0.04598645 |

At 2.6 bohr the **sign changes**. The geometry is nonstationary, so
the sign is a local curvature test without any claim of vibrational
stability. Across the eleven geometries, the following controls narrow
the scope of the discrepancy.

* Extrapolating the 0.001 and 0.002 gradient derivatives as
  $[4D(h)-D(2h)]/3$ agrees with the direct value within $3.50\times10^{-9}$.
  Using the two larger steps gives $9.19\times10^{-10}$ or better.
* All ground-state `Freq` matrices agree with the direct result to
  $1.43\times10^{-11}$. The largest singlet discrepancy outside the
  axial 2×2 block is $1.45\times10^{-11}$. Central singlet energies and
  gradients agree within $2.20\times10^{-11}$ and $2.99\times10^{-11}$.
  The four singlet `NumFreq` matrices agree within $6.49\times10^{-6}$.
* Equal nuclei **and** equal exponents give agreement in the axial
  entry. Breaking symmetry by changing only the exponent on one H
  already produces a discrepancy. On HeH⁺, equalizing the exponents
  leaves a large discrepancy.

## Independent direct calculation

The [reference implementation](../benchmarks/cis_single_channel_reference.py)
requires only mpmath. It evaluates normalized primitive s overlap,
kinetic, attraction and repulsion integrals with the order-zero Boys
function. It uses 45 decimal places for differentiation, including
implicit orbital response, before conversion to binary64. It imports
neither an AO integral library nor an electronic structure solver.

With $s$ the AO overlap, form $g=(\chi_1+\chi_2)/\sqrt{2(1+s)}$ and
$u=(\chi_1-\chi_2)/\sqrt{2(1-s)}$. Write the occupied orbital as
$o=g\cos\theta+u\sin\theta$ and the virtual as
$v=-g\sin\theta+u\cos\theta$. With the pair densities $oo$, $vv$ and
$ov$ the reference and the singlet and triplet CIS energies are

$$
 F=2h_{oo}+(oo|oo)+V_{nn},\qquad
 E_{S,T}=h_{oo}+h_{vv}+(oo|vv)\ \pm\ (ov|ov)+V_{nn}.
$$

The plus sign gives the singlet. To separate angular derivatives from
integral derivatives, use $d=(gg+uu)/2$, $p=(gg-uu)/2$ and $q=gu$.
Then $oo=d+p\cos2\theta+q\sin2\theta$, $vv=2d-oo$ and
$ov=q\cos2\theta-p\sin2\theta$. The only harmonics needed have orders
0, 2 and 4. The triplet energy is independent of the angle.

Solve $F_\theta=0$ with $F_{\theta\theta}>0$ for the RHF branch.
For a path parameter $x$ the chain rule gives

$$
 \theta'=-F_{\theta x}/F_{\theta\theta},\qquad
 \theta''=-\frac{F_{\theta xx}+2\theta' F_{\theta\theta x}
                  +(\theta')^2 F_{\theta\theta\theta}}{F_{\theta\theta}},
$$

$$
 E'=E_x+E_\theta\theta',\qquad
 E''=E_{xx}+2E_{\theta x}\theta'+E_{\theta\theta}(\theta')^2
                +E_\theta\theta''.
$$

For the isolated dimer a diagonal atomic Hessian block is
$\mathrm{diag}(E'/R,E'/R,E'')$, and the interatomic block is its
negative. Both the CPU and A100 [TDA driver](M3_TDA_HESSIAN.md)
reproduce the total energies, gradients and full matrices of the
eleven singlets and eleven triplets to better than $10^{-9}$.
The independent reference also checks the angular chain rule by
resolving the scalar RHF equation at displaced geometries.

## What happens with the basis held fixed

Use [inline Q centers](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/coordinates.html)
with no basis functions. Keep the two nuclei fixed. Moving a charge
changes one-electron matrix elements and the classical interaction,
while the AO metric, kinetic energy and two-electron integrals stay
constant. We retain charge–charge repulsion for two Q centers. The
zero-mass sites are used **only** for raw Cartesian derivatives.

The first eight cases use H₂ with equal exponents or HeH⁺ with unequal
exponents at $R=1.4$. The charge is ±0.5 at $(1.2,0,0.7)$ or +0.5 at
$(1.2,0,0)$ or $(1.2,0,1.4)$. Four subsequent tests change $R$ to 1.77,
use all four combinations of left nucleus and exponent and place +0.45
at $(1.1,0,-0.3)$ and −0.35 at $(-1.6,0,1.1)$. The 108 jobs comprise
two `Freq` and seven excited `EnGrad` per case. We displace only the
last charge along z for the explicit energy and gradient checks.

Let $L=-E_{S,\theta}/F_{\theta\theta}$, $u_i=d\theta/dx_i$ and
$g_i=d(\epsilon_v-\epsilon_o)/dx_i$ for charge coordinates $x_i$.
The following **empirical relation** accounts for the residual of the
entire Q–Q block in these models, including the intercharge elements.

$$
 H^{\rm ORCA\ Freq}_{ij}-H^{\rm direct}_{ij}
 \simeq -L\left(u_i g_j+g_i u_j\right).
$$

We identified the relation on the single-charge controls. The same
expression was then tested without adjustment on the four two-charge
systems. Both derivatives and $L$ come solely from the direct model.
At fixed basis the gap derivative can be evaluated as
$g_i=F_{\theta\theta i}/4+u_i F_{\theta\theta\theta}/12$.
Indeed, the explicit derivative of the gap is the difference of the
diagonal one-electron perturbations. At the RHF stationary point its
angular derivative is $2[(ov|vv)-(ov|oo)]$.

| System | Probes | Freq, last z | Direct, last z | Predicted shift, last z | Max absolute shift in block | Max unexplained |
|---|---|---:|---:|---:|---:|---:|
| H₂, equal exponents | +0.5 at midplane | −0.07709488 | −0.07709488 | 0 | <1e−12 | 9.9e−13 |
| HeH⁺, unequal exponents | +0.5 at midplane | −0.08826794 | −0.08667706 | −0.00159087 | 0.00159087 | 7.0e−12 |
| H₂, equal exponents | two | +0.01021367 | +0.01037426 | −0.00016059 | 0.00029098 | 5.5e−12 |
| HeH⁺, unequal exponents | two | +0.02468118 | +0.02541764 | −0.00073645 | 0.00509435 | 5.6e−12 |
| HeH⁺, equal exponents | two | +0.03419816 | +0.03492774 | −0.00072958 | 0.00364760 | 3.4e−12 |
| H₂, unequal exponents | two | −0.01195175 | −0.01174606 | −0.00020569 | 0.00300559 | 8.3e−12 |

Across all twelve cases, the reoptimized ORCA energy and gradient
differences at step 0.002 agree with the direct last diagonal to
$6.44\times10^{-7}$ and $8.72\times10^{-7}$ respectively.
Extrapolation of gradient differences at 0.001 and 0.002 brings the
maximum to $3.19\times10^{-9}$. The ground-state analytic Q–Q blocks
agree with the direct values to $7.54\times10^{-12}$. For symmetric H₂
at the midplane $L$ vanishes by symmetry, although moving the charge
along z produces $|u_z|>0.10$. This tests orbital response even in
a case where the residual vanishes.

This evidence ties a reproducible component of the discrepancy to
orbital response. It rules out moving AO integrals as a necessary
condition. The relation is specific to the one-configuration,
fixed-basis test. It leaves additional discrepancies for moving nuclei.
The data do not identify an internal line of code or establish a
general correction to ORCA Hessians.

For tests with the nuclear basis moving, see the [compensated
orbital paths](M3_CIS_MOVING_BASIS.md). The relation above fails
even for displacements that leave both orbital energies and the
specified rotation stationary to first order.

## Replay

```sh
python -m benchmarks.cis_single_channel
python -m benchmarks.cis_single_channel --reference
python -m benchmarks.cis_single_channel --backend cpu
python -m benchmarks.cis_single_channel --backend gpu
python -m benchmarks.cis_single_channel --write /path/to/new-directory
python -m benchmarks.cis_single_channel --audit /path/to/new-directory --reference
```

The first invocation uses just the archived ORCA data. `--reference`
and either backend require mpmath (tested with 1.3.0). A backend adds
the Electrolites checks on the isolated dimers. For a fresh audit run
ORCA 7.0.0 serially as `/absolute/path/to/orca calc.inp > calc.out`
in each new subdirectory before invoking `--audit`. The
[reader](../benchmarks/cis_single_channel.py) checks the echoed input,
basis and excitation dimensions, coordinate order, convergence, solver
and Hessian type, and normal termination. The SCF `Freq` file can shift
the origin and omit Q lines in the `$atoms` section. The reader checks
relative nuclear coordinates there and all centers in the main output.
