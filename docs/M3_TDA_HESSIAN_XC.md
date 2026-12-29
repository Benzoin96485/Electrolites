# Range separation and kinetic-energy-density TDA Hessians

The [restricted TDA Hessian](M3_TDA_HESSIAN.md) supports isolated
singlet and triplet roots of erf range-separated hybrids, $\tau$-dependent
meta-GGAs and their combinations. The same derivatives apply in vacuum
and [LR-C-PCM](M3_TDA_CPCM.md), with static or optical transition response.
The CPU and [GPU](M3_TDA_HESSIAN_GPU.md) implementations use a conventional
all-electron RKS reference. Each differentiates the supplied TDA operator, including its choice
of kinetic-energy density. Keep the range parameter fixed. No current
density, Laplacian, nonlocal correlation or dispersion terms are included.
The [reference restrictions](M3_TDA_HESSIAN.md#scope-and-dependencies)
still apply.

## Example

Use the same functional and quadrature settings from SCF through the
derivatives. The gradient requires third XC derivatives. General
semilocal Hessians need a Libxc build with fourth derivatives (LXC).
The [Slater power law](M3_TDA_HESSIAN.md#scope-and-dependencies) also
works when Slater is the sole semilocal part of a range-separated hybrid.

```python
from pyscf import dft, gto
from pyscf.dft import libxc
from electrolites import tda_hessian

xc = "cam-b3lyp"   # also "tpssh" or "HYB_MGGA_X_M11,MGGA_C_M11"
assert libxc.test_deriv_order(xc, 4)
mol = gto.M(atom="O 0 0 0; H .1 .75 .52; H 0 -.78 .6",
            basis="def2-svp", verbose=0)
mf = dft.RKS(mol, xc=xc)
mf.grids.level = 3
mf.small_rho_cutoff = 0
mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
td = mf.TDA().set(nstates=4, singlet=True, conv_tol=1e-9, lindep=1e-16).run()
result = tda_hessian.analyze(td, state=1)
print(result["energy"], result["hessian"][0, 0, 1, 1])
```

The second value is the O-y Cartesian curvature in Hartree/bohr².
This CAM-B3LYP example gives −76.042622363 Hartree and 0.376382162
Hartree/bohr².
At the same geometry an isolated triplet requires a new TDA calculation
with `singlet=False`. Tight convergence and a gap to all neighboring
roots are essential. No displaced-geometry data enter `analyze`.

## Terms in the stationary derivative

For the excited-state Lagrangian see [Liu and Liang, JCP 135, 014113
(2011)](https://doi.org/10.1063/1.3605504). The exchange coefficients
below follow [PySCF's range-separated convention](https://pyscf.org/_modules/pyscf/dft/numint.html).
With short- and long-range HF fractions $a_s,a_l$, write

$$
 K_{\rm eff}=a_s K_0+(a_l-a_s)K_\omega,\qquad
 v_0(r)=1/r,\qquad v_\omega(r)=\operatorname{erf}(\omega r)/r.
$$

The charge map is $J_0-K_{\rm eff}/2$. The transition map is
$2sJ_0-K_{\rm eff}$, with $s=1$ for singlets and $s=0$ for triplets.
The transition matrix is generally nonsymmetric. The implementation
uses the same weights in both maps, in the orbital and TDA response
and in the [first and second integral contractions](../electrolites/_tda_integrals.py).
The Hartree term occurs once. The coefficient of the long-range
exchange can be negative, or the full-range exchange can vanish.
Only one integral family is needed at a time. Each evaluation restores
the original molecular range parameter.

For a symmetric AO density $D$ let $A=(\phi,\phi_x,\phi_y,\phi_z)$
contain AO values and their first spatial derivatives at each point.
The [grid response](../electrolites/_tda_grid.py) differentiates five
density variables for a meta-GGA. For $B=\delta A$,

$$
 \tau=\tfrac12\sum_{i=x,y,z}\phi_i^T D\phi_i,\qquad
 \delta\tau=\sum_i B_i^T D\phi_i .
$$

In the adjoint of the density variation a multiplier $u_\tau$ therefore
adds $u_\tau D\phi_i$ to each spatial AO component. Applying that same
linear map to $B$ supplies the quadratic variation. Differentiating
the AO fields twice requires spatial derivatives through order three.
These terms act on the ground, relaxed difference and symmetrized
transition densities. For the spin kernel $f_t=f_{\alpha\alpha}\pm
f_{\alpha\beta}$ the curvature contains $p^T(\partial^2 f_t)p$.
Consequently both charge and spin channels need the complete mixed
fourth XC derivatives, including $\tau$. The code also differentiates
moving grid points and Becke weights through second order. It holds the
discrete quadrature and pruning decisions fixed.

## Low-density tails

The tests used PySCF 2.13 and Libxc 7.0.0 with LXC. The standard PySCF
library on the test host exposed derivatives only through order three.
A successful `test_deriv_order` check describes availability. Individual
values can still overflow in diffuse tails. On water/STO-3G, grid level 0,
the unmodified ωB97X fourth derivative was nonfinite at 21 grid points.
For r²SCAN the third derivative was nonfinite at ten points with total
density below $5.8\times10^{-15}$. The CPU solver reports invalid
sources before orbital iteration and rejects nonfinite LXC values.

Use a consistent functional-level threshold when needed. The
[benchmark helper](../benchmarks/tda_hessian_xc.py) registers a separate
Libxc definition for both spin channels and removes it after the run.
For example, in the preceding example replace the SCF and TD section
with the following code.

```python
from benchmarks.tda_hessian_xc import functional

with functional("wb97x", 1e-11) as code:
    mf = dft.RKS(mol, xc=code)
    mf.grids.level = 3
    mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
    td = mf.TDA().set(nstates=4, singlet=True, conv_tol=1e-9, lindep=1e-16).run()
    result = tda_hessian.analyze(td)
```

The numerical value is a tested setting for these small systems.
Recheck sensitivity to the threshold, grid, basis and root for each
application. Large transition densities in diffuse regions warrant
particular care. The Hessian routine never silently discards a point
or changes the SCF definition. On water S₁/def2-SVP, grid level 3,
raising the ωB97X threshold from $10^{-11}$ to $10^{-10}$ and $10^{-9}$
changed the full Hessian by at most $1.08\times10^{-8}$ and
$7.82\times10^{-8}$ Hartree/bohr², respectively.

### TPSSh tail sensitivity

Finite fourth derivatives can also be sensitive to roundoff. This
appeared in the [direct-integral comparison](M3_TDA_HESSIAN.md#memory-and-cost)
for water S₁ with TPSSh/cc-pVTZ, grid level 1. Using the same converged
reference isolated the effect of the integral implementation to
$2.36\times10^{-10}$ Hartree/bohr². In a separate pair of SCF solves
with the current implementation the largest Hessian difference was
$3.73\times10^{-7}$ Hartree/bohr². Subtracting only the difference in
$\sum_g w_g\,\delta\rho_g^T L_{pp,g}\,\delta\rho_g$ reduced this to
$1.47\times10^{-11}$. Here $\delta\rho_g$ contains the total first
derivatives of all five density variables and $L_{pp,g}$ contracts
the fourth XC derivative with two transition densities.

The optional `--lxc-roundoff` diagnostic changes each component of
$(\rho,\nabla\rho,\tau)$ by one representable step toward positive
infinity via `np.nextafter`. Only the evaluation of $L_{pp}$ uses
the perturbed values. The orbitals, transition densities, quadrature,
density derivatives and reported production Hessian stay fixed.
The maximum change in this contraction was $7.48\times10^{-7}$
Hartree/bohr² in one run. The largest individual contribution came
from $(-7.12724,0,-7.12724)$ bohr at total density
$2.15\times10^{-15}$ bohr⁻³. Small differences in the starting density
affect the magnitude of this diagnostic.

Applying a Libxc threshold of $10^{-11}$ throughout the calculation
reduced the one-step sensitivity to $1.11\times10^{-8}$ Hartree/bohr².
The largest change in a Hessian entry between thresholds of $10^{-12}$
and $10^{-11}$ was $3.10\times10^{-8}$ Hartree/bohr². To check
differentiation independently, the displaced calculations follow the
same normalized random direction with seed 701. These are maximum
errors in the Hessian action from central differences of the gradients
in Hartree/bohr². The root overlap exceeded 0.99999 at both steps.

| Libxc threshold | 0.001 bohr | 0.0005 bohr | Extrapolated |
|---|---:|---:|---:|
| Default | 5.30e-7 | 2.30e-7 | 1.92e-7 |
| 1e-11 | 4.02e-7 | 1.01e-7 | 3.04e-9 |

Energy second differences were more sensitive. At $10^{-11}$ their
extrapolated directional curvature differed by $3.51\times10^{-6}$
Hartree/bohr² for the smaller steps above and by $2.10\times10^{-6}$
for 0.004 and 0.002 bohr. The gradient differences at the larger
steps extrapolated to an error of $9.47\times10^{-9}$.
An audit matched 10124 quadrature points by atom and relative position
at every geometry. For both larger negative displacements one total
density crossed $10^{-11}$. For the positive displacements one
half-density crossed that value. Neither crossing occurred at the
smaller steps, so threshold crossings alone cannot explain all the
scatter in the energy differences.

At $10^{-12}$ neither total nor half-density crossed the threshold
at any of these displacements. With 0.004 and 0.002 bohr the
extrapolated energy curvature error fell to $2.24\times10^{-7}$
Hartree/bohr². The gradient-based Hessian error was
$3.40\times10^{-9}$ Hartree/bohr². The smaller of these errors
describes consistency with the analytic gradients on this particular
grid. Use the energy check separately when assessing absolute accuracy.

```sh
python -m benchmarks.tda_hessian_xc tpssh --basis cc-pvtz --lxc-roundoff
python -m benchmarks.tda_hessian_xc tpssh --basis cc-pvtz --lxc-roundoff --threshold 1e-11
python -m benchmarks.tda_hessian_cost water tpssh --basis cc-pvtz
python -m benchmarks.tda_hessian_xc tpssh --basis cc-pvtz --threshold 1e-11 --fd direction --step .001
python -m benchmarks.tda_hessian_xc tpssh --basis cc-pvtz --threshold 1e-11 --fd direction --step .004
python -m benchmarks.tda_hessian_xc tpssh --basis cc-pvtz --threshold 1e-12 --fd direction --step .004
```

## Reoptimized water derivatives

The [validation driver](../benchmarks/tda_hessian_xc.py) uses the water
geometry above, def2-SVP and a level 1 quadrature for the differentiation
tests. It rebuilds the SCF orbitals, TDA roots, grid and any cavity on
both sides of every displacement. Spin-adapted determinant overlaps
exceeded 0.99990 throughout. The smallest same-spin root gap exceeded
0.0626 Hartree. The displacements are 0.002 and 0.001 bohr. For a
central difference $D(h)$ the extrapolation is
$[4D(h/2)-D(h)]/3$. Reported errors are maxima in Hartree/bohr² over
every Cartesian Hessian entry.

| Set | Matrices | 0.002 | 0.001 | Extrapolated |
|---|---:|---:|---:|---:|
| Vacuum | 12 | 1.22e-5 | 3.05e-6 | 1.09e-9 |
| LR-C-PCM | 6 | 1.04e-5 | 2.59e-6 | 2.76e-9 |

The vacuum cases are S₁ and T₁ of CAM-B3LYP, ωB97X, TPSS, TPSSh,
M06-2X and M11. The solvent cases cover both spins of CAM-B3LYP and
M11 with optical response, and TPSSh with equilibrium response. The
ISWIG cavity retained 245 points throughout. The maximum translational
sum was below $5.7\times10^{-11}$ Hartree/bohr². The maximum of the
root, adjoint, CP-SCF and CP-TDA residuals was below $3.2\times10^{-12}$
Hartree. The extrapolated gradient from total energies agreed within
$2.6\times10^{-10}$ Hartree/bohr. The tests also cover short-range-only
and long-range-only exchange, SWIG and ISWIG cavity responses, CAM-B3LYP
S₂ and M11 T₂. For LiH at 1.60 Å, both spins of CAM-B3LYP, TPSSh
and M11 agreed with the extrapolated directional gradient derivative
within $1.8\times10^{-10}$ Hartree/bohr².

An independent energy-only check reconstructs each mixed partial from
the curvature along $e_i+e_j$ minus both diagonal curvatures, divided
by two. Each water matrix therefore uses 45 directions and 180 displaced
total energies at steps of 0.004 and 0.002 bohr. Root overlaps exceeded
0.99924. The largest error across the three matrices decreased from
$3.82\times10^{-5}$ to $9.55\times10^{-6}$ Hartree/bohr² on halving
the step. After extrapolation the maximum errors were
$9.81\times10^{-8}$ for CAM-B3LYP S₁, $1.10\times10^{-7}$ for TPSSh S₁
and $1.02\times10^{-7}$ for M11 T₁. This check uses neither the analytic
gradient nor the Hessian in the displaced electronic problems.

```bash
python -m benchmarks.tda_hessian_xc cam --fd full
python -m benchmarks.tda_hessian_xc wb97x --threshold 1e-11 --triplet --fd full
python -m benchmarks.tda_hessian_xc m11 --environment optical --fd full
python -m benchmarks.tda_hessian_xc tpssh --triplet --environment equilibrium --fd full
python -m benchmarks.tda_hessian_xc tpssh --system lih --fd direction
python -m benchmarks.tda_hessian_xc r2scan --threshold 1e-11 --fd direction --step .00025
python -m benchmarks.tda_hessian_xc m11 --triplet --fd energy --step .004
```

### Grid sensitivity

The tests above measure differentiation on a specified quadrature.
Grid convergence is a separate source of uncertainty. These are S₁
O-y curvatures at three PySCF grid levels in Hartree/bohr². Use
`python -m benchmarks.tda_hessian_xc m11 --level 5` and read
`hessian[1][1]` in the flattened benchmark output.

| XC | Level 1 | Level 3 | Level 5 |
|---|---:|---:|---:|
| CAM-B3LYP | 0.376125 | 0.376382 | 0.376390 |
| ωB97X | 0.312367 | 0.312351 | 0.312387 |
| TPSS | 0.367531 | 0.367323 | 0.367368 |
| TPSSh | 0.337455 | 0.337264 | 0.337307 |
| M11 | 0.407851 | 0.421788 | 0.421627 |
| r²SCAN | 0.189469 | 0.176852 | 0.180032 |

For ωB97X and r²SCAN the runs used `--threshold 1e-11`. The M11 value
at level 6 was 0.421601. The r²SCAN curvature is still grid sensitive.
In separate r²SCAN S₁ and T₁ level 1 directional checks, steps of
0.00025 and 0.000125 bohr gave extrapolated discrepancies below
$1.35\times10^{-9}$ Hartree/bohr². On STO-3G level 0, reaching a
comparable local derivative required steps of 0.0000625 and 0.00003125
bohr. Confirm a stable range of steps for each geometry and functional.

## A reduced-gradient discontinuity

HSE06 and LC-ωPBE use a piecewise scaling of the reduced gradient
$s=|\nabla\rho|/[2(3\pi^2)^{1/3}\rho^{4/3}]$ in Libxc 7.0.0.
See [the wPBEh expression](https://gitlab.com/libxc/libxc/-/blob/7.0.0/maple/gga_exc/gga_x_wpbeh.mpl)
and [`s_scaling_2`](https://gitlab.com/libxc/libxc/-/blob/7.0.0/maple/scaling.mpl).
For fixed $\rho=0.1$ and $s=1\pm10^{-10}$, Libxc's XC energy per
volume changed by $3.33\times10^{-6}$ for HSE06 and
$3.37\times10^{-6}$ for LC-ωPBE. For CAM-B3LYP the change was
$-5.92\times10^{-13}$. These are direct single-point XC evaluations
without orbitals, exact-exchange integrals or TDA response.

The [diagnostic](../benchmarks/tda_hessian_xc_switch.py) tracks the
crossing on water/STO-3G at grid level 0 along a normalized random
direction $d$ with seed 174. At $h=0.001$ bohr one HSE06 grid point
moved from $s=1.000054$ to $0.999939$ on one side. Its contribution
to the central XC energy numerator was $-6.43\times10^{-7}$ Hartree.
The total excited-state residual
$E(h)+E(-h)-2E(0)-h^2d^THd$ was $-6.34\times10^{-7}$ Hartree.
Halving the step preserved that residual. At 0.000125 bohr the point
stayed on the same branch and the residual fell to
$5.3\times10^{-14}$ Hartree. A derivative within a smooth branch
cannot include a finite jump across it. Check multiple steps and grid
levels when using such functionals.

```bash
python -m benchmarks.tda_hessian_xc_switch
```

## ORCA 7.0.0 controls

The [fixture](../benchmarks/data/tda_hessian_xc_orca7.json) records 104
completed ORCA 7.0.0 Linux AVX2 calculations using its Libxc 7.1.2
interface. All use the same water geometry, def2-SVP, no RI, no COSX,
all occupied orbitals, four roots per requested spin and tightened SCF
and response thresholds. The [replay](../benchmarks/tda_hessian_xc_orca.py)
uses the `%method` [Libxc definitions](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/DensityFunctionalTheory.html#libxc-functional-library)
for all five models. At each independently displaced `EnGrad` point
the requested root retained the leading `4a → 5a` configuration with
printed weight above 0.983 and at least 0.062 Hartree separation from
the other printed same-spin roots. Every frequency run reproduced the
central `EnGrad` root fingerprint and total energy within
$4.1\times10^{-11}$ Hartree.

All entries below are ORCA-only O-y curvatures in Hartree/bohr²,
before mass weighting or mode projection. The energy and gradient
columns use independent central differences of the `.engrad` files at
0.002 bohr. The `NumFreq` step is also 0.002 bohr.

| DefGrid3 S₁ | Freq | Energy FD | Gradient FD | NumFreq |
|---|---:|---:|---:|---:|
| CAM-B3LYP | 0.491576 | 0.376775 | 0.376707 | 0.376710 |
| ωB97X | 0.340358 | 0.313367 | 0.313959 | 0.314123 |
| TPSS | 0.505418 | 0.367592 | 0.367514 | 0.367350 |
| TPSSh | 0.455435 | 0.337514 | 0.337435 | 0.337285 |
| M11 | 0.698787 | 0.422070 | 0.420425 | 0.420748 |

For each singlet the gradient curvature changed by less than
$2.4\times10^{-5}$ over 0.004, 0.002 and 0.001 bohr. `NumFreq`
agreed with the 0.002-bohr gradient difference within 0.00033.
The analytic gap of 0.026–0.279 is much larger. For CAM-B3LYP, TPSSh
and M11 triplets ORCA explicitly switched `Freq` to numerical
frequencies with a 0.005-bohr increment. The three numerical results
were 0.310683, 0.239770 and 0.333875. They agreed with the corresponding
0.002-bohr gradient differences within 0.00022.

### Response-grid control

The [ORCA grid settings](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/numericalintegration.html#the-defgrids)
give separate TD and orbital response quadratures. DefGrid3 printed
32,863 SCF and 4,657 TD points at the origin. A repeat using angular
grid 6 and integration accuracy 4.959 for SCF, TD and the orbital
response printed 32,863 points for both SCF and TD. Differences below
again use 0.002 bohr, with 0.004 bohr also recorded.

| Matched grid | Freq | Energy FD | Gradient FD |
|---|---:|---:|---:|
| CAM-B3LYP S₁ | 0.494672 | 0.376475 | 0.376466 |
| ωB97X S₁ | 0.341647 | 0.312389 | 0.312574 |
| TPSS S₁ | 0.505351 | 0.367662 | 0.367600 |
| TPSSh S₁ | 0.455308 | 0.337575 | 0.337522 |
| M11 S₁ | 0.700933 | 0.420602 | 0.420310 |
| M11 T₁ | — | 0.337577 | 0.337297 |

Matching grids reduced the M11 energy versus gradient discrepancy
from 0.00165 to 0.00029 for S₁ and from 0.00275 to 0.00028 for T₁.
The five singlet analytic discrepancies persisted at 0.029–0.281.
This extends the [earlier singlet evidence](ORCA7_DISCREPANCIES.md#singlet-cis-and-tda-hessians)
to the tested range-separated and meta-GGA paths. It supports a problem
in ORCA 7.0.0's analytic singlet route. The specific missing or incorrect
term cannot be identified from these controls. The triplet fallback is
consistent with the [manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#excited-state-hessian)
and supplies no evidence about an analytic triplet implementation.

For a cross-program comparison, the maximum absolute difference between
the Electrolites level 5 Cartesian matrix and ORCA DefGrid3 `NumFreq`
for S₁ ranged from $8.7\times10^{-5}$ (TPSSh) to $2.08\times10^{-3}$
(M11) Hartree/bohr². The different quadratures and Libxc versions limit
the interpretation. The ORCA-only comparisons above avoid both
cross-program variables.

To replay existing data or prepare a new independent check, run the
following commands from the repository root. Use a new scratch path
with `--write`. Run ORCA 7.0.0 in each generated directory with
`calc.inp` and capture standard output as `calc.out` before collecting.

```bash
python -m benchmarks.tda_hessian_xc_orca
python -m benchmarks.tda_hessian_xc_orca --write "$SCRATCH/tda-xc-orca"
python -m benchmarks.tda_hessian_xc_orca --collect "$SCRATCH/tda-xc-orca"
```
