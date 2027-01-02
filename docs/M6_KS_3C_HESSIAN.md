# Moving-grid Hessians and IR intensities for hybrid 3c methods

[Composite 3c](M6_COMPOSITE_3C.md) supports PBEh-3c, B3LYP-3c and
[HSE-3c](M6_HSE_3C.md) with a molecular RKS or UKS reference.
The electronic derivatives include scalar ECPs and optionally a
full J/K fit. The ordinary `mf.Hessian().kernel()` keeps the fixed
quadrature default. Select the moving quadrature for the derivative
of an energy that rebuilds its atomic grids at every geometry.

```python
from pyscf import gto
from electrolites.composite_3c import composite
from electrolites import composite_3c_hessian as response

mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .6', verbose=0)
mf = composite(mol, 'B3LYP-3c')    # gpu=True selects GPU4PySCF
mf.grids.level = 3
mf.small_rho_cutoff = 0.
mf.kernel(conv_tol=1.e-12, conv_tol_grad=1.e-8)
driver = mf.Hessian().set(grid_response=True)
h = driver.kernel()
print(h.shape, driver.response_residual, driver.dipole_derivative.shape)
```

For a spectral calculation use the following alternative after the SCF.
The frequencies are harmonic and unscaled. Optimize the geometry before
interpreting the frequencies as normal modes at a minimum.

```python
result = response.vibrational(mf)
print(result['modes']['frequency'])       # cm^-1
print(result['modes']['ir_intensity'])    # km/mol
print(result['translation'], result['rotation'])
```

Both interfaces return NumPy arrays. Hessian indices are
(atom, atom, displacement, displacement) in Eh/bohr². The dipole
derivative uses (atom, displacement, dipole component) in e. With
`atmlst=[...]` the driver evaluates the full response and returns
the selected atom blocks. The device SCF orbitals remain on device.

## Derivative and checks

For quadrature point g attached to atom a, an AO on b experiences
a relative displacement with coefficient $\delta_{ia}-\delta_{ib}$
when nucleus i moves. At fixed AO density let $f_g$ denote the
XC energy per volume including the spin densities and their spatial
gradients. The explicit derivative contains

$$
\partial_{ij} E_{\rm xc}
=\sum_g (w_g f_{g,ij}+w_{g,i}f_{g,j}+w_{g,j}f_{g,i}+w_{g,ij}f_g).
$$

Dropping the point displacement and the weight derivatives defines
a different discrete derivative. Correcting the explicit term alone
also misses the moving derivative of the XC potential that drives
the coupled Kohn–Sham (CPKS) equations.

* On CPU [point and partition derivatives](../electrolites/_pressure_grid.py)
  supply the difference from PySCF's fixed-grid electronic Hessian and
  first Fock derivatives. The pair factors use the radii of the SCF
  grid, including [ECP atoms](M6_ECP_GRID_RESPONSE.md). The core terms
  use [contracted scalar ECP derivatives](M6_MINIX_HESSIAN.md).
* On GPU the orbital solver and the native moving-grid derivatives use
  the SCF grid. A separate CPKS grid on the reference remains unchanged.
  The [shared solver](../electrolites/_pressure_response.py) checks the
  physical occupied–virtual residual against `response_tol`, by default
  $10^{-9}$ Eh/bohr. The same first-order orbitals give the molecular
  dipole derivative. Geometry-only corrections have no dipole term.
* `response.analyze(mf)` reports the Hessian, dipole derivative, gradient,
  dipole, CPKS residual, raw asymmetry and rigid-motion checks. The
  electronic Hessian is analytic. The D3 and gCP Hessians use four-point
  central differences of their analytic gradients at a step of 0.002 bohr.
  `stencil_evaluations` counts displaced electronic calculations, zero in
  this mode. The correction stencil has no displaced SCFs.
* `response.analyze(mf, method='gradient', step=.002, order=4)` is an
  independent numerical route. Each of $3N\times{\tt order}$ displaced
  SCFs starts from the same central density and recomputes the total
  analytic gradient and dipole. Orders 2 and 4 are available.
  The calculation rejects SCF failures, changed occupation counts and
  a smallest singular value below 0.9 in either occupied overlap block
  between geometries. The smallest value is reported as `minimum_overlap`.
  These are local continuity checks. They do not prove state identity
  at a crossing or stability to symmetry breaking.

Both paths check canonicality and the AO metric, finite real orbitals,
integer occupations and a positive occupied–virtual gap of at least
$10^{-7}$ Eh. Use the converged vacuum model and the same atomic grid.
Density-dependent pruning is excluded because the gradient reconstructs
whole atomic grids. Radial-shell angular pruning is allowed. On CPU the
analytic partition uses original Becke weights and standard radii
adjustments. With Stratmann weights use the explicit gradient path.
Full auxiliary response is required for density fitting. External
fields, solvent, X2C and nonlocal correlation are outside these checks.
HF-3c retains its [own driver](M6_MINIX_HESSIAN.md).

## Displaced CPU controls

The [benchmark](../benchmarks/composite_3c_hessian.py) deliberately
uses PySCF 2.13's coarse level 1 grid. The [archive](../benchmarks/data/composite_3c_hessian.json)
contains the projected Hessians, dipole derivatives, two stencil
step sizes, all directions and response residuals. Each direction
mixes all nuclear Cartesian coordinates and has unit norm. Every
displaced calculation uses a fresh model and the central density.
The table gives the largest component of the difference from a
fourth-order derivative of the moving total gradient, in Eh/bohr².

| System | Method | Fixed at 0.002 bohr | Moving at 0.002 | Moving at 0.001 |
|---|---|---:|---:|---:|
| H₂O | PBEh-3c | 6.09e−3 | 3.17e−8 | 3.32e−8 |
| H₂O | B3LYP-3c | 1.95e−2 | 2.84e−8 | 3.33e−8 |
| H₂O | HSE-3c | 1.85e−2 | 1.89e−8 | 3.53e−8 |
| NH₂ doublet | PBEh-3c | 2.25e−3 | 3.57e−7 | 5.71e−7 |
| NH₂ doublet | B3LYP-3c | 1.09e−2 | 8.59e−8 | 1.88e−7 |
| NH₂ doublet | HSE-3c | 4.07e−3 | 1.69e−7 | 3.79e−7 |
| CsF | HSE-3c | 2.85e−2 | 2.08e−8 | 4.05e−9 |
| SbH₂ doublet | B3LYP-3c | 1.14e−2 | 1.31e−8 | 1.06e−7 |
| AgH | PBEh-3c | 2.29e−4 | 1.74e−8 | 1.42e−8 |
| H₂O, fitted | HSE-3c | 1.85e−2 | 1.24e−8 | 5.90e−8 |
| NH₂, fitted | B3LYP-3c | 1.09e−2 | 8.66e−8 | 1.90e−7 |
| AgH, fitted | PBEh-3c | 2.29e−4 | 1.54e−8 | 2.63e−8 |
| NH₂, fitted | HSE-3c | 4.06e−3 | 1.72e−7 | 3.84e−7 |

Across both steps, the largest difference from direct second energy
differences is $1.18\times10^{-6}$ Eh/bohr². The largest error against
displaced dipoles is $3.06\times10^{-6}$ e. The minimum occupied
overlap exceeds 0.99986. The largest CPKS residual is
$1.96\times10^{-10}$ Eh/bohr. Shrinking the step amplifies energy and
orbital convergence noise.

**Frozen coordinates.** Keeping the original Cartesian points and
weights for every displaced SCF, then also disabling grid response in
its gradient, tests the fixed derivative on its own terms. At 0.00025
bohr the errors for water/B3LYP-3c, NH₂/PBEh-3c and CsF/HSE-3c are
$1.93\times10^{-6}$, $1.63\times10^{-6}$ and $9.77\times10^{-6}$
Eh/bohr². These are much smaller than the mixed comparisons in the
first numerical column above.

**Absolute grid quality.** Translation of all nuclei and their grids
gives residuals below $5.7\times10^{-10}$ Eh/bohr². Rotation is more
sensitive. A finite angular rule anchored to the laboratory axes
does not follow molecular rotation. The check subtracts the required
rotation of the nonzero gradient. Its residual reaches 0.0503 Eh/bohr
for level 1 CsF. The unpruned (80, 302) and (100, 434) grids reduce
this to 0.00787 and 0.000638 Eh/bohr. At the same geometry the
harmonic stretch changes from 343.42 to 361.24 and 361.63 cm⁻¹.
These are grid sensitivity tests at a fixed geometry. Converge
the angular grid separately for spectroscopy.

## Fitted HSE-3c exchange

For the unapproximated exchange kernel $K_{\rm SR}=K_0-K_{\rm LR}$.
A fit uses three-center blocks B and the metric M for that
operator. In a finite auxiliary basis,
$B_{\rm SR} M_{\rm SR}^{-1} B_{\rm SR}^T$ can differ from the
difference of separately fitted full and long-range terms.

In PySCF 2.13.0 the HSE-3c energy, gradient and CPKS operator select
the short-range fit directly with `omega=-.11`. The RKS and UKS
`df.hessian` routines for `partial_hess_elec` and `make_h1` instead
combine full and long-range fits. The local
[3c adapter](../electrolites/composite_3c.py) selects only the
negative-omega K build in those two routines. This also applies to
the fixed-grid CPU 3c Hessian. It leaves the semilocal functional,
SCF orbitals and all upstream classes unchanged.

With the same converged H₂O density and 0.002 bohr stencil, the
following results use `conv_tol_grad=1.e-10`. The reduced basis places
two uncontracted s shells (2.0 and 0.3) and one p shell (0.6) on
every atom. Its purpose is to amplify a difference between fitting
conventions. It is unsuitable for predictions.

| Auxiliary basis | Separate fits in Hessian only, error in H·v | Short-range fit throughout | Dipole error before | Dipole error after |
|---|---:|---:|---:|---:|
| Default | 3.05e−7 | 1.82e−9 | 3.23e−7 | 9.44e−9 |
| Reduced | 3.52e−4 | 3.72e−9 | 4.61e−5 | 1.21e−8 |

GPU4PySCF 1.8.1 uses the two separate fits consistently. On H₂O the
A100 energy exceeds the CPU value by $3.7282702\times10^{-7}$ Eh.
At the CPU density D, the independent contraction
$-0.42\,{\rm Tr}[D(K_0-K_{\rm LR}-K_{\rm SR})]/4$ gives
$3.7282619\times10^{-7}$ Eh. The largest element of the Hessian
difference is $1.80\times10^{-6}$ Eh/bohr². Using separate fits in
the CPU SCF and its full response for this comparison reduces the
energy difference to $1.32\times10^{-12}$ Eh and the Hessian
difference to $6.36\times10^{-10}$ Eh/bohr².

Across seven A100 controls with matching exchange operators, the
maximum differences are $3.48\times10^{-9}$ Eh/bohr² for the Hessian
and $1.98\times10^{-8}$ e for the dipole derivative. These cover
direct water/B3LYP-3c, NH₂/PBEh-3c and CsF/HSE-3c and the four fitted
entries in the CPU table. Separate fits affect only the fitted HSE-3c
comparison. Use direct J/K for the defined 3c methods.

## Independent ORCA 7.0.0 controls

The [external benchmark](../benchmarks/composite_3c_hessian_orca.py)
runs three `Freq` calculations and 18 separate `EnGrad` jobs.
The [stored results](../benchmarks/data/composite_3c_hessian_orca7.json)
include Cartesian Hessians, masses, dipole derivatives, frequencies,
IR intensities, displaced gradients and energies. Each ORCA job
uses `NoRI NoCOSX DefGrid3`, angular grid 7 and `IntAcc 6.5`.
The Electrolites calculations use PySCF's unpruned (100, 434) grid,
direct exchange and the masses from the native Hessian. The grids and
their response approximations can differ. Values are maximum absolute
differences.

| Molecule | Method | Hessian (Eh/bohr²) | Dipole derivative (e) | Frequency (cm⁻¹) | IR (km/mol) |
|---|---|---:|---:|---:|---:|
| H₂O | B3LYP-3c | 2.22e−5 | 3.43e−5 | 0.0418 | 0.00836 |
| NH₂ | PBEh-3c | 4.53e−6 | 2.48e−5 | 0.0186 | 0.00250 |
| AgH | B3LYP-3c | 6.04e−6 | 8.48e−6 | 0.00275 | 0.00303 |

**Native consistency.** For the last atom's z displacement, compare
the ORCA analytic Hessian row with a four-point difference of its own
gradients at steps 0.002 and 0.001 bohr. The larger absolute errors
over both steps are $3.63\times10^{-6}$ for H₂O, $1.18\times10^{-6}$
for NH₂ and $8.77\times10^{-7}$ Eh/bohr² for AgH. The largest residual
of a native row sum over the atoms is $6.29\times10^{-7}$ Eh/bohr².
These numbers indicate the resolution of this comparison. They do
not identify a defect in the native analytic Hessian.

**Energy precision.** Differencing printed total energies twice can
be less reliable. For AgH the ORCA $H_{zz}$ on H is 0.11246358613
Eh/bohr². The direct fourth-order energy stencil at 0.001 bohr gives
a deviation of $-1.30711\times10^{-4}$ Eh/bohr². On the seven geometries
per molecule the span of
$E_{\rm final}-E_{\rm SCF}-E_{\rm D3,model}-E_{\rm gCP,printed}$
is below $10^{-12}$ Eh for each system. Thus the **ten-decimal**
`Egcp` printout tracks the gCP in the total energy to very high
precision. A perturbation of $5\times10^{-11}$ Eh at the central
point alone moves the curvature by $1.25\times10^{-4}$ Eh/bohr²
at this step.

As a diagnostic, replace only that printed term with the smooth
[3c gCP model](M6_COMPOSITE_3C.md) at each geometry. For AgH this
changes the energy curvature by $+1.24983\times10^{-4}$ and leaves
a difference of $-5.73\times10^{-6}$ Eh/bohr². For all three cases
and both steps the absolute residual after substitution is below
$5.74\times10^{-6}$ Eh/bohr². This is consistent with precision loss
in a geometry correction. The available outputs do not establish
how the correction is transmitted internally. Both the original
outputs and the separate diagnostic terms are retained in the archive.

## Reproduction

Use the optional `composite` dependencies. PySCF 2.13.0, GPU4PySCF
1.8.1 and pyscf-dispersion 1.7.0 were used for these controls.

```sh
pytest -q tests/test_composite_3c_hessian.py
python -m benchmarks.composite_3c_hessian
python -m benchmarks.composite_3c_hessian --fit-control
python -m benchmarks.composite_3c_hessian --grid-control
python -m benchmarks.composite_3c_hessian_orca --precision
python -m benchmarks.composite_3c_hessian_orca --grid 100 434
```

To regenerate the archives on compute nodes, specify new scratch paths.
Only the final command requires ORCA.

```sh
python -m benchmarks.composite_3c_hessian --run "$SCRATCH/ks3c"
python -m benchmarks.composite_3c_hessian --run "$SCRATCH/ks3c" --gpu --cases \
    water_b3lyp nh2_pbeh csf_hse water_hse_df nh2_b3lyp_df agh_pbeh_df nh2_hse_df
python -m benchmarks.composite_3c_hessian --collect "$SCRATCH/ks3c" --data "$SCRATCH/ks3c.json"
python -m benchmarks.composite_3c_hessian_orca --run "$SCRATCH/ks3c-native" \
    --orca "$ORCA_PATH/orca" --jobs 2 --data "$SCRATCH/ks3c-native.json"
```
