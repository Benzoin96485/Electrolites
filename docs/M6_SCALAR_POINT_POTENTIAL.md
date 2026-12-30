# Scalar-relativistic probes with point solute potentials in C-PCM

This optional model evaluates the nuclear and electronic potentials at
each surface center while retaining Gaussian charge interactions on the
surface. It follows the [point-potential convention for TD](M3_TD_POINT_POTENTIAL.md)
for the ground state. The [native polarizable continuum](M6_SCALAR_PCM_GRAD.md)
continues to use its own solute integrals. These choices affect the SCF
and must be made before solving it.

```python
from pyscf import gto, scf
from electrolites import efg_hfc, scalar_point_potential as point
from electrolites.scalar_rel import scalar_relativistic

mol = gto.M(atom="N 0 0 0; H 0 .79 .62; H 0 -.79 .62",
            basis="6-31g", spin=1, verbose=0)
core = scalar_relativistic(scf.UHF(mol), "x2c")
mf = point.attach(core, eps=80.151, lebedev_order=17)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
assert mf.converged
gradient = point.scf_gradient(mf)
row, = efg_hfc.gradients(mf, [0], tol=1.e-11)
print(row["solvent"], row["response_residual"])
print(gradient[1, 2], row["drho0"][1, 2])
```

The example and comparisons here use the native surface widths and
screening. [Cavity width options](M3_CPCM_WIDTHS.md) covers
`width_table` and `switch_cutoff`, a separate check on the FeF₃
surface files and a central-ion benchmark with a known energy.

## Scope

* Wrap conventional, real, all-electron RHF/RKS or UHF/UKS with
  `scalar_relativistic` on the chosen backend first. For example use
  `scf.UHF(mol).to_gpu()` before wrapping the core for GPU4PySCF.
  For one electron use iterative `scf.uhf.UHF`. Spherical orbitals,
  no symmetry, no ECP, no DF, no ghost centers and no applied fields.
  The attached driver owns a separate core helper and a fresh surface.
* Use ISWIG (default) or SWIG. The derivative requires an unfrozen,
  differentiable reference, stored surface matrices and a complete MO
  space. The surface moves even when the XC grid is held fixed.
  Attach before assigning a fixed XC quadrature. Reset clears the
  orbitals and the surface. Reconverge after any change of model or geometry.
* `point.scf_gradient` returns the total derivative in Eh/bohr. Use
  `efg_hfc.efg_grad`, `hfc_grad` or `gradients` for Cartesian or projected
  derivatives with the same units and options as the [native scalar
  path](M6_SCALAR_PCM_GRAD.md). A point solute potential is recorded
  in `row["solvent"]["solute_potential"]`. In a ⁵⁷Fe calibration it
  carries a separate solvent label. A fit to the native model cannot be
  transferred by changing only the driver.
* Point and Gaussian nuclear charge distributions are supported by
  the scalar core, the contact probes and their derivatives. Surface
  nuclear sources use the charge at its center. Use NR, DKH1/2 or X2C
  for electric response. ZORA supports spin derivatives only.
  The spin operator excludes spin-orbit contributions.
* The scalar point driver is for ground-state observables. It rejects
  TD constructors, native gradient and Hessian drivers, and backend
  conversion after wrapping. The ordinary point-potential driver retains
  its own restricted and unrestricted TD support.

## Coupled equations

For surface point $u$ the map on the contracted AO density is
$B_{u,ij}=-\langle i|1/|\mathbf r-\mathbf r_u||j\rangle$.
The static field sees the total density. Its fixed-density derivative
includes the derivative of $B$, the moving nuclear source and the
Gaussian surface interaction matrix $K$. An orbital perturbation
$\delta D$ generates the additional field
$-f B^T K^{-1}[B:\delta D]$, with $f=1-1/\epsilon$.
Both terms are evaluated by the same [surface implementation](../electrolites/_tda_cpcm.py)
as the point-potential total derivative. The first is added outside the
scalar transformation to the fixed-density Fock derivative. The second
acts on the spin sum in the coupled solve including its occupied
overlap source. Only the molecular derivative of the scalar Hamiltonian
is transformed. There is no direct surface charge in the EFG or spin
probe. The [picture-change derivatives](M6_ELECTRIC_PC_GRAD.md)
consume the resulting charge and spin density responses.

## Finite differences

```sh
python -m benchmarks.scalar_point_potential
python -m benchmarks.scalar_point_potential --gpu
python -m pytest -q tests/test_scalar_point_potential{,_gpu}.py
```

The [controls](../benchmarks/scalar_point_potential.py) use 6-31G,
$c=17$ a.u. and 50 Lebedev points before screening. Every displacement
reoptimizes the orbitals and charges on the specified backend. The
table gives upper bounds on the maximum absolute discrepancy against
five-point differences at 0.002 and 0.001 bohr. The energy slopes are
in Eh/bohr. Probes include all components of $dV$, $d\rho_0$,
$dA/P$ and $d\rho_{\rm spin}$ that apply, in atomic units per bohr.
The two SWIG controls are NH₂ DKH2 and H₂O NR. The remaining four use
ISWIG. NH₂⁸⁺ and H₂O NR have point nuclei. In the other rows a central
Gaussian of exponent 13.17 bohr⁻² amplifies finite-nucleus effects.

| Case | CPU energy | A100 energy | CPU probes | A100 probes |
|---|---:|---:|---:|---:|
| NH₂ X2C UHF | 4.45e−11 | 3.05e−11 | 1.54e−10 | 1.17e−9 |
| NH₂ DKH2 PBE0 | 5.24e−12 | 8.48e−11 | 1.45e−10 | 9.21e−10 |
| H₂O DKH1 PBE0 | 4.43e−11 | 4.54e−10 | 6.25e−11 | 1.18e−10 |
| H₂O NR RHF | 2.17e−11 | 5.05e−11 | 2.68e−10 | 1.23e−9 |
| NH₂⁸⁺ X2C UHF | 3.30e−11 | 3.49e−11 | 6.22e−9 | 1.71e−9 |
| NH₂ ZORA UHF spin | 5.83e−12 | 4.74e−12 | 1.98e−10 | 9.45e−10 |

## FeF₃ in water against ORCA 7.0.0

[Replay](../benchmarks/scalar_cpcm_orca.py) the [numeric archive](../benchmarks/data/scalar_cpcm_orca7.npz)
with `python -m benchmarks.scalar_cpcm_orca`. To regenerate the 24
inputs and outputs under scratch and write a fresh archive use

```sh
python -m benchmarks.scalar_cpcm_orca --orca "$ORCA_PATH/orca" \
  --collect "$SCRATCH/fe-water-new" --archive "$SCRATCH/fe-water-new.npz"
python -m benchmarks.scalar_cpcm_orca --archive "$SCRATCH/fe-water-new.npz"
```

Sextet UHF, explicit STO-3G, no RI or COSX, $\epsilon=80.151$, ISWIG
and 110 Lebedev points per sphere. Fe and F radii are 2.400 and 1.764 Å.
Use the [same geometry, speed of light, displacement direction and
branch check](M6_ELECTRIC_PC_GRAD.md) as in vacuum. Six displaced
calculations for each of four models give five-point derivatives at
0.008 and 0.004 bohr, extrapolated as $(16D_{.004}-D_{.008})/15$.
The minimum occupied overlap singular value exceeds 0.9939.

All ORCA surface centers have unique partners within 2.31e−8 bohr,
including both 322- and 323-point cavities. The ORCA file reports a
switch threshold of $10^{-7}$ and unscaled charges. The PySCF cavity
retains up to five more points. The comparison rescales ORCA charges
by $f$ and checks the electrostatic energy against $\phi^T f q/2$.
The ORCA property file and the matrices in the regular output are
checked independently. The largest absolute discrepancies across all
24 single points and the four extrapolated slopes are

| Quantity | Native Gaussian solute | Point solute |
|---|---:|---:|
| Surface potential (a.u.) | 2.90e−3 | 3.52e−9 |
| Surface charge after scaling (e) | 5.11e−5 | 1.29e−8 |
| Total energy (Eh) | 5.76e−5 | 1.24e−8 |
| Dielectric energy (Eh) | 5.74e−5 | 1.15e−8 |
| Fe contact density (bohr⁻³) | 2.86e−5 | 4.72e−8 |
| Fe EFG (a.u.) | 5.33e−5 | 1.16e−8 |
| Contact density slope (bohr⁻⁴) | 4.15e−5 | 3.22e−7 |
| EFG slope (a.u./bohr) | 1.45e−5 | 1.21e−7 |

The two models use identical surface interactions. This isolates the
solute potential convention. The magnetic comparison tests a separate
question. After converting the ORCA prefactor to atomic units per unit
spin, the symmetric spin-dipole slopes for DKH2 still differ by
8.48e−5 bohr⁻⁴ with either point or finite nuclei. Reusing the
[component-selection diagnostic](M6_MAGNETIC_PC_SANDHOEFER.md)
determined in vacuum reduces the largest difference in the six printed
components to 1.09e−7 bohr⁻⁴. The corresponding direct symmetric
spin-dipole differences for NR and X2C are below 1.21e−8 bohr⁻⁴.
The diagnostic never changes the operator or the analytic response.
For both solvent models all direct probe derivatives agree with
their own reoptimized, independently contracted tensor differences
within 4.32e−7 in the same atomic units.
