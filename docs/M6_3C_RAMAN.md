# A06 · Static Raman spectra of vacuum 3c methods

The molecular HF-3c, PBEh-3c, B3LYP-3c and HSE-3c drivers expose a
Cartesian response and a vibrational projection. The geometry in this
example is a test geometry. Optimize first for an equilibrium spectrum.

```python
from pyscf import gto
from electrolites.composite_3c import composite

mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .6', verbose=0)
mf = composite(mol, 'PBEh-3c')
mf.grids.level = 3
mf.small_rho_cutoff = 0.
mf.kernel(conv_tol=1.e-12, conv_tol_grad=1.e-9)
raw = mf.raman_response()
print(raw['polarizability'], raw['translation'])
spectrum = mf.raman(laser_nm=532.)
print(spectrum['frequency'], spectrum['activity'], spectrum['stokes'])
```

* `raman_response(tol=1e-10, max_cycle=80, block_size=2048)` returns
  `derivative[atom, displacement, field, field]` in bohr²,
  `polarizability` in bohr³, static `hyperpolarizability` in atomic
  units and residuals of both orbital solves. `translation` measures
  the maximum absolute sum over atoms. `beta_symmetry` measures the
  largest cyclic permutation defect. Output arrays are on the host.
* `raman(hessian=None, mass=None, laser_nm=None, temperature=298.15)`
  accepts the same solver options. It also returns harmonic frequencies
  (cm⁻¹), mode tensors (Å²/√amu), activities (Å⁴/amu) and depolarization
  ratios. A positive laser wavelength in nm requests relative Stokes
  weights at the specified temperature in K. The field response is
  static even with a laser wavelength. See `vibrations.raman_modes`.
* Supply an existing total Hessian in Eh/bohr², ordered
  `(atom, atom, displacement, displacement)`, to reuse the modes.
  Otherwise the code takes the [HF-3c Hessian](M6_MINIX_HESSIAN.md)
  or [moving KS-3c Hessian](M6_KS_3C_HESSIAN.md), including the
  geometry-only corrections. The optical calculation has
  `stencil_evaluations=0`. The correction Hessian uses four-point
  differences of analytic correction gradients, reported separately
  as `correction_stencil_evaluations=12*natm`, or zero for a supplied
  Hessian. No displaced electronic SCF is required in either case.

## Response and limits

For a stationary SCF energy, $\alpha_{ij}=-E_{F_i F_j}$.
The Cartesian Raman tensor is the negative second field derivative of
the nuclear **energy gradient**. We solve the first-order CPHF/CPKS
equations for three fields. The three axes and three pair sums give
the six independent second-order densities by polarization. Their
occupied–occupied and virtual–virtual blocks follow from idempotency.
Differentiating the energy-weighted density $P F P/n$ in each spin
channel accounts for Pulay terms, where $n$ is the orbital occupancy.
The force derivative includes the dipole integrals, scalar ECP, Coulomb
and exchange integrals, moving atomic quadrature and third XC derivatives.
D3, gCP and SRB contain no electric field. They affect the modes through
the Hessian.

Use converged, real canonical RHF/RKS or UHF/UKS orbitals with integer
occupations and a gap, at least two electrons, an unperturbed vacuum
reference, and direct or fully fitted J and K. The response checks
the orbital energies and occupations. Users should check the electronic
state and grid convergence separately. For KS use `small_rho_cutoff=0`
before the SCF, an XC implementation with third derivatives and the
original 3c functional. CPU grids require the original Becke partition
and a radius adjustment supported by the moving Hessian. Density
fitting includes the auxiliary basis motion.

GPU calculations use the SCF quadrature for both coupled solves on a
private copy. The solves and XC contractions use the device. AO integral
gradients use the host. For fitted HSE-3c, PySCF 2.13 fits short-range
exchange directly and GPU4PySCF 1.8.1 fits full and long-range exchange
separately. The two fits have different errors. In the water test with
a deliberately small auxiliary basis, using the split gradient on the
CPU short-range reference misses a directional polarizability derivative
by $1.54\times10^{-4}$ bohr². The matching short-range gradient reduces
that error to $3.68\times10^{-7}$ bohr² or less.

## Independent checks

The field-gradient control takes 25 gradients at two field magnitudes.
The maximum Cartesian discrepancies in bohr² were $3.47\times10^{-6}$
for water/HF-3c, $1.71\times10^{-6}$ for NH₂/HF-3c and
$1.43\times10^{-6}$ for water/B3LYP-3c on a level-0 grid.

The [electronic archive](../benchmarks/data/composite_3c_raman.json)
uses a normalized mixed displacement (NumPy seed 43) with four-point
derivatives of fully relaxed polarizabilities at steps 0.005 and 0.0025
bohr. The smallest occupied-space overlap across all displaced SCFs
exceeded 0.9988. KS cases use level-1 quadrature with
`small_rho_cutoff=0`. The two-step checks test differentiation of that
specific quadrature. They cannot establish grid convergence.

| Electronic controls | Cases | Maximum error at 0.005 (bohr²) | At 0.0025 (bohr²) | Static β vs 2n+1 rule (au) |
|---|---:|---:|---:|---:|
| CPU | 10 | 1.13e−5 | 2.21e−5 | 2.08e−11 |
| A100 | 3 | 7.64e−6 | 1.98e−5 | 3.29e−11 |

The CPU controls include HF-3c water, NH₂ and AgH, water/B3LYP-3c,
NH₂/PBEh-3c, AgH/PBEh-3c with fitted J/K, water and CsF/HSE-3c and
fitted HSE-3c on water and NH₂. The A100 controls repeat water/HF-3c,
water/B3LYP-3c and NH₂/PBEh-3c, giving a maximum CPU–GPU Cartesian
difference of $3.50\times10^{-8}$ bohr². For each calculation the
static $\beta$ from second-order densities is checked against the
cubic energy from first-order response only. The maximum translation
residual was $8.57\times10^{-12}$ bohr².

Three additional A100 tests run the full spectrum at the central
geometry, with CPU cross-checks on both optical tensors. They cover
AgH/HF-3c, open-shell NH₂/PBEh-3c and fitted water/HSE-3c. For the
last case the host control fits the full and long-range integrals
separately in both SCF and response. The Cartesian derivatives and
static $\beta$ passed absolute tolerances of $5\times10^{-6}$ au.

## Native ORCA 7.0.0 comparisons

All four native controls use `Freq Raman`, `NoSym`, `NoAutoStart`
and `NoSOSCF`. PBEh-3c uses `NoRI NoCOSX DefGrid3` with `AngularGrid 7`
and `IntAcc 6.5`. HF-3c uses `SCFMode Direct` for the reason below.
The full decks, masses, Hessians and Cartesian derivatives are in
[the native archive](../benchmarks/data/composite_3c_raman_orca7.json).
For this comparison only, both optical tensors use the same native
Hessian and masses, which removes differences in the normal modes.
Reprojecting each native tensor reproduces all printed activities
within $2.1\times10^{-6}$ Å⁴/amu. With a CPU unpruned (100,434) KS
grid the largest absolute deviations are

| Geometry | Method | Cartesian (bohr²) | Activity (Å⁴/amu) | Depolarization |
|---|---|---:|---:|---:|
| H₂O | HF-3c | 3.89e−5 | 4.41e−4 | 1.76e−6 |
| H₂O | PBEh-3c | 9.68e−5 | 4.84e−4 | 1.39e−5 |
| NH₂ | PBEh-3c | 2.65e−4 | 3.33e−3 | 1.29e−5 |
| AgH | PBEh-3c | 0.14778 | 1.60083 | 6.54e−4 |

Replacing `PBEh-3c` with `B3LYP-3c` in the water or AgH input made
ORCA stop at `main_input_check.cpp:1013` with a warning that native
third derivatives for B88 exchange were unavailable and a suggestion to
use LibXC. [Native HSE-3c keyword checks](M6_HSE_3C.md) also preclude
a direct comparison. The independent derivative tests cover both methods.

## AgH grid test

Both AgH calculations use Ag def2-ECP (28 core electrons), the
def2-mSVP contraction (Ag 5s3p2d1f, H 2s, 33 AOs), 42% HF exchange,
and direct J/K. The native output reports exact two-electron response
operators and an exact two-electron gradient. At the (100,434) grid
the total energy agrees to $1.84\times10^{-8}$ Eh. The largest
tensor difference, 0.14778 bohr², occurs in
$\partial\alpha_{xz}/\partial z_\mathrm{H}$. This is a comparison of
two discrete integrations on different grids.

Displacing H along $z$ and recomputing the polarizability exposes
sensitivity in both programs. For a fixed grid specification the
four-point derivative uses the fully relaxed SCFs at $\pm h$ and
$\pm 2h$. In these tables $h$ is in bohr and entries give
$\partial\alpha_{zz}/\partial z_\mathrm{H}$ in bohr². The final two
rows test the quadrature through displaced polarizabilities only.

| Integration | Analytic | 0.005 | 0.0025 | 0.0005 | 0.00025 |
|---|---:|---:|---:|---:|---:|
| ORCA, original | 9.061459 | 8.539397 | 8.536160 | 8.535965 | 8.535967 |
| ORCA, explicit response grid | 9.059150 | — | — | 9.059178 | 9.059175 |
| ORCA, dense | 8.387603 | 8.412697 | 8.389256 | — | — |
| CPU (100,434) | 9.111204 | 9.055711 | 9.106780 | 9.111224 | 9.111244 |
| CPU (110,770) | — | 8.579356 | 8.605185 | — | — |
| CPU (120,1202) | — | 8.357867 | 8.283976 | — | — |

The first two rows keep the native SCF grid of 70,594 points and
energy of −147.512697319100 Eh. Only the second explicitly requests
`Z_GridXC 7 Z_IntAccXC 6.5` in `%method`. For each setting,
`Freq Raman` gives the analytic column and separate `Polar 1`
calculations give the finite differences. At 0.00025 bohr the absolute
discrepancy falls from 0.52549 to $2.59\times10^{-5}$ bohr². This
isolates the role of the response integration settings without changing
the SCF. The small-step mismatch in the original calculation gives
no reason to adjust the analytic 3c equations.

The dense control uses `AngularGrid 7 IntAcc 8 GridPruning 0
HGridReduced false Z_GridXC 7 Z_IntAccXC 8 Z_Tol 1e-10`, with
129,521 SCF points. The three native activities are 83.503000,
83.467634 and 75.684261 Å⁴/amu. The sensitivity to quadrature
is large in both programs. The available grids do not establish a
converged absolute Raman activity for AgH. The
[grid archive](../benchmarks/data/composite_3c_raman_grid.json)
stores the input changes, analytic components and raw polarizabilities.
The default and explicit response-grid controls are evidence about
this ORCA 7.0.0 setup and do not establish a universal implementation
error.

## ORCA 7.0.0 conventional HF Raman termination

On the same water geometry the default HF-3c calculation selected
`Conventional`. It converged the SCF, then failed in `PROPERTIES`
at `shark_driver_fock_2el.cpp:734` with `Conv selected with HF exchange
needed but ILIST4 passed==0`. There was no `RAMAN SPECTRUM` or
`ORCA TERMINATED NORMALLY` marker. The process returned **0**. Setting
`%scf SCFMode Direct ... end` yielded both markers and the same
printed energy. Two ordinary RHF controls remove all 3c corrections.
Their default was `Direct`, and forcing `Conventional` reproduced the
same failure.

| Input on water | Energy (Eh), both runs | Default mode | Conventional | Direct |
|---|---:|---|---|---|
| HF-3c | −75.511933649152 | Conventional | abort | spectrum |
| RHF MINIX NoRI NoCOSX | −75.503578826928 | Direct | abort | spectrum |
| RHF def2-SVP NoRI NoCOSX | −75.960677277594 | Direct | abort | spectrum |

All six processes returned zero. This supports an integral-mode
dependency in the tested ORCA build. The [six input decks and observed
markers](../benchmarks/data/composite_3c_raman_mode_orca7.json) let
downstream checks require both normal termination and a property table.
The experiment does not identify the internal cause or cover other releases.

## Reproduction

Use a new scratch directory for each native run. The ORCA executable is
optional for replay from the committed measurements.

```bash
python -m benchmarks.composite_3c_raman
python -m benchmarks.composite_3c_raman --run "$SCRATCH/tensors"
python -m benchmarks.composite_3c_raman --run "$SCRATCH/tensors" --gpu --cases water_hf water_b3lyp nh2_pbeh
python -m benchmarks.composite_3c_raman --collect "$SCRATCH/tensors" --data new.json
python -m benchmarks.composite_3c_raman_orca
python -m benchmarks.composite_3c_raman_orca --run "$SCRATCH/raman" --orca "$ORCA" --jobs 2 --data native.json
python -m benchmarks.composite_3c_raman_mode "$SCRATCH/mode" --orca "$ORCA" --out modes.json
python -m benchmarks.composite_3c_raman_grid
python -m benchmarks.composite_3c_raman_grid --run "$SCRATCH/grids" --orca "$ORCA" --jobs 2 --data grids.json
python -m pytest -q tests/test_composite_3c_raman.py
```
