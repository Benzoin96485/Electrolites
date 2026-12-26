# ORCA 7.0.0 Skala force constants and displaced SCFs

[The controls](../benchmarks/skala_orca_hessian.py) use the water and NH₂
geometries in [the ground-state tests](M6_SKALA.md). Every job uses def2-SVP,
TightSCF, NoRI, NoSym, `NThreads_Skala 3` and `WeightCut 0.0`. Each molecule
has four frequency jobs and six separate displaced gradient jobs. The
[archive](../benchmarks/data/skala_hessian_orca7.json) contains the inputs,
masses, Hessians, dipole derivatives, spectra and convergence observations.

## Frequency requests

Both `! Freq` jobs issue the warnings `Analytical Hessian is not available
for the Skala DFT functional!` and `Switching to Numerical Frequencies!`
and complete normally. The resulting numerical increment is 0.005 bohr.
All eight jobs use central differences with translation invariance and
12 displacements. The other profiles request `NumFreq` with a 0.002 bohr
step. DefGrid2 contains 12781 and 12778 points respectively. DefGrid3
contains 32980 and 32972.

| System | Profile | Wavenumbers (cm⁻¹) | Intensities (km/mol) |
|---|---|---|---|
| H₂O | Freq, DefGrid2 | 1621.07, 3874.66, 4010.17 | 67.227, 10.625, 51.990 |
| H₂O | NumFreq, DefGrid2 | 1619.20, 3873.20, 4009.35 | 63.814, 9.853, 51.334 |
| H₂O | NumFreq, DefGrid3 | 1623.51, 3887.52, 4013.75 | 50.106, 15.564, 53.734 |
| H₂O | NumFreq, DefGrid2, All-Criteria | 1619.42, 3877.89, 4009.54 | 61.782, 13.189, 57.968 |
| NH₂ | Freq, DefGrid2 | 1536.05, 3354.27, 3554.66 | 20.866, 3.579, 2.653 |
| NH₂ | NumFreq, DefGrid2 | 1531.95, 3345.76, 3550.95 | 21.380, 6.364, 4.036 |
| NH₂ | NumFreq, DefGrid3 | 1527.94, 3364.92, 3568.89 | 19.891, 2.758, 1.294 |
| NH₂ | NumFreq, DefGrid2, All-Criteria | 1532.14, 3354.78, 3554.94 | 19.862, 3.636, 2.559 |

The fourth profile changes only the SCF convergence check relative to
NumFreq on DefGrid2. Reprojecting each ORCA Cartesian Hessian and polar
tensor with the archived masses and the [Electrolites IR
driver](M6_SKALA_HESSIAN.md) agrees with the ORCA spectra within
0.0003 cm⁻¹ and 0.000005 km/mol. This isolates the rigid-body projection,
mass normalization and intensity conversion.

The choice of finite difference and grid has a much larger effect.
On DefGrid2 the step change moves individual wavenumbers by up to 1.87
and 8.52 cm⁻¹ for H₂O and NH₂. Changing the grid at 0.002 bohr moves
them by up to 14.32 and 19.17 cm⁻¹. The different SCF histories below
also affect these numbers. The ORCA and PySCF quadrature families differ.
Use [matched-grid finite differences](M6_SKALA_HESSIAN.md#independent-validation)
for a test of the electronic derivatives.

## Why nominally identical displacements disagree

For the first H atom's x displacement ($h=0.002$ bohr), record the two
gradient and dipole values that enter ORCA's own numerical frequency run.
Compare with two independent `EnGrad` jobs using the same grid, nominal
step, thresholds and method. The largest coordinate mismatch is about
1e−11 bohr from the Å-to-bohr conversion. For both molecules the
negative displacement inside NumFreq starts from saved orbitals (`MOREAD`)
and reports convergence in just three cycles. Separate calculations
start from `MODEL POTENTIAL`. In the default `Total+1el-Energy` mode, the
last maximum density changes of the negative internal steps are
8.26e−5 and 3.71e−5 respectively. Both exceed the printed 1e−7 density
tolerance. The code reports an energy-based stop.

The following signed differences are NumFreq minus independent EnGrad.
$A_{xx}$ is the H(1) dipole derivative in e and $H_{xx}$ the corresponding
diagonal force constant in Eh/bohr².

| System | DefGrid | SCF check | NumFreq $A_{xx}$ | EnGrad $A_{xx}$ | Δ$A_{xx}$ | Δ$H_{xx}$ |
|---|---:|---|---:|---:|---:|---:|
| H₂O | 2 | Default | 0.15527261 | 0.17234609 | −0.01707348 | −4.030e−4 |
| H₂O | 2 | `ConvCheckMode 0` | 0.17122849 | 0.17122081 | +7.681e−6 | +4.715e−7 |
| H₂O | 3 | Default | 0.17579136 | 0.16859351 | +0.00719785 | −2.104e−4 |
| NH₂ | 2 | Default | −0.07495481 | −0.06081380 | −0.01414102 | −1.454e−3 |
| NH₂ | 2 | `ConvCheckMode 0` | −0.05804465 | −0.05802331 | −2.134e−5 | +3.450e−6 |
| NH₂ | 3 | Default | −0.04323898 | −0.04915456 | +0.00591558 | −1.875e−5 |

Changing just `%scf ConvCheckMode 0 end` selects `All-Criteria`. The four
internal H(1)x points now take eight cycles each, with maximum density
changes below 3e−8. The independent runs can still accept two consecutive
energy checks with a “reasonable” density change, as ORCA indicates in
its output. The archive records the observed changes and tolerances,
including the cases where an individual density criterion is exceeded.
A 6e−5 a.u. difference in the displaced dipole produces a 0.015 e slope
change when divided by $2h$. The controlled change in stopping criterion
strongly supports SCF path sensitivity as a source of the disagreement.
The small residual and the effect of grid choice remain separate issues.

## Recommended convergence check

For these molecules start with `TightSCF`, `%scf ConvCheckMode 0 end`
and `WeightCut 0.0` for both the parent frequency request and the
independent displacement controls. Inspect the achieved density changes
and gradient norms at the displaced points. Compare at least two step
sizes and grids before interpreting a spectrum. Matching only the name
of the SCF preset or the energy threshold is insufficient. At the same
step and grid this one change moves wavenumbers by up to 4.69 cm⁻¹ in
water and 9.02 cm⁻¹ in NH₂, and intensities by 6.63 and 2.73 km/mol.
The recommended setting was tested on DefGrid2. It provides a starting
point for validation and gives no guarantee for another molecule or grid.

## Reproduction

Use ORCA 7.0.0 with its matching CPU checkpoint and LibTorch as described
in [the Skala controls](M6_SKALA.md). Keep the work folder on scratch.

```bash
python -m benchmarks.skala_orca_hessian --orca "$ORCA_PATH/orca" \
    --work "$SCRATCH/skala-freq" --out skala_hessian_orca7.json
python -m pytest -q tests/test_skala_orca_hessian.py
```

The driver captures only the two relevant internal steps of each
DefGrid2 NumFreq job while ORCA writes and removes transient results.
It checks the serial x86-64 result format (one displacement index and
three double precision dipole components), geometry, convergence and
the numerical derivatives reconstructed from these values. The H(1)x
gradient slope and all three dipole slopes must match the final
`.hess` data within 5e−10 in atomic units. No transient result files
or model weights are distributed. Use `--collect` in place of `--orca
"$ORCA_PATH/orca"` to reread completed runs with their two saved steps.
