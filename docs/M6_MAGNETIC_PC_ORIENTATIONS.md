# Neutral-molecule checks of relativistic HFC components

Six axis permutations of the same UHF calculation give **two clusters**
for certain off-diagonal spin hyperfine components reported by ORCA 7.0.0.
The groups predict a seventh orientation, without an Electrolites density
or operator. Averaging the six permutations removes the component choice
but leaves a much larger DKH spin-dipole difference. The two observations
have different implications for comparisons with ORCA.

## A check using ORCA alone

The [FeF₃ data](../benchmarks/data/magnetic_pc_orientations_iron_orca7.json)
use the undeformed high-spin sextet of the [electric response tests](M6_ELECTRIC_PC_GRAD.md)
with STO-3G. The [PHF data](../benchmarks/data/magnetic_pc_orientations_phf_orca7.json)
use a neutral doublet with cc-pVDZ-DK. In Å the positions are P at the
origin, H at $(−0.90,1.10,0.15)$ and F at $(−1.07,−1.05,0.42)$.
These fixed geometries test components at Fe and P. Neither geometry is
assumed to be stationary. The basis contractions are supplied explicitly.
Each system has eight choices of Hamiltonian and picture change (PC), with
one fresh all-electron UHF calculation per orientation. The controls use
`NoSym`, `NoAutoStart`, `NoRI`, `NoCOSX`, `OneCenter false` for
relativistic runs and the same `rho, fgrad, aiso, adip` probes.

A permutation uses $R=\det(P)P$ with $P$ the permutation matrix. The
common sign keeps the rotations proper and cancels in a rank-two tensor.
The [seventh rotation](M6_MAGNETIC_PC_SANDHOEFER.md#a-rotation-check-independent-of-electrolites)
mixes all three coordinates. For each rotated molecule bring the reported
matrix back to the original axes as $R^\mathsf{T} A(Rx) R$. All magnetic
values below are in bohr⁻³ after removing `PPP=1000000`.

For example, exchanging x and y and negating all coordinates leaves the
xy element of a symmetric tensor unchanged. The printed `Total HFC matrix`
gives these values in MHz with the diagnostic prefactor still applied.

| System | Method | Original xy | Rotated yx | Difference in 0.0001 MHz steps |
|---|---|---:|---:|---:|
| FeF₃ | DKH2 PC2 | −1107.6909 | −1107.7033 | 124 |
| PHF | X2C PC2 | 37442.8589 | 37442.6055 | 2534 |

The benchmark uses the higher precision `ARaw` from the property files and
checks the rounded text against it. The following table gives the maximum
off-diagonal span over six permutations, the largest change from the
original to the tilted frame after transforming back, and the span of
sorted eigenvalues **after removing the isotropic part** over all seven
frames. Each column uses the largest absolute component.

| System | Hamiltonian, PC | Off-diagonal span | Tilt | Traceless eigenvalue span |
|---|---|---:|---:|---:|
| FeF₃ | NR, 0 | 5.41e−11 | 2.35e−10 | 7.16e−11 |
| | DKH2, 0 | 5.28e−11 | 5.36e−10 | 1.37e−10 |
| | DKH1, 1 | 7.62e−10 | 6.17e−10 | 2.94e−10 |
| | DKH2, 1 | 7.18e−10 | 7.32e−10 | 3.22e−10 |
| | DKH2, 2 | 1.24e−8 | 1.04e−8 | 4.79e−9 |
| | DKH2, 2 Gaussian | 1.25e−8 | 1.05e−8 | 4.79e−9 |
| | X2C, 1 | 1.25e−8 | 3.81e−9 | 4.74e−9 |
| | X2C, 2 | 4.62e−9 | 1.37e−9 | 1.69e−9 |
| PHF | NR, 0 | 4.51e−9 | 1.84e−9 | 4.43e−9 |
| | DKH2, 0 | 1.83e−9 | 1.22e−8 | 3.94e−9 |
| | DKH1, 1 | 1.02e−8 | 6.73e−9 | 8.28e−9 |
| | DKH2, 1 | 7.81e−9 | 9.42e−9 | 4.86e−9 |
| | DKH2, 2 | 2.41e−8 | 2.26e−8 | 2.14e−8 |
| | DKH2, 2 Gaussian | 2.26e−8 | 1.86e−8 | 1.72e−8 |
| | X2C, 1 | 2.53e−8 | 1.74e−8 | 2.05e−8 |
| | X2C, 2 | 2.53e−7 | 7.49e−8 | 1.88e−7 |

Across 112 calculations, relative to the corresponding unrotated input,
the largest energy change is 2.03e−9 Eh or less. Printed ⟨S²⟩ is unchanged
within each group. Contact densities and back-transformed EFGs change
by at most 2.01e−9 and 7.67e−10 in atomic units. The PHF isotropic HFC
changes by as much as 1.34e−8 bohr⁻³ even at NR. This limits conclusions
from the smaller shifts. The off-diagonal spans in the two examples above
exceed both corresponding NR and PC0 controls by factors of at least 50.

## Predicting a seventh orientation

Use the component rule from the [one-electron check](M6_MAGNETIC_PC_SANDHOEFER.md).
Suppose a general real tensor $B$ rotates covariantly. At each orientation
retain all diagonals and three ordered entries of $RBR^\mathsf T$, then
copy those entries into their transposed positions. Use xy, zx and zy for
DKH, and yx, zx and zy for X2C. Each ordered off-diagonal entry in the
original axes is sampled exactly three times by the six permutations.
The [benchmark](../benchmarks/magnetic_pc_orientations.py) forms their
separate means. The diagonals use all six samples.

The resulting $B$ predicts the tilted output by applying the same rule
once in that frame. A competing prediction uses $(B+B^\mathsf T)/2$,
which equals the six-frame mean identically, even with noisy samples.
The table compares both predictions with the **unused** seventh output
in its own frame. Within-group error is the largest absolute residual
of the retained entries relative to their separate means.

| System | PC2 | Within group | Symmetric prediction | Ordered prediction |
|---|---|---:|---:|---:|
| FeF₃ | DKH2 | 2.66e−10 | 5.06e−9 | 7.41e−10 |
| PHF | X2C | 4.94e−9 | 1.02e−7 | 6.64e−9 |

This supports a component selection effect in these printed quantities.
A simultaneous transpose of the inferred matrix and the selection mask
would give exactly the same outputs. This experiment alone cannot
identify the internal convention, subroutine or physical operator.

## Independent UHF and the remaining DKH difference

A second set of 112 SCFs uses the [scalar Hamiltonians](M6_MAGNETIC_PC.md)
and a direct Pauli-integral construction. The occupied-space test rotates
real s, p and d basis functions on each center, with d represented by
traceless Cartesian quadratics. It checks the AO overlap in each frame and
the singular values of the overlap between occupied spaces for both spins.
The smallest of these singular values exceeds 0.99999999999. This tests
state continuity in the independent calculation. The energy and ⟨S²⟩
differences from ORCA are below 2.8e−9 Eh and 4.7e−7. The complete
Electrolites spin tensor changes by less than 5e−10 bohr⁻³ on rotation
back to the original axes.

Compare the six-frame ORCA mean to two symmetric tensors in the original
frame. The first comes from symmetrizing the complete direct result $D$.
The second uses the same trace but the traceless part of the result
with the magnetic AO indices interchanged **before decoupling** for DKH.
For X2C both predictions use $D$. The AO interchange and the Cartesian
component selection above act on different indices.

| System | Hamiltonian, PC | Mean vs direct | Mean vs diagnostic |
|---|---|---:|---:|
| FeF₃ | DKH2, 0 | 7.56e−10 | 7.56e−10 |
| | DKH1, 1 | 1.76e−4 | 6.77e−10 |
| | DKH2, 1 | 1.76e−4 | 6.80e−10 |
| | DKH2, 2 | 1.23e−4 | 7.01e−10 |
| | DKH2, 2 Gaussian | 1.23e−4 | 7.07e−10 |
| | X2C, 2 | 7.44e−10 | 7.44e−10 |
| PHF | DKH2, 0 | 1.02e−9 | 1.02e−9 |
| | DKH1, 1 | 4.75e−3 | 1.71e−9 |
| | DKH2, 1 | 4.75e−3 | 9.37e−10 |
| | DKH2, 2 | 3.16e−3 | 9.38e−10 |
| | DKH2, 2 Gaussian | 3.16e−3 | 2.34e−9 |
| | X2C, 2 | 2.52e−9 | 2.52e−9 |

The ordered tensor inferred from the six permutations agrees with the
unsymmetrized diagnostic to 5.11e−9 across all 16 models. The DKH
difference therefore survives removal of the Cartesian selection effect.
The [published equations and Pauli checks](M6_MAGNETIC_PC_SANDHOEFER.md#checking-the-paper)
give no justification for an AO interchange restricted to the traceless
part. Both diagnostics stay outside the production path. These results
concern the requested spin terms in ORCA 7.0.0, with no inference for
other versions, total EPR responses, or the accuracy of either model
against experiment.

## Reproduction

Run in the source tree. The first two commands need neither ORCA nor new
SCFs. Add `--scf` to rerun both spin channels independently at each geometry.

```bash
python -m benchmarks.magnetic_pc_orientations iron
python -m benchmarks.magnetic_pc_orientations phf
python -m benchmarks.magnetic_pc_orientations phf --scf --case x2c2
python -m pytest -q tests/test_magnetic_pc_orientations.py
```

For new ORCA data choose a fresh directory. Omit `--orca` to parse
completed jobs. The input digest covers all 56 decks per system.
Only the condensed values are archived.

```bash
for system in iron phf; do
  python -m benchmarks.magnetic_pc_orientations "$system" \
    --collect "$SCRATCH/rot-$system" --orca /path/to/orca \
    --archive "$SCRATCH/rot-$system.json" || exit 1
done
```
