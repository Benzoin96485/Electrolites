# Unrestricted orbital-window gradients

`electrolites.utd_window_grad` differentiates the SCF energy plus
one isolated UHF or UKS TDA, TDHF or TDDFT excitation. The coupled spin
problem can retain arbitrary canonical pairs. One spin can have no
active pairs. Both spins contribute to the orbital relaxation.

```python
from pyscf import gto, scf
from electrolites import utd_window_grad as grad

mol = gto.M(atom='N 0 0 -.1; H .03 .801 .547; H 0 -.821 .529',
            basis='def2-svp', spin=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
td = mf.TDHF().set(nstates=4, conv_tol=1e-10)
roots = grad.solve_window(td, orbwin=((2, 4, 5, 9), (1, 3, 4, 8)))
row = grad.analyze(roots, state=1)
print(row['pairs_by_spin'], row['gradient'])
```

This retains 15 alpha and 15 beta pairs. The gradient has shape
`(natm, 3)` and units Eh/bohr. `kernel` returns this NumPy array.
`analyze` also returns `energy`, `excitation`, `density`, `difference`
and `orbital_response`. Densities have separate spin blocks on the
input device. The [spin-specific population solver](M3_UTD_POPULATION_WINDOW.md)
uses the same selection and densities.

## Selection and limits

* Supply a fresh spin-conserving, conventional UHF/UKS TDA or full
  X,Y driver to `solve_window`. The default solver is `auto`.
  Choose `dense` or `iterative` explicitly when needed. Use one-based
  state numbers. The two inclusive OrbWin rows use zero-based absolute
  MO indices and the [population conventions](M3_UTD_POPULATION_WINDOW.md#inputs-and-scope).
  The alternative `occupied` and `virtual` lists may be permuted and
  different in each spin. An optional boolean `pair_mask` in list order
  further restricts the allowed pairs.
* `analyze` also accepts population and parent `cis_d` or `dh_td`
  projections, GPU frozen-core roots and conventional unrestricted
  native roots with an optional explicit frozen mask. It reports the
  selected indices, masks, counts and the `alpha` and `beta`
  canonical-rotation diagnostics. The energy excludes perturbative
  doubles, localizations and shifts.
* Use complete canonical molecular orbitals, occupied first, real
  spherical AOs, both spins occupied and positive occupied–virtual gaps.
  The default `canonical_tol` is 1e-6 Eh on the complete Fock matrices.
  `gap_tol` is 1e-7 Eh on same-occupation pairs with different selections.
  The default `root_tol` of 1e-6 checks the projected equations.
  `complement_residual` is the maximum residual outside the two
  selections. A large value there can be physical. Degenerate roots,
  crossings of a selection boundary and changes of membership require
  separate treatment. Check enough roots to establish isolation.
* All-electron vacuum and [LR-C-PCM](M3_UTD_CPCM.md) support moving
  Gaussian or point-solute surfaces under equilibrium or optical response.
  `grid_response=False` holds the KS grid fixed. The cavity still moves.
  Standard XC kernel and third derivative requirements apply. Density
  fitting, spin flip and spin–orbit interactions are outside this
  interface. [Scalar ECP windows](M3_TD_WINDOW_ECP_GRAD.md) require
  field-free vacuum references. Computed native Casida roots with complete X,Y can
  enter the adjoint. Projected solves require a full X,Y driver.

## Overlap derivative

Use the [spin-specific canonical rotations](M3_UTD_POPULATION_WINDOW.md#canonical-rotations)
in both the relaxed density and the source for the full coupled
occupied–virtual adjoint. Let `T_s` be the resulting total relaxed
density of spin s. `D_s` is its ground-state density, `F′_s` the
effective field derivative from the two difference densities and the
transition terms including the XC third derivative. The equal-occupation
parts of `T_s−D_s` must contribute to this field. For the coefficient
matrix `C_s` and diagonal orbital energies `ε_s` the term multiplying
`−dS` is the sum over spins of

```text
W_s = sym(C_s ε_s C_sᵀ S T_s + C_s C_sᵀ (L_s + F′_s D_s)).
```

Here `L_s` contains the half-weighted orbital-column derivatives of
both transition channels. Although the eigenvector equation is projected,
the column derivatives retain components along excluded orbitals. This
also holds for a mask with different rows within a single spin sector.
There is no derivative of the discrete membership. The integral, grid
and reaction-field contractions use these relaxed densities directly.

## Independent tests

The [CPU tests](../tests/test_utd_window_grad.py) differentiate
independent SCF plus projected-root energies at ±0.0005 and ±0.00025
bohr along a normalized mixed displacement. Each point rebuilds its
quadrature and surface. Cross-geometry overlaps of both transition
densities identify the root. Eight cases include a fully inactive beta
sector, second roots, UHF, PBE, PBE0, TPSS, CAM-B3LYP, two dielectric
regimes and a point solute. The largest fourth-order error is
2.55e−10 Eh/bohr. Other checks match closed-shell singlet and triplet
gradients in both response models and compare explicitly frozen native
calculations. The [GPU tests](../tests/test_utd_window_grad_gpu.py)
rebuild SCF and projected roots on A100 and exercise dense and
iterative solves and an independent frozen-core driver.

## ORCA nuclear displacements

The [archive](../benchmarks/data/utd_window_grad_orca7.json) pairs
the four NH₂/def2-SVP UHF centers from the
[uniform-field experiment](M3_UTD_POPULATION_WINDOW.md#orca-field-comparisons)
with 80 additional ORCA 7.0.0 EnGrad calculations. Both TDHF windows
use all nine Cartesian coordinates. TDA tests the first H y coordinate
for each window. Each stencil displaces one nucleus by ±0.001 and
±0.0005 bohr, retaining the spin windows, root and conventional J,K.
`both` uses the selection shown above. `vlow` uses alpha `3,4,6,9`
and beta `2,3,5,8`. The latter states have ⟨S²⟩ near 1.76, so the
numbers describe a spin-contaminated root.

The [extractor](../benchmarks/utd_window_grad.py) verifies the input,
convergence, printed windows, energies, dominant spin pair and
multiplicity label at every point. The smallest reported root gap
is 0.04359 Eh. The unrelaxed excited-minus-ground density has a
normalized cross-geometry overlap above 0.9999957 with the corresponding
center, summed over spins using the rectangular AO overlap. All SCF
orbital gradients are below 1.5e−9 and final printed Davidson residuals
below 1e−10. Central energies differ by at most 1.64e−10 Eh.

Maximum absolute discrepancies from the fourth-order ORCA energy
derivative in Eh/bohr follow. The final column tests a fixed source
hypothesis against **all nine** printed gradient components per center.

| Response | Window | Components probed | ORCA EnGrad | Electrolites | Source prediction vs EnGrad |
|---|---|---:|---:|---:|---:|
| TDA | both | 1 | 2.688e−3 | 1.87e−8 | 4.18e−10 |
| TDA | vlow | 1 | 5.339e−4 | 1.28e−7 | 8.80e−10 |
| TDHF | both | 9 | 4.878e−3 | 1.74e−8 | 4.14e−10 |
| TDHF | vlow | 9 | 1.511e−3 | 1.28e−7 | 8.73e−10 |

For TDHF `both` the N z derivative from ORCA energies is
−0.102863374 Eh/bohr. The printed gradient is −0.107741471.
This check uses a root with ⟨S²⟩ about 0.794.

To test the [field-based source hypothesis](M3_UTD_POPULATION_WINDOW.md),
solve the same coupled UHF equation for the proposed change `δZ_s`.
Use `δT_s = sym(V_s δZ_s O_sᵀ)`, where `δZ_s` has virtual rows
and occupied columns. Propagate this change to the one-electron,
Coulomb and exchange terms and the overlap weight

```text
δW_s = sym(O_s (O_sᵀ δF_s O_s) O_sᵀ + V_s δZ_s ε_occ,s O_sᵀ).
```

The transition terms cancel. No gradient is fitted and no new parameter
enters this test. Agreement on all 36 components suggests a common
orbital-response discrepancy in the printed dipole, density and
gradient. The experiment cannot identify a unique internal implementation
cause. The production result follows the energy derivatives.

```sh
python -m benchmarks.utd_window_grad
python -m benchmarks.utd_window_grad --run-orca /path/to/fresh/scratch --write /tmp/check.json
```

Set `ORCA_PATH` to the directory containing `orca` and `orca_2json`
for the second command. The first uses the small archived summaries
and the spin-window density archive.
