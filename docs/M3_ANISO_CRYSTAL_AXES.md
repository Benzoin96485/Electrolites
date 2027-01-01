# Magnetic and anisotropy axes in a crystal

[Magnetic anisotropy](M3_ANISO.md) supplies the principal values and
Cartesian axes. `aniso.crystal_axes` places points on those lines in a
direct crystallographic basis. The default distance from the center is
1 Å, following the `ABCC_abc` and `ABCC_center` specification in the
[ORCA 7 manual, section 5.33](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html).

## Example

This example replays the small H₂O⁺ magnetic doublet in the synthetic
triclinic cell of the [paired ORCA control](M3_ANISO_ABCC_ORCA.md).
Run it from the repository root.

```python
import json
from benchmarks.aniso_crystal import DATA
from benchmarks.aniso import model
from electrolites import aniso

row = json.loads(DATA.read_text())['H2O+']
p = aniso.pseudospin(model(row['model']))
cell = aniso.CrystalCell(row['cell'])
g = aniso.crystal_axes(p, cell, row['center'])
print(g.values, g.groups)
print(g.positive.T, g.negative.T)
```

Each column in `g.positive` or `g.negative` is one unwrapped fractional
position. For example, the two points for the first axis are approximately
(0.25528516, 0.27797674, 0.37566853) and (0.01871484, 0.28202326, 0.38433147).
Their midpoint is (0.137, 0.280, 0.380). Reversing the sign of an eigenvector
interchanges its two points.

- For a magnetic multiplet `p`, `aniso.crystal_axes(p, cell, center)` uses
  the full lab-frame magnetic moment. It redetermines the principal axes
  of the trace metric used by `aniso.main_axes` even when `p` was constructed
  with a different operator or a user-selected frame. Higher-rank contributions
  to the moment enter this metric.
- For spin at least one, pass `p.zfs()` or another
  `qdpt.ZeroFieldSplitting` for the rank-two D tensor. Its axes retain the
  order of `zfs.axes`, increasing absolute principal value. Signed principal
  values are in cm⁻¹.
- For an existing orthonormal frame, use `cell.axes(values, axes, center)`.
  The three columns of `axes` must correspond to `values`. The low-level
  conversion preserves their order and accepts either handedness. The
  optional `distance_angstrom` is positive. All three calls take a
  **fractional** center.

## Frame, metric and unresolved lines

Supply `(a,b,c,alpha,beta,gamma)` in Å and degrees. Angles α, β and γ are
between b and c, c and a, and a and b respectively. In the default frame
a lies along +x, b in the xy plane on the positive y side, and c has
positive z. The columns of `cell.matrix_angstrom` are the direct lattice
vectors. For example, `cell.cartesian_angstrom(f)` maps fractional
coordinates to this frame, and `cell.fractional(xyz)` reverses the map.
Both accept a single vector or a (3, N) array of columns.

Let $B$ contain these direct vectors and $G=B^T B$ be the cell metric.
The upper triangular factor of the angular Gram matrix, scaled by the
three lengths, produces $B$ in the standard frame. This is equivalent
to the trigonometric orthogonalization in
[Glasser, J. Appl. Cryst. 53, 1101–1107 (2020), section 2.1](https://doi.org/10.1107/S1600576720007311).
For an active lab rotation $Q$ use `CrystalCell(parameters, rotation=Q)`
so that the basis becomes $Q B$. Lattice lengths and angles alone cannot
determine an arbitrary lab rotation. A translation drops out of axis
displacements. Keep the fractional center consistent with the crystal
origin. For Cartesian unit columns $U$ and distance $d$ in Å,

```math
V=B^{-1}U,\qquad V^TGV=I,\qquad F_\pm=f_0\mathbf{1}^T\pm dV .
```

`fractional` holds $V$ per Å. A unit Cartesian displacement generally
has a fractional vector of Euclidean length different from one. The code
solves the linear systems directly. It rejects impossible angles, zero
volume and severely ill-conditioned cells. It retains negative coordinates
and points outside the unit cell so the displayed displacement keeps its
length and direction. There is no symmetry expansion, nearest-image
selection, CIF parser or crystal-field calculation in the conversion.

`groups` lists zero-based column indices in each principal subspace.
The maximum spread within each group is bounded by
`atol + rtol * max(abs(values))`, by default `1e-8 + 1e-7 * max(abs(values))`.
`atol` has the units of the principal values. Choose tolerances consistent
with the numerical accuracy of the input. `resolved` marks the one-dimensional
groups. Inside an unresolved group the returned columns are just one basis
of the space. For comparisons use the projectors in the same order as
`groups`. For group $J$ they are

```math
P_{\rm cart}=U_J U_J^T,\qquad
P_f=B^{-1}P_{\rm cart}B=V_J V_J^T G,\qquad P_f^T G=G P_f .
```

`cartesian_projectors` holds $P_{\rm cart}$ and `projectors` holds $P_f$.
An axial tensor gives a plane and a line. An isotropic tensor gives one
three-dimensional space. The formula is invariant under any orthogonal
change of basis within a group. Compare subspaces in a common frame and
match them by principal values.

## Independent checks

The [tests](../tests/test_aniso_crystal.py) use the measured triclinic
cell and Co1, Cl1 through Cl4 atomic sites reported by
[Baughman, Shane and McCormick, Acta Cryst. E67, m1 (2011)](https://journals.iucr.org/e/issues/2011/01/00/cv2786/index.html).
The cell parameters are (6.9179, 8.2866, 13.4395, 72.188, 87.292, 69.045).
The fractional Co site is (0.08521, 0.39063, 0.24591). Retaining the
reported negative ligand coordinates gives a volume of 683.31239 Å³
against 683.31(5) Å³. With the rounded fractional coordinates the largest
deviations from Table 1 are 0.000102 Å across four Co–Cl distances and
0.00628° across six Cl–Co–Cl angles. This tests the experimental geometry.

An optional check with ASE 3.27.0 converts 497 random rotated cells and
centers using `Cell.fromcellpar`, `cartesian_positions` and `scaled_positions`.
The largest difference in the fractional positions is 1.84e−15. Rotating
the two degenerate axes within their plane changes the fractional projector
by at most 2.67e−15. Other checks cover the analytic inverse of the ORCA
manual's hexagonal cell, unrestricted signs, a nonprincipal pseudospin
frame, an isotropic moment and invalid cells.

### ORCA Cartesian reference

`python -m benchmarks.aniso_crystal` replays the [small archive](../benchmarks/data/aniso_crystal_orca7.json)
and the [CoH₂ moment archive](../benchmarks/data/aniso_ito_orca7.json).
The calculations use the same electronic energies and matrices for
Electrolites and ORCA 7.0.0. The g and D references come from successful
SINGLE_ANISO Cartesian tables. For D use the last three columns, which
refer to the initial Cartesian frame. Axes are matched by the signed
principal value, then aligned by sign. All lines in these controls are
resolved. The molecular CoH₂ data use a test hexagonal cell with Co at
the origin for the conversion. The CoCl₄²⁻ data use the [second native
ABCC pair](M3_ANISO_ABCC_ORCA.md#second-pair-at-a-measured-triclinic-geometry),
with ASE mapping the experimental Co and four Cl sites to Cartesian
coordinates. The archive retains the four lowest spin–orbit states used
in the pseudospin analysis. This tests the isolated-ion calculation
at the experimental geometry. The susceptibility of the crystal and
the effects of counterions are outside this comparison.

| System | Tensor | Largest main-value error | Largest Cartesian component error | Fractional site error from rounded axes |
| --- | --- | ---: | ---: | ---: |
| H₂O⁺ | g | 3.07e−9 | 4.74e−7 | 7.70e−8 |
| CoH₂ | g | 3.43e−9 | 4.28e−7 | 4.55e−8 |
| CoH₂ | D | 0.000481 cm⁻¹ | 3.83e−7 | 4.07e−8 |
| CoCl₄²⁻ | g | 2.97e−9 | 5.00e−7 | 5.74e−8 |
| CoCl₄²⁻ | D | 0.000485 cm⁻¹ | 4.85e−7 | 5.18e−8 |

The last column compares with an independent conversion of the six-decimal
Cartesian data using direct trigonometric vectors and reciprocal cross
products. With full-precision Cartesian axes both conversions agree to
4.2e−17. Native ORCA ABCC fractional output was unavailable due to a
[reproducible utility failure](M3_ANISO_ABCC_ORCA.md). No conclusion about
an undocumented ORCA axis orientation or sign convention follows from
this comparison. The [OpenMolcas SINGLE_ANISO manual](https://molcas.gitlab.io/OpenMolcas/sphinx/users.guide/programs/single_aniso.html)
describes a Cartesian magnetic center for its standalone ABCC input.
Convert that center to fractional coordinates before using this API.

For a fresh H₂O⁺ control, follow the [paired input instructions](M3_ANISO_ABCC_ORCA.md).
Use `python -m benchmarks.aniso_crystal --collect DIR radical` to print a
record. Collection checks that only the two ABCC lines changed, the two
electronic data files match byte for byte and the off calculation includes
the utility completion marker.
