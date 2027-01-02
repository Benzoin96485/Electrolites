# Double-hybrid polarizability with scalar ECPs

The static [electric energy curvature](M3_MP2_POLARIZABILITY.md) and
[adiabatic dynamic response](M3_DH_DYNAMIC.md) support real canonical
RKS and UKS with scalar molecular ECPs. The same public entry points
handle CPU and GPU objects. The ECP is fixed in a length-gauge electric
field. The [valence convention](M3_MP2_ECP_DYNAMIC.md#conventions)
includes effective nuclear charges in the permanent dipole. All
frequencies and properties below use atomic units.

```python
from pathlib import Path
import sys
from pyscf import dft, gto
from pyscf.gto.basis import parse_gaussian
from electrolites import mp2_polar
from electrolites.dhdft import PARAMETERS

m = gto.M(atom="Rb 0 0 0; H 0 0 4.47", unit="bohr", basis="def2-svp",
          ecp={"Rb": "def2-svp"}, charge=1, spin=1, verbose=0)
xc, os, ss = PARAMETERS["PBE0-DH"]
mf = dft.UKS(m, xc=xc)
mf.small_rho_cutoff = 0
mf.grids.atom_grid = (110, 770)
mf.grids.prune = None
mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
path = Path(sys.prefix)/"share/psi4/basis/def2-svp-ri.gbs"
aux = {s: parse_gaussian.load(path, s) for s in ("Rb", "H")}
opts = dict(c_os=os, c_ss=ss, auxbasis=aux)
p = mp2_polar.polarizability(mf, **opts)
d = mp2_polar.polarizability(mf, freq=[0., .04, .13j], **opts)
print(p["dipole"], d["isotropic"])
```

Use nonresonant frequencies. The [double-hybrid
restrictions](M3_DH_DYNAMIC.md#bounds-and-failure-modes) continue to
apply. The spin weights refer to the explicit electrons. The frozen
space excludes any electrons already replaced by the ECP. The exchange
and correlation kernels act on the explicit density. This model has no
polarizable core, reconstructed core density or spin–orbit channels.
A converged SCF energy alone does not establish convergence of the
response quadrature.

## Independent electrical fields

The [tests](../tests/test_dh_ecp_dynamic.py) use off-axis LiH₃ and LiH₂
with a synthetic two-electron scalar ECP. With 4 and 3 electrons
respectively, these are closed-shell and open-shell controls. The fixed
(10, 26) quadrature is for differentiation tests. The directional vector
is $(0.6,-0.48,0.64)$. RKS freezes one explicit pair and UKS retains
all occupied orbitals. TPSS denotes the scaled test functional in the
[recipe table](../benchmarks/dh_dynamic.py).

For the static test, repeat SCF and PySCF spin-scaled RI-MP2 under seven
uniform fields at spacing 0.001 and difference the total and correlation
energies. In addition to the examples below, the static check includes
RSX-QIDH/RKS. Across these checks the dipole and static polarizability
projections differ by at most 1.28e−11 and 3.29e−8 for the separate
SCF and perturbative contributions.

The [nonlinear periodic solver](../benchmarks/_dh_floquet.py) uses
the energy and potential of the density functional, with no second or
third XC derivatives. For each frequency it evaluates the quasienergy
through Fourier order ±3 at amplitudes 0, ±0.001 and ±0.0005.
The table gives the larger absolute error of the SCF and correlation
projections after Richardson extrapolation.

| Recipe | Reference | Frequency 0.028 | Frequency 0.088i |
|---|---|---:|---:|
| B2PLYP | RKS | 1.29e−8 | 2.84e−9 |
| PBE0-DH | UKS | 9.04e−9 | 2.87e−8 |
| TPSS | RKS | 2.19e−8 | 1.52e−8 |
| TPSS | UKS | 6.94e−8 | 5.71e−8 |


## ORCA 7.0.0 and quadrature dependence

The [32 native inputs and records](../benchmarks/data/dh_ecp_dynamic_orca7.json)
use RbH along z at 4.47 bohr and its vertical cation. Both use def2-SVP,
def2-ECP with 28 removed electrons, def2-SVP/C, no further freezing,
conventional SCF and Libxc forms of the double hybrids. The reference
property is the MP2 tensor with relaxed density. The first ORCA grid uses
`DefGrid3` and `Z_GridXC 6 Z_IntAccXC 5.0`. The dense variant uses
`AngularGrid 7 IntAcc 7 GridPruning 0 HGridReduced false Z_GridXC 7
Z_IntAccXC 7`. The Electrolites calculations use PySCF's unpruned
(110, 770) grid. Its angular order matches the dense ORCA setting.
The radial nodes, partition and screening still differ.

The table gives the computed $(\alpha_{xx},\alpha_{zz})$ pair for
each setting. The RbH/B2PLYP property shows particularly poor grid
convergence. Treat these values as numerical diagnostics.

| Molecule and method | ORCA DefGrid3 | ORCA dense | Electrolites (110, 770) |
|---|---:|---:|---:|
| RbH B2PLYP | 34.48694, 111.07185 | 49.04978, 101.45905 | 98.52881, 124.80936 |
| RbH PBE0-DH | 44.53882, 85.71008 | 44.52450, 85.67283 | 44.51690, 85.53010 |
| RbH⁺ B2PLYP | 9.77092, 12.83833 | 9.73610, 12.86108 | 9.57756, 12.82363 |
| RbH⁺ PBE0-DH | 9.50772, 12.69957 | 9.68536, 12.71732 | 9.72132, 12.76104 |

The total energy differences between the dense ORCA controls and
Electrolites are below 5.56e−8 hartree. Even the SCF responses differ by
up to 0.25138 on RbH/B2PLYP. The disagreement is amplified in the
perturbative contribution, where third XC derivatives enter.

### Native step test

Keep the dense native settings fixed. Run four more single points for
each system at $F_z=\pm0.00025,\pm0.0005$ with a zero field origin.
The following are the z components from the native tensor, the
five-point second derivative of the energy with sign reversed and
the fourth-order derivative of the relaxed dipole. The energy printed
in the output has only twelve digits after the decimal point.

| Molecule and method | Analytic | Energy curvature | Dipole slope |
|---|---:|---:|---:|
| RbH B2PLYP | 101.45905 | 101.17878 | 100.71965 |
| RbH PBE0-DH | 85.67283 | 85.65936 | 85.64364 |
| RbH⁺ B2PLYP | 12.86108 | 12.86494 | 12.86133 |
| RbH⁺ PBE0-DH | 12.71732 | 12.75809 | 12.75865 |

### Independent step test

On the *same* PySCF (110, 770) quadrature used to compute the analytic
RbH/B2PLYP result, reoptimize the KS reference at each field and
evaluate PySCF SCSDFRMP2 with both scales set to 0.27. The
[raw energy records](../benchmarks/data/dh_ecp_grid_fields.json)
include both components and the ionic term. The sign-reversed
five-point curvature at spacing $h$ approaches the large analytic
values as $h$ decreases. Roundoff grows as $1/h^2$ and already affects
the smallest steps.

| $h$ | xx | zz |
|---:|---:|---:|
| 2.5e−4 | 49.37081 | 100.46573 |
| 1.25e−4 | 50.49794 | 100.73075 |
| 6.25e−5 | 53.87682 | 104.95384 |
| 3.125e−5 | 66.37178 | 115.66839 |
| 1.5625e−5 | 81.38159 | 121.05360 |
| 7.8125e−6 | 88.69441 | 123.90612 |
| 3.90625e−6 | 96.57023 | 124.72468 |
| 1.953125e−6 | 98.31951 | 124.79801 |
| Analytic | 98.52881 | 124.80936 |

### Low-density contribution

The [grid diagnostic](../benchmarks/dh_ecp_grid.py) resolves
$-k_\mathrm{xc}[D_x,D_x,P]$ into weighted contributions, where $D_x$
is the SCF field response and $P$ the relaxed perturbative correction.
On the (110, 770) grid in RbH/B2PLYP the ten largest terms by absolute
magnitude sum to **45.60656** in xx. The full third-derivative
contribution is **48.85966**. One point at
$(9.455828,-0.677352,-2.297357)$ bohr contributes 7.95382.
Its density is 4.592e−9 and its gradient norm is 8.658e−10 in atomic
units. This region can matter greatly to a third derivative while
contributing very little to the energy.

To isolate the quadrature, freeze every orbital and response matrix
from a given PySCF grid. Reintegrate this single term by adaptive
Gauss–Kronrod cubature in cylindrical coordinates. For this axial state
use $2\pi r\,dr\,dz$ and the azimuthal average of xx, given by half
the sum of xx and yy. Both coordinates are measured from Rb. The
integration box has $r\in[0,L]$ and $z\in[-L,L+4.47]$.


The table compares the third-XC **contribution alone** at each
self-consistent grid of 110 radial points per element. The adaptive
run uses $L=24$ bohr with absolute and relative tolerances of 0.005.
The SCF, field response and perturbative relaxation are recomputed
when the original angular grid changes.

| Angular points | Original xx | Original zz | Adaptive xx | Adaptive zz |
|---:|---:|---:|---:|---:|
| 590 | +2.07047 | +29.23351 | −0.12711 | −0.42575 |
| 770 | +48.85966 | +23.79795 | −0.13410 | −0.42687 |
| 974 | −4.09702 | −27.12487 | −0.12671 | −0.41971 |

With the 770-point response matrices, increasing the margin to 25.5
bohr and tightening both tolerances to 0.002 gives −0.13406 and
−0.42674. Substituting just these integrals into the original
tensor would give xx = 49.53509 and zz = 100.58468. These numbers
diagnose sensitivity at fixed matrices. The SCF and response
quadratures still need convergence checks of their own. The code
preserves the response on the supplied grid. It applies no clipping
or empirical correction to these finite terms.

The combination of grid dependence within each implementation,
step dependence within a single quadrature, and concentration of
the largest terms in a few points supports quadrature sensitivity.
It does not establish a defect in ORCA. For a new system vary radial
and angular grids independently. Check individual tensor elements,
including changes under molecular rotation. Near this sensitivity,
also use a sequence of finite-field spacings.

## Frequency and GPU checks

Both nonzero-frequency requests for each molecule and recipe stop
with the same [analytical MP2 property limitation](M3_DH_DYNAMIC.md#orca-700-static-controls-and-frequency-requests).
On the PySCF (110, 770) grid the zero-frequency and independent static
tensors agree to 3.55e−11 or better for all four controls.
The example yields isotropic PBE0-DH values of 10.73456, 10.76640
and 10.41669 for RbH⁺ on this grid. These finite-grid values have
no assigned basis or grid convergence accuracy. The synthetic
controls also compare completed GPU4PySCF double-hybrid calculations
to CPU results for both spin cases, direct and RI-JK SCF, and the
separate semilocal and current terms.

## Reproduction

The [driver](../benchmarks/dh_ecp_dynamic.py) uses the
[complete Psi4 auxiliary file](M3_MP2_ECP_MAGNETIZABILITY.md#reproduction).
The optional adaptive calculation uses SciPy's `integrate.cubature`.
For the 590- or 974-point tests add `--grid 590` or `--grid 974`.
For the tighter adaptive check add `--size 25.5` and change
`--axial` to `0.002`.

```sh
aux="$CONDA_PREFIX/share/psi4/basis/def2-svp-ri.gbs"
python -m pytest -q tests/test_dh_ecp_dynamic.py
python -m benchmarks.dh_ecp_dynamic --aux "$aux" --dynamic
python -m benchmarks.dh_ecp_grid --aux "$aux" --axial .005 --write-fields "$SCRATCH/dh-rbh.json"
```

To regenerate the native records in a new directory, run

```sh
python -m benchmarks.dh_ecp_dynamic --run "$SCRATCH/dh-ecp-dyn" --orca "$ORCA" --jobs 2 --data "$SCRATCH/dh-ecp-dyn.json"
```
