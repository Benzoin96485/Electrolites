# Static electric response with native DRACO radii

Use the [MOIST electric API](M3_MOIST_ELECTRIC.md) on an equilibrium
[DRACO](M6_DRACO.md) reference with iSwiG spheres and native EEQ
or [CEH-v2](M6_DRACO_NATIVE_CEH.md).
The field couples to the solute. At fixed geometry the atomic charges,
coordination numbers and DRACO radii are independent of the applied
field. Along a nuclear displacement all three can vary. The difference
matters for Raman tensors and activities.

```python
from pyscf import gto, scf
from electrolites import draco, moist_electric

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46',
            basis='def2-svp', verbose=0)
mf = draco.attach(scf.RHF(mol), 'water', 'cpcm', eps=80.151,
                  width_table='jpcb2005', switch_cutoff=1.e-7)
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
field = moist_electric.analyze(mf)
raman = moist_electric.raman(mf, laser_nm=532.)
print(field['polarizability'], field['hyperpolarizability'])
print(raman['frequency'], raman['activity'])
print(abs(raman['radius_response']).max())
```

The example uses a common derivative test geometry. Use a stationary
structure for spectral assignments. The fitted example requires the
[external parameters](M6_DRACO.md#getting-the-data). The public tests
use explicit synthetic coefficients and need no parameter file.

## Scope and outputs

The [fixed-radius field response](M3_MOIST_ELECTRIC.md#field-derivatives)
and [DRACO Hessian](M6_DRACO_HESSIAN.md) restrictions apply. C-PCM and
COSMO conductors support point and Gaussian ESP. The SMD parameterization
uses a C-PCM conductor and a geometry-only CDS term. A standalone radius
program, external CEH, DROP, density contours, frozen polarization and external
fields are excluded. RHF, UHF, RKS and UKS are supported with real
integer occupations. Use at least two electrons, an all-electron basis
and a gapped solution. Both backends return NumPy arrays.

`moist_electric.raman_response(mf)` returns the electric tensors and the
following derivatives, with no displaced SCF evaluations. The translation
diagnostic sums over atoms, leaving the displacement axis and field pair.

| Key | Axes | Meaning |
|---|---|---|
| `fixed_radii` | atom, xyz, field, field | $\partial_X\alpha$ with all sphere radii fixed |
| `radius_derivative` | radius, field, field | $\partial_{r_a}\alpha$ at fixed nuclei |
| `radius_jacobian` | radius, atom, xyz | $\partial_X r_a$ |
| `radius_response` | atom, xyz, field, field | $\sum_a(\partial_{r_a}\alpha)(\partial_X r_a)$ |
| `derivative` | atom, xyz, field, field | $d\alpha/dX$, the sum of the fixed and radius contributions |
| `minimum_margin` | scalar | Smallest relative separation from the angular screening threshold |

All derivatives use bohr² except the dimensionless radius Jacobian.
`moist_electric.raman(mf)` adds normal modes and activities. For SMD only
the geometry-only CDS part of the nuclear Hessian uses a fourth-order
gradient stencil. The separate `cds_stencil_evaluations` count is $12N$
for $N$ atoms. It is zero when the caller supplies a Hessian.

## Derivative

[Plett et al., Eqs. 1–4](https://doi.org/10.1021/acs.jpclett.3c03551)
give the charge and coordination dependence of the radii.
[Wittmann et al., Sec. 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12020456/)
derive SCF gradients for moving radii. Our implementation differentiates
the conductor energy gradient twice with respect to the electric field.

For $Sq=-fv$ and $E=v^Tq/2$, let $X$ be an independent position or radius
coordinate, and primes denote derivatives along one field direction.
Both $S$ and $f$ are field-independent. The solution charge derivatives
are $q^{(k)}=-fS^{-1}v^{(k)}$ for $k=1,2$. Therefore

$$
E_X'' =
(q'')^T v_X + 2(q')^T v_X' + q^T v_X''
+ \frac{(q'')^T S_Xq+(q')^T S_Xq'}{f}.
$$

At $f=0$ the conductor terms vanish. The surface pullback includes the
motion of each point, its Gaussian exponent, the iSwiG exposure of every
neighbor and the diagonal interaction. We first form both independent
derivatives, then contract the radius term with the atomic charge and coordination
Jacobian. This separates the error made by freezing the radii at a given
geometry from any change in frequencies or mode rotation. The Raman
sign is $\partial_X\alpha=-E_X''$ for a directional quadratic form.
The first and second orbital responses, Pulay and XC terms are shared
with the [MOIST solver](M3_MOIST_ELECTRIC.md#second-order-density-and-raman-tensors).

## ORCA 7 checks

The [ORCA DRACO section](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html#dynamic-radii-adjustment-for-continuum-solvation-draco)
describes the native driver. For each model in the table we ran
HF/def2-SVP with explicit EEQ charges and the native point coupling.
Use the dielectric printed by ORCA, `width_table='jpcb2005'`, 194
Lebedev nodes per sphere and `switch_cutoff=1.e-7` to match its grid.
These choices are explicit benchmark controls. The library defaults
are unchanged. With those defaults the six cases retain 14 to 31 more
points and the maximum dipole-derived polarizability discrepancy
increases from 3.32e−6 to 6.90e−5 au.

The [archive](../benchmarks/data/draco_electric_orca7.json) contains

* 366 `EnGrad` calculations at the original geometries, 61 per case.
  The [three-step field protocol](M3_MOIST_ELECTRIC.md#native-orca-700-controls)
  estimates $\alpha$ and $\beta$ from energies and dipoles and the
  full Cartesian Raman derivative from gradient curvature.
* 432 additional `EnGrad` calculations that mix an independent nuclear
  displacement and an applied field. Each direction has 48 jobs, from
  four displaced structures and twelve fields ($\pm 0.008$ and
  $\pm 0.004$ au along each axis). Form a central derivative of the
  printed dipoles with respect to field, extrapolate it, then differentiate
  the resulting polarizabilities with a second pair of central stencils.
  The largest nuclear displacement is 0.004 bohr on the common direction.
  The second step is half the first.
* 24 `NumFreq` jobs with 432 displaced gradients. Each case has three
  nuclear increments (0.00125, 0.000625 and 0.0003125 bohr), then an
  explicit full-displacement control at the last increment. With
  `TransInvar false` alone the neutral molecules still use $6(N-1)$
  displacements. The two ions use $6N$ already. Adding
  `NumHessTransInvar false` gives $6N$ in every case. Activities use
  the full control and independently projected modes. All comparisons
  reconstruct the observables from ORCA records. The archive contains
  no ORCA analytic Raman output or fitted parameters.

The field origin in the energy is zero, whereas the SCF property dipole
uses the center of mass. We check both choices and subtract $Q R_{\rm cm}$
from the zero-origin dipole for this one comparison. The largest component
of the shift is 0.05764 au in ammonium and 0.80555 au in formate.
The correction cancels in a field derivative at fixed geometry.

### Why the radius response matters

The first three common directions change the active grid. We retained
them and added a second direction for each, selected by inspecting
angular labels and the radius change before comparing electric tensors.
The three largest replacement displacements are 0.002, 0.004 and
0.001 bohr in table order. The other cases used their original directions.
All six reported mixed stencils retain every active label. Comparison
of point counts alone would miss an exchange of two angular nodes.

The first three error columns use bohr². The fourth is the largest
change in activity in Å⁴/u on removing the radius contribution while
holding the modes and total Hessian fixed.

| Solute, model and solvent | Mixed dipole error | Mixed error with frozen radii | Full field-gradient error | Activity change |
|---|---:|---:|---:|---:|
| H₂O, C-PCM water | 2.36e−6 | 0.203 | 0.00210 | 3.91 |
| NH₂, C-PCM water | 1.29e−4 | 0.112 | 0.00350 | 3.89 |
| H₂O, SMD acetonitrile | 7.87e−6 | 0.168 | 0.00452 | 8.64 |
| NH₄⁺, C-PCM acetonitrile | 8.90e−7 | 0.0340 | 0.00456 | 38.0 |
| HCOO⁻, SMD water | 3.70e−5 | 0.0316 | 0.00112 | 1.35 |
| H₂S, C-PCM water | 3.66e−6 | 0.245 | 0.000566 | 13.2 |

The electric-field curvature of the gradient is sensitive to subtraction
error. In C-PCM water on H₂O, reducing the field step from 0.008 to 0.004
and 0.002 au gave maximum Cartesian errors of 0.00800, 0.00248 and
0.00169 bohr². The finer Richardson combination gave 0.00210 bohr².
The mixed comparison is a separate test of one nuclear direction per
case. It does not establish that same accuracy for every component.

The matching six CPU calculations reproduce the point counts and
agree within 1.95e−8 bohr in radii, 1.01e−9 Eh in energy and 9.24e−9
Eh/bohr in gradients. Dipole-derived $\alpha$ and $\beta$ differ by
at most 3.32e−6 and 0.00132 au. The two analytic evaluations of $\beta$
agree within 5.97e−11 au. The largest discrepancy in activity from the
field-gradient control is 0.145 Å⁴/u. The A100 checks include C-PCM
water on H₂O and NH₂ and SMD acetonitrile on H₂O. The five synthetic
CPU/GPU pairs additionally exercise COSMO, Gaussian ESP, unrestricted
and density-fitted KS and TPSS.

### Reproduction

```bash
# The first two tests use no fitted parameters.
python -m pytest -q tests/test_draco_electric.py
python -m pytest -q tests/test_draco_electric_orca.py -k 'not test_orca'

# Supply the unmodified DRACO 1.0.0 parameter archive for the SCF comparisons.
export ELECTROLITES_DRACO_DATA=/path/to/DRACO-1.0.0.tar.gz
python -m benchmarks.draco_electric_orca
python -m benchmarks.draco_electric_orca --default-grid
python -m benchmarks.draco_electric_orca --gpu --select cpcm-water-water cpcm-water-amino
python -m pytest -q tests/test_draco_electric*.py

# Generate raw records with a licensed ORCA installation, or omit --orca to re-read.
python -m benchmarks.draco_electric_orca "$SCRATCH/draco-fields" \
  --orca /path/to/orca --workers 4 --orca-only --save "$SCRATCH/draco-fields.json"
```
