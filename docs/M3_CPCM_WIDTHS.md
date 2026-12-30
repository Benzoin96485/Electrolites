# C-PCM charge widths, surface screening and an analytic reference

The [ordinary](M3_TD_POINT_POTENTIAL.md) and
[scalar](M6_SCALAR_POINT_POTENTIAL.md) point-potential drivers accept two
independent cavity settings. The default remains the native Gaussian
charge width and native screening of the selected backend.

```python
from pyscf import gto, scf
from electrolites import td_point_potential as point

mol = gto.M(atom="O 0 0 0; H 0 -.76 .59; H 0 .76 .59", basis="sto-3g")
mf = point.attach(scf.RHF(mol), lebedev_order=17, width_table="jpcb2005",
                  switch_cutoff=1.e-7).run(conv_tol=1.e-12)
gradient = point.scf_gradient(mf)
```

* `width_table="jcp2005"` uses the PySCF `pcm.XI` coefficients from
  Gregersen and York, [JCP 122, 194110 (2005), Table II](https://doi.org/10.1063/1.1899146).
  `"jpcb2005"` uses the **printed** coefficients from their earlier
  [JPCB 109, 536 (2005), Table 1 and Eq. 4](https://doi.org/10.1021/jp0469968).
  Use the angular **order** in the API. The earlier table supports only
  the eleven grids below. A missing entry raises an exception.
* `switch_cutoff=None` keeps points with $w_i F_i>10^{-16}$ on PySCF
  2.13 and $w_i F_i>10^{-12}$ on GPU4PySCF 1.8.1. An explicit cutoff
  in $(0,1)$ keeps $F_i\geq\mathrm{cutoff}$ after all pair switches
  have been applied. The ORCA 7.0.0 files in this experiment print
  $10^{-7}$. The derivatives hold grid membership fixed. A displacement
  over a screening threshold can introduce a small discontinuity.
* `radii_table` entries are in bohr. With no explicit table, the
  nonzero `r_probe` setting follows the native builders in these two
  versions, angstrom on CPU and bohr on GPU. The default is zero on both.
  A fitted ⁵⁷Fe protocol records the probe in bohr, the nondefault
  width and cutoff, and a fingerprint of an explicit nonstandard radii
  table. Refit if the protocol differs.
* Rebuild and reconverge after changing the surface. The SCF and TD
  solvers check the options and grids, including for an optical field
  with a different dielectric. Point-potential results report
  `width_table` and `switch_cutoff` in `cpcm` (TD) or `solvent`
  (scalar derivatives). The native Gaussian-solute driver is unchanged.

## What the printed widths identify

For a surface point on atom $A$ use its radius $R_A$ in bohr and the
Lebedev weight $w_i$ normalized to $4\pi$ over the **whole** sphere.
The inverse length $\xi_i$ is the square root of the Gaussian exponent.
The observations below use the unmodified `G_width` column of `.cpcm`
files for [FeF₃ in water](M6_SCALAR_POINT_POTENTIAL.md), DKH2 with
point nuclei at the first positive displacement. The inferred
coefficient is $\zeta_i=\xi_i R_A\sqrt{w_i}$. Grouping the same printed
radius, weight and width with their multiplicities preserves the extrema.
All groups across the eleven grids give the earlier table within
$4.41\,10^{-7}$. The angular weights are printed to nine decimals.

| Order | Directions per sphere | Retained points on FeF₃ | JPCB | JCP |
|---:|---:|---:|---:|---:|
| 5 | 14 | 51 | 4.865 | 4.86458714334 |
| 7 | 26 | 89 | 4.855 | 4.85478226219 |
| 11 | 50 | 160 | 4.893 | 4.89250673295 |
| 17 | 110 | 322 | 4.901 | 4.90101060987 |
| 23 | 194 | 535 | 4.903 | 4.90337644248 |
| 29 | 302 | 799 | 4.905 | 4.90498088169 |
| 35 | 434 | 1114 | 4.906 | 4.90567349080 |
| 41 | 590 | 1485 | 4.905 | 4.90624071359 |
| 47 | 770 | 1904 | 4.899 | 4.90656435779 |
| 53 | 974 | 2374 | 4.907 | 4.90685167998 |
| 59 | 1202 | 2897 | 4.907 | 4.90704098216 |

In particular, rounding the later table to three decimals gives 4.906
and 4.907 for 590 and 770. Both differ from the earlier values. These
observations distinguish the two published sets of numbers. They do
not identify the source code or intent of the external program.

The point solute potential $V$ and Gaussian charge interaction $K$ are
separate choices. With $r_{ij}$ the distance between surface centers,
the independent dense control uses

$$
 K_{ij}=\mathrm{erf}\!\left(\frac{r_{ij}}{\sqrt{\xi_i^{-2}+\xi_j^{-2}}}\right)/r_{ij}
 \quad (i\ne j),\qquad
 K_{ii}=\sqrt{2/\pi}\,\xi_i/F_i .
$$

The raw file charge is compared to $q=-K^{-1}V$ and the dielectric
energy to $f V^T q/2$, $f=1-1/\epsilon$. The reaction field uses $f q$.
ISWIG depends on $\xi_i$ through the exposure $F_i$. The
[builder](../electrolites/_cpcm_widths.py) constructs unscreened spheres,
recomputes the pair switches and then selects points before factoring
$K$. SWIG depends on the radii and distances alone for its switches.
Neither path changes a global width table.

## Central charge with a known energy

A unit point charge at the center of a spherical cavity has
$G_\mathrm{Born}=-f/(2R)$. There is no intersection with a second
sphere and no switch truncation. This compares both width tables to a
known energy independently of a molecular benchmark.

The [second control](../benchmarks/cpcm_born.py) uses RHF Li⁺, a deliberately
compact two-function $s$ basis with exponents 4 and 1, water
$\epsilon=80.151$ and the printed single radius $R=4.127161876$ bohr.
The density is spherical. Even the most diffuse Gaussian product gives
a relative tail in the potential of $\mathrm{erfc}(\sqrt{2}R)<2\,10^{-16}$.
ORCA's printed potentials agree with $1/R$ within $4.2\,10^{-10}$ a.u.
on all retained points. Subtracting the printed dielectric energy from
the total gives the independent vacuum energy, −6.680385031020 Eh,
within $8\,10^{-13}$ Eh on every grid. This model tests electrostatics
and makes no prediction of a physical solvation free energy.

| Directions | ORCA $G/G_\mathrm{Born}-1$ | Earlier table, unit sphere | Later table, unit sphere |
|---:|---:|---:|---:|
| 14 | −2.48658e−5 | −2.48657e−5 | 6.22e−15 |
| 110 | 2.29730e−7 | 2.29847e−7 | 2.07e−13 |
| 302 | −2.49992e−7 | −2.49874e−7 | 1.06e−13 |
| 590 | 1.16019e−5 | 1.16020e−5 | 2.35e−14 |
| 770 | 6.19219e−5 | 6.19220e−5 | 1.47e−14 |
| 1202 | 2.68411e−7 | 2.68528e−7 | 3.53e−14 |

Across all eleven grids the JCP relative error stays below $4.10\,10^{-13}$.
For JPCB the largest difference in the **signed** relative errors
between the independent unit sphere and ORCA is $1.18\,10^{-10}$,
comparable to the rounding of the radius. The largest absolute ORCA
error against Born theory is $7.41\,10^{-6}$ Eh at 770 points, larger
than the 590-point error. The production point driver, reconverging
both models with the printed radius, reproduces the two unit-sphere
errors to $2.1\,10^{-15}$ on CPU and $1.8\,10^{-15}$ on A100. With
the earlier table the total energy agrees with ORCA within
$2.45\,10^{-11}$ Eh on both backends.

This explains a finite-grid bias in this ORCA calculation and is a
reason to keep the later coefficients as the default. A more accurate
Born limit alone does not rank molecular cavities or select the best
solute potential for an arbitrary observable.

## Fixed surface fields and self-consistent FeF₃

The [24 archived displacements](../benchmarks/data/scalar_cpcm_orca7.npz)
cover NR, DKH2 with point or Gaussian nuclei and X2C. Use 110 directions,
the printed Fe and F radii and the same $10^{-7}$ switch cutoff in
both regenerated grids. Assign the printed potentials by nearest center
and require a bijection. Maximum absolute errors for independent solves
with those potentials held fixed are

| Geometry, switches and widths | Unscaled charge (e) | Dielectric energy (Eh) |
|---|---:|---:|
| JCP | 1.30e−8 | 1.09e−8 |
| JCP geometry and switches, printed widths only | 5.09e−9 | 1.14e−10 |
| JPCB including regenerated ISWIG switches | 8.38e−10 | 1.33e−10 |
| Printed coordinates, switches and widths | 7.63e−10 | 4.90e−11 |

The second row is a diagnostic with inconsistent switches. The third
is the selectable point model. A new SCF solution at every displacement
with the third model gives the following maximum differences against
ORCA 7.0.0. The 322 or 323 points match at each geometry.

| Quantity | Absolute difference |
|---|---:|
| Total energy (Eh) | 2.50e−9 |
| Dielectric energy (Eh) | 2.91e−10 |
| Surface potential (a.u.) | 1.43e−9 |
| Scaled surface charge (e) | 5.79e−10 |
| Fe EFG (a.u.) | 2.48e−9 |
| Fe contact density (bohr⁻³) | 1.90e−9 |
| EFG directional derivative (a.u./bohr) | 1.17e−7 |
| Contact density directional derivative (bohr⁻⁴) | 3.11e−7 |

The last two comparisons use the extrapolated five-point stencils in
[the scalar control](M6_SCALAR_POINT_POTENTIAL.md). The DKH2
spin-dipole slope still differs by $8.48\,10^{-5}$ bohr⁻⁴.
The [vacuum diagnostic](M6_MAGNETIC_PC_SANDHOEFER.md) gives a maximum
difference of $9.45\,10^{-8}$ bohr⁻⁴ for the six printed components.
This supports treating that magnetic discrepancy separately. No
component substitution is made in the production derivative.

## Excited states and an independent cutoff control

The two parameter sets were each replayed for 15 water states, 20
ordinary radical cases and 8 larger-cavity radical cases, with the
same point solute integrals. All 28 radical surface counts match the
ORCA files using the earlier table and explicit switch threshold.
For [CH₂, full UHF response](M3_UTD_CPCM.md) with optical screening,
def2-SVP and 590 directions, the four combinations give these
absolute differences against the same ORCA root.

| Widths | Switch screening | Points | State energy (Eh) | Gradient (Eh/bohr) | Relaxed Mulliken (e) |
|---|---|---:|---:|---:|---:|
| JCP | native | 995 | 3.03e−7 | 2.37e−6 | 2.79e−5 |
| JCP | 1e−7 | 985 | 3.03e−7 | 2.37e−6 | 2.79e−5 |
| JPCB | native | 995 | 9.78e−10 | 1.90e−8 | 1.31e−8 |
| JPCB | 1e−7 | 985 | 9.87e−10 | 1.92e−8 | 1.30e−8 |

Changing the width accounts for most of the difference here. The
threshold accounts for the point count. This conclusion is specific
to this observable and grid. The CH₂ PBE0 optical TDA root 2 is also
sensitive to XC quadrature. The following errors use JCP with native
screening and JPCB with $10^{-7}$ screening, in that order.

| Directions | PySCF KS level | Gradient (Eh/bohr) | Relaxed Mulliken (e) |
|---:|---:|---:|---:|
| 110 | 5 | 4.56e−6 / 4.36e−6 | 8.25e−5 / 7.87e−5 |
| 302 | 5 | 3.96e−6 / 4.18e−6 | 7.16e−5 / 7.57e−5 |
| 590 | 3 | 1.32e−4 / 1.22e−4 | 2.59e−3 / 2.40e−3 |
| 590 | 5 | 1.41e−5 / 4.13e−6 | 2.63e−4 / 7.48e−5 |
| 590 | 6 | 1.29e−5 / 2.96e−6 | 2.40e−4 / 5.14e−5 |

The 302-point comparison moves slightly farther from ORCA at level 5.
The two choices are exposed separately to keep such checks possible.

## Reproduction

```bash
python -m benchmarks.cpcm_widths
python -m benchmarks.cpcm_born --scf
python -m benchmarks.cpcm_born --gpu
python -m benchmarks.cpcm_widths --iron
python -m benchmarks.cpcm_widths --td water
python -m benchmarks.cpcm_widths --td radicals
python -m benchmarks.cpcm_widths --td probes
python -m benchmarks.cpcm_widths --cross uhf
python -m benchmarks.cpcm_widths --cross pbe0 --level 5
python -m benchmarks.cpcm_widths --cross pbe0 --level 6
python -m benchmarks.scalar_point_potential --width-table jpcb2005 --switch-cutoff 1e-7
python -m benchmarks.scalar_point_potential --gpu --width-table jpcb2005 --switch-cutoff 1e-7
python -m pytest -q tests/test_cpcm_widths.py tests/test_cpcm_widths_gpu.py
```

Run these commands from the source tree. The
[grid groups](../benchmarks/data/cpcm_widths_orca7.json) and
[central-ion energies](../benchmarks/data/cpcm_born_orca7.json) record
input digests. Recollect each with `python -m benchmarks.cpcm_widths` or
`python -m benchmarks.cpcm_born` and the additional options
`--collect NEW_DIRECTORY --orca /absolute/path/to/orca --archive NEW_FILE.json`.
Omit `--orca` to validate and reread previously generated files.
Use different work directories for the two experiments.

For the six displaced scalar cases the largest difference from
reoptimized energy slopes was $7.75\,10^{-11}$ Eh/bohr on CPU and
$6.44\,10^{-10}$ Eh/bohr on A100. The corresponding maxima for the
electric and spin probes in their atomic units were $6.03\,10^{-9}$
and $1.23\,10^{-9}$. The restricted and unrestricted TD tests separately
check displaced energies, field derivatives and device agreement on
both ISWIG and SWIG.
