# Fixed MOIST cavity radii

`RadiiSet` gives a molecule one radius per atom, including distinct
radii for atoms of the same element. Reuse it for the continuum and
pressure terms on a single cavity.

```python
from pyscf import gto, scf
from electrolites import moist, pressure
from electrolites.moist_radii import RadiiSet

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46',
            basis='def2-svp', verbose=0)
spec = RadiiSet('bondi', elements={8: 1.91}, atoms={1: 1.45})
print(spec.resolve(mol, unit='angstrom'))  # 1.91, 1.45, 1.10

wet = moist.attach(scf.RHF(mol), 'C-PCM', 78.355, cavity='ISWIG',
                   radii_table=spec, lebedev_order=17, point_potential=True)
mf = pressure.attach(wet, pv=2., gostshyp=10.)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
print(mf.e_tot, mf.nuc_grad_method().kernel())
```

The native `mixed` control below gives −75.934596867474 Eh and 229
points. The `%moist` settings for this example are `RadiiSet bondi`,
`Radius[8] 1.91` and `AtomRadii(1,1.45)` with 110 angular points per
atom, CPCM in water, 2 GPa pV and 10 GPa GOSTSHYP.

## Input and precedence

1. `RadiiSet()` selects `gauss`. `RadiiSet('orca_radii', scale_gauss=1.1)`
   changes the uniform scale from 1.2 to 1.1. Only `orca_radii` takes a
   scale. Names are case insensitive.
2. `elements` maps nuclear charge $Z$ to a final radius in Å. With an ECP
   the element is identified by the atom symbol.
3. `atoms` maps a **zero-based** index in the current atom order to a
   final radius in Å. An atom entry takes priority over an element entry
   for the same site. There is no additional scaling of either override.
   If the molecule is reordered, remap the indices.

Both mappings are copied into the immutable specification. `element(z)`
applies element overrides, and `resolve(mol)` includes atom overrides.
Both return bohr by default and accept `unit='angstrom'`. A missing
entry needs an explicit radius for the element or every affected atom.
The Zn controls demonstrate both choices. The Python interface takes a
mapping with one value per key. The native replay retains repeated input
lines and checks that the last `AtomRadii` value for a site takes effect.

| Set | Valid $Z$ before overrides | H, C, N, O (Å) |
|---|---|---|
| `gauss` | 1–118 | 1.32, 2.04, 1.86, 1.824 |
| `orca_radii` at 1.2 | 1–118 | 1.32, 2.04, 1.86, 1.824 |
| `cpcm_radii` | 1–118 | 1.30, 2.00, 1.83, 1.72 |
| `cosmo_radii` | 1–94 | 1.30, 2.00, 1.83, 1.72 |
| `smd` | 1–118 | 1.20, 1.85, 1.89, 1.52 |
| `bondi` | 1–20, 31–38, 49–56, 81–88 | 1.10, 1.70, 1.55, 1.52 |
| `d3` | 1–94 | 1.09155, 1.45515, 1.31125, 1.24085 |

The table selects the cavity radii only. Solvation physics, the
potential integral approximation and any nonelectrostatic energy
are separate settings. In particular `smd` enables no additional SMD
terms. Several heavy-element entries are placeholders from the chosen
table. The available range describes data coverage, with no claim of
chemical accuracy for each element.

`drop.for_molecule(mol, table=spec)`, `moist.attach(..., radii_table=spec)`
and standalone `pressure.attach(..., radii_table=spec)` accept the same
specification. When the SCF already has a continuum, attach pressure
without repeating its settings. Keep `vdw_scale` and `r_probe` at their
defaults. A geometry-dependent `radii` callback is a separate choice.

- SvdW-DROP and CFC-DROP use the resolved sphere radii in the projection.
  On ISODENSITY-DROP they define the reference cavity. The contour still
  follows the electronic density.
- Supplying a `RadiiSet` with `ISWIG` selects the [MOIST switch
  threshold](M3_MOIST_ISWIG.md) of $10^{-10}$ with zero area threshold,
  unless explicit cutoffs are given. Existing PySCF default radii and
  arrays in bohr retain their previous screening. PySCF `SWIG` takes
  just one value per element. Use `ISWIG` for inequivalent H atoms.
- The fixed radii have zero coordinate derivatives. The surface,
  pressure and solvent still respond to geometry changes. Limitations
  at hard cutoffs and changes of projection branch remain in force.
  SCF scanners copy the pressure and solvent helpers before moving their
  geometry so subsequent derivatives on the original object retain its
  original cavity.

## Parameter sources and units

The [ORCA 7 manual, section 2.14](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
specifies the first six sets and override syntax in table 2.99 on p. 191.
The complete keyword list on p. 202 also includes `d3` and specifies
`Scale_Gauss`. The numerical data follow the [MOIST tables at
ba52c8c](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/data/radii.f90#L33-L211)
and the [static radius lookup](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/radii/static.f90#L192-L235).
The implementation preserves the stored D3 hydrogen value 1.09155 Å.
The unscaled `gauss` and `bondi` entries differ for Li, Br and Sr.
The NaCl controls distinguish `cpcm_radii` (Na 1.755 Å) from
`cosmo_radii` (Na 1.8 Å). Water alone cannot separate those sets.

MOIST [pins mctc-lib v0.6.1](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/subprojects/mctc-lib.wrap).
Its [conversion](https://github.com/grimme-lab/mctc-lib/blob/v0.6.1/src/mctc/io/convert.f90#L23-L35)
uses $\hbar/(m_e c\alpha)$ with the [CODATA 2018 inputs](https://github.com/grimme-lab/mctc-lib/blob/v0.6.1/src/mctc/io/codata2018.f90).
This gives 0.5291772109044924 Å/bohr. The native `orca_radii` values and
explicit overrides instead agree with 0.5291772083 Å/bohr. The 118
`orca_radii` atom records constrain that factor to the interval
[0.52917720829795, 0.52917720830241] from the precision of their printout.
The small conversion difference is visible even for H at the default scale.


## ORCA 7.0.0 comparisons

`benchmarks/moist_radii_orca.py` regenerates 106 jobs with MOIST
1.2.1-alpha (ba52c8c). Two independent runs produced byte-identical
numerical archives. The driver validates input echoes, native model
labels, atom ordering, geometry, convergence and the surfaces.

- Sixty separate calculations with two electrons each probe **704 entries**. Each groups up to
  twelve elements spaced 18 bohr apart with one s function per site and
  50 iSwiG angular points. The large net charges serve to expose radius
  selection. Only the selected elements and radii are compared. No
  chemical energies are inferred from these artificial systems. The
  largest radius discrepancies are $5.00\times10^{-5}$ Å and
  $4.99\times10^{-5}$ bohr in the four-decimal setup tables, and
  $4.99\times10^{-10}$ bohr in the nine-decimal `.cpcm` atom blocks.
- Seven rejection tests cover the scale on a different table, zero scale,
  zero element and negative atom radii, an out-of-range atom index, the
  unsupported `rahm` keyword and a missing Zn entry in `bondi`.
- The 27 independent `EnGrad` runs use HF/def2-SVP, 110 angular points,
  point electrostatics, fresh starts and `DirectResetFreq 1`. The DROP
  cases use `scheme='ORCA7'`, `wleb_prune=0` and `drop_tolerance=1.e-13`
  to match the threshold reported by the native run. The tests include
  water, NaCl, Zn, the NH₂ radical, the isodensity reference cavity, and
  the combination of CPCM, pV and GOSTSHYP.
- Twelve `NumFreq` calculations run all 18 displaced gradients for
  each of three water models at four increments. Both translation
  shortcuts are off. These test derivatives at a common geometry, with
  masses read from the corresponding ORCA Hessian files.

The CPU comparisons match all 6,244 retained points one-to-one by
position and sphere owner. The errors below are maxima over the complete
set, including the density-dependent contour. The largest point-position,
area and width deviations are on that contour.

| Quantity | Maximum absolute discrepancy |
|---|---:|
| Atom radius | 4.99e−10 bohr |
| Point distance, area, Gaussian width | 6.45e−9 bohr, 2.92e−9 bohr², 1.90e−8 bohr⁻¹ |
| Solute potential, energy weight, IEF-PCM apparent charge | 1.50e−9, 5.89e−10, 5.10e−10 a.u. |
| Total energy, gradient component | 1.82e−9 Eh, 1.20e−9 Eh/bohr |
| GOSTSHYP amplitude, energy per point | 4.85e−9 a.u., 4.60e−12 Eh |
| pV volume contribution per point | 4.99e−13 bohr³ |

As in the [iSwiG audit](M3_MOIST_ISWIG.md), the pressure conversion
diagnostic uses native volume and energy columns. Its value is
$+6.47\times10^{-10}$ Eh for `mixed`. The raw total energy difference
of $+5.58\times10^{-10}$ Eh includes this effect.

The table gives the maximum absolute Cartesian Hessian differences in
Eh/bohr². For each increment $h$ in bohr, the second group of rows
uses $(4H_h-H_{2h})/3$. The pressure example is more sensitive to the
increment. At the smallest steps, extrapolation also magnifies numerical
noise in the displaced native gradients.

| Native reference | CPCM SvdW-DROP | IEF-PCM CFC-DROP | CPCM iSwiG with pV and GOSTSHYP |
|---|---:|---:|---:|
| 0.0025 | 2.22e−6 | 2.14e−6 | 1.97e−5 |
| 0.00125 | 5.58e−7 | 5.37e−7 | 4.79e−6 |
| 0.000625 | 1.41e−7 | 1.38e−7 | 1.19e−6 |
| 0.0003125 | 4.98e−8 | 5.94e−8 | 2.93e−7 |
| Extrapolated at 0.00125 | 5.15e−9 | 6.22e−9 | 1.69e−7 |
| Extrapolated at 0.000625 | 1.39e−8 | 1.48e−8 | 1.77e−8 |
| Extrapolated at 0.0003125 | 4.09e−8 | 5.14e−8 | 2.77e−8 |

At 0.00125 bohr the maximum dipole derivative, frequency and intensity
discrepancies are $1.98\times10^{-7}$ e, 0.00746 cm⁻¹ and
0.000537 km/mol. An independent STO-3G test compares directional energy
and gradient differences from four displaced SCF scans against the
analytic gradient and Hessian on all three surface types.

## Reproduction

```bash
python -m benchmarks.moist_radii_orca
python -m benchmarks.moist_radii_orca --gpu --case both cfc mixed radical contour
python -m benchmarks.moist_radii_orca --folder /scratch/new-radii --orca /path/to/orca --workers 3 --save --data /scratch/radii.json
python -m benchmarks.moist_radii_orca --folder /scratch/new-radii
```

Use a fresh directory with `--orca`. Without `--orca` the driver
rereads the raw reference files there. The `--case` argument selects
molecular comparisons after loading the full reference. The archived
measurements include every native surface column used by the matching
routine and all four step sizes.
