# ⁵⁷Fe Mössbauer shifts and static spectra

`electrolites.mossbauer` computes Fe contact densities, electric field
gradients (EFGs), signed quadrupole splittings and calibrated isomer shifts.
A nuclear spin Hamiltonian combines the EFG with a magnetic field. Spectra
can describe a single orientation or a powder, including a laboratory-fixed
applied field. [Analytic derivatives](M3_MOSSBAUER_GRAD.md) cover the
calibrated shift, splitting, hyperfine field and broadened spectrum.
[Stochastic spectra](M3_MOSSBAUER_DYNAMICS.md) allow the internal
field and EFG to change during nuclear precession, using a supplied
jump process or `magrelax` electronic populations.
All atom indices start at zero.

## Molecular calculation

This example uses the triplet ferrate(VI) ion, [FeO₄]²⁻, at the TPSS
geometry in the [Römelt, Ye and Neese supporting information](https://doi.org/10.1021/ic801535v.s001).
The inexpensive preliminary density speeds up convergence. The final step
uses conventional Coulomb and exact-exchange integrals, B3LYP with VWN5,
CP(PPP) on Fe, Ahlrichs TZVP on O and an aqueous COSMO reaction field.
See the [aqueous controls](M3_MOSSBAUER_WATER.md) for the protocol change,
the two Fe bases, the article audit and the SCF stability checks.

```python
import numpy as np
from pyscf import dft, gto
from electrolites import mossbauer as mb

mol = gto.M(atom="""
Fe -0.006048  0.000584  0.000042
O   1.660892  0.005855 -0.000247
O  -0.545958  1.578335  0.000132
O  -0.554251 -0.792441 -1.360507
O  -0.554635 -0.792332  1.360581
""", charge=-2, spin=2, basis=mb.romelt_basis(), verbose=0)

guess = dft.UKS(mol, xc='B3LYP5')
guess.grids.level = 1
guess.conv_tol = 1.e-6
guess.kernel()
mf = mb.configure_grid(mb.romelt_water(dft.UKS(mol, xc='B3LYP5')))
mf.conv_tol = 1.e-10
mf.conv_tol_grad = 1.e-6
mf.kernel(dm0=guess.make_rdm1())
assert mf.converged

cal = mb.romelt('B3LYP5')
site, = mb.analyze(mf, geometry='TPSS', calibration=cal)
print(site['rho0'], site['isomer_shift_mm_s'], site['dEQ_mm_s'])
sticks = mb.lines(site)
v = np.linspace(-6., 6., 2401)
absorption = mb.spectrum(sticks, v, fwhm_mm_s=.24)
```

On the CPU this gives 11820.169929 bohr⁻³, −0.871067 mm/s and
−0.028969 mm/s. Ferrate belongs to the calibration set. Its experimental
shift in the table is −0.87 mm/s. An A100 UKS run with the same initial
density gave 11820.169922, −0.871065 and −0.028969 in the same units.
Apply `.to_gpu()` before `mb.romelt_water` to run the final SCF on device. The doublet here is narrower than the line width.

Omit `calibration` to obtain electronic observables alone. Then
`site['isomer_shift_mm_s']` is `None` and `mb.lines(site, shift_mm_s=0.)`
gives relative positions. `analyze` selects every Fe by default and accepts
`atoms=[...]` to choose sites. An explicit `dm` can be a real symmetric
total or alpha/beta spatial AO density on the host or device. The caller
identifies its method and property picture through the supplied mean field.
Use `cal.predict(rho)` for external densities after checking the conditions.

## Optional Coulomb fitting for contact densities

For BP86 and TPSS, `mb.contact_auxbasis(mol)` returns a PySCF
`auxbasis` dictionary. It splits the 12-primitive s contraction on Fe
in `def2-universal-jfit`, adding 11 auxiliary functions per Fe site.
The primary orbital basis, Fe p through g auxiliary functions and
ligand fitting bases are unchanged. The option is explicit. The
[molecular example](#molecular-calculation) above uses direct integrals.

For example, using the converged ferrate density as a starting guess,
one can change the functional to TPSS and run a new SCF.

```python
ks = dft.UKS(mol, xc='TPSS')      # for GPU, set ks = ks.to_gpu() before fitting
ks = ks.density_fit(auxbasis=mb.contact_auxbasis(mol))
wet = mb.configure_grid(mb.romelt_water(ks))
wet.kernel(dm0=mf.make_rdm1())
assert wet.converged
row, = mb.analyze(wet, geometry='TPSS')
print(row['rho0'], row['protocol'].density_fitting)
```

This option targets **Coulomb** fitting in nonrelativistic calculations
with CP(PPP) on iron and TZVP ligands. It has no validation for fitting
exact exchange. Verify the desired property against a direct reference.
`mb.protocol` records the change, including for numbered Fe sites.
The direct `mb.romelt` calibrations do not match this RI calculation.
Use `mb.fit` with standards computed under the same conditions before
reporting calibrated shifts.

See the [eight-compound holdout and controlled changes to the Fe s
contraction](M3_MOSSBAUER_TRANSFER.md) for the error of the fitted
contact densities and the experimental test of the direct calibrations.

## Calibration and transfer

The [ORCA 7 Mössbauer section](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/moessbauer.html)
gives the relation

$$
\delta=\alpha(\rho-C)+\beta.
$$

Here ρ and C are in bohr⁻³, β and δ in mm/s, and α in mm/s per bohr⁻³.
A fit absorbs choices of electronic method, geometry, basis set, nuclear
model, experimental reference and temperature. In particular, mixing
temperatures can introduce a second-order Doppler contribution.
`mb.analyze` requires the target geometry label with a calibration and
checks the computational protocol. `geometry='TPSS'` declares how the
geometry was obtained. The program cannot infer that fact from Cartesian
coordinates. It also cannot detect a changed electronic state, a customized
density generator or every change of numerical integration.

### Literature data and reproduction

`mb.romelt()` refits the rounded numerical points on
[pp. S35–S57 of the supporting information](https://doi.org/10.1021/ic801535v.s001)
for the [2009 paper](https://doi.org/10.1021/ic801535v). We checked all
15 printed Table 1 rows and all 39 numerical SI series. Use
`mb.romelt(source='table1')` to read the printed coefficients directly.
Use `fe_basis='TZVP'` on both `romelt` and `romelt_basis` to switch the Fe
basis. ZORA-TZVP is available as printed coefficients for external densities.

`electrolites/_mossbauer_data.py` stores integer hundredths of ρ − C and
of the experimental shifts. The 24 nonrelativistic SI refits include ten
all-TZVP series (C = 11580, see the [audit](M3_MOSSBAUER_WATER.md))
and the following fourteen CP(PPP) series (C = 11810).

| Geometry | Ligand basis | Methods | Number of observations |
|---|---|---|---|
| TPSS | TZVP | BP86, TPSS, TPSSh, B3LYP5, B2PLYP | 20 each |
| TPSS | def2-TZVPP | BP86, TPSS, B3LYP5, B2PLYP | 20, 20, 20, 14 |
| BP86 | TZVP | BP86, TPSS, TPSSh, B3LYP5, B2PLYP | 19, 19, 19, 19, 14 |

The experimental values retain the scale of SI references 1 and 2
(S61). The tables do not assign a single measurement temperature to the
whole set. No temperature conversion has been applied. `fe3cl6` has no
experimental shift. S47's `feno605` and `fesme2` are matched to `feno6`
and `fesme` by the table order and experimental values. Unlisted
calculations are omitted from each fit. B2PLYP users must supply a
density from the intended double-hybrid protocol.

Footnote 17 specifies aqueous COSMO and unrestricted open shells. The
native transfer protocol uses point nuclei, direct integrals and PCM with
the COSMO dielectric function at ε = 80.151. The original cavity, dielectric,
screening and auxiliary-basis settings are incompletely specified.
**Migration from the previous vacuum example** requires adding
`mb.romelt_water` before the final SCF. A vacuum reference now fails the
protocol check. For an explicit sensitivity analysis, call
`cal.predict(site['rho0'])` on an uncalibrated site.
ORCA 7 prints VWN-5 for B3LYP in the reference outputs. Use PySCF's
explicit `B3LYP5` instead of relying on the configurable `B3LYP` alias.

CP(PPP) has 17 uncontracted s, seven p, three d and one f radial
functions on Fe, giving 60 spherical AOs. The three tightest s functions
continue a geometric series with ratio 2.5. See the
[discussion of the CP(PPP) construction](https://pmc.ncbi.nlm.nih.gov/articles/PMC7756273/)
and [ORCA basis-set reference](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/basisset.html).
The radial parameters were checked against ORCA 7 basis exports.
`mb.romelt_basis()` adds one d polarization shell to PySCF's Ahlrichs TZV
for B, C, N, O, F, Si, P, S, Cl and Br. The hydrogen functions coincide
with def2-TZVP. `mb.romelt_basis('def2-TZVPP')` uses PySCF's library on
the ligands. The original TZVP and def2-TZVP ligand spaces generally differ.

For S41 (B3LYP, TZVP ligands, TPSS geometry), the slope is
−0.36606984 with β = 2.85183714 at C = 11810. The R² is 0.97518,
the residual standard deviation 0.07655 mm/s and the leave-one-out
RMSE 0.07968 mm/s. Densities span 11814.20 to 11820.18 bohr⁻³.
Predictions outside this interval emit a warning. Set `extrapolate='raise'`
to require interpolation or `'allow'` to permit deliberate extrapolation.

There are numerical inconsistencies within the SI. The CP(PPP) rows
of S59 and S60 print positive values under α followed by negative values
under β. Direct regression gives the opposite assignment. For example,
the BP86 geometries with B3LYP give α = −0.36841 and β = 2.86173
(S54–S55), consistent with reading S59's 2.863 and −0.369 in reverse
order. The first table on S58 already uses a negative slope. Its
BP86/def2-TZVPP β of 2.958 at C = 11810 differs from 7.83156 obtained
from S38–S39. For Fe(II) chloride, inserting the S58 coefficients and
ρ = 11826.53 would give −3.98 mm/s for a reported +0.90 mm/s.
The code consistently fits the individual measurements.

| Omitted from S41 | Refit α | Refit β | S60 pair in printed order |
|---|---:|---:|---:|
| fe2cl4 | −0.368028 | 2.867253 | 2.860, −0.367 |
| fe3poro2 | −0.366909 | 2.858896 | 2.858, −0.367 |
| fe4mac | −0.366125 | 2.852126 | 2.874, −0.370 |

The [interval calculation](M3_MOSSBAUER_WATER.md#can-the-printed-precision-explain-the-fit-differences)
rules out rounding alone for nine of 15 pairs of S60 deletions under
unweighted least squares on the tabulated samples. The underlying
unrounded inputs are unavailable. The tests also independently solve
every deletion in a weighted data set.

### Fit local standards

```python
# rho and measured are matched 1-D arrays of bohr^-3 and mm/s.
protocol = mb.protocol(mf, geometry='TPSS')
local = mb.fit(rho, measured, protocol=protocol, names=compound_ids,
               weights=1/sigma**2, reference='alpha-Fe at 298 K',
               source='local standards, measured at 298 K')
delta = local.predict(target_density)
se_mean = local.mean_se(target_density)
cv_rmse = local.regression.loo_rmse
```

Give the actual reference and temperatures. Positive relative
inverse-variance weights are rescaled to mean one. By default C is the
weighted mean density. Leave-one-out fits require at least three rows
and a nonzero density variance after deleting any row. The covariance
uses weighted residual variance with n − 2 degrees of freedom. `mean_se`
covers uncertainty of the fitted mean. A new compound also has chemical
scatter and electronic-structure uncertainty. Remove all related samples
together for a family-level validation. Directly supplied coefficients
use `mb.Calibration(alpha, beta, center, protocol, reference, source)`.

## Electronic and nuclear conventions

[EFG and HFC](M1_EFG_HFC_BS.md) supplies a common second-derivative
operator M. The density is −tr(M)/(4π), so EFG and contact density
require one contraction. The electronic EFG is −M + tr(M) 1/3 and the
other nuclei add the usual traceless point-charge tensors. The operator
in [scalar_rel](M6_DKH_ZORA.md) includes picture change for DKH1,
DKH2 and spin-free one-electron X2C. A Gaussian nuclear model gives
the nuclear-volume average satisfying

$$
\frac{\partial E}{\partial\langle r^2\rangle}=\frac{2\pi}{3} Z\bar\rho.
$$

Tests check finite differences at fixed AO density. Relativistic point
nuclei have a singular complete-basis limit. Prefer finite nuclei, for
example `nucmod=gto.mole.dyall_nuc_mod` in `gto.M`, and refit with the
same model. ECPs, periodic systems, spinors, bare PySCF X2C helpers and
ZORA density picture change are outside the present support.

Principal axes are right-handed columns with |Vzz| ≥ |Vyy| ≥ |Vxx|.
With η = (Vxx − Vyy)/Vzz, the signed frequency and its conversion are

$$
\Delta_Q/h=\frac{e Q V_{zz}}{2 h}\sqrt{1+\eta^2/3},
\qquad v = \frac{h c}{E_\gamma}\nu .
$$

Positive velocity denotes higher photon energy at the absorber.
`dEQ_mm_s` retains the sign of Q Vzz. `abs_dEQ_mm_s` is the isolated
doublet separation. Zero-field powder line positions alone cannot
determine the sign. At an exact tie in |Vzz| the axis ordering is
ambiguous. The lab-frame Hamiltonian uses the full tensor.

`mb.FE57` uses the 3/2 excited-state Q = 0.16 b from
[Martínez-Pinedo et al.](https://arxiv.org/abs/nucl-th/0101026),
Eγ = 14.4125 keV and the ground and excited magnetic moments
+0.09062 and −0.1549 nuclear magnetons from the
[Mössbauer Effect Data Center](https://medc.dicp.ac.cn/Resources/Fe.htm).
`mb.Fe57(...)` allows alternate constants. With dimensionless spin
operators and nuclear g factors μ/(I μN), the ground spin is 1/2
and the excited spin is 3/2. The code diagonalizes both Hamiltonians.

$$
H_g=-g_g\mu_N\mathbf B\cdot\mathbf I_g,\qquad
H_e=-g_e\mu_N\mathbf B\cdot\mathbf I_e+
\frac{eQ}{6}\sum_{ab} V_{ab} I_{e,a} I_{e,b}.
$$

`mb.analyze(mf, spin=[0., 0., 1.], ...)` adds the frozen contact plus
spin-dipole field for this spin-one example. For H/h = S · A · I, use
`mb.field_from_hfc(A_MHz, spin)`, which evaluates
−Aᵀ⟨S⟩/(g_g μN/h) in tesla. Supply a ground-state ⁵⁷Fe tensor with the
chosen magnetic moment. This conversion cancels the nuclear g factor.
The internal HFC calculation uses an open-shell alpha/beta density.
The [scalar-relativistic path](M6_ELECTRIC_PC_GRAD.md) includes
spin picture change in the field and spectrum derivatives for DKH1,
DKH2 and X2C. It omits orbital magnetism and spin-orbit effects. Use a
measured or independently modeled total field when they matter. A calculated local field does not establish static
magnetic order or slow electronic relaxation on the nuclear time scale.


## Lines, polarization and powders

All eight level differences are formed after diagonalization. Magnetic
dipole amplitudes use the Clebsch–Gordan coefficients for
½ ⊗ 1 → 3/2. The photon couples through **n** × ε, where **n** is the
propagation direction and ε a complex transverse electric polarization.
Unpolarized radiation averages its two transverse modes. For a random
direction the polarization projector is 1/3 times the unit matrix.
`temperature` sets nuclear Boltzmann populations in kelvin. Equal
populations are the default. Zero temperature averages the degenerate
lowest levels.

```python
V = np.diag([-.37, -1.13, 1.50])   # EFG in atomic units
B = [2., 7., -9.]                 # internal field in tesla
powder = mb.lines(V, field_t=B, shift_mm_s=.3)
oriented = mb.lines(V, field_t=B, direction=[0., 0., 1.],
                    polarization=np.array([1., 1j, 0.])/np.sqrt(2.))
external = mb.powder(V, applied_field_t=[0., 0., 4.], internal_field_t=B,
                     direction=[0., 0., 1.], temperature=4.2, order=24)
blend = mb.spectrum([powder, external], v, weights=[3., 1.],
                    fwhm_mm_s=.24, gaussian_fwhm_mm_s=.10)
```

* `lines` uses a total field in the EFG frame. It takes `site['field_t']`
  if available. An explicit `field_t` replaces it. Without a beam
  direction, the internal field and EFG rotate together in the powder.
* `powder` keeps the applied field and beam fixed in the laboratory.
  The field in a crystallite is its frozen internal field plus the applied
  field expressed in its local coordinates. Gauss–Legendre and periodic
  azimuth quadrature sample the latter direction. The remaining roll
  about the applied field averages analytically, retaining the axial
  antisymmetric polarization term for circular radiation. The quadrature
  combines strengths before normalization. Check convergence of the
  broadened spectrum by increasing `order`. This model omits domain
  realignment, electronic polarization by the applied field and texture.
* `velocity_mm_s` and `strength` group coincident sticks with total strength
  one. `area` records their relative pre-normalization strength. `lines`
  also retains the ungrouped frequencies, transition matrix of strengths
  and the individual nuclear energies divided by h, in MHz.
* `spectrum` returns a normalized thin-absorber absorption density per
  mm/s. The Lorentzian FWHM combines source and absorber and defaults
  to 0.194 mm/s. A Gaussian component gives a Voigt profile. Site weights
  specify relative integrated areas. Include site abundances, recoilless
  fractions and any relevant polarization factors explicitly. Truncating
  the grid loses tails. Saturation, dynamical relaxation, second-order
  Doppler corrections and E2 admixture to M1 radiation are omitted.

The zero-field doublet has equal powder areas. For a pure 33 T magnetic
field the powder gives 3:2:1:1:2:3 at high temperature. With propagation
along the field the Δm = 0 lines vanish. The
[NBS SRM 1541 iron foil certificate](https://tsapps.nist.gov/srmext/certificates/archives/1541.pdf)
reports six peak positions at 25.2 °C relative to sodium nitroprusside.
After subtracting their mean of +0.261267 mm/s, the largest deviation
from the nominal [33 T](https://tsapps.nist.gov/srmext/certificates/archives/493.pdf)
zero-EFG prediction is 0.00422 mm/s. This exceeds
the reported 0.0004 mm/s standard deviation of the mean. The use of a
rounded field and nuclear moments limits that comparison. The tests also
compare a non-collinear mixed-field tensor against an explicit matrix and
the powder average against direct three-Euler-angle integration.

## Validation with ORCA 7.0.0

The tests below retain the original **vacuum** data and transfer the SI
relation deliberately for sensitivity analysis. The separate
[aqueous validation](M3_MOSSBAUER_WATER.md) uses the published solvent
condition and checks both Fe bases.

The [benchmark script](../benchmarks/mossbauer.py) and
[compact reference archive](../benchmarks/data/mossbauer_orca7.json)
include the actual inputs and small numerical results. The ORCA command
requests `fgrad, rho, ist=57` in `%eprnmr`, adding `aiso, adip` where
appropriate. There are two distinct levels of comparison.

1. **Same density.** The benchmark reads the exact exported basis and
   occupied molecular orbitals from `orca_2json`. It converts the spherical
   AO ordering and f signs and verifies overlap orthonormality. The
   largest absolute differences over the reference decks are below
   8 × 10⁻⁸ bohr⁻³ for contact density, 5.1 × 10⁻⁸ a.u. per EFG component
   and 9 × 10⁻⁵ MHz per HFC component. The HFC comparison uses the ⁵⁷Fe
   tabular g = 0.1809 matching ORCA. The default magnetic moment in
   `mb.FE57` gives g = 0.18124, which scales the raw A tensor by 1.00188.
2. **Independent densities.** The eight SI structures use PySCF's own
   AO library plus the explicit CP(PPP) and TZVP setup, conventional
   B3LYP5, and self-consistent point-nucleus NR or finite-nucleus DKH2
   and X2C. A preliminary low-grid guess, optionally projected from
   def2-SVP, helps charge and spin convergence. NR, DKH2 and X2C each
   converge first on level 5, then on the denser Fe grid. The SCFs use
   no ORCA wavefunctions. No stability search is assumed by this
   comparison. See the high-spin caution below.

### Density agreement and calibration sensitivity

| Method | Δρ at level 5 | Δρ with denser Fe grid | ΔVᵢⱼ | Δsplitting, mm/s |
|---|---:|---:|---:|---:|
| NR | 0.000289 | 0.000231 | 0.01450 | 0.00075 |
| DKH2 | 0.05515 | 0.00168 | 0.01859 | 0.00077 |
| X2C | 0.01467 | 0.00166 | 0.01859 | 0.00077 |

Entries are upper bounds on maximum absolute differences. Densities
are in bohr⁻³. EFG entries use atomic units. Splittings use
the same photon energy and frequency conversion on both sides. The
largest tensor departures involve high-spin [FeF₆]⁴⁻ and are more
sensitive to the occupied d orbital and the integration grid than the
principal-value combination determining the doublet separation.

The new nonrelativistic densities also permit a direct comparison with
the two-decimal densities in S41 on the same eight geometries. The
largest departure is −0.08457 bohr⁻³ for [FeF₆]⁴⁻. Its
11814.11543 falls below the fitted interval despite its inclusion in
the original calibration set. Using the S41 slope changes the shift by
+0.03096 mm/s relative to the tabulated density. The next largest
density departure is −0.05826 bohr⁻³ for [FeCl₄]²⁻. These historical
differences exceed the present cross-code spread and the rounding
interval. The original SCF and quadrature details would be needed to
attribute them. An even larger source of error can be the fit itself.
For example, the Fe(III) chloride prediction of +0.353 mm/s is
0.163 mm/s above its S41 experimental value.

Refitting the same eight experimental shifts (S41) to these independent
densities illustrates the effect of changing Hamiltonians. All use
C = mean ρ and β = +0.31625 mm/s. The calculation uses a small, chemically
narrow subset. Treat these as reproducibility checks only.

| Method | C | α | RMSE, mm/s | Leave-one-out RMSE, mm/s |
|---|---:|---:|---:|---:|
| NR | 11816.84879 | −0.355070 | 0.07503 | 0.09300 |
| DKH2 | 13776.58959 | −0.298095 | 0.07265 | 0.09049 |
| X2C | 14360.50586 | −0.286108 | 0.07263 | 0.09046 |

The two relativistic slopes differ, even with the same Gaussian
nuclear prescription and same orbital basis. `validation_fit` in the
benchmark exposes all observations and leave-one-out predictions.

### Radial grid and picture change

For the spherical high-spin Fe³⁺ ion in CP(PPP), the UHF contact density
with independent orbitals differs from ORCA by less than 9 × 10⁻⁶ bohr⁻³
for NR, DKH2 and X2C with both point and Gaussian nuclei. For UKS, radial
integration of the steep core matters, even when energies appear converged.
The following values are densities in bohr⁻³. The scalar rows use finite
nuclei. The atomic comparisons match ORCA's speed of light.

| Fe³⁺ B3LYP | PySCF level 3 | PySCF level 5 | Fe (360, 590) | ORCA DefGrid3 | ORCA IntAcc 12 |
|---|---:|---:|---:|---:|---:|
| DKH2 | 13773.099 | 13773.846 | 13773.790281 | 13773.790668 | 13773.790281 |
| X2C | 14357.162 | 14357.603 | 14357.588250 | 14357.588455 | 14357.588251 |

`configure_grid` uses 360 radial points and a maximum of 590 angular
points on Fe. It retains the grid's angular pruning and explicit ligand
overrides and sets the default level to 5. For a molecular example, the
B3LYP5 DKH2 [FeO₄]²⁻ contact density on ORCA orbitals is 13780.515670.
Dropping operator picture change with the same orbitals gives 23353.971463.
The bare value is unsuitable for calibration.

The [ORCA 7 JSON utility](https://www.faccts.de/docs/orca/7.0/manual/contents/utilitiesvisualization/orca_2json.html)
documents `1elIntegralsRel` as a request for X2C integrals. For example,
the exported H₀₀ from the finite-nucleus UHF/DKH2 ion is 419982.53494 Eh,
the X2C value. Its DKH2 core element is 419968.82894 Eh.
Reconstructing the actual unrestricted HF core independently in both
spin channels from S C ε Cᵀ S − (J − K) agrees with the selected method
to within 2.6 × 10⁻⁷ Eh per element across all six atomic HF cases.

### Auxiliary basis and unit conventions

Holding B3LYP/CP(PPP)/TZVP, the geometry, spin, SCF thresholds and
DefGrid3 fixed gives the following ORCA 7 results for [FeO₄]²⁻.

| Coulomb and exchange treatment | ρ(0) | ⟨S²⟩ |
|---|---:|---:|
| NoRI | 11820.163806 | 2.048229 |
| RIJCOSX def2/J | 11819.684278 | 2.048099 |
| RIJDX def2/J | 11819.684278 | 2.048101 |
| RIJCOSX AutoAux | 11820.163865 | 2.048223 |
| RIJDX AutoAux | 11820.163862 | 2.048225 |

With def2/J, switching the exchange treatment changes the density by
only 1.0 × 10⁻⁷ bohr⁻³. Changing the Coulomb fit to AutoAux recovers
the direct result within 6 × 10⁻⁵ bohr⁻³. This isolates a sensitivity
to the Coulomb auxiliary basis for tight core functions. Applying the
same S41 slope to both densities would move δ by +0.17554 mm/s.
Other shifts vary in both signs, for example +0.14030 for Fe(CO)₅
and −0.10354 for [FeF₆]⁴⁻. A universal offset is inappropriate.
Use a tested auxiliary space or a matching recalibration. See also
[ORCA's RI conventions](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/ri.html).

For [FeF₆]⁴⁻ the printed 45.279110 MHz and 3.903372 mm/s imply
11.6 MHz per mm/s. Across the archive, dividing the printed MHz
by 11.6 reproduces the ORCA velocities to 0.00000051 mm/s. The
14.4125 keV conversion gives 11.6245 MHz per mm/s and approximately
3.89515 mm/s for this molecule. ORCA's rounded conversion increases
absolute velocity splittings by about 0.21%. This difference persists
even on a common density.

### High-spin Fe(II) and the sign of the splitting

A surprisingly large rotation effect appears for quintet [FeCl₄]²⁻.
Apply the proper rotation

$$
R=\frac13\begin{pmatrix}-2&-2&1\\-2&1&-2\\1&-2&-2\end{pmatrix}
$$

to every atom of the TPSS geometry. The following are ORCA 7 B3LYP
NoRI DefGrid3 results with VeryTightSCF. The velocities in this table
use ORCA's printed convention. The final column records the lowest
eigenvalues reported by
[`SCFStability`](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/stabilityanalysis.html)
before and after any restart.

| Initial geometry and option | Energy, Eh | ρ(0) | ΔQ, mm/s | Internal stability |
|---|---:|---:|---:|---:|
| Original | −3104.547833048 | 11815.191901 | −3.567161 | unchecked |
| Rotated | −3104.547889826 | 11815.196262 | +3.616647 | unchecked |
| Original with SCFStability | −3104.547891876 | 11815.196271 | +3.616427 | −0.001761 → +0.002582 |
| Rotated with SCFStability | −3104.547889826 | 11815.196262 | +3.616647 | +0.002461 |

The two unchecked solutions both have ⟨S²⟩ within 0.006 of six. Three
further controls separate tensor rotation, grid and SCF effects.

1. Back-rotating the occupied AO density and recomputing the EFG gives
   Rᵀ V R within 4.6 × 10⁻⁸ a.u. The smallest singular values of the
   overlaps between original and back-rotated occupied orbitals are
   0.999970 (α) and 0.960481 (β). The two determinants differ.
2. Both densities seed fresh UKS optimizations in the **same** original
   frame on the same dense grid. Their final β overlap minimum remains
   0.960807. The first solution gives −3.55891 mm/s and the second
   +3.60878 mm/s on the 14.4125 keV scale. The second is lower by
   59.237 μEh. The two isomer shifts differ by only 0.00162 mm/s.
3. The benchmark interpolates the two occupied spaces by rotating each
   pair of principal vectors through a fraction t of its principal angle.
   Every density remains idempotent with the correct spin populations.
   At t = −0.05 and +0.05 the energies lie 0.191 and 0.211 μEh below
   t = 0. Around t = 1 both analogous steps raise the energy by more
   than 0.6 μEh. PySCF's internal stability check gives lowest
   orbital-Hessian eigenvalues of −0.00316 and +0.00531 Eh, respectively.
   Compare signs across programs, as the grids, orbital rotations and
   convergence thresholds differ.

A second quintet, [FeF₆]⁴⁻, gives +3.903372 and +3.905952 mm/s in the
two orientations in ORCA. Both pass the ORCA stability check. Starting
from a β overlap minimum of 0.972121, the common-frame optimizations
end with both minima above 0.9999999 and splittings within
0.00001 mm/s of each other.

The unchecked chloride calculation therefore converges to a saddle.
There is an additional subtlety. The two **stable** chloride solutions
have close powder splittings but different tensors. Starting from the
ORCA restart in the original frame, the dense-grid UKS gives a third
solution with ΔQ = +3.60853 mm/s. It is only 1.34 μEh below the
solution from the rotated guess. Their minimum β orbital overlap is
0.84507. Vxz changes from −0.90222 to +0.90405 a.u. Reflecting the
first tensor through z = 0 reduces the maximum tensor difference from
1.8063 to 0.00184 a.u. or less. This plane nearly interchanges the
two out-of-plane Cl atoms of the molecule.

Although the two solutions have powder line positions within
0.00015 mm/s at a common center, their zero-field lower-velocity
line fractions for an unpolarized beam along (1, 0, 1)/√2 are
0.54856 and 0.34629. The distinction matters for an oriented sample.

For an unrestricted solution `mf`, the following calculation starts from
its converged orbitals, follows a descent direction when available and
checks internal stability. It updates `mf` in place.

```python
from electrolites import trah

out = trah.kernel(mf, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ,
                  conv_tol=1.e-10, conv_tol_grad=1.e-6,
                  max_macro=50, max_micro=100)
assert out['converged'] and out['stable']
site, = mb.analyze(mf)
transferred_shift = cal.predict(site['rho0'])  # vacuum diagnostic
```

Starting at the first common-frame chloride solution, this took five
accepted steps. The final gradient norm was 8.2 × 10⁻⁸ and the lowest
Hessian eigenvalue +0.00536 Eh. ΔQ = +3.60859 mm/s and δ = 0.94968 mm/s.
The energy agrees with the reoptimized ORCA restart within 10⁻⁹ Eh.
Eigenvector signs, starting orbitals and numerical grids can change
which side of the saddle is selected.

The independent eight-site comparison above retains the unchecked
solutions for reproducibility. Check SCF stability and competing orbital
and spin assignments when reporting physical predictions. A local stability
check cannot establish the global ground state. Near a crossing of the
two largest absolute EFG eigenvalues, the convention for choosing Vzz
can flip the signed splitting while the isolated powder separation
remains continuous.

### Comparison with reported molecular spectra

[Pápai and Vankó, Table 1](https://doi.org/10.1021/ct4007585)
([open manuscript, pp. 9–11](https://real.mtak.hu/19153/1/papai2013ms_REAL.pdf#page=9))
gives the following experimental examples. Shifts refer to α-Fe at
room temperature. The first experimental column is the measured
shift at the stated sample temperature. The second is the authors'
estimate at 4.2 K. The calculations use the S41 calibration unchanged,
the independent NR densities and the TRAH chloride solution.
All shift and splitting entries are in mm/s.

| Entry | Sample | K | δ | δ at 4.2 K | δ calc. | ΔQ observed | ΔQ calc. |
|---|---|---:|---:|---:|---:|---:|---:|
| 15 | Fe(CO)₅ | 143 | −0.18 | −0.12 | −0.127 | +2.52 | +2.522 |
| 32 | (Et₄N)₂[FeCl₄] | 4.2 | 1.00 | 1.00 | 0.950 | 3.30 | +3.609 |
| 50 | [Fe(H₂O)₆]Cl₃ | 78 | 0.50 | 0.53 | 0.511 | 0.00 | +0.072 |
| 51 | Et₄N[FeCl₄] | 77 | 0.30 | 0.33 | 0.353 | 0.00 | −0.011 |
| 66 | K₂FeO₄ | 78 | −0.85 | −0.82 | −0.869 | 0.00 | −0.030 |

Only entry 15 specifies the sign among these five observations. For
Fe(CO)₅, the calculated powder lines are at −1.38758 and +1.13432 mm/s.
For entry 32, the magnitude exceeds the reported separation by
0.309 mm/s, and the observation cannot choose between opposite signs.
The calculations use isolated molecules or ions, without counterions,
lattice distortions or thermal averaging. S41 includes these chemical
species, sometimes with different experimental shifts. These rows give
a scale for interpretation and do not constitute an independent test of
the isomer-shift fit.

For a frozen magnetic example, take the direct [FeCl₄]⁻ high-spin
Fe(III) density with ⟨S⟩ = (0, 0, 5/2). Contact and spin-dipole terms
give an internal field of 30.138 T. The powder simulation has six
dominant lines between −4.499 and 5.205 mm/s and two weak mixed
transitions with fractional areas near 3 × 10⁻⁷. The printed ORCA
tensors and the recomputed operators on shared orbitals lead to
positions within 2.3 × 10⁻⁵ mm/s. This is a check on the electronic
inputs to the static model. It does not imply that a frozen sextet is
observed at 77 K.

## Reproduction

The archive contains 57 ORCA 7.0.0 inputs and compact results. The
following commands work from the project root. The first two require
only the project and CPU dependencies. The third uses GPU4PySCF
on an NVIDIA GPU.

```sh
python -m benchmarks.mossbauer
python -m pytest -q tests/test_mossbauer.py tests/test_mossbauer_spectra.py \
    tests/test_mossbauer_orca.py
python -m pytest -q tests/test_mossbauer_gpu.py
```

For an independent recalculation of the ferrate example and atomic
controls, use a writable scratch directory.

```sh
python -m benchmarks.mossbauer --atomic --fresh fe6o4 \
    --write "$SCRATCH/fe6o4.json"
```

Without `--collect`, the benchmark starts with the existing archive and
updates the selected calculations. For a fully fresh run, set
`ORCA_PATH` to the directory containing `orca` and `orca_2json`,
configure the ORCA runtime, and point `work` at a new scratch directory.
This calculation includes 24 independent molecular SCFs at two grid
settings, in addition to the ORCA and stability calculations.

```sh
work=$(mktemp -d "$SCRATCH/mossbauer.XXXXXXXX")
python -m benchmarks.mossbauer --run-orca "$work"
python -m benchmarks.mossbauer --collect "$work" --atomic --branches "$work" \
    --fresh fe2cl4 fe2cn6 fe2f6 fe3cl4 fe3f6 fe3h2o fe6o4 feco5 \
    --write "$work/results.json"
```

`--run-orca` creates one new folder per input. Scalar molecular
calculations read the corresponding NR orbital guess. `--collect`
rebuilds the shared-density comparison. `--branches` additionally
requires the exported orbitals, prints PySCF internal stability
diagnostics and runs the TRAH check. `--fresh` uses the original
molecular coordinates, charge and spin in each input and generates
independent densities. Inspect the spin and orbital solutions before
interpreting any drift from the reference results.
