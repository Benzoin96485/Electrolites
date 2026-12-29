# Aqueous ⁵⁷Fe calibration and controls

The [molecular example](M3_MOSSBAUER.md) uses the SI fit and a water
reaction field. The [article](https://doi.org/10.1021/ic801535v) specifies
aqueous COSMO for all systems, unrestricted open shells, TPSS/TZVP
geometries for Table 1 and BP86/TZVP geometries for the other series
(footnote 17). It cites ORCA 2.6.35 (footnote 18) and discusses point
nuclei (footnote 22). The [supporting information](https://doi.org/10.1021/ic801535v.s001)
gives molecular coordinates, spins and the regression inputs. It does
not fully define the historical cavity, dielectric or numerical settings.

## Selecting a fit

```python
from electrolites import mossbauer as mb

refit = mb.romelt('B3LYP5')                       # S41, CP(PPP) on Fe
tab = mb.romelt('B3LYP5', source='table1')       # printed Table 1
tz = mb.romelt('B3LYP5', fe_basis='TZVP')        # S42
basis = mb.romelt_basis(fe_basis='TZVP')          # for gto.M(..., basis=basis)
external = mb.romelt('TPSS', fe_basis='ZORA-TZVP', source='table1')
```

Use `predict` for externally prepared densities of the corresponding
method. Each printed fit stores the reported slope, intercept and center.
A printed fit has no inferred covariance, training range or deletion
statistics. All-electron, nonrelativistic fits to the rounded points have
those diagnostics. Both interfaces use the same experimental scale.
The Table 1 ZORA option only converts a supplied density. B2PLYP also
requires an independently prepared double-hybrid density.

The tables use BP for BP86 and B3LYP for VWN5. The software checks
B3LYP5 explicitly. Ahlrichs TZVP on Fe has 33 spherical functions.
We round the parent TZV exponents and coefficients to eight decimal
places **before** contraction normalization and add the p shell of
exponent 0.134915. Evaluating the unrounded functions on the same
eight ORCA density matrices increases ρ by 0.007049–0.007054 bohr⁻³.
The basis check distinguishes these variants and also distinguishes def2-TZVP.

## Article and SI audit

[Independent extraction and regression](../benchmarks/mossbauer_literature.py)
checks all 15 printed rows (including R² and standard deviation), reads
39 SI series on S35–S57 and cross-checks every retained native input.
Fitting uses the listed shifts at the stated center. The sample count
varies by table. For all-TZVP the counts in BP86, TPSS, TPSSh, B3LYP5,
B2PLYP order are 20, 23, 23, 20, 19 at the TPSS geometry and 19, 19,
19, 19, 13 at the BP86 geometry. For the fourteen CP(PPP) protocols
see the [full list](M3_MOSSBAUER.md#literature-data-and-reproduction).
We make no artificial adjustment to obtain a common count.

* Among the five Table 1 CP(PPP) series the largest shift change between
  the printed and refitted relations evaluated at the training densities
  is 0.00653 mm/s or less. For S41 alone the maximum is 0.000874 mm/s.
* S39 lists 13813.84 for BP86/TZVP `fe3cn6`, exactly the S40 BP86/ZORA
  value. Other nonrelativistic values lie near 11580. Keeping it produces
  α = −0.000205 and R² = 0.0462. The flagged refit excludes that row,
  emits a warning and gives α = −0.336157, β = 1.033304 and R² = 0.9298.
  Compared with printed α = −0.340, β = 1.034 the maximum change is
  0.02244 mm/s. No replacement value is inferred.
* S37 TPSS/ZORA `fe4mac` has 13813.57, also present in the BP86/ZORA
  table. As a diagnostic, deletion changes α from −0.1043 to −0.364854,
  β from 0.6605 to 1.38503 and R² from 0.348 to 0.947. The published
  coefficients are −0.365 and 1.385. S43 B3LYP/ZORA and S45–46
  B2PLYP/ZORA give identical densities throughout their common table,
  despite different printed fits. We expose no ZORA refits.
* Three TPSS/TZVP entries on S36 coincide exactly with BP86 on S39.
  The TPSS/TZVP refit warns and retains them. This preserves the 23-point
  regression closest to the printed Table 1 result. See the
  [two-geometry check](#duplicate-entries-at-two-geometries) below.

## Can the printed precision explain the fit differences?

The [rounding check](../benchmarks/mossbauer_loo.py) tests unweighted
least squares with an intercept, the tabulated compounds, and fixed
centers $C$. We read the negative coefficient as the slope. This
reverses the printed labels on the last two tables of S58 and on S59–60.
Each printed density, shift and coefficient can vary by half a unit of
its **last displayed decimal place**. For example, the interval for a
shift printed as `0.9` is [0.85, 0.95] mm/s. Even `0` is allowed to vary
by 0.5 mm/s. Entries with no measured shift are absent from the fit.

Write $x=\rho-C$ and let $y$ denote the measured shift. If $D$ is
the set of retained samples, both normal equations require

$$
T_D(g)=\frac{1}{|D|}\sum_{k\in D}g(x_k)\left(y_k-\alpha_D x_k-\beta_D\right)=0
$$

with $g=1$ and $g(x)=x-p$. Any fixed $p$ works. We choose the mean of
all printed $x$ in the original series. For S60 the check subtracts two
such equations, taking account of the **same** uncertain rows in both
fits. Thus experimental values for shared samples cancel exactly. For
fixed data the difference is affine in the printed coefficients and
its extrema occur at corners of their intervals. At each corner the
sites are independent. Maximize and minimize each site's contribution at
both endpoints of $y$ and at both endpoints and any interior extremum of
the quadratic in $x$. The calculations use rational arithmetic until the
[archive](../benchmarks/data/mossbauer_loo.json) is written. Excluding
zero rules out this rounding model. Containing zero is inconclusive,
since the two equations need not be satisfied by the same inputs.

* **S58.** The $g=1$ test excludes four of nine nonrelativistic rows.
  For CP(PPP) and def2-TZVPP ligands the mean residual ranges in mm/s
  are [4.833, 4.929] for BP86, [0.399, 0.489] for TPSS and
  [1.570, 1.671] for B2PLYP. For BP86 with the recontracted basis
  the range is [−0.470, −0.329]. The second ZORA table on S58 has no
  unambiguous matching subset and is outside this test.
* **S59.** All 15 means for BP86 geometries are compatible with zero
  after the coefficient order change.
* **S60.** Nine of the 15 pairs exclude zero in at least one test.
  The comparison of the omissions `fe3poro2` and `fe4mac` fails in all
  five series. For example, with B3LYP5/CP(PPP) the difference of the
  two $g=x-p$ equations lies in [−0.0092244, −0.0023001] mm/s × bohr⁻³.
  Here the equation for `fe3poro2` is taken first.

As a diagnostic we tried every Fe(IV) label as the last omission while
keeping the other two labels fixed. Only `fe4poro` survives comparison
with both in B3LYP5/CP(PPP), TPSSh/CP(PPP) and TPSSh/ZORA. No Fe(IV)
choice survives for TPSS/TZVP or B3LYP5/ZORA. The latter uses a
suspect series on S43. These observations cannot identify which
compounds, weights or unrounded data the authors used. We retain
the labels and compute the deletion statistics directly from the
declared training sample.

## Transfer to current solvent models

`mb.romelt_water(mf)` wraps an unconverged SCF object in the
[PySCF or GPU4PySCF PCM implementation](https://pyscf.org/user/solvent.html)
with `method='COSMO'` and ε = 80.151. The matched
[ORCA 7 option](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
is `CPCMC(water)`. Both use the factor (ε−1)/(ε+½). ORCA's older COSMO
implementation was removed before version 4. The archived ORCA 7 jobs
have 679–1694 surface points. Our controls use the default SWIG surface,
order 29 and radii scaled by 1.2. Matching the factor alone leaves
cavity and quadrature differences.

The automatic check distinguishes vacuum, other dielectrics and models,
custom radii, frozen fields, restricted open shells, finite nuclei,
density fitting and custom core potentials. Supply the correct geometry
label. This check cannot verify every attribute of a density supplied
by the caller. A vacuum `mb.analyze(mf)` remains valid. Passing the
aqueous calibration to that call now raises an environment mismatch.

## Matched gas and water controls

Each row uses eight TPSS geometries with unchanged spin and integration
settings on both sides. The table gives mean absolute deviations from
the rounded SI densities, in bohr⁻³. The count compares those absolute
deviations site by site. Values come from [ORCA 7.0.0 results](../benchmarks/data/mossbauer_water.json)
and the earlier [vacuum archive](../benchmarks/data/mossbauer_orca7.json).

| Functional | Fe basis | Vacuum | CPCMC(water) | Closer in water |
|---|---|---:|---:|---:|
| B3LYP5 | CP(PPP) | 0.031713 | 0.010588 | 6 |
| B3LYP5 | TZVP | 0.014552 | 0.044328 | 1 |
| BP86 | CP(PPP) | 0.170577 | 0.144377 | 5 |
| BP86 | TZVP | 0.022340 | 0.051536 | 1 |
| TPSS | CP(PPP) | 0.271724 | 0.241782 | 6 |
| TPSS | TZVP | 0.273007 | 0.288249 | 3 |
| TPSSh | CP(PPP) | 0.024936 | 0.016759 | 5 |
| TPSSh | TZVP | 0.028680 | 0.007924 | 7 |

The solvent change brings all four CP(PPP) means closer to the tabulated
values. With TZVP it helps TPSSh and increases the other three means.
These tests evaluate transfer across versions. They cannot establish
which cavity the authors actually used.

On S36, `fe2f6` and `fe6o4` have the same TPSS and BP86 entries of
11579.39 and 11586.02, respectively. Our aqueous TPSS/TZVP results
are 11580.43353 and 11587.03925. ORCA 7 gives 11580.43125 and
11587.03917. Switching the ORCA 7 solvent off leaves differences of
+0.92568 and +1.01215 from S36, respectively. The two outliers account
for most of the TPSS/TZVP mean error. BP86 and TPSS also have systematic
differences from older CP(PPP) densities in several species. Those
discrepancies remain open.

## Duplicate entries at two geometries

We checked all three common values and the outlier on S39 using the
[SI geometries](https://doi.org/10.1021/ic801535v.s001) for both TPSS
and BP86. The [16 new calculations](../benchmarks/data/mossbauer_si_checks.json)
use ORCA 7.0.0, CPCMC(water), nonrelativistic TZVP, RI-J with AutoAux,
DefGrid3, and each site's specified charge and multiplicity. The entry
`feno6` denotes the entire 42-atom iron nitrosyl complex on S14–15
and S31–32. Only the functional changes within each pair. Each table cell
gives ρ(TPSS) followed by ρ(BP86) in bohr⁻³.

| Site | SI TPSS geometry S36, S39 | SI BP86 geometry S49–52 | ORCA 7 TPSS geometry | ORCA 7 BP86 geometry |
|---|---:|---:|---:|---:|
| `fe2f6` | 11579.39 / 11579.39 | 11580.38 / 11579.47 | 11580.431 / 11579.517 | 11580.428 / 11579.519 |
| `fe6o4` | 11586.02 / 11586.02 | 11587.05 / 11586.03 | 11587.039 / 11586.034 | 11587.004 / 11585.999 |
| `feno6` | 11582.79 / 11582.79 | 11583.84 / 11582.83 | 11583.826 / 11582.828 | 11583.831 / 11582.834 |
| `fe3cn6` | 11584.08 / 13813.84 | 11584.12 / 11583.08 | 11584.037 / 11583.009 | 11584.098 / 11583.069 |

For the first three sites the modern TPSS–BP86 gaps span 0.909 to 1.005
across both geometries. The largest change in a density between the two
geometries for a fixed functional is only 0.0353. The BP86 numbers at
both geometries lie within 0.13 of the duplicated values. The independent
conventional-integral controls above also reproduce the large TPSS
offsets for `fe2f6` and `fe6o4`. Together these results suggest copied
entries. We cannot recover the original calculation files or exclude
undocumented changes. Neither the alternative calculations nor a guess
at corrected values enter the calibrations.

With C = 11580, fitting all 23 TPSS points gives α = −0.335843,
β = 1.325863 and R² = 0.9003, close to −0.336, 1.327 and 0.90 printed
in Table 1. As a sensitivity check, deleting all three gives −0.359134,
1.433119 and 0.8826. The residual standard deviation drops from 0.14356 to
0.10859 mm/s, but the range has also narrowed. Predicted shifts at the
original training densities change by up to 0.12146 mm/s. This selection
by discrepancy cannot validate a new fit. At the duplicated `feno6`
density the retained fit's residual alone is +0.34886 mm/s.

## B3LYP5 operator and SCF checks

The shared-density test reconstructs the AO density and contracts the
operators on the exact ORCA orbitals. The independent CPU and A100 runs
start from an inexpensive PySCF gas-phase guess and reoptimize with water,
without ORCA orbitals. The entries are maximum absolute differences
over all sites or individual Cartesian tensor components.

| Comparison | Fe basis | ρ (bohr⁻³) | V (a.u.) |
|---|---|---:|---:|
| Shared density vs ORCA 7 | Both | 4.64e−10 | 4.96e−8 |
| Independent CPU or GPU vs ORCA 7 | CP(PPP) | 0.002039 | 0.015661 |
| Independent CPU or GPU vs ORCA 7 | TZVP | 0.002006 | 0.010344 |
| CPU vs A100 | CP(PPP) | 6.48e−6 | 9.72e−6 |
| CPU vs A100 | TZVP | 2.65e−6 | 5.04e−4 |

Two small conversion choices matter at this precision. Across 16 aqueous
and 57 earlier shared densities, using 234.965 MHz per atomic unit of
EFG per barn of Q gives the ORCA splittings within 4.96e−7 MHz. We infer
that rounded factor from the printed results and use the PySCF physical
constants in production. The ORCA velocity output also uses
11.6 MHz per mm/s. [Our convention](M3_MOSSBAUER.md#auxiliary-basis-and-unit-conventions)
uses the photon energy. The largest CPU–GPU difference in **absolute**
doublet separation is 2.24e−6 mm/s. In [FeF₆]³⁻ the CP(PPP) EFG has
eigenvalues (−3.84349e−5, +1.48021e−7, +3.82869e−5) on CPU and
(−3.84882e−5, −4.55526e−8, +3.85338e−5) on A100. Ordering by magnitude
changes the sign of Vzz. The signed results are −0.00007163 and
+0.00007191 mm/s. Retaining the tensors and sign convention exposes
this ambiguity.

## BP86, TPSS and TPSSh operator and SCF checks

All 96 vacuum and water controls now include a separate evaluation of
the density at the iron nucleus and of the EFG on the ORCA orbitals.
The largest discrepancies are 4.84e−10 bohr⁻³ and 4.99e−8 a.u. The
[archive](../benchmarks/data/mossbauer_water.json) also contains 48
independent aqueous SCFs on each backend. Each row below takes maxima
over the eight sites, using independent SCFs throughout. Columns 3–5
give absolute contact differences in bohr⁻³. The last column compares
absolute doublet separations in mm/s.

| Method | Fe basis | CPU vs ORCA | A100 vs ORCA | CPU vs A100 | Separation, CPU vs A100 |
|---|---|---:|---:|---:|---:|
| BP86 | CP(PPP) | 0.002211 | 0.002211 | 8.37e−6 | 5.17e−6 |
| BP86 | TZVP | 0.009235 | 0.009236 | 5.82e−6 | 2.09e−6 |
| TPSS | CP(PPP) | 0.002227 | 0.002228 | 9.05e−6 | 2.01e−6 |
| TPSS | TZVP | 0.002277 | 0.002274 | 6.22e−6 | 2.11e−6 |
| TPSSh | CP(PPP) | 0.002234 | 0.002232 | 4.07e−6 | 2.07e−6 |
| TPSSh | TZVP | 0.002237 | 0.002235 | 6.73e−6 | 2.25e−6 |

The largest CPU–A100 EFG component difference is 1.71e−5 a.u.
The BP86/TZVP outlier is [FeCl₄]²⁻. The initial CPU and A100
solutions have a negative splitting. ORCA gives +2.848524 mm/s.
Retaining this discrepancy in the comparison exposes a state-selection
problem. All other contact differences from ORCA are below 0.00228.

## Aqueous [FeCl₄]²⁻ orbital stability

ORCA 7 internal stability and restart give the following B3LYP5 values. A
separate [FeF₆]⁴⁻ control has positive curvature and identical initial
and final energies on both bases.

| Basis | Lowest curvature (Eh) | Energy change (μEh) | ΔQ before and after (ORCA mm/s) |
|---|---:|---:|---:|
| CP(PPP) | −0.001776 → +0.002598 | −60.922 | −3.550510 → +3.602181 |
| TZVP | −0.001624 → +0.002406 | −50.025 | −2.955399 → +3.004900 |

We reconverged both imported branches with one grid and one COSMO model,
then interpolated occupied subspaces along principal angles. The
spin density matrices remain idempotent. Each trial density gets its own
reaction field. The following energy changes are in μEh relative to the
nearest endpoint, except that the center column compares endpoints.

| Fe basis | t = −0.05 | t = 0.05 | E(1) − E(0) | t = 0.95 | t = 1.05 |
|---|---:|---:|---:|---:|---:|
| CP(PPP) | −0.192 | −0.221 | −61.924 | +0.623 | +0.721 |
| TZVP | −0.203 | −0.214 | −50.767 | +0.479 | +0.556 |

Thus there is an explicit direction of negative curvature at the first
solution in both bases. The restart is locally lower along this path.
The test does not prove global stability. The SCF comparison archive
keeps the original solutions so that all checks can be repeated.

## Reproduction

Run from the repository root. Set `ORCA_PATH` to the ORCA 7.0.0 directory
and put intermediate files in a fresh scratch directory. The first two
commands need only the stored data and the local article files, respectively.
Only PDF extraction requires `pypdf`.

```bash
python -m benchmarks.mossbauer_water
python -m benchmarks.mossbauer_literature "$ARTICLE" "$SI"
python -m benchmarks.mossbauer_loo --si "$SI"
d=$(mktemp -d "$SCRATCH/fe57.XXXXXX")
python -m benchmarks.mossbauer_si_checks --si "$SI"
python -m benchmarks.mossbauer_si_checks --si "$SI" --run-orca "$d/si" --output "$d/si.json"
python -m benchmarks.mossbauer_water --run-orca "$d" --controls
python -m benchmarks.mossbauer_water --collect "$d" --controls --output "$d/orca.json"
python -m benchmarks.mossbauer_water --scf cpu --output "$d/cpu.json"
python -m benchmarks.mossbauer_water --scf gpu --output "$d/gpu.json"
python -m benchmarks.mossbauer_water --scf cpu --controls --output "$d/controls-cpu.json"
python -m benchmarks.mossbauer_water --scf gpu --controls --output "$d/controls-gpu.json"
python -m benchmarks.mossbauer_water --chloride-paths "$d" --output "$d/paths.json"
python -m benchmarks.mossbauer_water --combine "$d"/{orca,cpu,gpu,paths}.json \
    --control-scfs "$d"/controls-{cpu,gpu}.json --output "$d/check.json"
python -m pytest -q tests/test_mossbauer*.py
```
