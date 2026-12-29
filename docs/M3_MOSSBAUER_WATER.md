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
* Three S36–37 TPSS/TZVP values coincide with S39 BP86/TZVP to the last
  printed digit. They remain in the default SI fit. The consequences for
  two of those sites are quantified below. The available evidence cannot
  distinguish transcription from undocumented protocol changes.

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

## Aqueous [FeCl₄]²⁻ orbital stability

ORCA 7 internal stability and restart give the following values. A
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
d=$(mktemp -d "$SCRATCH/fe57.XXXXXX")
python -m benchmarks.mossbauer_water --run-orca "$d" --controls
python -m benchmarks.mossbauer_water --collect "$d" --controls --output "$d/orca.json"
python -m benchmarks.mossbauer_water --scf cpu --output "$d/cpu.json"
python -m benchmarks.mossbauer_water --scf gpu --output "$d/gpu.json"
python -m benchmarks.mossbauer_water --chloride-paths "$d" --output "$d/paths.json"
python -m benchmarks.mossbauer_water --combine "$d"/{orca,cpu,gpu,paths}.json --output "$d/check.json"
python -m pytest -q tests/test_mossbauer*.py
```
