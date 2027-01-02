# Fluoride integration grids in ORCA 7.0.0

The largest SCF discrepancy in the [original 3c comparison](M6_COMPOSITE_3C.md#validation)
is **116 µEh** for CsF with B3LYP-3c. Changing just the ORCA radial
quadrature reduces the magnitude to 3.2 µEh. With a second angular
scheme and the new radial choice, the difference is 0.033 µEh.
The same controls bring all eight fluoride comparisons below 0.215 µEh.

These results concern the specific ORCA 7.0.0 grids below. They give no
evidence that adjusting functional or dispersion parameters is necessary.
The [B and F polarization exponents](M6_COMPOSITE_3C.md#basis-and-grid-comparisons)
are a separate convention. All comparisons here match ORCA's printed
def2-mSVP fluorine d exponent of 0.5, instead of the published 0.8 used
by default in Electrolites.

## Matched calculations

The [37 single points](../benchmarks/data/composite_3c_grids_orca7.json)
reuse the original geometries, basis, ECPs, direct Coulomb and exact exchange.
The benchmark checks the radial and angular grids, pruning, weight
scheme and cutoffs in each ORCA output. The SCF column comes from the
converged total energy before gCP and D3. Their combined contribution
stays constant to $10^{-12}$ Eh within each system and functional.

The first and second runs below differ by just `RadialGrid GaussChebyshev`.
The first uses the archived input's explicit grid overrides on `DefGrid3`.
Its output names the radial rule `OptM3 with GC (2021)`. ORCA's
[manual on numerical integration](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/numericalintegration.html)
describes the roles of angular grids, integration accuracy and pruning.

| Label | Radial | Angular | IntAcc | Pruning |
|---|---|---|---:|---|
| `archive` | OptM3 with GC | Lebedev 770 | 6.5 | adaptive |
| `rad` | Gauss–Chebyshev | Lebedev 770 | 6.5 | adaptive |
| `dense` | Gauss–Chebyshev | Lebedev 770 | 10 | off |
| `gcgl` | Gauss–Chebyshev | product, `NThetaMax 0.50` | 8 | off |

Each entry below is **ORCA minus Electrolites in µEh** for the SCF
energy including nuclei. The independent calculations use PySCF 2.13.0
with a (150, 974) grid per atom and pruning disabled. The smaller
(90, 590) control moves those energies by up to 3.05 µEh. The
last digits depend on quadrature in both programs.

| Method | Geometry | `archive` | `rad` | `dense` | `gcgl` |
|---|---|---:|---:|---:|---:|
| PBEh-3c | CsF | +29.204 | −2.115 | +3.011 | +0.118 |
| PBEh-3c | KF | +2.791 | +0.245 | −1.744 | −0.140 |
| PBEh-3c | NaF + Mg | +3.189 | −0.099 | −1.725 | +0.186 |
| PBEh-3c | AgF | +0.863 | +0.494 | −1.475 | −0.076 |
| B3LYP-3c | CsF | +116.249 | −3.171 | +1.880 | −0.033 |
| B3LYP-3c | KF | +16.727 | −0.157 | −3.146 | −0.006 |
| B3LYP-3c | NaF + Mg | +10.752 | −2.775 | −1.652 | +0.214 |
| B3LYP-3c | AgF | +6.124 | +0.251 | −1.628 | −0.066 |

All eight archived ORCA electron counts deviate by more than $10^{-4}$.
The largest absolute errors with `rad` and `gcgl` are below
$4\times10^{-6}$ and $2\times10^{-7}$ electrons, respectively.

## CsF at the ORCA density

For each B3LYP-3c run, `orca_2json` exports the actual basis, orbitals
and occupations. The [benchmark](../benchmarks/composite_3c_grids.py)
maps the spherical AOs to PySCF order, converts the geometry using ORCA's
0.5291772083 Å per bohr, then builds $D=C\,\mathrm{diag}(f)\,C^T$.
The largest element of $C^TSC-I$ is below $1.3\times10^{-14}$. Rebuilding
the energy outside the semilocal XC term,

$$E_{\rm rest} = E_{\rm nuc}+\mathrm{Tr}\left[
D\left(h+\tfrac12 J[D]-\tfrac{a}{4}K[D]\right)\right],$$

including the scalar ECP and the functional's exact exchange fraction $a$,
and adding back ORCA's printed `E(XC)` recovers each ORCA SCF energy
within $6.9\times10^{-10}$ Eh. This checks that the basis, potential
and exchange convention match before we vary quadrature.

ΔXC below is the unpruned (180, 4334) XC energy **minus ORCA's
printed XC**, in µEh, on each run's own orbitals. The independent
grid integrates all nine densities to 18 electrons within
$2.4\times10^{-8}$, and its XC energy differs from the (170, 2030)
control by less than 0.0028 µEh. The total energy column includes D3 and gCP.

| ORCA grid | Points | ORCA electrons | ORCA total, Eh | ΔXC, µEh |
|---|---:|---:|---:|---:|
| `archive` | 78,954 | 17.995936584 | −119.965253645 | −114.256 |
| `archive` with tighter cutoffs | 78,998 | 17.995936584 | −119.965253645 | −114.256 |
| `archive` with IntAcc 10 | 121,821 | 17.997668611 | −119.965306028 | −63.308 |
| Same, pruning off | 176,725 | 17.997671627 | −119.965307818 | −61.519 |
| `archive` with IntAcc 14 | 169,948 | 17.998490306 | −119.965330132 | −39.647 |
| `rad` | 77,579 | 18.000003514 | −119.965373066 | +2.917 |
| `dense` | 152,615 | 18.000001094 | −119.965368014 | −2.135 |
| OptM3 with GC, product grid | 295,990 | 18.000886619 | −119.966840859 | +1474.966 |
| `gcgl` | 600,850 | 17.999999823 | −119.965369928 | −0.221 |

The tighter cutoffs use `BFCut 1e-14 WeightCut 1e-16`. The two product
grids differ only in radial scheme. More points alone can increase the
energy error. In the archived case, changing the XC integration on the
original density accounts for 114.256 µEh of the discrepancy. Reintegrating
all energies on the (180, 4334) grid gives −119.9650959290 Eh for
the archived orbitals and −119.9650981768 Eh for each of the `rad`,
`dense` and `gcgl` orbitals. The remaining 2.25 µEh between densities
is consistent with orbital relaxation. These are SCF energies.

This isolates a numerical integration issue in the specified ORCA
calculations. The evidence cannot identify an error in ORCA's internal
implementation, prove the result for other grid presets or establish
gradient accuracy.

## Reproduction

From an installed checkout with the `composite` extra, run the independent
SCFs and the scalar archive tests without ORCA.

```sh
python -m benchmarks.composite_3c_grids
python -m pytest -q tests/test_composite_3c_grids.py
```

For a compact radial check run this input in a clean directory. Repeat
in a second directory with `RadialGrid GaussChebyshev` before the first
`end`. The product-grid control uses `AngularGrid 0 IntAcc 8 GridPruning
Unpruned NThetaMax 0.50 RadialGrid GaussChebyshev` in the same block.

```text
! B3LYP-3c VeryTightSCF NoRI NoCOSX DefGrid3
%method AngularGrid 7 IntAcc 6.5 end
%scf Thresh 1e-13 TCut 1e-14 end
%output Print[P_gCP] 3 end
* xyz 0 1
Cs 0 0 0
F 0 0 2.35
*
```

With local ORCA 7.0.0, regenerate all 37 controls under a new scratch
directory. Only the scalar data are archived. Regeneration checks normal
termination and SCF convergence, then runs the frozen-orbital analysis.
To repeat just the analysis replace `--run` by `--collect` with the same
directory and `--orca` path.

```sh
python -m benchmarks.composite_3c_grids --run "$SCRATCH/fluorides" \
  --orca /path/to/orca --jobs 3 --data "$SCRATCH/new-grids.json"
```
