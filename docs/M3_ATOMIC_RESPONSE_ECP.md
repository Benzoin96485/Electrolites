# Atomic electric response with scalar effective cores

The [atomic response](M3_ATOMIC_RESPONSE.md) entry point accepts scalar
molecular ECPs for moments, charge flow, dipole polarizabilities and
quadrupole response in vacuum. The three frequencies supported by
[the molecular solver](M3_MULTIPOLE_RESPONSE.md) are static, real and
purely imaginary. Use real orbitals, spherical bases and integer
occupations. The same RHF/RKS, UHF/UKS and one-electron HF rules apply.
Spin-orbit ECP channels, periodic pseudopotentials, X2C, embedding,
nonlocal XC response and optional core restoration are outside this model.

```python
from pyscf import gto, scf
from electrolites import atomic_response

mol = gto.M(atom='Rb .15 .12 -.23; H -.16 .3 2.13', basis='def2-svp',
            ecp={'Rb': 'def2-svp'})
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
a = atomic_response.analyze(mf, freq=.08, level=5, tail_bounds=True)
b = atomic_response.analyze(mf, freq=.08, level=5, proatoms='valence_hf')
print(a['proatoms'], a['charge_error'], a['quadrature_error'])
print(a['polarizability_bounds'][0, 2, 2], b['polarizability'][0, 2, 2])
```

## Two choices of reference atoms

For each atomic contribution integrate only the explicit electron
density. The point charge at site A is $Z_A-c_A$, with $c_A$ the ECP
core count. Keep the grid and the Hirshfeld fractions fixed in every
field derivative. All coordinates are relative to one common origin
in bohr, defaulting to zero even for an applied field. For a meta-GGA,
`tau='dobson'` includes the spin current in the odd dynamic channel.
The [paired derivatives](M3_PAIRED_MGGA.md) apply to a doubly occupied
single orbital. No velocity operator enters this length response.

* `proatoms='auto'` first requests the [calibrated radial
  table](M3_HIRSHFELD_HEAVY.md). The lookup uses the full atomic number.
  `'orca7'` explicitly requires complete coverage. The table represents
  external measurements of ratios in ORCA 7.0.0. It preserves positive
  fractions even where an extrapolated native fit might change sign.
* `'valence_hf'` solves [neutral spherical atoms](M3_HIRSHFELD_VALENCE.md)
  with the basis and scalar ECP of each site. The result includes the
  isolated-atom energies, residuals, angular populations and electron
  counts. If the calibration lacks an element, `'auto'` warns and uses
  this model for every site in an ECP molecule. The original
  `'spherical_hf'` remains all-electron only.

`charge_error` is the sum of the atomic charges minus the molecular
charge. `charge_response_error` is the signed three-vector of charge
response sums. `quadrature_error` and `quadrupole_error` give the dipole
and quadrupole response sums minus their direct AO contractions. The
calculation retains these errors and the unadjusted atomic values.
`ngrid` reports the point count.

### Sensitivity to positive outer tails

With `tail_bounds=True`, the calibrated model returns `charge_bounds`,
`dipole_bounds`, `quadrupole_bounds`, and, for `polar=True`,
`charge_response_bounds`, `polarizability_bounds` and
`quadrupole_response_bounds`. Each array appends an axis for lower and
upper endpoints to the corresponding result. The
[allowed profiles](M3_HIRSHFELD_HEAVY.md#outer-tail-sensitivity) hold
all sampled radii fixed. Each unknown tail can lie between zero and
its last positive sample. For a nominal fraction $w_A$ bounded by
$l_A,u_A$ and the signed contribution $v$ including the grid weight,
density or density derivative and Cartesian factor, accumulate

```text
lower change = (l_A − w_A) max(v, 0) + (u_A − w_A) min(v, 0)
upper change = (u_A − w_A) max(v, 0) + (l_A − w_A) min(v, 0)
```

This also handles negative quadrature weights. Each endpoint bounds
one component separately. The extrema need not occur simultaneously.
These bounds exclude errors in quadrature, SCF, inner extrapolation and
interpolation. Signed reference densities are outside the assumed family.

## Validation and radial quadrature

The [18 molecular records](../benchmarks/data/atomic_response_ecp_orca7.json)
use ORCA 7.0.0, conventional RHF or UHF, def2-SVP and a 28-electron
def2-ECP. RbH, HI, Rb⁺ and TeH₂⁺ use zero, 0.08 and 0.08i a.u. The
other six calculations test the static grid. Across the four systems and
both sets of fractions, maximum absolute differences at level 5 are

| Quantity | Atomic sum vs AO | Molecular AO vs ORCA |
|---|---:|---:|
| Charge | 8.00e−9 | |
| Dipole | 3.11e−8 | 1.18e−9 |
| Raw quadrupole | 7.57e−8 | 4.26e−9 |
| Charge response | 3.71e−8 | |
| Dipole response | 1.02e−7 | 2.39e−8 |
| Quadrupole response | 2.94e−7 | |

Individual atoms depend on the reference model. For RbH at 0.08 the
largest deviation from the native `PolarAtom` table is 0.009285 with
the calibrated table and 0.5163 with neutral HF atoms. The two atomic
sums agree within 10⁻¹⁰. At zero frequency, four-point differences of
fresh signed Cartesian fields at 0.0001 and 0.0002 recover the charge,
dipole and quadrupole responses to 1.72×10⁻⁹. These checks use
synthetic LiH and LiH₂ scalar cores with RHF, UHF, PBE0 and PBE.
A100 repeats on RbH, HI, TeH₂⁺ and restricted and unrestricted TPSS
agree with CPU values, including interval endpoints, to 7.04×10⁻¹⁰.

For the internally generated ECP grid this property uses
Gauss–Chebyshev radial quadrature. In RbH the far tail contributes
more strongly to response moments than to charge. Here are independent
PySCF radial choices at level 5 for the 0.08 calculation. Entries are
maximum absolute errors in the atomic sums.

| Radial rule | Points | Dipole response | Quadrupole response |
|---|---:|---:|---:|
| Treutler | 70,872 | 1.67e−3 | 2.08e−2 |
| Mura–Knowles | 56,568 | 1.19e−4 | 5.75e−4 |
| Becke | 69,696 | 7.25e−8 | 1.24e−6 |
| Gauss–Chebyshev | 62,840 | 5.38e−8 | 1.54e−7 |

The default all-electron grid and the `stockholder.hirshfeld` defaults
are unchanged. Supply the same built `grids` object to both functions
to compare their individual moments at identical quadrature.

## Native grid controls

Within each ORCA 7.0.0 RbH job at `AngularGrid 7 GridPruning 0`, subtract
the molecular tensor from the sum of the printed `PolarAtom` entries.
The largest absolute component decreases with `IntAcc`. The molecular
zz values change by less than 10⁻⁷. All comparisons below use atomic units.

| IntAcc | Points | Maximum sum error | Maximum atomic difference vs calibrated level 5 |
|---:|---:|---:|---:|
| 6.5 | 91,989 | 6.52e−3 | 6.52e−3 |
| 14 | 207,367 | 3.28e−4 | 3.29e−4 |
| 32 | 483,043 | 7.80e−6 | 8.19e−6 |
| 64 | 973,139 | 3.91e−7 | 2.40e−6 |

For HI and TeH₂⁺ the molecular response changes by at most 1.61×10⁻⁹
between `IntAcc 6.5` with the default pruning and `IntAcc 14 GridPruning 0`.
The largest atomic changes are 0.001739 and 0.001543. At 14 the printed
tables exceed the corresponding positive-tail intervals by up to
0.002386 and 0.001510. This sensitivity is in the distribution among
atoms. The following test isolates a possible source.

## Sign of the tail

The [six inversion-symmetric tests](../benchmarks/data/atomic_response_tails_orca7.json)
have a central H at zero with one s and three p primitives of common
exponent a. Two H lie at ±1.5 bohr along z. The six I or Te centers lie
in pairs at ±7.08, ±8.74 and ±9.86 bohr along x, y and z, respectively.
Every off-center basis contains a single s function of exponent 20a.
The charge leaves only two electrons. These are numerical probes with
12 AOs. All use `Z_Solver DIIS`. Preliminary default Pople runs failed
for some exponents, so only normally terminated DIIS jobs with all
three linear equations converged enter the comparison.

[Independent AO calculations](../benchmarks/atomic_response_tails.py)
give the molecular polarizabilities within 5.62×10⁻¹⁸ of ORCA. For
field i the only nonzero first-order density matrix entries are the
s–pᵢ and pᵢ–s pair, with negative coefficients. Therefore the local
response of dipole i is a positive constant times
$r_i^2\exp(-2a|\mathbf r|^2)$. A negative atomic contribution here
tests the sign of the weighting. Atomic polarizabilities for ordinary
molecules have no corresponding positivity guarantee.

For each pair divide its summed `atomicPolarIso` by the sum for the
two H at 1.5 bohr. A narrow probe approaches the ratio of pro-atom
densities at the origin. Odd powers in a local Taylor expansion
integrate to zero, so the first width correction scales as 1/a.
Use $(4R_{320}-R_{80})/3$ to remove it. At 1280 the native table
reports zeros for all three negative tail samples and the relative
atomic sum error grows to 3.14×10⁻⁴. The archive retains this limit
check separately.

| Element and radius in bohr | PolarAtom extrapolation | Independent [one-electron spin ratio](../benchmarks/data/hirshfeld_radial_checks.json) |
|---|---:|---:|
| I 7.08 | 7.10631545e−4 | 7.10658130e−4 |
| I 8.74 | −2.82504540e−6 | −2.82265328e−6 |
| I 9.86 | −1.70244576e−5 | −1.70239726e−5 |
| Te 7.08 | 1.16760843e−3 | 1.16763960e−3 |
| Te 8.74 | 3.36525485e−5 | 3.36558798e−5 |
| Te 9.86 | −1.66430062e−5 | −1.66422131e−5 |

All six differences are below 3.12×10⁻⁸ and the three negative
ones below 2.40×10⁻⁹. The measurements support signed tails in
the native weighting. They cannot determine the treatment of near
cancellation inside ORCA or uniquely explain every molecular difference.

```sh
python -m benchmarks.atomic_response_ecp
python -m benchmarks.atomic_response_ecp --radial-scan
python -m benchmarks.atomic_response_tails
python -m pytest -q tests/test_atomic_response_ecp{,_gpu}.py
d=$(mktemp -d "$SCRATCH/atomic-ecp.XXXXXX")
python -m benchmarks.atomic_response_ecp --run-orca "$d/mol" --write "$d/molecular.json"
python -m benchmarks.atomic_response_tails --run-orca "$d/tail" --write "$d/tails.json"
```
