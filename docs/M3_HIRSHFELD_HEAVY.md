# Heavy-atom Hirshfeld populations and effective cores

The [stockholder driver](../electrolites/stockholder.py) supports calibrated
radial weights for **109 elements** (H–Db, Mt–Cn). Any of these sites can
use a molecular effective core potential. Use real spin-resolved or total
AO densities in a spherical basis. No ORCA installation is needed.

```python
from pyscf import gto, scf
from electrolites import stockholder

mol = gto.M(atom="Cl 0 0 -4.25; Hg 0 0 0; Cl 0 0 4.25", unit="Bohr",
            basis="def2-svp", ecp={"Hg": "def2-svp"}, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
h = stockholder.hirshfeld(mf, proatoms="orca7", level=5, tail_bounds=True)
print(h["charges"], h["charge_bounds"][1])
print(h["electron_error"], h["spin_error"])
```

This gives about 0.60689 e on Hg. Compare the **sum errors** with the
precision you need, and repeat with a denser grid if necessary. The
reported intervals describe a separate sensitivity to the tails.

## Which charge enters the partition?

Write $Z_A$ for atomic number, $c_A$ for electrons removed by the ECP,
and $w_A$ for the stockholder fraction from the [radial table](../electrolites/data/hirshfeld_orca7.json).
Use $Z_A$ to select the profile. Integrate the explicit electron density
$\rho$ and the spin difference $\rho_s$ with the same weights.

$$
q_A = Z_A-c_A-\int w_A(\mathbf r)\rho(\mathbf r)\,d\mathbf r,
\qquad s_A = \int w_A(\mathbf r)\rho_s(\mathbf r)\,d\mathbf r.
$$

The ECP changes both the effective nuclear charge and the orbitals.
The atom-centered electronic moments include only explicit electrons.
No core density, relativistic picture change or atomic normalization is
added. In PySCF, `mol.atom_charges()` already subtracts the core count.
Indexing the table with this effective charge would give the F profile
for Rb with a 28-electron core or the Ca profile for Hg with a 60-electron
core. The driver restores `atom_nelec_core` for profile selection only.

The [ORCA manual, section 5.1.6](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/population.html)
specifies an element-dependent Gaussian representation. A comparison
on the same localized one-electron density tests the ECP convention.
Changing the core and compensating the input charge leaves the spin
population of each site unchanged within 6.67e−16. The charge changes
on ECP sites equal the number of removed electrons in magnitude within
7.11e−15 e. These results cover every element Rb–Rn, two exponents per
element and 16 sites per run.

The default `proatoms="auto"` uses one convention per molecule.
`proatoms="orca7"` requires complete coverage. Sg, Bh, Hs and Nh–Og
gave **zero spin on every probe site** in both experiments below, even
near the nucleus. All nine are omitted. Auto warns and tries the
spherical neutral-atom HF convention for an all-electron system with an
unavailable profile. That requires an adequate basis and a converged
atomic solution. For an ECP system with a missing profile, auto warns
and selects [explicit-valence neutral atoms](M3_HIRSHFELD_VALENCE.md)
for **all** sites. This changes the reference model and preserves the
effective nuclear charge in the population analysis.

## Numerical profiles and tests

For the [generation protocol](M3_POPULATION.md#hirshfeld-profiles-and-independent-controls)
the occupied Gaussian, reference H at 1.5 bohr and two-exponent
extrapolation remain unchanged. The [generator](../benchmarks/hirshfeld_profiles.py)
turns off automatic ECPs so the charge always selects one electron.
There are 82 elements from Rb through Og, 12 interleaved sets of radii
and two orbital exponents, giving 1,968 new ORCA 7.0.0 calculations.
The H–Kr entries and their log interpolation are unchanged.

For the 73 new usable profiles, interpolate the dimensionless density
ratio itself on the uniform log-distance mesh. Its logarithmic
derivative would be singular at a zero. Cubic Hermite interpolation uses
slopes from a cubic spline. The interior Bernstein coefficients are
constrained to be nonnegative. For monotone data each knot derivative
is also bounded by three times each adjacent secant in magnitude with
matching sign. The measured Tc maximum around 6 bohr is retained.
At each endpoint continue the log density linearly in squared radius
with matched slope. A turning point in a weak outer tail (beyond
8 bohr, ratio below 0.001) or a nonpositive sample ends the usable
branch. There is no per-element fit to molecular charges.

The [independent probes](../benchmarks/hirshfeld_heavy_probes.py) change
the centers, individual exponents (160,000 and 640,000 bohr⁻²), reference
direction, radius list and quadrature. The [264 calculations](../benchmarks/data/hirshfeld_radial_checks.json)
comprise 164 all-electron runs plus 100 ECP controls. Compare the
fraction $X/(X+H)$ against H at 1.5 bohr. Across 1,098 held-out
samples within the retained intervals the maximum absolute error is
1.53e−6 and the median is 5.85e−9. This is a pointwise validation.
It does not establish molecular accuracy for every element.

### Outer-tail sensitivity

In the held-out tests 26 heavy elements have at least one negative
ratio outside the retained interval. At the first nonpositive sample,
continuing the signed fit into a region with other atoms could give
a fraction outside [0,1]. Two terms of opposite sign can nearly
cancel in the denominator. For instance at 8.74 bohr the isolated
Hg and Xe probes give ratios of −1.17827e−4 and −1.44402e−4.
Electrolites preserves nonnegative weights and normalizes them at
each point using the largest log density as a common shift.

With `tail_bounds=True` the returned `charge_bounds` and `spin_bounds`
have shape `(natm, 2)` with lower and upper limits. Keep every sampled
profile fixed out to its individual last radius. Beyond that radius
let the unknown ratio vary between zero and its last measured positive
value. For lower and upper admissible ratios $l_A,u_A$ the bounds
at a point with nonzero total density follow by monotonicity,

$$
\frac{l_A}{l_A+\sum_{B\ne A}u_B}\le w_A \le
\frac{u_A}{u_A+\sum_{B\ne A}l_B}.
$$

A single site always has weight one. Accumulate the endpoints in
reverse order for negative integration contributions, including signed
spin densities. These are conservative marginal bounds on the given
grid. They need not be simultaneously attainable. They exclude errors
in the input density, inner extrapolation, interpolation, basis and
quadrature. Signed ORCA results can lie outside this family.

## ORCA 7.0.0 molecular checks

The [driver](../benchmarks/hirshfeld_heavy.py) and [reference numbers](../benchmarks/data/hirshfeld_heavy_orca7.json)
cover 20 molecular examples, one stability restart, three tighter SCF
solutions and 33 further quadrature controls. All use conventional HF,
distances in bohr, `AngularGrid 7` and default `IntAcc 7.5` unless varied.
Most use def2-SVP with its ECP assignment. The ORCA preset for BaF
contains 44 AOs, including a Ba f shell, compared with 37 in the PySCF
library. The comparison explicitly supplies the latter Ba basis to
ORCA. All-electron RbH, HI and AuH use matching DZP-DKH bases without
a relativistic Hamiltonian. These are controlled numerical examples.

The fixed-density tests use `orca_2json` MOs, check the AO metric and
reintegrate on PySCF grids. Across the 24 primary inputs the largest
electron-count error against the AO trace is 1.31e−6 e at level 5.
The maximum change in atomic charge relative to level 9 is 4.80e−5,
3.78e−6 and 3.32e−7 e at levels 3, 5 and 7 respectively. The reference
series retain their own quadrature errors. No molecular charge or spin
is redistributed.

For the 57 fixed ORCA densities, charges, spins and both intervals
agree between NumPy and A100 within 1.28e−13 at level 5. For the
24 independent PySCF solutions the corresponding maximum is 1.44e−8
including SCF reruns.

### SCF stability of PbO⁺

On PbO⁺ at 3.66 bohr the independent UHF calculations initially
differ in the Pb charge by **0.06255 e** and spin by **0.10744**.
With common orbitals, the charge error at the original stationary point
is below 2e−6 e. Adding only [`Stab`](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/stabilityanalysis.html)
to the ORCA input finds a stability eigenvalue of −0.019915005149 and
restarts the SCF. The second solution has a lowest eigenvalue of
2.307e−9. The PySCF internal stability check on the reoptimized ORCA
density independently finds a negative direction. Following it recovers
the same lower state.

| UHF solution | ORCA energy (Eh) | PySCF energy (Eh) | Pb charge here (e) | Pb spin here |
|---|---:|---:|---:|---:|
| First | −266.3038220472 | −266.3038220474 | 1.29239 | 0.11970 |
| After stability analysis | −266.3241332223 | −266.3241332226 | 1.22984 | 0.01226 |

This demonstrates two SCF stationary points. Compare like states
before attributing a population discrepancy to the partition.

### Diffuse spin and missing density

Varying the ORCA integration accuracy gives the following discrepancies
in its electron counts, in electrons relative to the nominal total.

| Molecule | 4.5 | 6.0 | 7.5 | 9.5 | 12.0 |
|---|---:|---:|---:|---:|---:|
| SrF | −0.002476 | −0.001391 | −0.000915 | −0.000582 | −0.000370 |
| BaF | −0.004859 | −0.003323 | −0.002533 | −0.001892 | −0.001411 |
| LaO | −0.002162 | −0.001073 | −0.000644 | −0.000370 | −0.000212 |

At 7.5 on BaF the reported Ba charge is 0.569417 e, versus 0.566885
on a level-5 grid with the same orbitals. The F charges differ by less
than 1e−6 e. Almost the entire discrepancy tracks the missing electrons
on Ba. At 12.0 the reported Ba charge is 0.568295 e. Differences in the
input densities cannot explain this trend. Over all 33 additional
controls the largest Frobenius difference of orthonormalized densities
from their 7.5 counterpart is 1.12e−8.

Use the `-tight` inputs to distinguish a smaller SCF error.
On LaO, even at `VeryTightSCF`, the spin assigned to O differed by
2.77e−5 between independently optimized and imported orbitals. After
tightening orbital convergence in both programs the light-site spin
differences against ORCA are below 1.8e−8 across all three molecules.
This leaves the heavy-site quadrature deficit.

### Grid-sensitive charge transfer

ORCA charges (e) at four `IntAcc` values and the positive-profile
calculation with imported orbitals at level 5 are shown below.

| Center | 5.0 | 7.5 | 9.0 | 12.0 | Here | Outer-tail interval here |
|---|---:|---:|---:|---:|---:|---:|
| Hg in HgCl₂ | 0.606871 | 0.603611 | 0.606760 | 0.606939 | 0.606888 | [0.606756, 0.606954] |
| Au in all-electron AuH | 0.435668 | 0.435880 | 0.435583 | 0.438381 | 0.438753 | [0.436435, 0.441710] |
| Cs in CsI | 0.671274 | 0.671048 | 0.671236 | 0.671034 | 0.671212 | [0.671209, 0.671465] |

Changes exceed the total charge defects. In HgCl₂ the ORCA molecular
electron count is within 1e−6 e on all four grids while Hg moves by
0.00333 e. With the four sets of orbitals on the same grid the Hg
charge changes by less than 4e−11 e. The negative ratios in the separate
one-electron probes offer a possible mechanism for sensitivity to the
grid. They do not prove how ORCA treats each denominator. The AuH
interval also shows that the physically positive continuation is itself
uncertain at the scale of a few thousandths of an electron.

The [PBE and PBE0 controls](M3_MBIS_ECP.md#dft-grid-effect-in-hgcl₂)
repeat the HgCl₂ grid scan with both Hirshfeld and MBIS on each
density. The large shift at 7.5 persists for Hirshfeld. The Hg MBIS
charge varies by less than 4e−7 e in the same calculations.

## Reproduction

Use fresh directories on scratch for the generation steps. All reference
inputs are generated from code. Only the small ratio and molecular tables
are stored in the repository.

```bash
python -m benchmarks.hirshfeld_profiles "$SCRATCH/heavy" "$SCRATCH/combined.json" \
    --extend electrolites/data/hirshfeld_orca7.json --orca "$ORCA_PATH/orca" --workers 4
python -m benchmarks.hirshfeld_heavy_probes --folder "$SCRATCH/heldout" \
    --orca "$ORCA_PATH/orca" --workers 4 --data "$SCRATCH/probes.json"
python -m benchmarks.hirshfeld_heavy --collect "$SCRATCH/molecular" \
    --orca "$ORCA_PATH/orca" --workers 2 --data "$SCRATCH/molecular.json"
python -m benchmarks.hirshfeld_heavy --fixed "$SCRATCH/molecular" --grid --level 5
python -m benchmarks.hirshfeld_heavy --fixed "$SCRATCH/molecular" --grid --level 5 --gpu
```

For an independent SCF replay without ORCA and the automated tests use

```bash
python -m benchmarks.hirshfeld_heavy --level 5
python -m benchmarks.hirshfeld_heavy_probes
python -m pytest -q tests/test_stockholder.py tests/test_hirshfeld_heavy*.py
```
