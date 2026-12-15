# LED mechanisms, virtual localization and HFLD pair domains

This update covers parts of A10, F04 and J04 of the
[development plan](Electrolites_Next_Development_Plan.md).
[Ordinary LED](M2_LED.md) and [HFLD](M3_HFLD.md) use the same
virtual-space analysis but solve different amplitude equations.
All differences below are Electrolites minus ORCA 7.0.0. One nEh
is 1e-9 Eh. The component tolerance is 10 nEh throughout.

## Accessing the decomposition

```python
from electrolites.hfld import HFLD

# mf is a converged water dimer RHF. The atom groups are zero-based.
d = HFLD(mf, [[0, 1, 2], [3, 4, 5]], strong_model='pair_domain',
         led_localizer='boys_scdm', auxbasis='def2-svp-ri')
d.kernel()
x = d.excitations
print(x.local_dipole, x.cross, x.charge_transfer, x.singles)
for (i, j), p in x.interfragment.items():
    print(i, j, p.fragments, p.local_dipole, p.cross, p.to_a, p.to_b, p.other)
print(x.dispersion.sum(), d.weak.sum(), d.e_corr)
```

For ordinary DLPNO-CCSD(T) pass `led=True`, `fragments=...` and
`led_localizer=...` to `DLPNO_CCSD_T` and use `x = d.led.strong`.
The default particle localizer is still `boys`. HFLD still defaults to
`strong_model='projected'`. Occupied localization uses the separate
`localizer` option.

Each unordered, interfragment occupied LMO pair has a record with
fragment labels A < B. If i belongs to A and j to B, local dipole
excitations leave each particle on its own hole's fragment. Crossed
excitations place each particle on the other hole's fragment. Their sum
is the strong dispersion. The two transfer fields give the energy with
both particles on the named destination, and `other` contains excitations
to additional fragments. All five sum to the occupied pair energy.
The global charge-transfer matrix is donor-major and also includes
contributions from pairs whose two holes are on one fragment.
The overall partition includes the occupied–virtual Fock singles separately.
The weak dispersion remains a separate matrix.

In a same-spin block the amplitude is already antisymmetric. Multiplying
it by half an antisymmetrized integral preserves the sum but shares the
result equally between the local and crossed channels. The code now
uses the ordered Coulomb integral with the antisymmetric amplitude,
keeping the particle order until after classification. On He···H the
two equal and opposite errors of about 5.83 µEh fall below 0.4 nEh each.
Both the pair sum and the complete strong CC ledger are checked.

## Three choices of virtual localization

The [ORCA LED manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/led.html)
describes the particle localization choices and excitation classes.
Our implementations optimize real orthogonal rotations.

* `boys` starts in the solver's pair orbitals and maximizes the sum of
  squared centroids.
* `boys_scdm` uses pivoted QR on the transpose of the pair coefficients
  in a symmetrically orthogonalized AO basis. The selected columns give
  a deterministic starting rotation for the same Foster–Boys objective.
  Different stationary solutions can change the partition. No reference
  energy is used to select a rotation.
* `pipek_mezey` maximizes the sum of squared **atomic** Mulliken
  populations. It tries forward and reversed Jacobi orders, retaining
  the larger objective. In a six-dimensional truncated water pair, the
  second solution gains 0.00172 in objective and reduces the LD error
  from −348.44 to −0.28 nEh. Fragment labels are assigned after rotation.

In the occupied space, ordinary Boys now checks whether a 45-degree
pair rotation can reduce the spread. This catches symmetry saddles
with a vanishing gradient. The GPU reuses the dipoles from the final
cost evaluation for this check. The default LED occupied localizer
`boys_checked` continues to perform a full Jacobi check. Neither check
proves a global maximum.

## Ordinary DLPNO-CCSD with very small cutoffs

The [stored inputs and outputs](../benchmarks/data/led_orca7.json)
retain the original three cases and seven additional runs. Each pair
of Electrolites localizations reuses one converged CC wavefunction.
The table compares strong dispersion, the two intra-fragment terms
and both directed transfers. The last column is the largest absolute
error among those four intra-fragment and transfer terms.

| System and ORCA control | ΔCCSD (nEh) | ΔLD Boys (nEh) | ΔLD SCDM start (nEh) | Max intra or CT, SCDM (nEh) |
|---|---:|---:|---:|---:|
| He₂ original | 0.25 | −2.56 | −2.56 | 51.34 |
| He₂ tight LED | 0.25 | 0.44 | 0.44 | 2.34 |
| (H₂)₂ original | 0.04 | 1.48 | 1.48 | 20.06 |
| (H₂)₂ tight LED | 0.04 | −0.52 | −0.52 | 1.06 |
| (H₂O)₂ original | 78.46 | −34.64 | −3.45 | 64.82 |
| (H₂O)₂ tight LED | 78.46 | −31.64 | −0.45 | 46.82 |
| (H₂O)₂ tight LED, no PNO cutoff | 0.46 | −31.64 | −0.45 | 17.78 |

Tight LED changes only ORCA's `LocTolLed` to 1e-12. Setting both
`TCutCMO` and `TCutCPAO` to zero in that control leaves the water
results unchanged at printed precision. Changing `TCutPNO` from 1e-14
to zero instead raises ORCA's printed mean pair rank from 37 to 38.
Electrolites retains all 38 virtuals throughout. This accounts for
the CCSD energy difference at these cutoffs. A change of localization
alone cannot change that energy. Tightening `LocTolLed` to 1e-14 or
using fixed, tighter occupied localization at zero cutoff leaves the
printed partition unchanged. Intra-fragment energy on fragment 2 and
transfer from 2 to 1 still differ by about +17.8 and −17.2 nEh.

For ordinary TightPNO CCSD, host and GPU calculations with the same
occupied orbitals also checked the partition and fp-LED reconstruction.
The largest host/GPU difference was 1.71e-11 Eh for (H₂)₂ with
Pipek–Mezey and 4.65e-11 Eh for water with the SCDM start. These are
implementation checks. The original [TightPNO comparisons](M2_LED.md)
still have larger cross-code discrepancies.

## HFLD strong pairs

The opt-in [pair-domain model](M3_HFLD_PAIR_DOMAINS.md) now uses
signed gross atomic Mulliken populations in RI screening. For RHF,
the factor of two relating ordered and unordered PNO occupations
also applies to the diagonal singles cutoff, in addition to its own
scale factor. The direct linear response from a retained neighbor k
is evaluated as `2 S(ii,ik) K(ik) S(ik,kk) t(k)` in the singles
equation for i. On the default water dimer the eight diagonal spaces
retain 162 orbitals in total and the mean auxiliary count is 145.
The strong energy error moves from about −48 to −1.28 nEh and the
dispersion error from −26.9 to −2.07 nEh.

High-spin ROHF and UHF-derived QRO use the spin-orbital version with
iterative LMP2. The MP2 guess includes intra-subsystem coupling.
After classification only strong inter-subsystem doubles and their
exchange matrices enter CC. A fixed ledger carries the weak MP2
energies once. The singles spaces and occupied–virtual integrals for
dressing remain available. The direct response uses the retained pair
spaces. Ring terms require common strong neighbors. An empty external
domain removes the bare virtual–virtual factor and three-virtual terms.
Partially occupied external domains still use the whole pair space.
The implementation is an experimental model inferred from numerical
controls. The internal equations of another code need not coincide.

### Original 20 RHF controls

| Model and reference | Strong energy passes | Strong energy, pair count and LD pass |
|---|---:|---:|
| PR #20, original | 18/20 | 14/20 |
| Updated, default Boys, original | 19/20 | 15/20 |
| Updated, SCDM start, original | 19/20 | 16/20 |
| Updated, SCDM start, tight ORCA LED control | 19/20 | 19/20 |

The last row uses energies from a separate ORCA run for each input
and preserves the original pair-count checks. The other rows use the
original energies. The small-cutoff
water LD error changes from −30.22 to −3.78 nEh with the SCDM start.
Grouped He₃, He₃ with two weak pairs and He₄ have LD errors of −12.86,
−11.21 and −18.71 nEh. The tight-LED control reduces their magnitudes
below 9 nEh. Default Ne···He retains zero strong pairs here versus one
in the original reference. Repeated ORCA runs also differed in that
count. No system-dependent choice of occupied start is made. Across
both starts and all 20 cases the largest host/GPU difference in strong
energy or LD was below 8e-11 Eh.

### Additional two-fragment HFLD controls

The [12 inputs](../benchmarks/data/hfld_led_orca7.json) use tight
localization. The Boys cases below use the SCDM start. PM denotes
Pipek–Mezey with matching ORCA `LED 1`. Strong denotes **interfragment
doubles**. On an open shell the singles also enter `s.e['lccsd']`.
The determinant in the correlation calculation is QRO while the
additive HF energy is UHF. Both are compared separately.

| Case | ΔStrong (nEh) | ΔSingles (nEh) | ΔLD (nEh) | All 11 terms pass |
|---|---:|---:|---:|:---:|
| Water | −1.12 | 0 | −1.07 | yes |
| Water, small cutoffs | −0.85 | 0 | −0.78 | yes |
| Water, no DO or MKN screening | −1.12 | 0 | −1.51 | yes |
| Water, PM | −1.12 | 0 | −0.28 | yes |
| Water, small cutoffs, PM | −0.85 | 0 | −0.23 | yes |
| He₂, small cutoffs, PM | 0.00 | 0 | 0.31 | yes |
| (H₂)₂, small cutoffs, PM | 0.00 | 0 | 0.45 | yes |
| He···H | 0.01 | 0.00 | −0.01 | yes |
| He···H, shorter distance | 2.02 | −0.52 | 0.04 | yes |
| H₂···H | 87.32 | −32.38 | 4.31 | no |
| He₂···H | 0.56 | −0.14 | −0.95 | yes |
| He···OH | 21.00 | 1256.08 | 8.63 | no |

The eleven terms are the two reference energies, strong doubles,
singles, local dipole, crossed excitations, two directed transfers,
weak dispersion, total LD and final energy. LD passes in all 12.
H₂···H also misses a directed transfer by 74.84 nEh. The He···OH
singles error is the largest discrepancy. These failures are retained
in the benchmark. CPU and GPU differ by less than 5e-11 Eh on these
terms. Tests also cover a three-fragment ROHF/QRO triangle, mixed
strong and weak edges and the all-weak limit. The open-shell controls
use Boys particle localization. No external open-shell PM accuracy
claim is made.

## Reproduction

Run at the repository root with the package on the Python path.
The reporting commands include the failures above. Add `--gpu` to any
of the first four commands to use the GPU drivers.

```bash
python benchmarks/led_localization.py
python benchmarks/hfld_pair_domains.py
python benchmarks/hfld_pair_domains.py --led-localizer boys_scdm
python benchmarks/hfld_led.py --scdm
python benchmarks/hfld_led.py --scdm --check heh hehshort heh2 water_fixed water_limit_fixed water_dm water_pm he2_limit_pm hydrogen_limit_pm water_limit_pm
python benchmarks/dlpno_led.py water --method ccsd --host --led-localizer boys_scdm
python -m pytest -q tests/test_dlpno_led.py tests/test_hfld_led.py tests/test_hfld_pair_domains.py
python -m pytest -q tests/test_dlpno_led_gpu.py tests/test_hfld_gpu.py
```
