# Distant-pair controls for DLPNO, HFLD and LED

The [equations and literature](DLPNO_DISTANT_PAIRS.md) specify an unordered
spatial pair sum, high-spin occupation weights and the collinear bound for
`T_CUT_PRE`. The tests below separate those choices from the accuracy of
a dipole approximation. ORCA 7.0.0 supplies independent external outputs.
Its high-spin result has a reproducible spectator dependence.

## A real pair missed by the dot-product screen

Place one H₂ on the x axis with a 0.72 Å bond. Place the other, with a
0.80 Å bond along y, at $(R/\sqrt2,R/\sqrt2,0)$. The almost perpendicular
transition dipoles have finite projections on the line of centers.
The RHF/LMP2 controls use NormalPNO, `T_CUT_DO_IJ=1e-5` and
`T_CUT_PRE=1e-6` Eh. Values below are magnitudes in µEh, except DOI.

| Basis | R (Å) | DOI | Former bound | Collinear bound | Oriented dipole | Full MP2 |
|---|---:|---:|---:|---:|---:|---:|
| STO-3G | 6 | 4.37e-6 | <1e-12 | 2.4210 | 1.3618 | 1.3768 |
| STO-3G | 7 | 1.81e-7 | <1e-12 | 0.9601 | 0.5400 | 0.5427 |
| STO-3G | 8 | 3.90e-9 | <1e-12 | 0.4309 | 0.2424 | 0.2433 |
| 6-31G | 7 | 6.14e-7 | <1e-12 | 2.1696 | 1.2204 | >1 |

The host, padded CUDA and spatial hash now retain the 6 Å STO-3G pair
before crude MP2. At 7 and 8 Å it contributes the oriented dipole energy.
Both DLPNO-MP2 and DLPNO-CCSD in ORCA report zero at the **first** dipole
screen for the 6 Å case and −0.540037 and −0.242364 µEh at 7 and 8 Å.
The later CCSD report can include eliminated MP2 pairs. At 6 Å it prints
−1.370942 µEh with the same label. The archive parser uses the first
report, before the second, independent pair reduction.

## Spin and integral controls

`benchmarks/dlpno_distant_audit.py` uses explicit four-center integrals
without density fitting. Each spin gets its own occupied and virtual
semicanonical blocks. The ROHF beta block includes the singly occupied
orbitals as virtuals. The occupied eigenvectors in these systems are
fragment-local. The script rejects a gross population farther than 0.001
from either 0 or 1. It sums $i$ on the left, $j$ on the right, over both
spin labels and all virtuals, with the exchange term for like spins.
The two occupied orientations cancel the factor 1/2. These are frozen-core
interfragment doubles, excluding singles, intrafragment response and BSSE.

H₂O···NH₃, H₂O···CH₃ and NH₂···CH₃ use def2-SVP. The value of $R$ is the
second molecule's translation along z. The local calculations use Boys
orbitals, def2-SVP/C and NormalPNO. For each complex all 16 cross-fragment
spatial pairs enter the dipole tail. In the table all values are in
$10^{-7}$ Eh. The former column evaluates the old count on the same
pair list. The ORCA column gives the printed first screen of DLPNO-CCSD.

| Reference | R (Å) | Four-center MP2 | Former | Current | ORCA |
|---|---:|---:|---:|---:|---:|
| RHF | 10 | −5.0199 | −9.6113 | −4.8057 | −4.5671 |
| RHF | 14 | −0.6728 | −1.2721 | −0.6361 | −0.6129 |
| ROHF doublet | 10 | −5.5939 | −12.9729 | −4.9029 | −12.8312 |
| ROHF doublet | 14 | −0.7474 | −1.7257 | −0.6537 | −1.7127 |
| ROHF triplet | 10 | −6.8582 | −17.2390 | −5.7949 | −12.9574 |
| ROHF triplet | 14 | −0.9093 | −2.2686 | −0.7636 | −1.7116 |

The local high-spin model has a common spatial virtual space and an
average Fock matrix. The explicit-spin, same-space RI controls in
`tests/test_dlpno_distant_pairs.py` separately check the DD, DS and
parallel SS factors at 10 and 20 Å. The independent semicanonical
comparison above includes the effects of using different spaces. A
multiplicity alone gives no spatial pair weight. For example the 10 Å
doublet combines −3.3193 DD and −1.5836 DS in the table's units.

For UHF input this implementation uses QRO. At 10 Å the doublet gives
−4.8913 from QRO, −5.4776 from the unrestricted four-center doubles,
and −5.2569 from summing ORCA's three UHF DLPNO-MP2 spin channels.
These three calculations differ in orbital model or pair approximations.
None of these controls defines a general unrestricted DLPNO method.

## ORCA 7.0.0 spectator control

Consider just the closed H₂O···NH₃ pair above. Add either H· or He at
$(0,0,z)$ Å. H· changes the total spin with negligible physical coupling
to the pair. Use `VeryTightSCF NormalPNO` with DLPNO-CCSD, def2-SVP and
def2-SVP/C. Compare each case with itself after setting
`%mdci TCutDOij 0 end`. This disables dipole-based prescreening and
leaves the later crude MP2 cut in place. It also avoids changing the
strong-pair threshold. The keyword `TCutPre` itself was rejected by
the ORCA 7.0.0 MDCI input parser.

Write $D_X=E_{\rm total}^{\rm default}(X)-E_{\rm total}^{\rm disabled}(X)$
and $\delta_X=D_X-D_{\rm bare}$. Both use final single-point energies.
The first dipole screen and energy differences below are in µEh.

| R (Å) | Spectator | Reference | Skipped | Dipole | $D_X$ | $\delta_X$ |
|---|---|---|---:|---:|---:|---:|
| 10 | none | RHF | 16/36 | −0.456709 | +0.004581 | 0 |
| 10 | H·, +45 | ROHF | 32/73 | −1.826837 | −1.365547 | −1.370128 |
| 10 | He, +45 | RHF | 24/45 | −0.456750 | +0.004584 | +0.000003 |
| 14 | none | RHF | 16/36 | −0.061290 | +0.000653 | 0 |
| 14 | H·, +45 | ROHF | 32/73 | −0.245158 | −0.183216 | −0.183869 |
| 14 | He, +45 | RHF | 24/45 | −0.061369 | +0.000656 | +0.000003 |

* On each on/off comparison, the SCF energies agree within $10^{-10}$ Eh
  and the printed strong-pair energies agree to nine decimal places. The
  changed total tracks the weak channel. Holding geometry, charge, spin
  and SCF fixed within each difference removes static electrostatic and
  exchange contributions. The double difference also removes the common
  error of replacing the dipole estimate by crude MP2.
* Moving H· to $z=+80$ or $-45$ Å leaves the printed dipole unchanged
  at both separations. The UHF input at +45 Å gives the same dipole
  and changes the double differences by about $10^{-12}$ Eh. The He
  double differences are roughly $3\times10^{-12}$ Eh. Electrolites
  separately labels the water–ammonia and spectator terms. Its original
  water–ammonia term changes by less than $3\times10^{-17}$ Eh in the
  RHF and ROHF spectator sweep.
* The ORCA H· to bare ratios are 4.000002 and 3.999967. Each double
  difference equals three times the signed bare dipole to within
  $3\times10^{-12}$ Eh. This links the effect to the final energy and
  rules out an isolated printing convention. The counts are consistent
  with both orientations of the DD pairs in the open-shell screen.
  Counts alone explain a factor of two at most. The extra weight and
  the implementation responsible for it cannot be established from
  external outputs. This evidence concerns the tested high-spin
  DLPNO-CCSD path and version. It gives no reason to rescale other methods.

## HFLD and LED controls

The six original def2-SVP archive geometries in `hfld_orca7.json` and
`led_orca7.json` were rerun on an A100. Each calculation already passes
the DOI criterion for **every** off-diagonal spatial pair. The old
and current prescreens both have empty distant lists. The distant
correction is exactly zero in all 18 cases. The following residuals
therefore cannot be attributed to this fix. Values are Electrolites
minus archived ORCA dispersion in µEh. The LED column sums strong and
weak interfragment dispersion from the CCSD step.

| Archive case | HFLD projected | HFLD pair domain | LED |
|---|---:|---:|---:|
| he2 | −23.404 | −0.002 | −0.012 |
| hydrogen | −22.511 | −0.0005 | +0.529 |
| nehe | −0.826 | −0.171 | −0.426 |
| trimer | −158.990 | +0.0001 | +6.141 |
| water | −170.465 | −0.002 | +36.879 |
| oh | −151.658 | −69.967 | +42.711 |

The HFLD model choice changes the treatment of strong pairs and
their external domains. The LED `strong.local_dipole` label classifies
particle excitations within explicit pairs. It is distinct from the
weak-channel spatial dipole sum. The [HFLD](M3_HFLD.md) and
[LED](M2_LED.md) controls cover these mechanisms.

### Separated fragments

For the separated systems HFLD uses `T_CUT_PRE=1e-7` by default.
NormalPNO CCSD+LED uses `1e-6`. Values below give the dispersion
assigned to the two-fragment contact in µEh. ORCA HFLD is the difference
between final and SCF energies. ORCA LED uses interfragment weak energy
because the printed strong dispersion is zero. Each ORCA entry gives
default / `TCutDOij 0`.

| System | R (Å) | HFLD projected | HFLD pair domain | ORCA HFLD | LED | ORCA LED |
|---|---:|---:|---:|---:|---:|---:|
| RHF | 10 | −0.461290 | −0.461290 | −0.461290 / −0.461290 | −0.456709 | 0 / −0.461290 |
| RHF | 14 | −0.061290 | −0.061290 | 0 / −0.061943 | −0.061290 | 0 / −0.061943 |
| Doublet | 10 | −0.454331 | −0.454331 | 0 / 0 | −0.477793 | 0 / 0 |
| Doublet | 14 | −0.063629 | −0.063629 | 0 / 0 | −0.063629 | 0 / 0 |
| Triplet | 10 | −0.530459 | −0.530606 | 0 / 0 | −0.578672 | −0.215853 / −0.215853 |
| Triplet | 14 | −0.075996 | −0.075996 | 0 / 0 | −0.075996 | −0.028191 / −0.028191 |

* In both HFLD models at 10 Å, the former screen marked 16, 14 and
  6 distant pairs respectively. The corrected screen sends all 16 cross
  pairs to crude MP2. At 14 Å all 16 pairs are distant under both
  screens. Both LED separations have 16 distant pairs under both
  screens. Thus the counting and spin fixes alone change the LED
  distant energies on these geometries. The HFLD prescreen also
  changes the 10 Å branch.
* These ledger runs let the GPU drivers localize their occupied orbitals.
  The spin table above instead fixes the host solver's localized orbitals
  on both backends. The resulting numbers differ slightly. Only the
  matched-orbital runs are used to measure CPU/GPU numerical agreement.
* The fragment ledgers and the solver totals agree within
  $1.5\times10^{-12}$ Eh across the 18 calculations. Each fragment has
  four active occupied spatial orbitals. Including frozen core, the two
  fragment alpha/beta counts are (5,5)+(5,5), (5,5)+(5,4) and
  (5,4)+(5,4) respectively. Singly occupied orbitals have the expected
  fragment labels. When the entire contact is distant, the correlation
  dispersion equals the upper-triangular dipole entry to $10^{-14}$ Eh.
  See `benchmarks/dlpno_distant_ledger.py` for the individual checks.
* In the ORCA 7.0.0 RHF 14 Å HFLD calculation, the first screen reports
  −0.061290 µEh, yet the printed interfragment dispersion vanishes and
  the final energy differs from SCF by less than $10^{-12}$ Eh. With
  `TCutDOij 0` the final correction is −0.061943 µEh. The 10 Å HFLD
  control goes to crude MP2 already and gives −0.461290 µEh with
  either setting. These controls isolate a dependence on the dipole
  prescreen in this asymptotic regime.
* In the 10 Å closed-shell CCSD+LED output the printed weak correlation
  energy is −21.632 µEh but its LED intra sum is −21.175787 µEh and
  inter sum is zero. At both distances the difference between total
  weak energy and the sum of intra and inter weak energies equals the
  dipole estimate within the printed $5\times10^{-10}$ Eh rounding
  error. With prescreening disabled the weak sum closes at that precision.
  ORCA 7.0.0 manual sections 5.38 and 5.39 describe weak dispersion
  and the HFLD extraction from LED. The observed missing amount in the
  decomposition does not imply that it is absent from the CCSD total.
  The open-shell deficits persist when dipole screening is disabled,
  showing that other effects remain. There is no source-level diagnosis
  here.

## Derivatives and numerical controls

The 6-31G triplet NH₂···CH₃ at $R=8$ Å has 13 distant spatial pairs.
The largest screened bound is $9.9142\times10^{-7}$ Eh. At 7.98 Å
it rises to $1.0075\times10^{-6}$ Eh and the count drops to 12.
A central difference straddling this switch differed from the analytic
gradient by $9.61\times10^{-8}$ Eh/bohr. Stencils at 0.008/0.004 Å
and 0.004/0.002 Å keep the same pairs and give extrapolated errors
of $6.70\times10^{-12}$ and $4.56\times10^{-11}$ Eh/bohr. The test
aligns the displaced localized orbitals by maximum absolute cross-geometry
overlap before comparing the masks. With `T_CUT_PRE=1e-5` the original
0.04/0.02 Å stencil remains on one branch and gives
$1.36\times10^{-12}$ Eh/bohr. The derivatives assume fixed selection.

The ROHF, QRO and RHF GPU checks fix the same occupied orbitals as on
the host. The GPU uses padded batched virtual spaces. The optional
hierarchical sum itself runs on the host. The total LMP2 differences
in the 14 cases above were below $1.5\times10^{-11}$ Eh. On the 9 Å
cc-pVDZ water dimer the GPU dipole correction is −5.31e-7 Eh and the
difference from canonical DF-MP2 is +8.05e-8 Eh at one, two and four
CPU threads.

One initial GPU run of the full-space hydrogen dimer LED test differed
from its independently localized canonical dispersion by
$1.09\times10^{-8}$ Eh against a $10^{-8}$ Eh tolerance. This calculation
explicitly disables pair screening. The unmodified test passed in both
a focused rerun and the full LED suite. Separate one-, two- and
three-thread repeats with Jacobi thresholds from $10^{-11}$ to
$10^{-15}$ did not reproduce that failure. Its cause remains unresolved.

## Reproduction

Run these from the source root, using scratch for the ORCA work directory.
The ORCA executable must be supplied separately. The 40-job reconstruction
refuses to overwrite existing case directories. Omit `--orca` to reparse
the matching inputs and outputs. Reported differences can vary in the last
digits with eigensolver, localization and convergence settings.

```sh
python -m benchmarks.dlpno_distant_audit --gpu
python -m benchmarks.dlpno_distant_ledger
python -m benchmarks.dlpno_distant_ledger --distant
python -m benchmarks.dlpno_distant_orca "$SCRATCH/dipole-check" \
    --orca "$ORCA_PATH/orca" --workers 3 > "$SCRATCH/dipole-check.json"
python -m benchmarks.dlpno_distant_orca "$SCRATCH/dipole-led" --ledger \
    --orca "$ORCA_PATH/orca" --workers 3 > "$SCRATCH/dipole-led.json"
python -m pytest -q tests/test_dlpno_dipole_bound.py tests/test_dlpno_distant_pairs.py \
    tests/test_dlpno_distant_orca.py tests/test_dlpno_dipole_prescreen.py
```

The [ORCA numeric archive](../benchmarks/data/dlpno_distant_orca7.json)
records separate SCF, strong, weak, dipole and total energies where
available. The [24 HFLD and LED calculations](../benchmarks/data/dlpno_distant_ledger_orca7.json)
also record interfragment terms and weak residuals where printed.
The archived discrepancy is an external observation. The
internal regression target is invariance of the original pair under
a remote spectator.
