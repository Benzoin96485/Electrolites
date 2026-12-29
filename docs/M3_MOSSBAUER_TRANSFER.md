# Transferring a ⁵⁷Fe calibration to new calculations

## Eight compounds held out together

How well do the computed isomer shifts agree with experiment when the
target compounds have played no part in the fit? The [split and fit
script](../benchmarks/mossbauer_transfer.py) uses the experimental
column of the [supporting information](https://doi.org/10.1021/ic801535v.s001)
on the same scale as the [aqueous calibrations](M3_MOSSBAUER_WATER.md).
It intersects the eight nonrelativistic series for four functionals and
two Fe bases with TZVP ligands at TPSS geometries. All eight contain the
same 17 usable compounds in this intersection.

* The **nine training sites** are `fe2poroac`, `fe3az`, `fe3mac`,
  `fe3oeppy`, `fe3poro2`, `fe4mac`, `fe4poro`, `feno6` and `feno7`.
  Each fit has its own slope and intercept, equal weights, the original
  center and the rounded SI contact densities. The original full-sample
  coefficients and covariance never enter these predictions.
* The **eight test sites** are `fe2cl4`, `fe2cn6`, `fe2f6`, `fe3cl4`,
  `fe3f6`, `fe3h2o`, `fe6o4` and `feco5`. These were the compounds with
  archived [independent aqueous calculations](../benchmarks/data/mossbauer_water.json).
  For `fe2cl4` we use the [stabilized solutions](../benchmarks/data/mossbauer_chloride.json)
  throughout. The SI values remain as printed.

Each of the first four numerical columns is the **mean absolute error
in mm/s against the same eight measured shifts**. Only the source of
the eight test densities varies. The last two columns give the CPU root
mean square error and the count outside the training density range.

| Functional | Fe basis | SI | ORCA 7 | CPU | A100 | CPU RMSE | Outside |
|---|---|---:|---:|---:|---:|---:|---:|
| B3LYP5 | CP(PPP) | 0.092132 | 0.091748 | 0.091620 | 0.091620 | 0.103022 | 4 |
| B3LYP5 | TZVP | 0.099593 | 0.106389 | 0.106474 | 0.106475 | 0.128471 | 3 |
| BP86 | CP(PPP) | 0.132096 | 0.196399 | 0.196237 | 0.196238 | 0.218536 | 4 |
| BP86 | TZVP | 0.103145 | 0.119208 | 0.119278 | 0.119278 | 0.152473 | 4 |
| TPSS | CP(PPP) | 0.121187 | 0.213269 | 0.213108 | 0.213108 | 0.239950 | 4 |
| TPSS | TZVP | 0.102851 | 0.104950 | 0.105096 | 0.105096 | 0.141390 | 4 |
| TPSSh | CP(PPP) | 0.101004 | 0.095353 | 0.095221 | 0.095222 | 0.113070 | 4 |
| TPSSh | TZVP | 0.083489 | 0.086301 | 0.086457 | 0.086456 | 0.128211 | 3 |

Across the 64 predictions, the largest CPU–A100 difference is below
0.00000661 mm/s and the largest CPU–ORCA difference is below 0.001050
mm/s. Agreement between implementations says little about the much
larger predictive error. Every CPU fit extrapolates for `fe2f6`, `fe6o4`
and `feco5`. Only B3LYP5/TZVP and TPSSh/TZVP interpolate for `fe2cl4`.
The small, nonrandom test set includes compounds at the extremes of the
shift range. It cannot establish a universal ranking of functionals.

**The means can hide large changes.** For TPSS/TZVP, replacing the
[flagged S36 densities](M3_MOSSBAUER_WATER.md#duplicate-entries-at-two-geometries)
by the independent CPU results changes the `fe2f6` prediction by −0.37149
mm/s and the `fe6o4` prediction by −0.36285 mm/s. The signed errors
(predicted minus measured) go from +0.25633 to −0.11516 and from +0.10608
to −0.25677 mm/s. The two changes in absolute error largely cancel.
Removing the third flagged entry, `feno6`, from **every training set**
changes the TPSS/TZVP CPU mean absolute error by −0.000843 mm/s. The
maximum absolute change across the eight protocols is below 0.00378 mm/s.
These are sensitivity checks only. The tabulated densities are preserved.

## Which part of the Coulomb fit affects the Fe nucleus?

For BP86 and TPSS with Fe CP(PPP) we measured the effect of changing
only the Coulomb fit on the same eight systems. The [ORCA 7.0.0
inputs and extraction](../benchmarks/mossbauer_auxiliary.py) use
CPCMC(water), the same geometries, spins, Fe orbital basis, TZVP
ligands, DefGrid3 and VeryTightSCF. Every RI-J job starts with a copy
of that system's converged direct orbitals, including the stabilized
Fe(II) chloride solution. Each of the 16 references has eight new
calculations in the [archive](../benchmarks/data/mossbauer_auxiliary.json).

The [ORCA auxiliary basis description](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/basisset.html)
identifies SARC/J through Kr as decontracted def2/J. The Fe auxiliary
basis in the def2/J output has 19s5p5d3f3g primitives contracted to
8s5p5d2f3g. The contracted s function combines twelve primitives. A
contracted f shell combines two. The table gives the mean and maximum
of $|\rho_{\rm RI}-\rho_{\rm direct}|$ over the 16 solutions in bohr⁻³.
The function count is for [FeCl₄]²⁻, as an example.

| Coulomb fit | Functions | Mean | Maximum |
|---|---:|---:|---:|
| def2/J | 293 | 0.235108 | 0.483186 |
| def2/J with the Fe basis written out | 293 | 0.235108 | 0.483186 |
| Decontract ligand auxiliaries only | 397 | 0.242968 | 0.482421 |
| Decontract Fe f only | 300 | 0.235361 | 0.483186 |
| Decontract Fe s only | 304 | 0.001181 | 0.002106 |
| SARC/J on Fe only | 311 | 0.001238 | 0.002132 |
| SARC/J on all atoms | 415 | 0.001142 | 0.001967 |
| AutoAux | 1,282 | 0.000090 | 0.000235 |

For the explicit Fe control we read PySCF's `def2-universal-jfit`,
write its exponents and coefficients in `NewAuxJGTO` and keep the
contractions. It reproduces **all 16** built-in def2/J densities to
every printed decimal. Releasing only the Fe s contraction in this input
adds 11 functions and reduces the maximum discrepancy by a factor of
229. Releasing the f contraction adds seven functions and leaves the
maximum almost unchanged. Releasing all ligand contractions has little
effect on the maximum either. The large error in this test is specific
to the Fe s contraction in the Coulomb fit.

### How can a small orbital change matter?

Every contact evaluated independently on the exported orbitals agrees
with ORCA within 4.90e−10 bohr⁻³. The smallest singular value between
the direct and fitted occupied spaces is above 0.99999989 over all
128 cases and both spins. There is no evidence for a change of
electronic state here.

We also evaluated the change directly in terms of AO amplitudes at
the Fe nucleus. For one spin, let $v$ contain the AO values,
$P=C_o C_o^T$ be the direct occupied density, $S$ the AO overlap,
and $\Delta P$ the change in that density after fitting. Set
$a=SPv$ and $b=v-a$. The contact change is exactly

$$
\Delta\rho = 2 a^T \Delta P b + a^T \Delta P a + b^T \Delta P b .
$$

We add both spins, using half the total density for each spin in
restricted calculations. The sum of the two diagonal terms never
exceeds 1.61e−6 bohr⁻³ in magnitude. The three terms together recover
each observed difference within 9.2e−10 bohr⁻³. The occupied–virtual
cross term accounts for nearly the whole large change. Small orbital
rotations can affect the density at the nucleus appreciably even when
the occupied spaces are very close.

### What this says about the article

Using the same stabilized chloride on both sides, the mean absolute
differences from the SI CP(PPP) densities in bohr⁻³ for BP86 and TPSS
are 0.143342 and 0.241009 with direct integrals, versus 0.139594 and
0.164137 with def2/J. Several individual differences change sign.
For TPSS on `fe6o4`, the discrepancy grows from −0.06487 to
−0.25052 bohr⁻³. For `fe2f6` it changes from −0.30332 to +0.17987.
The modern def2/J choice alone does not recover the old data. A
smaller mean difference cannot identify the historical auxiliary
basis, grid, solvent cavity or SCF solution. We keep the
[original article and SI audit](M3_MOSSBAUER_WATER.md#article-and-si-audit)
separate from these controls.

## Reconverging in Electrolites

The [opt-in helper](M3_MOSSBAUER.md#optional-coulomb-fitting-for-contact-densities)
implements the Fe-s-only change with `mb.contact_auxbasis(mol)`.
It keeps a distinct protocol for the Coulomb fit. Use `mb.fit` on
matching standards if an isomer shift is required.

For comparison with ORCA we took the direct orbitals only as an
initial guess, reconstructed the orbital basis, and recomputed the
direct density in the [modern aqueous PCM](M3_MOSSBAUER_WATER.md#transfer-to-current-solvent-models).
We started **both** RI-J calculations from that new direct density.
The settings were PySCF or GPU4PySCF, `mb.configure_grid`, convergence
criteria of 1e−11 Eh and 2e−7 on the orbital gradient, and 14 DIIS
vectors. These are separate self-consistent calculations with a
shared start. The [CPU](../benchmarks/data/mossbauer_auxiliary_cpu.json)
and [GPU](../benchmarks/data/mossbauer_auxiliary_gpu.json) archives
each contain 48 solutions.

The first two numerical columns below compare the contacts against
the backend's own direct answer, in bohr⁻³. The others compare the
same choice of fit across programs. All columns are maximum absolute
differences over the 16 site and functional combinations.

| Fit | CPU vs direct | A100 vs direct | CPU vs A100 | CPU vs ORCA | A100 vs ORCA |
|---|---:|---:|---:|---:|---:|
| Direct | 0 | 0 | 1.64e−6 | 0.002227 | 0.002227 |
| def2/J | 0.483060 | 0.483060 | 1.57e−6 | 0.002102 | 0.002102 |
| Fe s only | 0.002102 | 0.002102 | 7.80e−7 | 0.002198 | 0.002197 |

The smallest singular value of either spin's occupied-space overlap
with the corresponding direct solution exceeded 0.99999997 on each
backend. Both reproduce the effect of changing the Fe s contraction.
The remaining cross-program differences for the direct and two fitted
models are comparable. This comparison includes differences in cavity
and numerical quadrature.

One direct BP86 calculation on aqueous `fe3h2o` reached the initial
limit of 85 GPU iterations. We discarded that result. An independent
run with the same DIIS settings converged in 26 steps. As a diagnostic,
scaling DIIS error vectors by 10⁵ gave convergence in 15 steps. The
archived repeat uses **ordinary DIIS** with the same thresholds and
a limit of 180 iterations. It converged in 23 steps. All three
converged contact densities lie within 4e−8 bohr⁻³ of one another.
These runs do not establish why the first calculation stalled.

### Does the better numerical fit improve experimental predictions?

For this **separate** test we fit only the eight recomputed compounds,
leaving one out at a time. Each prediction uses the other seven
experimental shifts and the seven densities from exactly the same
functional, backend and fitting basis as the target. No published
calibration coefficients or SI densities enter this calculation.
The [tests](../tests/test_mossbauer_auxiliary.py) repeat all 96
seven-point regressions with explicit least-squares solves.

The table gives the CPU leave-one-out RMSE against experiment and
the largest absolute change of a single prediction relative to
direct integration. All quantities are in mm/s. The A100 values
of these two summary statistics agree within 0.000001 mm/s.

| Method | RMSE direct | RMSE def2/J | RMSE Fe s only | Max change def2/J | Max change Fe s only |
|---|---:|---:|---:|---:|---:|
| BP86 | 0.153195 | 0.131700 | 0.152984 | 0.097976 | 0.000692 |
| TPSS | 0.140351 | 0.118755 | 0.140145 | 0.100296 | 0.000699 |

Releasing the Fe s contraction brings predictions close to the
direct calculation. **Ordinary def2/J has the smallest experimental
RMSE in this small sample** for both functionals, despite its much
larger contact error relative to direct integration. The test
supports using the Fe s option to reproduce direct calculations.
It gives no evidence of a general improvement in experimental accuracy.

## Reproduction

The [held-out predictions](../benchmarks/mossbauer_transfer.py)
and [auxiliary basis controls](../benchmarks/mossbauer_auxiliary.py)
use only the stored numerical data by default. The first two commands
write the individual shifts, density ranges, extrapolation labels,
training membership and error summaries to scratch. The third reports
both electronic and experimental differences.

```bash
out=$(mktemp -d "$SCRATCH/fe57-check.XXXXXX")
python -m benchmarks.mossbauer_transfer --output "$out/holdout.json"
python -m benchmarks.mossbauer_transfer --omit-feno6 --output "$out/holdout-8.json"
python -m benchmarks.mossbauer_auxiliary
python -m pytest -q tests/test_mossbauer_{transfer,auxiliary}.py
```

To recompute, first generate the direct orbitals with
[the water and chloride drivers](M3_MOSSBAUER_WATER.md#reproduction).
Keep their `d` directory and `ORCA_PATH`. The RI-J driver reads
`controls` and `chloride-controls` and creates `auxiliary`, with
one new directory per fit. Select a job count appropriate for the
allocated CPUs and memory. Native CPU recomputation uses one process
per worker with independent PySCF settings. The GPU driver runs
sequentially on one device. The CPU and GPU commands can run without
the extra 128 ORCA calculations if the direct orbitals already exist.

```bash
python -m benchmarks.mossbauer_auxiliary --run-orca "$d" --jobs 4 --output "$out/ri.json"
python -m benchmarks.mossbauer_auxiliary --collect "$d" --output "$out/replay.json"
python -m benchmarks.mossbauer_auxiliary --native "$d" --jobs 4 --output "$out/cpu.json"
python -m benchmarks.mossbauer_auxiliary --native "$d" --gpu --output "$out/gpu.json"
```

For just the six ferrate calculations on either backend, add
`--site fe6o4` to its `--native` command. The [water driver](../benchmarks/mossbauer_water.py)
also accepts `--sites fe6o4 --controls` to generate just this compound's
starting orbitals. Only the Fe(II) chloride needs a separate stability
run. Use `--water "$d/check.json" --chloride "$d/chloride.json"` with
`mossbauer_transfer` to analyze freshly generated full archives.
