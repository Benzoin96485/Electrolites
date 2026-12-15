# HFLD strong pairs on closed-shell references

This page records the baseline merged in [PR #20](https://github.com/Benzoin96485/Electrolites/pull/20).
For the current equations, open-shell extension, updated results and
reproduction commands see [HFLD and LED controls](M3_HFLD_LED.md).
The numerical comparisons below refer to the baseline implementation
at commit `a087abf`.

The [projected HFLD solver](M3_HFLD.md) agrees with an independent
occupied-space projection of canonical DF-CCSD. It gives substantially
more negative dispersion than ORCA 7 on the original small dimers.
An alternative RHF model now screens the integrals and intermediates
using the graph of strong pairs. It is available on the CPU reference
solver and the public GPU driver.

**At 1e-8 Eh, the new model matches the strong correlation energy in
18 of 20 ORCA 7 comparisons.** Fourteen cases also match the pair count
and final dispersion. All 14 small-cutoff strong correlation energies
pass, including mixed strong and weak pairs. The remaining errors and
localization controls are below. This is an inference from numerical
experiments with the public ORCA interface. The comparisons do not
establish equivalence of all CC equations or domains.

## Usage

```python
from pyscf import gto, scf
from electrolites.hfld import HFLD

mol = gto.M(atom='He 0 0 0; He 0 0 2.1; He 0 1.8 1.3',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
d = HFLD(mf, [[0], [1], [2]], strong_model='pair_domain',
         auxbasis='def2-svp-ri', T_CUT_PAIRS=1e-4, T_CUT_PNO=1e-14,
         E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-9, MAXITER=100)
d.kernel()
graph = d.solver.pair_domains
if graph is not None:
    print(graph.edges.sum() // 2, graph.external.sum() // 2)
    print(d.solver.e['lccsd'])  # intermediate strong correlation
print(d.e['strong'], d.e['weak'], d.e_corr, d.e_tot)
```

The original `strong_model='projected'` remains the default. The
RHF pair-domain model uses `ORCA_COMPAT=True` and `MIN_PNOS=1` unless
overridden. This selects semicanonical PNOs with occupation-based cuts
on a uniform calculation. Specify `LMP2_MODE='iterative'` for the full
LMP2 guess, including couplings to intra-subsystem pairs before the CC
step. As with the other uniform semicanonical runs, use iterative LMP2
for mixed PNO levels. The all-weak case returns before building the CC
graph. The subsequent open-shell implementation uses iterative LMP2.

## Where the two calculations separate

The [fixture](../benchmarks/data/hfld_orca7.json) contains ORCA 7.0.0
inputs, startup and iteration energies, mean EXT1 basis sizes, pair
counts, singles norms and LED results. We used exact HF J/K, def2-SVP
and def2-SVP/C, explicit fragments and a frozen chemical core. The
controls for He₂, (H₂)₂ and water establish two points.

* Switching `UseFullLMP2Guess` changes the reported MP2 guess. The
  final strong correlation energies differ by at most 1.1e-10 Eh in
  the three small-cutoff comparisons.
* Ordinary `DLPNO-CCSD LED` with `HFFragInter {1 1} {2 2}` reproduces
  those interfragment strong energies and dispersion values. Only the
  dispersion enters the HFLD energy.

The host probe starts with zero singles and semicanonical doubles in
the retained PNO spaces. It computes a Jacobi step with the 0.2 Eh
shift printed by ORCA, then restores the seed for the actual solve.
The following strong correlation energies are in microhartree. The
first column gives the common Electrolites starting point. Each
comparison uses the same fragment labels and small-cutoff decks.

| System | Start | Projected step 1 | Pair-domain step 1 | ORCA step 1 |
|---|---:|---:|---:|---:|
| He₂ | −113.618 | −134.131 | −108.579 | −108.579 |
| (H₂)₂ | −105.284 | −125.932 | −99.495 | −99.495 |
| (H₂)₃, three subsystems | −513.650 | −626.662 | −426.962 | −426.962 |
| (H₂)₃, two subsystems | −406.429 | −497.801 | −378.363 | −378.363 |
| Water dimer | −2027.046 | −2407.919 | −2039.818 | −2039.818 |

The discrepancy is already present before virtual localization and
the LED excitation partition. For He₂ the hole–hole ladder dominates
the first change. A rule that simply removes the particle–particle
ladder everywhere fails on trimers.

## What the pair graph changes

1. Sum the two ordered RHF MP2 energies before comparing to
   `T_CUT_PAIRS`. Both orientations always get the same classification.
   In the He₂ and (H₂)₂ semicanonical controls the printed non-diagonal
   PNO occupations are twice the eigenvalues of the ordered density
   used here. For example the leading He₂ values are 0.000013509 and
   0.0000067545. PR #20 applied this normalization to non-diagonal
   CC PNOs. The updated model also applies it to diagonal singles
   spaces. Preliminary MP2 cuts keep their own conventions.
2. Retain a graph edge for each strong inter-subsystem pair. Save
   weak MP2 energies including their PNO losses once and clear weak
   and excluded doubles and their corresponding exchange matrices.
   Keep the diagonal spaces for singles. The strong PNO loss, dipole
   tail and eliminated crude pairs retain their usual LD accounting.
3. For a retained pair `ij`, build the mixed particle–hole terms only
   for local occupied indices `k` with both `ik` and `kj` retained.
   If there is no such index, zero the bare virtual–virtual DF block
   and the three-virtual integral for this pair. Keep the occupied
   integrals, the hole–hole ladder and remaining singles dressing.
   The linear singles correction to the occupied Fock matrix uses
   retained edges. The direct singles response uses the strong
   neighbors of the corresponding occupied orbital.
4. A nonempty external domain uses the existing pair virtual space.
   The model distinguishes empty and nonempty domains. It does not
   estimate the fraction of a large extended PAO domain to retain.
   The current implementation still builds the underlying integral
   blocks before screening. No general speedup is assumed.

The He₃ controls use a single geometry. Changing either subsystem
grouping or the weak threshold removes the last common neighbor.
ORCA reports the following average numbers of EXT1 basis functions.
The model counts unordered edges with an external domain.

| Input | Strong pairs | ORCA mean EXT1 | Edges with external domain |
|---|---:|---:|---:|
| Three subsystems, all strong | 3 | 15 | 3 |
| First two fragments grouped | 2 | 0 | 0 |
| Three subsystems, TCutPairs = 1e-4 | 2 | 0 | 0 |
| Three subsystems, TCutPairs = 1.4e-4 | 1 | 0 | 0 |

## Numerical limits

The table uses microhartree for LD. The final two columns use
**nanohartree** for signed errors, Electrolites minus ORCA. A 10 nEh
error corresponds to the 1e-8 Eh gate. The first six rows use default
ORCA HFLD thresholds. The other rows use smaller cutoffs.

| System | LD | ORCA LD | Strong CC error (nEh) | LD error (nEh) |
|---|---:|---:|---:|---:|
| He₂ | −78.851 | −78.849 | −0.53 | −2.09 |
| (H₂)₂ | −69.286 | −69.286 | −0.73 | −0.50 |
| (H₂)₃ | −327.205 | −327.205 | −1.74 | +0.19 |
| (H₂)₃, grouped | −276.603 | −276.601 | −2.91 | −2.40 |
| Water dimer | −1169.293 | −1169.266 | −47.93 | −26.90 |
| Ne···He | −29.968 | −29.797 | +7488.97 | −170.63 |
| He₂, small cuts | −78.851 | −78.849 | −0.004 | −2.26 |
| (H₂)₂, small cuts | −66.154 | −66.155 | −0.004 | +0.72 |
| Water dimer, small cuts | −994.375 | −994.345 | −0.74 | −30.22 |
| Ne···He, small cuts | −25.550 | −25.549 | −1.06 | −1.02 |

* **Water.** With small cutoffs all 16 strong pairs are retained.
  Both correlation energies agree within 0.75 nEh in total, yet the
  dispersion differs by 30.22 nEh. Tightening only `LocTolLed` leaves
  27.22 nEh. At default cuts the singles norms are 0.000985990 and
  0.000964596. Tightening only ORCA `STol` from 1e-6 to 1e-10 changes
  the strong energy by 0.96 nEh. The remaining singles-space and LED
  differences need separate checks.
* **Localization of virtual orbitals.** The other three LD failures
  are grouped He₃, He₃ with two weak pairs, and He₄. Repeating the
  ORCA decks with `LocTolLed 1e-12` brings their absolute LD differences
  below 9 nEh. This is a separate sensitivity test. The original
  comparison retains all six failures.
* **Ne···He.** ORCA reports randomized occupied localization. Five
  runs of the identical default input produced four solutions with
  one strong pair and one with none. LD ranged from −29.971 to
  −29.791 microhartree. The default Electrolites Boys start gives
  zero strong pairs. Starting Boys in eigenvectors of the projected
  dipole along the internuclear axis gives one, with LD −29.733
  microhartree. This exposes a discrete selection change. We keep
  the original reference for scoring. With all four pairs strong
  both Electrolites starts pass the energy checks.

The [ORCA HFLD manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/hfld.html)
describes the user-facing model, subsystem exclusions and LED options.
The [fixture](../benchmarks/data/hfld_orca7.json) records each control
separately. For `localization_control`, insert the indicated single
line immediately after `DoLEDHF True`. For `nehe_repeats`, rerun the
unchanged `nehe` input in fresh directories.

## Execution checks

Across the 20 inputs, the largest absolute host versus GPU errors in the
final run were 6.2e-13 Eh in the strong CC sum and 1.8e-12 Eh in LD.
An earlier run gave a maximum LD difference of 1.5e-11 Eh. The GPU path
uses batched CC contractions. Occupied and pair-virtual localization
and the final partition run on the host. The timings below include
HF/LED and subsystem subtraction for two additional public-driver
runs. Each used one A100 40 GB, four CPU threads for the complex and
one for isolated SCFs. The first total includes HF, the first complex
calculation and isolated SCFs. The second pass reuses only the HF
solution and clears the CuPy pool. Python startup is excluded. GPU
process memory sampled every 0.25 s is a lower bound. The host value
is the observed process high-water mark.

| System | AOs | Strong / active | First total s | Complex first / warm s | Isolated warm s | GPU / host MiB |
|---|---:|---:|---:|---:|---:|---:|
| Water dimer | 48 | 16 / 16 | 26.97 | 26.58 / 1.33 | 0.23 | 886 / 1221 |
| CuCl₂⁻···He | 72 | 4 / 17 | 15.62 | 14.55 / 2.97 | 0.59 | 2666 / 1305 |

The CuCl₂⁻ reference uses def2-universal-JKFIT for HF. Its interaction
energy was +0.001072738 Eh on both passes. This checks execution and
repeatability. The metal case has no ORCA accuracy comparison.

## Reproduction

Run from the repository root. The default benchmark emits one JSON
record per input with both sets of signed errors. The `passed` field
uses the original reference, the unordered pair count and both energy
gates. `--check` makes any failed comparison exit with a nonzero status.
The host-only first-step replay is excluded from the timing table.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python benchmarks/hfld_pair_domains.py
python benchmarks/hfld_pair_domains.py --gpu
python benchmarks/hfld_pair_domains.py --model projected he2_limit hydrogen_limit water_limit trimer_limit two_limit
python benchmarks/hfld_pair_domains.py --axial nehe nehe_limit
python benchmarks/hfld_pair_domains.py --check he2 hydrogen trimer two
python -m pytest -q tests/test_hfld_pair_domains.py tests/test_hfld.py tests/test_dlpno_fragment_rules.py tests/test_dlpno_led.py
python -m pytest -q tests/test_hfld_gpu.py tests/test_dlpno_led_gpu.py tests/test_dlpno_multilevel.py tests/test_dlpno.py
python tests/test_dlpno_mp2.py
python tests/test_features.py

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for name in water cucl2_minus
do
    python benchmarks/dlpno_resource_monitor.py --interval .25 --output "$name.json" \
        -- python benchmarks/dlpno_hfld.py "$name" --strong-model pair_domain --repeats 2
done
```
