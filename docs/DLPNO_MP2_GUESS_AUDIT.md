# A threshold-dependent discrepancy in the ORCA 7.0.0 MP2 guess summary

In a closed-shell water-dimer DLPNO-CCSD calculation, two printed
values for the initial L-MP2 correlation energy differ by as much as
627.412 µEh. Every discrepancy in the [24-run record](../benchmarks/data/dlpno_guess_orca7.json)
can be reconstructed from the projected contributions of specific
weak pairs, with a maximum unexplained difference of 0.149 nEh.
This observation concerns intermediate MP2 bookkeeping. These data
give no evidence for adding that difference to the converged CCSD,
LED or HFLD energies.

## A one-parameter control using just the native program

Use the exact `input37` in the data file. This is the water geometry
and SCF block of [the LED case](../benchmarks/data/led_orca7.json),
with `DLPNO-CCSD`, `TightPNO`, `UseFullLMP2Guess true`, `PrintLevel 3`
and `LocTolLed 1e-12`. The conventional HF calculation uses def2-SVP.
The correlation fitting set is def2-SVP/C. Run three fresh calculations
changing **only** `TCutPairs`. Use separate directories to exclude
restart effects. All energies in the table are printed Hartree.

| Quantity | 37e−6 | 40e−6 | 55e−6 |
|---|---:|---:|---:|
| Initial total L-MP2 energy (non-screened pairs) | −0.405638569690 | −0.405638569690 | −0.405638569690 |
| Initial PNO correlation energy | −0.405405543835 | −0.405369031580 | −0.405329568752 |
| Screened pair estimate | 0 | 0 | 0 |
| MP2 pairs not kept | −0.000292153686 | −0.000292153686 | −0.000292153686 |
| PNO error of retained pairs | −0.000016847252 | −0.000016847252 | −0.000016847252 |
| Initial total correlation energy | −0.405714544772 | −0.405678032517 | −0.405638569690 |
| Converged strong CCSD | −0.424190482 | −0.424190482 | −0.424190482 |
| Corrected CCSD | −0.424499483 | −0.424499483 | −0.424499483 |
| Strong dispersion | −0.000935704 | −0.000935704 | −0.000935704 |
| Weak dispersion | −0.000303270 | −0.000303270 | −0.000303270 |

Use the **last** occurrence of each MP2 quantity, after the refined
domains. The first row includes the iterative L-MP2 PNO error
correction. The sixth row equals the sum of rows 2–5 within print
precision and reappears as `E(L-MP2) including corrections`. Its
difference from the first row resides entirely in row 2 in this control.
The final list of retained occupied pairs and all their ranks agree
across the three runs. The cases with zero screened estimate avoid
the ambiguity of comparing different sets of MP2 pairs.

## Reconstruction from independent pair energies

The [RHF pair study](DLPNO_CC_RANKS.md) describes the published
density and energy normalization, the two selection passes and
alignment of the independently converged occupied space with the
individual native `.loc` files. For this diagnostic,
[dlpno_guess_audit.py](../benchmarks/dlpno_guess_audit.py) builds
the MP2 quantities without a CC iteration. It projects **every**
refined pair onto its own CC PNO space before applying the strong
list. Neither the native per-pair energies nor the amplitudes enter
the reconstruction.

For unordered occupied pair \(p\), let \(c_p\) be the crude
semicanonical energy and \(e_p\) the refined energy including the
PNO truncation loss. Let \(a_p\) be the projected contribution, the sum
of \(K_{ij}:(2T_{ij}-T_{ij}^{\mathsf T})\) over both directions
once each, or over a single diagonal entry. In these examples there
is no prescreened energy. The native initial count agrees with the
crude test. Its final strong list agrees pairwise with
\(S=\{p:|c_p|\ge t,\ |e_p|\ge t\}\) including all diagonals. A
non-overlapping energy partition must satisfy

\[
  E_{\rm MP2} =
  \sum_{p\in S}a_p+\sum_{p\notin S}e_p+
  \sum_{p\in S}(e_p-a_p).
\]

The hypothesis tested independently at every cutoff is that the
second printed total also contains
\(\sum_{p\in B} a_p\), where
\(B=\{p:|c_p|<t,\ |e_p|\ge t\}\) excludes diagonals. Each pair
in \(B\) already contributes its full energy to the weak correction.
For example, at 32 µEh the reconstruction gives the following
values in µEh. Indices include both frozen core orbitals, as in the
native printout.

| Pair | Crude \(c_p\) | Refined \(e_p\) | Projected \(a_p\) |
|---|---:|---:|---:|
| 2,8 | −30.722043 | −35.805101 | −34.705923 |
| 2,9 | −29.066106 | −34.033349 | −32.974953 |
| 3,8 | −30.267817 | −35.389065 | −34.409157 |
| 3,9 | −31.875127 | −37.494060 | −36.512235 |
| Projected sum | | | −138.602269 |

The native totals are −0.405638569690 and −0.405777172017 Eh.
Their difference is −138.602327 µEh. The sum of the four refined
energies would be −142.721575 µEh. Thus the projected and full
weak-pair hypotheses are distinguishable.

## Both modes of the MP2 guess

Each entry gives the number of crossing pairs, the observed difference
and the projected reconstruction, with differences in µEh. In
semicanonical mode the first total uses the final
`SL-MP2 correlation energy (all non-screened pairs)`. The same
geometry, basis and SCF thresholds were used throughout.

| Cut in µEh | Iterative count | Observed | Projected | Semicanonical count | Observed | Projected |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 1 | −22.452431 | −22.452427 | 0 | 0 | 0 |
| 24.35 | 0 | 0 | 0 | 0 | 0 | 0 |
| 26 | 2 | −52.682062 | −52.682055 | 0 | 0 | 0 |
| 29.02 | 1 | −30.638826 | −30.638818 | 0 | 0 | 0 |
| 30.6 | 3 | −98.022965 | −98.022928 | 0 | 0 | 0 |
| 32 | 4 | −138.602327 | −138.602269 | 0 | 0 | 0 |
| 37 | 2 | −75.975082 | −75.975064 | 0 | 0 | 0 |
| 40 | 1 | −39.462827 | −39.462829 | 0 | 0 | 0 |
| 55 | 0 | 0 | 0 | 0 | 0 | 0 |
| 167.12 | 2 | −365.799161 | −365.799091 | 1 | −165.869863 | −165.869869 |
| 168.95 | 3 | −555.674697 | −555.674582 | 1 | −167.662098 | −167.662104 |
| 200 | 3 | −627.412392 | −627.412244 | 0 | 0 | 0 |

In the 12 controls without crossings the printed totals agree.
Across all controls the independent full, weak, and retained PNO
correction terms agree with the corresponding native values within
0.673, 0.316 and 0.075 nEh. Adding the signed projected terms from
\(B\) to the local initial PNO sum reproduces
the native initial PNO sum to 0.698 nEh.

This is evidence for overlap of two contributions in the reported
guess when the two selection passes disagree in one direction.
External output cannot establish the source-code mechanism. The
experiment covers these RHF inputs and this program version. It
does not establish a discrepancy in a separate standalone MP2
calculation. Electrolites reports the partition that counts each pair
once. Its benchmark retains the second native value as `reported_total`.

## Reproduction

These commands reproduce just the three native controls from the
repository root.

```bash
python - "$SCRATCH/guess-control" "$ORCA_PATH/orca" <<'PY'
import json, pathlib, subprocess, sys
deck = json.load(open("benchmarks/data/dlpno_guess_orca7.json"))["input37"]
for cut in [37, 40, 55]:
    work = pathlib.Path(sys.argv[1], str(cut))
    work.mkdir(parents=True)
    inp = deck.replace("TCutPairs 37e-6", f"TCutPairs {cut}e-6")
    (work/"test.inp").write_text(inp)
    with (work/"test.out").open("w") as f:
        subprocess.run([sys.argv[2], "test.inp"], cwd=work, stdout=f, check=True)
PY
```

For the full 24-point reproducible reconstruction use fresh scratch
storage and an ORCA installation that includes `orca_2json`.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.dlpno_pair_ranks "$SCRATCH/ranks" --group screen --orca "$ORCA_PATH/orca"
python -m benchmarks.dlpno_guess_audit "$SCRATCH/ranks" > "$SCRATCH/reconstructed.jsonl"
```
