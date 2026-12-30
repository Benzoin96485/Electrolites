# Sign of the auxiliary SOMO denominator in ORCA 7

In five doublet complexes the SOMO traces printed by ORCA 7.0.0
select a different sign in an auxiliary denominator from our direct
reading of the published equation. The change is confined to the
auxiliary orbital space. It does not change any physical UMP2
denominator, spin sum or weak pair classification.

## Two definitions

The diagonal pair \(pp\) of the single alpha SOMO cannot carry a
double excitation. [Saitow et al., JCP 146, 164105 (2017)](https://doi.org/10.1063/1.4981521),
Section II E, Eqs. (103)–(105), introduce an approximate density to obtain
its singles. In an orthonormal PAO frame diagonalizing the spin-average
Fock operator, let \(f_p=(F^\alpha_{pp}+F^\beta_{pp})/2\) and call the
virtual eigenvalues \(\epsilon_a\). Write the two controls as

\[
 t_{ab}(\sigma)=\frac{(pa|pb)}
 {2\sigma f_p-\epsilon_a-\epsilon_b},\qquad
 D_{pp}(\sigma)=t(\sigma)^\mathsf{T}t(\sigma).
\]

The opt-in [doublet CC model](DLPNO_NEV_DOUBLET.md) exposes the choice
as `nev_somo`. Its default `'paper'` has \(\sigma=+1\), using
\(F_{pp}=f_p\) in Eq. (104). The comparison option `'removal'` has
\(\sigma=-1\). The name denotes replacing the occupied Fock element
by its negative and makes no claim about an exact ionization energy.
All other operations are the same. In particular the physical \(ip\)
pairs retain the ordinary alpha removal term.

We can determine which of these two density spectra describes the
output. We cannot determine the internal expression used to construct
it. Multiplying the entire amplitude by −1 gives the same density.
The sign convention for the symbol \(F_{pp}\), later implementation
changes or an implementation error could each account for a difference.
The data give no basis for attributing it to a particular source-code
statement.

## A discriminating experiment

Use the [five geometries and controls](../benchmarks/dlpno_nev_doublet.py),
def2-SVP and def2-SVP/C, conventional UHF, the same atom groups and
core spaces, and the actual localized occupied frame of each native
calculation. The correlation inputs use the spin-block QRO convention.
The separate polar rotations of the active DOMO block and of the SOMO
keep the independently converged occupied subspaces orthonormal. The
measurements are retained density fractions, the sum of retained
eigenvalues divided by the full trace, taken from the final refined
occupation analysis. The individual signs are tested at the same
cutoffs without fitting any continuous parameter.

The 1e−7 auxiliary doubles cutoff tests \(D_{pp}\) without changing
physical doubles. ORCA prints this fraction as the last `(PQ)` pair.
The singles cutoff is 3e−9 by default. Changing only `TCutPNOSingles`
to 1e−7 in the `tied` runs makes the printed singly occupied singles
trace sample the same point of this spectrum. This discriminates the
sign even when both choices keep the same rank. The Li···He and
He···NH₂ calculations were added as independent tests after the sign
hypothesis was identified.

| System | \(+f_p\) PP fraction | \(−f_p\) PP fraction | ORCA PP fraction | P1 ranks at 3e−9, + / − |
|---|---:|---:|---:|---:|
| H₂···H | 0.99999530057809 | 0.99999742809330 | 0.99999742809296 | 12 / 13 |
| He···OH | 0.99999284773040 | 0.99999999645885 | 0.99999999645885 | 15 / 15 |
| H₂O···OH | 0.99999723856790 | 0.99999441149317 | 0.99999441149373 | 17 / 19 |
| Li···He | 0.99999953925955 | 0.99999997857752 | 0.99999997857752 | 11 / 11 |
| He···NH₂ | 0.99998700854645 | 0.99999972705286 | 0.99999972705291 | 20 / 20 |

Across all 18 inputs in the [compact record](../benchmarks/data/dlpno_nev_orca7.json),
the maximum absolute PP and P1 trace errors for the second sign are
both below 5.7e−13. The largest errors for the first sign are
1.134e−4 and 1.272e−5. On the He···NH₂ `ps` control with a 3.33e−7
doubles cutoff, the PP ranks are 15 and 18. Adding the beta SOMO
gives 16 and 19, respectively. The native PQ count is 19. The counts
for the actual IJ and IP pairs agree under either sign.

## Interpretation and stability

For the water–OH TightPNO geometry the occupied average is
−0.2670373721 Eh and the lowest pair virtual energy is +0.1546724891 Eh.
Every denominator for the first sign is negative. Its smallest absolute
value is 0.843420 Eh. With the second sign six ordered denominators
are positive, and the smallest magnitude is only 0.019971 Eh. For
Li···He the minimum magnitudes are 0.324468 and 0.038610 Eh.
The alternative can have small denominators even in a well separated
occupied and virtual spectrum. Either option rejects a denominator
below 1e−12 Eh in magnitude. Use `solver.nev_somo_gap` and
`solver.nev_somo_positive` to inspect the minimum absolute value and
the count of positive entries.

For the original water–OH CCSD(T0) LED case, changing this sign
shifts the total CCSD discrepancy from −5.798 to −4.358 µEh and LD
from +0.232 to +0.228 µEh. The shift is only part of the difference.
For He···OH in the `tied` control the CCSD discrepancy changes from
−2.406 to −2.972 µEh. The printed occupation traces select the second
sign much more clearly than the CC energies. The existing calculation
and the new model's default therefore retain the published convention.

The [HFLD control](HFLD_NEV.md#auxiliary-somo-sign-control) varies
the same sign in a different model that excludes intra-subsystem
doubles. It independently tests the sign at other cutoffs, including
the all-weak case where there is no CC energy to compare.

Both host and A100 solves were repeated on all 18 inputs for each
choice of sign. The PP, P1 and pair ranks agree in all 36 comparisons.
The largest absolute differences in the two auxiliary traces are
8.31e−14. The CCSD correlation energies differ by at most 2.39e−10 Eh,
LD by 1.23e−11 Eh and WD by 2.08e−13 Eh. These comparisons test backend
consistency for each sign separately.

## Reproduction

Use an empty scratch location for the first command. A complete
installation of ORCA with `orca_2json` is required. The same files
support both host and device calculations. For just the two held-out
systems add `--cases lihe henh2` to both commands.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.dlpno_nev_doublet "$SCRATCH/nev-ranks" --somo paper removal \
    --orca "$ORCA_PATH/orca" --output "$SCRATCH/nev-host.json"
python -m benchmarks.dlpno_nev_doublet "$SCRATCH/nev-ranks" --somo paper removal \
    --gpu --output "$SCRATCH/nev-gpu.json"
```

The full output includes the PP denominator diagnostics, individual
orbital labels, grouped PAO energies by spin, and all retained
fractions. In the shorter JSON records `trace_pp` is the auxiliary
fraction at the doubles cutoff, `trace_p` is the P1 fraction, and the
third entry of `ranks` includes the extra beta virtual SOMO. Raw
eigenvector phases have no role in these three quantities.
