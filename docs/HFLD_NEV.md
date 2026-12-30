# Doublet NEV-PNOs and weak dispersion in HFLD

The [frozen-core check](HFLD_QRO.md) resolves most of the earlier OH
singles residual at small cutoffs. The separate **pair-density** option
here targets the substantially larger dispersion error at normal cutoffs.
It is available for the pair-domain model with a high-spin ROHF or QRO
doublet, one SOMO, at least one correlated doubly occupied orbital, real
orbitals and integral occupations. ROHF coefficients must be ordered as
doubly occupied, singly occupied, then virtual. The UHF path constructs
its own spatial frame from the spin densities.

## Use

~~~python
from benchmarks.hfld_nev import inputs
from electrolites.hfld import HFLD

mf, fragments, cuts = inputs('water_oh_fixed')
d = HFLD(mf, fragments, strong_model='pair_domain', pair_density='nev_doublet',
         qro_fock='spin_blocks', nev_somo='paper', uhf_stability=None, **cuts)
d.kernel()
print(d.e_corr, d.excitations.singles, d.weak)
for pair in d.solver.nev_pairs.values():
    print(pair.occupied, pair.rank, pair.strong, pair.pao, pair.pno, pair.weak)
~~~

The ordinary pair density and average-Fock QRO remain the defaults.
For ROHF omit the QRO keyword. With UHF, the spin-block choice acts
only on the initial orbital frame. Subsequent Fock operators are built
from the common spatial determinant. The additive HF energy and
subsystem definitions follow [HFLD](M3_HFLD.md). A CPU calculation with
the same density model is available in the [benchmark](../benchmarks/hfld_nev.py).
Choose `nev_somo='removal'` for the [auxiliary sign
control](#auxiliary-somo-sign-control). Use `T_CUT_PNO_DIAG_SCALE`
for the singles cutoff factor. The separate `cc_convention` and
`cc_singles_scale` overrides apply to ordinary CC calculations.

The opt-in mode makes one refined pass over the usual DOI/dipole list.
It uses the same PAO and fitting domains, projected strong-pair CC
equations, spin-specific CC virtual spaces and LED partition as the
existing pair-domain solver. It bypasses the crude and iterative LMP2
steps. Their initial-PNO and pair-screening options do not enter this
mode. Use occupation-only truncation and the standard pair-domain
minimum of one. A pair below that minimum is treated as weak. This model
requires dense RI and has no triples or fragmented nuclear gradients.
The GPU path gathers the three-index blocks and solves the local metric
on device, returns the small pair matrices for host diagonalization and
spin contractions, then runs the standard GPU CC solver. The CPU path
uses PySCF and NumPy/SciPy with independent RI and CC implementations.

The [DID and atomic partition](M3_ADLD_DID.md) can be evaluated on the
completed driver. Each weak pair contributes half to each occupied
orbital. A zero-dimensional retained space still carries its full PAO
UMP2 energy. The directed entries are recorded before the all-weak
early exit. `adld.local(d).energy` therefore equals `d.e_corr`, even
when no strong pairs survive. `adld.local(d, weak=False)` gives zero
in that case. The host tests explicitly check per-orbital sums for
mixed, zero-rank and all-weak cases. The device tests evaluate the
same partition and reconstruct the density from the occupied orbitals.

## Reduction to one SOMO

The starting point is [Saitow et al., JCP 146, 164105 (2017)](https://doi.org/10.1063/1.4981521),
§§II B, II E, III B and Appendices A and B. The weak-pair convention
follows [Altun, Neese and Bistoni, JCTC 18, 2292 (2022)](https://doi.org/10.1021/acs.jctc.1c01295),
§2. The following equations specify the reduction used here. This
is a single-reference doublet pair model, unrelated to a full
multireference NEVPT2 energy calculation.

Let \(i,j\) denote active doubly occupied LMOs, \(p\) the alpha SOMO,
\(F=(F^\alpha+F^\beta)/2\), \(f_i=F_{ii}\), and \(\epsilon_a\)
the eigenvalues of \(F\) on the nonredundant pair PAOs. Resolve
degeneracies of that frame by diagonalizing \(F^\alpha\) within the
degenerate subspace. Write \(K_{ab}=(ia|jb)\) and define
\(A=t+t^T,\ B=t-t^T\). For an \(ij\) pair set

\[
t_{ab}=\frac{K_{ab}}{f_i+f_j-\epsilon_a-\epsilon_b},\qquad
u_a=\frac{(ia|jp)}{f_i+f_j-F^\beta_{pp}-\epsilon_a},\qquad
v_a=\frac{(ja|ip)}{f_i+f_j-F^\beta_{pp}-\epsilon_a}.
\]

For \(i\ne j\) the density is

\[
D_{ij}=AA^T+3BB^T+
  \tfrac14(2uu^T+2vv^T-uv^T-vu^T).
\]

The last term uses a half amplitude for each of the two ordered
semi-internal contributions, followed by the density contraction in
Appendix B. The explicit factor matters. At 3.33e−7 the full-domain
water–OH calculation gives a lowest retained \(ij\) trace of 91.93840%.
Using the full amplitude in both contributions gives 93.35647% and
changes several ranks. ORCA prints 91.938403785222%. For a diagonal
DOMO use \(D_{ii}=2tt^T+uu^T\).

For an \(ip\) pair replace \(f_j\) in \(t\) by \(F^\alpha_{pp}\)
and set

\[
c_a=\frac{(ip|pa)-F^\alpha_{ia}}{f_i-\epsilon_a},\qquad
D_{ip}=\tfrac12 AA^T+\tfrac23 cc^T.
\]

The triplet external contribution survives in the pair energy but
cancels from this density. The direct/spin-flip overlap for a single
SOMO has diagonal entries 2 and off-diagonal entries −1. Solving against
the spin-flip coupling gives the coefficient 2/3. The pair classification
uses the semilocal energy from the same operators, including the
three-active-index contribution \((F^\beta_{pi})^2/(f_i-F^\beta_{pp})\).
The energy thresholds are TCutPairs and 0.33 TCutPairs for \(ij\) and
\(ip\), respectively. The SOMO scale is also printed in the native input
summary.

The diagonal SOMO cannot represent a physical double excitation.
Equations (104)–(105) supply an auxiliary singles space with
\(D_{pp}=t^Tt\) and \(t_{ab}=(pa|pb)/(2f_p-\epsilon_a-\epsilon_b)\).
Both kinds of diagonal use 0.03 TCutPNO by default. The full PAO space
is used if no singles direction survives. The method keeps complete
clusters at a cutoff and preserves all PAOs for a zero cutoff.

## UMP2 correction and conservation

The pair-density and energy-correction steps use different denominators.
In the same spin-average PAO eigenvectors take the diagonal elements of
\(F^\alpha\) and \(F^\beta\) separately for the UMP2 denominators. Append
the SOMO to the beta virtual space. Form the antisymmetrized integral
\(G\) for equal spins and the direct integral for opposite spins. Divide
\(G\) by the spin-specific occupied energy sum minus the virtual sum
to obtain \(T\). For an unordered spatial pair, accumulate the two
opposite-spin orientations where allowed, with factor one, and the
allowed equal-spin blocks with factor one half.

For the retained energy project **both** \(G\) and \(T\) with the same
pair eigenvectors, extending the beta projector by the SOMO. The
difference between complete and projected energies corrects a strong
pair. A weak or zero-rank pair contributes its entire complete PAO
energy exactly once. The separate distant-pair contribution remains
in the ledger. Diagonal spaces supply singles only. The diagnostic
records in the example give the AA, combined AB/BA and BB contributions
for every retained-domain inter-subsystem pair. The sum of the weak
terms and the distant corrections reconstructs the weak dispersion.

For water–OH at normal cutoffs, the three complete components are
−399.075195, −1005.328428 and −366.720289 µEh. Separately diagonalizing
the two spin Focks before building this guess changes the total from
−1771.123912 to −1772.641165 µEh. The projected sum is −1683.477752 µEh.
Solving newly diagonalized spin denominators **after** projection gives
−1684.890989 µEh. ORCA 7.0.0 prints −1771.1239 and −1683.4777 µEh for the
complete and retained sums. The CPU regression independently inverts the
full auxiliary metric and performs this check with MO projectors.

## Native comparisons

All errors are Electrolites minus ORCA in µEh. The inputs use def2-SVP,
def2-SVP/C, direct HF and the Boys controls of the QRO study. The water
threshold variations change only the specified keyword. No global
LoosePNO or TightPNO preset is implied.

| Case | Δ singles | Δ strong doubles | Δ weak | Δ LD |
|---|---:|---:|---:|---:|
| Water–OH, previous iterative model with spin-block QRO | +0.34607 | −0.85471 | −8.86993 | −69.96416 |
| Water–OH, 3.33e−7 | +0.03049 | +0.12780 | −0.00001 | +0.06974 |
| Water–OH, 1e−7 | −0.00094 | +0.12812 | <0.00001 | −0.04989 |
| Water–OH, 5e−7 | +0.03000 | +0.12481 | −0.00001 | +0.06129 |
| Water–OH, zero PNO cutoff | −0.02214 | +0.11786 | <0.00001 | +0.06845 |
| Water–OH, TCutPairs 1e−4 | +0.03626 | +0.15280 | −0.00002 | +0.07333 |
| He···OH, normal | +0.02498 | +0.01843 | <0.00001 | +0.01433 |
| He···NH₂, normal | +0.03383 | +0.01997 | <0.00001 | +0.01242 |

For the 17 cases with native CC iterations, sorted retained trace
fractions differ by at most 1.8e−7 for \(ij\), 7.1e−7 for \(ip\) and
1.7e−11 for \(ii\). The default \(pp\) trace differs
by up to 3.53e−6. For normal water–OH the paper's \(pp\) expression
gives 0.99999723857, while ORCA prints 0.99999994589. We keep the
published expression. The original 10 nEh accuracy criterion is still
missed by some strong, singles and LD components. Their residuals
cannot all be attributed to this auxiliary space.

## Auxiliary SOMO sign control

Change only `nev_somo='paper'` to `nev_somo='removal'`. The latter
uses \(-2f_p-\epsilon_a-\epsilon_b\) in the artificial \(pp\)
amplitude described above. It leaves \(ip\) and \(ij\), the physical
spin-dependent UMP2 denominators, and all screening parameters intact.
The [CC study](DLPNO_SOMO_SIGN.md) defines both conventions and
compares the printed ORCA 7.0.0 occupation traces at different
thresholds. The alternative sign is an experimental diagnostic.
It has no independent derivation from the cited HFLD equations.

Across these 18 HFLD inputs the maximum absolute error in the retained
\(pp\) singles fraction falls from 3.523e−6 to below 6.2e−13. This
includes the all-weak input where the native occupation analysis
precedes the exit without CC iterations. For normal water–OH the
alternative gives 0.999999945887. Six ordered auxiliary denominators
are positive and the smallest absolute denominator is 0.019971 Eh.
The diagnostics are `d.solver.nev_somo_positive` and
`d.solver.nev_somo_gap`. A magnitude below 1e−12 Eh raises an error.

The table gives the predicted \(pp\) rank and Electrolites minus ORCA
errors in **nEh**. Each cell shows paper / removal in that order.
These cases have no empty physical pair and require no correction.

| Case | Rank | Δ singles | Δ strong doubles | Δ LD |
|---|---:|---:|---:|---:|
| Water–OH, 3.33e−7 | 15 / 19 | +30.5 / +15.9 | +127.8 / +128.1 | +69.7 / +68.3 |
| Water–OH, 1e−7 | 17 / 19 | −0.9 / −1.5 | +128.1 / +128.0 | −49.9 / −50.0 |
| Water–OH, zero PNO cutoff | 33 / 33 | −22.1 / −22.1 | +117.9 / +117.9 | +68.5 / +68.5 |
| Water–OH, TCutPairs 1e−4 | 15 / 19 | +36.3 / +20.3 | +152.8 / +151.8 | +73.3 / +70.8 |
| He···OH, normal | 14 / 15 | +25.0 / +21.6 | +18.4 / +18.5 | +14.3 / +14.3 |
| He···NH₂, normal | 19 / 19 | +33.8 / +31.6 | +20.0 / +20.1 | +12.4 / +12.5 |

For the 17 cases with CC iterations the mean absolute singles error
changes from 25.54 to 19.02 nEh. The corresponding strong error
changes from 92.87 to 93.16 nEh. Even equal ranks can span different
spaces, as for normal He···NH₂. Across the 18 host runs for each
sign the largest LD change is 2.50 nEh and each PAO or PNO spin sum
changes by less than 8e−14 Eh on independent SCF restarts.
The weak contributions and the effect of empty pair spaces therefore
require separate checks. Agreement with the traces does not identify
the implementation in the native program.

## Zero-rank and all-weak controls

A pure antisymmetric \(ip\) external amplitude with zero spin-flip
coupling illustrates why an empty NEV-PNO space can have finite UMP2
energy. The code preserves that energy. The following entries compare
the native weak term as printed, with no correction added to the
native result. The zero-rank column is computed separately by summing
the complete UMP2 contributions of just those pairs.

| Case | Empty pairs | Zero-rank UMP2 | Δ weak | Δ LD |
|---|---:|---:|---:|---:|
| Water–OH, 7e−7 | 1 | −12.361957 | −12.361967 | −12.20734 |
| Water–OH, 1e−6 | 2 | −26.858847 | −26.858861 | −26.79852 |
| Water–OH, 1e−6 without other screening | 2 | −26.858847 | −26.858861 | −26.79861 |
| OH translated by (0.25, −0.30, +0.20) Å, 3.33e−7 | 1 | −6.914534 | −6.914519 | −6.87001 |

Three observations support a loss of these contributions between the
two visible native passes.

1. At 5e−7, 7e−7 and 1e−6, the fine-stage PAO UMP2 energies change from
   −1771.1239 to −1758.7619 and −1744.2650 µEh. The native lists change
   from 28/36 to 27/35 and 26/34. The number of retained \(ip\) densities
   falls from four to three and then two.
2. Setting TCutPairs, TCutMKN, TCutDO and TCutPreScr to zero and
   UseFullLMP2Guess to true leaves the 1e−6 discrepancy intact. In this
   case both native passes use the full domains. The initial UMP2 pair
   loss is 26.8589 µEh, the later pair loss is zero, and the final weak
   term is −169.739370 µEh. Our two individual empty pairs carry
   −12.361957 and −14.496890 µEh. Excluding only those pairs for
   diagnosis leaves a weak-term discrepancy below 0.00002 µEh.
3. The translated geometry independently reproduces the change with
   a different single empty pair. Across the 17 CC cases, projected spin
   sums agree to 7.3e−11 Eh and the PAO spin sums on matching nonempty
   lists agree to 7.4e−11 Eh. These checks use the native spin components.

A separate extreme input sets TCutPairs to 0.1 Eh. ORCA reports zero
remaining CC pairs, skips the iterations and prints zero dispersion.
Its early UMP2 PAO sum is −1771.6958 µEh and its later partial list
still carries −129.8845 µEh. Electrolites retains all active-domain
UMP2 energy, −1771.123912 µEh, and returns that as the all-weak LD.
This case has no empty virtual spaces. The two observations concern
different boundaries. External output cannot establish an internal code
path or prove the same behavior in other versions.

## Reproduction

The [18-case archive](../benchmarks/data/hfld_nev_orca7.json) includes
the two native spin decompositions, retained traces, screening losses
and final terms. Use a new scratch directory for fresh jobs.

~~~bash
names="water_oh_fixed normal_tight normal_loose water_oh_limit nodo pno heoh"
names="$names heoh_normal henh2_normal heoh_full henh2_full water_shift"
names="$names loose_all pno7 pno5 pno3 weak weakonly"
python -m benchmarks.hfld_nev $names --native "$SCRATCH/hfld-nev" \
    --orca "$ORCA_PATH/orca" --backend none --output "$SCRATCH/orca-nev.json"
CUDA_VISIBLE_DEVICES='' python -m benchmarks.hfld_nev $names --output "$SCRATCH/cpu-nev.json"
python -m benchmarks.hfld_nev $names --backend gpu --output "$SCRATCH/gpu-nev.json"
CUDA_VISIBLE_DEVICES='' python -m benchmarks.hfld_nev $names --somo removal \
    --output "$SCRATCH/cpu-nev-removal.json"
python -m benchmarks.hfld_nev $names --backend gpu --somo removal \
    --output "$SCRATCH/gpu-nev-removal.json"
python -m pytest -q tests/test_hfld_nev.py tests/test_hfld_nev_gpu.py
~~~

The case names are accepted individually. Omit the executable to read
an existing native directory. Compare `pp` to the archived fraction,
`pp_rank` to the ranks above and `energy` to the archived energies.
The CPU and A100 calculations agreed within 3.6e−12 Eh over all 18
inputs, both signs and eight correlation terms.
As a separate check with both CUDA packages hidden, expanding the
inactive-pair storage from one placeholder to the full PAO space
changed every term by less than 1.4e−12 Eh on He···OH, mixed strong/weak
water–OH and the water–OH 1e−6 control.
