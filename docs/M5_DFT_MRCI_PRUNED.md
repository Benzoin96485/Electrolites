# p-DFT/MRCI on the R2016 Hamiltonian

[Roadmap G13](Electrolites_Next_Development_Plan.md) offers a
[variational solver](M5_DFT_MRCI.md), a [second-order effective
Hamiltonian](M5_DFT_MRCI2.md) and now a pruned variational calculation.
ORCA 7 exports a BHLYP reference and RI-C integrals. The comparison
here uses a separate program, GRaCI, for the post-SCF calculation.

## Usage

Install the `selected-ci` extra. CuPy is needed for `backend="gpu"`.
Use a restricted BHLYP calculation with `auxbasis` or pass a
`dftmrci_io.Interface` as the first argument.

```python
from pyscf import dft, gto
from electrolites import dftmrci, dftmrci_io, dftmrci_pruned

mol = gto.M(atom="O 0 0 0; H 0 -.757 .587; H 0 .757 .587", basis="def2-svp")
mf = dft.RKS(mol, xc="bhandhlyp").run(conv_tol=1e-11)
data = dftmrci_io.from_rks(mf, "def2-svp-ri")
out = dftmrci_pruned.kernel(data, 4, 4, nroots=4, threshold=.9)
s = out.screening
print(s.ncsf, out.ncsf, s.fraction[s.roots])
print(out.variational, out.correction, out.e_tot)
print(out.reference_root, out.matched_weight, out.oscillator_strength())
full = dftmrci.kernel(data, 4, 4, nroots=4, engine="links")
print(abs(full.overlap(out))**2)
```

Energies are in hartree. The reference and SD generation, frozen core,
energy window, DDCI2 and explicit occupation inputs follow `dftmrci`.
The same `dftmrci.Refinement` settings update reference occupations.
With `nested=True` the next retained space contains all previously
retained configurations. Each pass recomputes the screening estimates.
The determinant limit applies **before** pruning. The preliminary
calculation builds the rectangular external-to-reference couplings and
external CSF diagonals without the external square Hamiltonian or
density links. It still enumerates the original determinant sector.
The GPU path uses CuPy for the screening products and the retained
CI solver. Configuration bookkeeping and state matching stay on the CPU.

## Selection and assignment

[Neville and Schuurman, JCTC 2021](https://doi.org/10.1021/acs.jctc.1c00959)
describe [Eqs. (6)–(11)](https://arxiv.org/pdf/2109.11675).
Their numerical study used the Grimme–Waletzke Hamiltonian. This
implementation defaults to R2016. We test the effects of pruning
at fixed Hamiltonian and orbitals.

Let $k$ label an eigenstate of the reference space, $i$ an external
CSF, $\Delta_{ik}=E_k-H_{ii}$ and $h_{ik}=\langle i|H|k\rangle$.
With zero shift the first-order coefficient is $a_{ik}=h_{ik}/\Delta_{ik}$.
A zero denominator with nonzero coupling raises an error. `regfac`
allows an ISA shift $b$ in squared hartree, giving
$a_{ik}=h_{ik}\Delta_{ik}/(\Delta_{ik}^2+b)$.

1. Include up to `nbuffer=10` extra reference eigenstates and select
   `nroots` by $E_k+\sum_i a_{ik}h_{ik}$.
2. For each of these roots sum $|a_{ik}|^2$ over all spin couplings
   of each occupation, then keep the leading occupations up to the
   requested fraction of the total squared norm. With `criterion="csf"`,
   rank individual CSFs before completing each retained occupation.
   Take the union across roots, including exact ties. `threshold=1`
   skips deletion. The reference is always present.
3. With a shift and `promote=True`, also retain occupations where
   any bare amplitude of magnitude at least 0.055 falls below that
   cutoff after damping. `screening.damped` records the affected
   occupation indices independently of the switch.
4. Solve the retained CI problem. Assign the discarded correction
   $\sum_{i\ \mathrm{discarded}} |a_{ik}|^2\Delta_{ik}$ to each
   variational root by overlap with the reference eigenstates.
   This is the EN expression at zero shift. Use `correct=False`
   to leave the energy unchanged. The default one-to-one assignment
   maximizes total squared overlap. `matching="nearest"` allows a
   reference root to be used multiple times.
5. Order corrected energies, vectors, residuals and assignments
   together. Oscillator strengths use corrected gaps with the retained
   variational transition densities. `screening` remains in model
   state order. `matched_weight` is the squared projection on the
   assigned model state, while `reference_weight` sums over the
   entire reference space.

### Why state checks matter

[The accuracy comparison](../benchmarks/dftmrci_pruning_accuracy.py)
uses the same SD selection for the full and pruned solutions. Each
row reports the maximum absolute error in an excitation energy in mEh
after assigning the roots by maximum total squared CI overlap, and the
smallest squared overlap. The reference is fixed during each comparison.

| Case | Threshold | Retained / total CSFs | Minimum overlap² | Variational | Corrected |
|---|---:|---:|---:|---:|---:|
| H₂O singlet | .90 | 27 / 39 | .99900 | .56952 | .11602 |
| C₄H₆ | .90 | 361 / 2695 | .95114 | 10.8451 | 9.3221 |
| C₄H₆ | .99 | 880 / 2695 | .98796 | 4.8168 | 29.7978 |
| C₆H₈ | .99 | 1252 / 8950 | .99835 | .82864 | .27244 |
| C₈H₁₀ | .90 | 430 / 24934 | .75718 | 14.8054 | 5.5504 |
| C₈H₁₀ | .999 | 6422 / 24934 | .99862 | .68774 | .54371 |

The C₄H₆ .99 calculation has a minimum `matched_weight` of only .00796.
The correction worsens the gap despite good full-to-pruned overlaps.
For H₂CO singlets the five-root calculation loses a state even at .999
(minimum overlap² below .00001). Comparing a sorted gap list in this
case can compare different physical states. Check the overlaps, try
additional target roots, enlarge or refine the initial reference and
verify the full-space limit. Extra model states alone do not expand
the number of retained-space eigenvectors. In all seven cases at
`threshold=1` the energies and vectors returned to the unpruned limit.

## Independent GRaCI controls

The [archive](../benchmarks/data/dftmrci_pruned_graci.json) uses
[GRaCI 255e2c0](https://github.com/schuurman-group/graci/tree/255e2c06196709bf2f69bd7557465f32bbea2b4d)
with the [tight integral and reference thresholds](M5_DFT_MRCI2.md#reproduction-and-bounds)
of $10^{-12}$ and $10^{-10}$ respectively. Six unshifted cases
(30 roots) use the original selection loop. The 31 shifted cases
(156 roots) were run twice to isolate a flag traversal issue.

Under `graci/dep/bitci/src/ci`, `pt2/enpt2.f90` lines 59 and 136
define a CSF-length mask `idsp` and set `ndsp=sum(idsp)`.
`pruning/prune.f90` line 212 passes that count and mask to
`pruning/pspace.f90`. Line 118 visits positions 1 through `nexplicit`,
the **count** of set flags. Flags beyond this prefix cannot affect
the selection. The `all_flags` control changes only this loop bound
to `csfdim`. The original loop agreed with promotion disabled for
27 shifted cases within $1.43\times10^{-12}$ Eh. Keep the other four
outside that statistic.

| Formaldehyde case | Promotion off | Original loop | All flags |
| --- | ---: | ---: | ---: |
| `h2co_s` | 42 | 46 | 73 |
| `h2co_s_ddci2` | 42 | 46 | 73 |
| `h2co_t_short` | 46 | 49 | 65 |
| `h2co_t_short_tight` | 76 | 79 | 85 |

The archived properties also expose an independent ordering issue.
After the external correction, four records have adjacent roots in
reverse energy order. The root numbers below start at 1 and include
the ground state. The last column gives the largest change in an
oscillator strength when each dipole is paired with its own gap.

| Loop | Case | Roots | Reversal (Eh) | Max change in $f$ |
| --- | --- | --- | ---: | ---: |
| Original | `c8_8_0_1` | 5, 6 | 1.08119e-5 | 3.48e-10 |
| Original | `c12_6_0_1_tight` | 2, 3 | 4.37677e-5 | 8.12005e-4 |
| All flags | `c8_6_0_1` | 5, 6 | 1.32551e-3 | 5.22e-8 |
| All flags | `c12_6_0_1_tight` | 2, 3 | 4.37742e-5 | 8.12119e-4 |

Combining sorted gaps with dipoles in variational order reproduces
the archived strengths for these cases within $4.45\times10^{-16}$.
The [replay](../benchmarks/dftmrci_pruned_graci.py) checks that
relation first. It then reorders energy and transition moment
together and computes $f=2\Delta E|\mu|^2/3$.

With this alignment, the six unshifted and 31 full-mask runs agree
in retained configuration and CSF counts. Maximum absolute differences
over their 186 roots are

| Backend | Energy (Eh) | Oscillator strength | Absolute dipole component (au) |
| --- | ---: | ---: | ---: |
| CPU | 1.26e-12 | 8.26e-11 | 8.00e-10 |
| A100 | 1.37e-12 | 4.64e-10 | 4.77e-9 |

```bash
python -m benchmarks.dftmrci_pruned_graci --mode bare
python -m benchmarks.dftmrci_pruned_graci --mode original
python -m benchmarks.dftmrci_pruned_graci --mode all_flags
```

Add `--gpu` to replay on device. To regenerate the archive, use
`--inputs original` and `--inputs adjusted`. Run
`graci calc.inp > calc.out` in each case directory with the
corresponding build, then use `--extract original adjusted`.
The two controls use the same BHLYP orbitals and R2016 conventions.

## Reference selection is a separate calculation

The calculations above use supplied reference spaces. For future
automatic selection, [Grimme (1996)](https://doi.org/10.1016/0009-2614%2896%2900722-1)
uses an exchange-dependent DFT/CIS correction in Eqs. (7)–(8),
p. 131, averaging exchange over degenerate orbitals first. The
scanned B3LYP parameters on p. 132 read $c_1=0.317$,
$c_2=0.033$ Eh and $c_3=1.27\times10^7$ Eh$^{-4}$.
`ci/dftcis/dftcis_param.f90` lines 35–55 in the pinned build
use $0.0033$ Eh for $c_2$ and label the BHLYP parameters
($c_1=0.59596$ for singlets and $0.49596$ for triplets) temporary.
The tenfold discrepancy remains unresolved. These parameters do
not enter the R2016 pruning calculations here.
