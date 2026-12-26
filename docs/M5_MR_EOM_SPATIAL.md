# H09 · Spatial MR-EOM and the formaldehyde calculation

`mr_eom.kernel(mc, roots, algebra="spatial")` uses spatial tensors for
the T, T†, SXD and U transformations. This is the automatic choice for
more than 16 correlated MOs. It uses the same restricted reference,
truncation, EKT denominators, convergence criteria and choice of SXD and U
equations as the [particle-sector implementations](M5_MR_EOM.md).
The spatial path does not drop orbitals or approximate individual
contractions. The density cumulant truncation and the operator truncation
of the underlying MR-EOM model still apply.

## Formaldehyde

The following example uses the geometry and model in the ORCA 7 manual,
§3.23.1. The reference is a common set of real CASSCF orbitals, CAS(6,4)
with three singlets and three triplets at equal weight. The final
diagonalizations use six roots each. Freezing the 1s pair on each of C
and O leaves 72 of 74 MOs. The singlet and triplet spaces contain 1,322
and 1,578 CSFs. The archived orbital frame isolates the post-CASSCF
part of the calculation.

```python
import json

from benchmarks import mr_eom_spatial as reference
from electrolites import mr_eom

key = "CH2O_def2-TZVP"
rec = json.loads(reference.DATA.read_text())["systems"][key]
mc = reference.reference(key, rec)
out = mr_eom.kernel(
    mc, {0: 6, 1: 6}, frozen=2, level="U", tol=1e-10, sxd_equations="orca7"
)
print(out.algebra, out.dimensions, out.e_tot)
spectrum = mr_eom.properties(out)
print(spectrum.oscillator_strength)
```

For CCPT add `ccpt=True`. The [ORCA convention](M5_MR_EOM_WICK.md)
uses the empirical SXD residual and midpoint U exchange vertex.
The default `sxd_equations="km"` continues to select the literal
generalized normal product and outgoing U vertex. The following
differences measure post-CASSCF reproducibility under the ORCA
convention. They do not measure the physical accuracy of the spectrum.

## Contractions

`_mr_eom_diagrams.py` represents a one-body vertex by one directed
line and a two-body vertex by two lines. Line $i$ carries a creator
$p_i$ and an annihilator $q_i$ of the same spin. A two-body tensor is
the opposite-spin coefficient in creation-first order, with a factor
$1/2$ multiplying the sum over both line spins. At the SXD vertex the
virtual line always comes first. Exchanging its two lines would produce
the same sum, so the factor cancels there.

Each matching links creators to annihilators. A closed cycle contributes
two from the spin sum. An open path carries a free spin into the output.
Close each open path separately to form a permutation $P$ of $m$ lines.
If $P$ has $c$ cycles and $r$ of them have been cut, the factor is

$$
(-1)^{m-c}\,2^{c-r}.
$$

The sign is the parity of the permutation, including the order imposed
on the remaining free legs. Cutting one edge in each of up to two cycles
enumerates the full set of matchings for the retained ranks. For rank
two, add the simultaneous interchange of the two creator and two
annihilator indices to restore the output normalization.

* A single edge gives the per-spin density $d$ when the creator comes
  first, and $d-I$ in the other order. The minus sign for interchanging
  fermions is included here. The core density is the identity and the
  virtual density vanishes.
* Two edges can instead form a connected four-leg contraction
  $\lambda_{pq,ij}=\Gamma^{\alpha\beta}_{pq,ij}-d_{pi}d_{qj}$
  on the active indices. Both matchings enter with their own permutation
  sign. Edges grouped into a cumulant may revisit a vertex but the
  group must span different normal products.
* The vertex order provides $[H,Y]$ and $[[H,Y],Y]/2$ for ordinary
  similarity transformations. For SXD, join the two generators into one
  normal product in $[H,\{Y^2\}]/2$ and add $-Y[H,Y]$. Forbid all
  contractions internal to a normal product. The optional ORCA residual
  correction acts after this calculation.

The code combines identical terms by relabeling lines and equivalent
vertices. Identity links identify indices, and intersecting orbital
domains eliminates structural zeros. In `_mr_eom_spatial.py` every
remaining summation label has two occurrences counting the output.
The boundary of a subset of operands is the symmetric difference of
their index sets. A dynamic program over subsets selects binary products
and rejects any intermediate larger than $n^4$ elements for $n$ MOs.
Only expressions, shapes, slices and paths are cached.

During the iterative solve the T update needs $F_{vi}$, $W_{vvij}$
and $W_{vabc}$, where $a,b,c$ are active and $i,j$ are occupied.
The last block is needed for the cumulant part of the projected singles.
SXD and U need their respective doubles blocks. The EKT rotations of
the denominators can likewise be restricted to their nonzero rectangular
blocks. When a partial residual passes the tolerance the solver builds
the full transformed operator and checks the residual again. Only the
full operator can enter the next stage.

## Wide determinants

Above 31 MOs, `_mr_eom_wide.py` generates selected determinants directly
as Python integers, with alpha modes first and beta modes offset by $n$.
Removing the $k$-th occupied mode gives the phase $(-1)^k$ for zero-based
$k$. Grouping equal remainders after removing one or two electrons
gives the Slater–Condon joins. A join yields at most 65,536 entries per
batch even when a single key has many more pairs. Sparse $S_+$ determines
the spin projection. Transition densities, spin-flip matrix elements and
optical properties use the selected strings directly. A full PySCF CI
array is optional and restricted to fewer than 64 orbitals.

Two costs still grow rapidly. The integral tensors and several work
arrays are quartic in the number of MOs. The default CI Hamiltonian in
the wide determinant basis and the projected eigensolve are dense.
The [direct option](M5_MR_EOM_DIRECT.md) can instead factor the
determinant action by residue populations and iterate on a few roots.
`mc.max_memory` checks array estimates before large allocations. Allow
additional space for Python, BLAS and third-party workspace. A short
trajectory or a small number of requested roots need not imply a small
CI matrix.


## Numerical checks

The 20 ORCA 7.0.0 inputs give 17 completed spectra and three T failures.
For each system the parser checks the input, frozen orbitals, geometry,
basis ordering, common MO frame, reference eigenvalues and final spin
order. The def2-TZVP transfer uses the real spherical $f_{+3}, f_{-3}$
phase change from ORCA to PySCF. Coordinates are taken from the exported
Bohr geometry. The six independent CASCI eigenvalues in this frame agree
with the 72-MO reference within $5.6\times10^{-11}$ Eh.

For the main threshold scan the Electrolites solve stays at a maximum
amplitude residual of $10^{-10}$, with dense Hermitian diagonalization.
"Amplitude" changes ORCA `STol` from $10^{-7}$ to $10^{-10}$. "CI" sets
both `ETol` and `RTol` in `%mrci` to $10^{-13}$. "Standard" leaves
the CI thresholds at their defaults. The columns show the largest
absolute differences. The energy columns are in nEh. $f$ is the electric
dipole oscillator strength for the five same-spin absorptions from the
lowest singlet. $\lvert\mu\rvert$ compares the absolute Cartesian components
to account for eigenvector phases.

| Method | Tightened in ORCA | T | CAS block | 12 final roots | $f$ | $\lvert\mu\rvert$ (au) |
|---|---|---:|---:|---:|---:|---:|
| CCPT | Standard | 0.253 | 0.587 | 20.350 | 3.75e−5 | 1.35e−4 |
| CCPT | Amplitude | 0.253 | 0.551 | 20.350 | 3.75e−5 | 1.35e−4 |
| CCPT | CI | 0.253 | 0.587 | 0.901 | 1.06e−7 | 5.32e−6 |
| CCPT | Both | 0.253 | 0.551 | 0.506 | 1.06e−7 | 5.32e−6 |
| CC | Standard | 3.372 | 51.779 | 30.083 | 3.11e−5 | 3.27e−4 |
| CC | Amplitude | 0.372 | 0.464 | 16.626 | 3.10e−5 | 3.27e−4 |
| CC | CI | 3.372 | 51.779 | 22.083 | 1.02e−7 | 4.33e−6 |
| CC | Both | 0.372 | 0.464 | 0.536 | 1.14e−7 | 4.33e−6 |

The scan separates two effects. The change in the CC reference block
follows the transformation tolerance. Most of the discrepancy in the
optical intensities follows the final eigensolve. The threshold dependence
is consistent with iterative convergence and the precision of the printed
fields. No separate defect in the ORCA Hamiltonian is inferred here.
Reference weights agree within $4.89\times10^{-5}$ for the two tightest
runs. On the smaller STO-3G, 6-31G and def2-SVP formaldehyde problems
(10, 20 and 36 correlated MOs), all six CC and CCPT calculations have
maximum final root error below 0.99 nEh.

At def2-SVP the H₂O and H₇ CCPT roots agree within 0.70 nEh. With
`SingularPT 0.01` the H₇ CC roots agree within 0.72 nEh. ORCA did
not converge its ordinary T solve on either H₂O or H₇ within 100 steps.
The last reported residuals were 0.037668207 and 0.005342936. The
projected H₂O calculation also reached the limit at 0.009404111.
The archive retains these as failures and excludes them from spectrum
error statistics.
An [independent solution and FCI control](M5_MR_EOM_NEWTON.md)
finds distinct real T solutions for the projected water problem.

A single-thread CPU measurement on Perlmutter took 43.41 s for CC
and 16.60 s for CCPT on the 72-MO reference. The respective peak process
resident sizes were 2,450,108 and 2,447,620 KiB. These times cover the
solver including the final diagonalizations. They exclude the original
ORCA orbital optimization and property evaluation. They are specific
to the example and vary with the node, library and warmed paths.

## Reproduction

Run from the source tree with the package importable and sufficient
memory. The first three checks are small.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_mr_eom_spatial.py
python -m benchmarks.mr_eom_traces --algebra spatial
python -m benchmarks.mr_eom_traces --algebra spatial --sxd-equations orca7
python -m benchmarks.mr_eom_spatial
```

The tests compare random non-Hermitian normal-ordered Hamiltonians,
non-diagonal active densities and nonzero cumulants to explicit sectors
before Hermitization. They test all four transformations and the partial
residuals, combined CC and CCPT spectra, block EKT updates, wide joins,
spin flips and memory checks. The archived replay includes all 20 input
records. Use `--system CH2O_def2-TZVP` to run only the large example.

To regenerate, write the input subdirectories with
`python -m benchmarks.mr_eom_spatial --inputs DIR` inside scratch.
Run `orca case.inp > case.out 2>&1` in each subdirectory and
`orca_2mkl case -molden` for normal terminations. Keep the failure logs.
Run `python -m benchmarks.mr_eom_spatial --extract DIR --data fresh.json`
and `python -m benchmarks.mr_eom_spatial --data fresh.json`. The archive
contains the orbital frames and numerical comparisons. The raw ORCA
work files stay in scratch.
