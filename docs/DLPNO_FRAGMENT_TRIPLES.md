# RHF fragment DLPNO triples gradients and one-electron response

A converged spatially restricted fragment calculation with `triples='t0'`
or `triples='t1'` now supplies a total nuclear gradient, a relaxed
one-electron density, and derivatives of individual triples contributions.
`'t'` is an alias of `'t1'`. The derivative is in the original supersystem.
For example, an atom on another fragment can move the response of a
selected fragment triple through the coupled electronic state.

## Using a parent calculation

The same API applies to the CPU `CPUDLPNO` and GPU `DLPNO_CCSD_T`
energy drivers with a `fragments` partition. This example uses the
included asymmetric hydrogen trimer, nonuniform pair rules, narrow PNO
spaces, and two different TNO cut multipliers. The benchmark helper
prepares RHF and stationary Boys orbitals and solves the energy.

```python
from benchmarks import dlpno_fragment_triples as example
from electrolites import dlpno_field

mol, options = example.problem("mixed")
parent = example.solve(mol, options, level="t1")
adj = parent.nuc_grad_method(method="adjoint")
g = adj.kernel()                                  # Hartree/bohr
g_t = adj.triple_kernel()                         # all triples
g_001 = adj.triple_kernel((0, 1, 0), atmlst=[2])  # only atom 2
g_inc = adj.triple_kernel(term="iterative_correction")

mu = dlpno_field.kernel(parent).dipole(unit="Debye")
selected = dlpno_field.kernel(parent, triple=(0, 0, 1))
dm_001 = selected.dm                              # spin-summed relaxed AO
mu_001 = selected.dipole()                        # atomic units
screen = dlpno_field.kernel(parent, term="t_screened")

direct = parent.nuc_grad_method(method="direct")
direct.kernel([2])
parts = direct.fragment_gradients
g_001_all_terms = parts.triple((1, 0, 0))
g_001_kept = parts.triple((1, 0, 0), term="t0_kept")
```

The direct calculation returns all contributions on the requested atom
rows. Its `parts.total` equals `parts.reference + parts.correlation`,
where `parts.correlation` equals
`parts.pairs.sum(axis=(0, 1)) + parts.triples`. The individual triples
terms live in `parts.triple_terms[term][sorted_labels]`. The adjoint
uses one scalar objective per call. `adj.energy` and `adj.de` describe
the most recent successful fragment objective. A saved total-response
checkpoint cannot be used as a selected gradient.

Labels are zero-based fragment indices. Permuting a key has no effect.
Each spatial triplet contributes exactly once, including cases with
repeated labels. Several spatial triplets can share a key. The two
LMOs on fragment 0 and one on fragment 1 in the merged trimer test
give three terms at `(0,0,1)`. A valid empty selection contributes zero.
The selected energy, gradient, and density omit the explicit nuclear
reference. A `pair` selector and a `triple` selector are mutually exclusive.

| Objective | Meaning |
|---|---|
| `kernel()` on the gradient or field driver | Entire supersystem, including RHF |
| `triple_kernel()` or field `term='triples'` | Complete triples correction |
| `'t_screened'` | Sum of preliminary T0 energies below the screening threshold |
| `'t0_kept'` | Recomputed fine-space T0 for the survivors |
| `'iterative_correction'` | Coupled T minus T0 in the scaled spaces, iterative parents only |

Use `triples=None` to build a CCSD-only energy. A fragment response
must match its parent level. See also [pair gradients](DLPNO_FRAGMENT_GRADIENT.md)
and [field conventions and AO contraction](DLPNO_FRAGMENT_FIELD.md).

## Energy and derivative

[Jiang et al., J. Chem. Phys. 161, 082502 (2024)](https://doi.org/10.1063/5.0219963),
in particular the triples equations through Eq. (112) and the
extrapolation in Eq. (114), supply the energy construction. The
[ORCA 7 MDCI manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
explains the keyword names and the multi-level exclusion. Native ORCA
`DLPNO-CCSD(T)` requests the semicanonical T0 model and
`DLPNO-CCSD(T1)` requests the iterative model. The published
[Sparta et al. article](https://doi.org/10.1021/acs.jctc.7b00260)
was unavailable for this audit. The results here differentiate the
existing Electrolites energy. They establish neither the full set of
ORCA fragment presets nor the details of its gradient implementation.

For a spatial triplet $u=(i,j,k)$ with $i\leq j\leq k$, omit $i=j=k$.
All three pairs must be present, and the weak-pair count must pass
`TRIPLES_MAX_WEAK_PAIRS`. A `no_triples_fragments` list removes $u$
when **all three** LMOs are assigned to the listed fragments.
With preliminary energies $p_u$, let
$D=\{u:\lvert p_u\rvert<\mathrm{T\_CUT\_TRIPLES\_WEAK}\}$.
The remaining set is $K$. Define $f_u$ as the fine T0 contribution,
$c_u$ as T0 in the scaled spaces and $q_u$ as the converged iterative
contribution in those same scaled spaces. The totals are

$$
E_{T0}=\sum_{u\in D}p_u+\sum_{u\in K}f_u,\qquad
E_T=E_{T0}+\sum_{u\in K}(q_u-c_u).
$$

The preliminary auxiliary/PAO domains and TNO cutoff use the `_PRE`
settings. The fine stage uses `T_CUT_TNO`. The energy sorts surviving
triplets by decreasing $|f_u|$ until the signed cumulative fraction
exceeds 0.9. Multiplication by `T_CUT_TNO_STRONG_SCALE` or
`T_CUT_TNO_WEAK_SCALE` then selects the spaces for **both** terms
of the iterative increment. The benchmark explicitly records the
sets, stage ranks, PAO pivots, fitting domains, scale factors and
occupied substitution links that pass `F_CUT_T`. The response checks
the parent spatial lists, every stage's TNO ranks, iterative assignments,
and the replayed energy in each fragment entry. The checks augment
the two PNO-rank tests and the strong-pair mask in the CCSD response.
The GPU energy retains the already computed per-chunk rank integers
for restricted fragment calculations. No extra device TNO bases are
kept for either discarded T0 pass.

Select a contribution by multiplying each summand by the indicator
of its stage and sorted fragment key. For amplitude residuals $R(x,a)=0$
and that scalar objective $G(x,a)$, solve

$$
R_a\,a_x=-R_x,\qquad
R_a^\mathsf{T}\lambda=G_a^\mathsf{T},\qquad
\frac{dG}{dx}=G_x-\lambda^\mathsf{T}R_x.
$$

The direct and adjoint paths evaluate the same local equations with
the full coupled amplitude response. All retained triples enter the
linear solve for the iterative term, including ones outside the
selected entry. Dropping triplets **before** the solve changes this
system. Summing entries after the solve is a different observable.
The exclusion test checks unchanged fine terms and a changed iterative
increment. The screened source retains the preliminary-space response.
The fine and scaled TNO projectors, their inter-triplet overlaps,
occupied Fock couplings, CCSD doubles, both PNO transformations,
weak MP2 pairs, Boys and SCF relaxation, and RI metric dependence
remain active. A fixed AO Hamiltonian perturbation has no explicit
integral geometry derivative. The field driver returns $D$ with
$dE/dt=\mathrm{Tr}(D V)$ for $h+t V$. A uniform field uses $V=r$
and adds the nuclear interaction only for the total and reference.
The permanent dipole is minus the field derivative.

Use stationary real RHF with a separated frozen-core boundary if
freezing orbitals. Keep all localization minima, domains, hard selections
and retained projectors on a differentiable branch. The adjoint uses
the existing [fixed-frame and tie rules](DLPNO_FOCK_RESPONSE.md).
A threshold crossing or ambiguous retained/discarded boundary can
invalidate a two-sided derivative. The selected spaces rotate
continuously even when their dimensions stay fixed. Both the standard
and [on-demand RI energy](DLPNO_FRAGMENT_LOCAL.md) require an iterative
MP2 parent and coupled singles. Independent singles spaces, HFLD,
and a stand-alone HF exclusion at the CCSD level are outside this
restricted implementation. The [high-spin implementation](DLPNO_FRAGMENT_UTRIPLES.md)
uses an adjoint for ROHF and UHF-derived QRO references.

### Parent convergence

Set `T_CUT_ITER=0.` and converge both amplitudes and energy tightly.
The CPU energy can freeze individual triplets whose energy change
is small. If any froze, the response recomputes all final triples
residuals and rejects an RMS above the parent's `R_CONVERGENCE`.
The device iteration updates all entries. No energy thresholds were
changed. The following CPU tests used `R_CONVERGENCE=1e-11` and
`E_CONVERGENCE=1e-12`. Energy differences are relative to a fresh
solve with no early freezing.

| Model | `T_CUT_ITER` | Change in $E_T$, Eh | Maximum triplet RMS |
|---|---:|---:|---:|
| H₂···He expanded | 0.001 | +1.024e−10 | 6.82e−9 |
| H₂···He expanded | 0.00001 | −4.24e−16 | 9.47e−15 |
| Close trimer, mixed | 0.001 | +1.003e−8 | 3.27e−7 |
| Close trimer, mixed | 0.00001 | −3.30e−12 | 2.62e−10 |

An absolute energy replay tolerance of $2\times10^{-8}$ Eh alone
would accept all four. Only the second row meets the stated residual
requirement.

## Numerical checks

All systems use def2-SVP with def2-SVP-RI fitting. The CPU and A100
tests start from CPU PySCF RHF. On A100 the local energy driver,
tensor responses, local RI backend and the explicitly requested
triples primal backend use the device. The field driver retains its
host iterative primal and both paths retain host orbital and Krylov
control. A separate test disabled CuPy and GPU4PySCF imports.

The [benchmark](../benchmarks/dlpno_fragment_triples.py) reconverges
RHF, localization and all correlation stages at each displaced
Hamiltonian or geometry. A projected guess and maximum overlap align
the occupied orbitals. Any change of the discrete signature aborts the
comparison. Atom 2 moves along normalized $(0.31,-0.47,0.826)$. The
electric field uses the same axis. The independent symmetric
off-diagonal AO perturbation has unit Frobenius norm and seed 1701.
The three step sizes are $(8,4,2)\times10^{-4}$ bohr,
$(2,1,0.5)\times10^{-4}$ a.u. for the field, and
$(4,2,1)\times10^{-4}$ for the AO test. The table uses
$(4D_{h/2}-D_h)/3$ from the two largest steps, with $D_h$ a central
difference. The script also returns every raw error and the second
extrapolation. Entries are absolute errors of the total, followed by
the maximum over the triples sum, stage terms and selected keys when
`--components` was used. All quantities are in atomic units.

| Case and driver | Geometry | Dipole | AO operator |
|---|---:|---:|---:|
| Mixed T0, CPU | 3.12e−10 / 1.65e−12 | 4.13e−10 / 7.32e−12 | 4.41e−9 / 3.26e−11 |
| Mixed T1, CPU | 3.06e−10 / 1.68e−12 | 4.57e−10 / 7.31e−12 | 4.44e−9 / 3.26e−11 |
| Close T1, CPU | 9.92e−12 / 1.86e−11 | 4.51e−10 / 3.97e−11 | 3.13e−10 / 2.11e−11 |
| Close T1, `F_CUT_T=.09`, CPU | 1.09e−11 / 1.85e−11 | 5.09e−10 / 4.01e−11 | 3.24e−10 / 2.08e−11 |
| All screened T1, CPU | 3.16e−10 / 5.29e−13 | 5.22e−10 / 2.50e−12 | 4.41e−9 / 2.40e−11 |
| Distant-pair T1, CPU | 3.01e−10 / 1.66e−12 | 4.12e−10 / 7.12e−12 | 4.43e−9 / 3.67e−11 |
| `gross_unordered` T1, CPU | 3.19e−10 / 1.52e−12 | 4.50e−10 / 7.11e−12 | 4.32e−9 / 3.62e−11 |
| Mixed T1, A100, total and triples sum | 1.81e−10 / 2.82e−13 | 5.39e−8 / 8.68e−11 | 1.99e−9 / 1.37e−11 |
| H₂···He T0, A100, total and triples sum | 1.13e−10 / 2.96e−13 | 5.68e−10 / 9.75e−12 | — |

In the mixed trimer, seven preliminary ranks $(4,5,2,2,7,2,5)$
become $(8,11,2,8)$ in the fine stage and $(7,10,2,4)$ in the
scaled stage. The last stage uses multipliers 1.5 and 4 for the first
and last two entries respectively. The triples sum
$-3.01589483359\times10^{-5}$ Eh includes $-5.29294\times10^{-9}$ Eh
from screening and $-1.20852\times10^{-8}$ Eh from the iterative
increment. Their geometry derivatives are $-8.109\times10^{-9}$
and $-1.809\times10^{-8}$ Eh/bohr. Omitting either source is measurable.

In the closer trimer the sole change `F_CUT_T=0.` to `.09` removes
24 of 36 occupied substitution links. The fine T0 stays at
$-0.000393124105672$ Eh. The iterative increment changes from
$8.38283\times10^{-8}$ to $4.11800\times10^{-8}$ Eh, and its dipole
projection from $-2.48533\times10^{-6}$ to $-1.16558\times10^{-7}$
a.u. In the fully screened case $K$ is empty and the preliminary terms
still contribute $-1.28238\times10^{-5}$ Eh. Excluding every fragment
before screening gives zero triples energy, gradient and density.

Across the mixed CPU cases the largest direct versus adjoint difference
on any tested gradient entry was $4.4\times10^{-13}$ Eh/bohr. The AO
density reconstructed from the reference, pairs and triples agreed
within $1.5\times10^{-12}$. The two A100 cases agreed with CPU analytic
total gradients within $1.4\times10^{-13}$ Eh/bohr and dipoles within
$6.6\times10^{-12}$ a.u. The mixed A100 **energy differences** are
less precise. Their raw dipole errors were −9.91e−8, +1.56e−8 and
+8.72e−8 a.u. Smaller steps do not guarantee better accuracy when
subtracting independently converged total energies.

### Independent expanded-space limit

With all domains and ranks expanded, no excluded fragments and
`F_CUT_T=0.`, the iterative energy can be checked against independent
PySCF density-fitted canonical CCSD(T) at every geometry and field.
The table shows absolute energy differences in Eh and analytic versus
canonical finite-difference total derivative errors in atomic units.
The Li 1s orbital stays frozen in both calculations.

| System | Total energy | Triples energy | Geometry | Dipole |
|---|---:|---:|---:|---:|
| H₂···He | 2.22e−14 | 1.68e−16 | 9.59e−13 | 8.94e−11 |
| (H₂)₃ | 5.14e−13 | 3.74e−15 | 1.96e−11 | 6.51e−12 |
| Close (H₂)₃ | 5.13e−13 | 1.11e−14 | 1.38e−11 | 6.30e−11 |
| H₂···LiH | 1.09e−12 | 8.10e−14 | 1.09e−11 | 1.34e−10 |

For H₂···LiH the largest discrepancies against re-solving the **local**
energy were $3.54\times10^{-9}$ Eh/bohr, $1.22\times10^{-8}$ a.u.
for the dipole and $7.44\times10^{-9}$ for the AO projection. The
canonical AO difference was $7.05\times10^{-11}$. These values put
the finite-difference noise in perspective.

## Native ORCA 7.0.0 controls

The [archive](../benchmarks/data/dlpno_fragment_triples_orca.json)
contains 108 energies. Each of four models has T0, iterative with
`TCutIter 0.0` and iterative with the native per-triplet stopping
criterion. Each series has a central geometry, four geometric
displacements and four uniform fields. All use `NoRI NoCOSX` for
RHF, def2-SVP/C for correlation, `TCutPairs 0.0`,
`TCutPNO=TCutPNOSingles=TCutTNO=1e-14`, `TCutDO=TCutMKN=1e-12`,
`TNOSCALES=TNOSCALEW=1`, `STol=1e-10` and `TriTolE=1e-12`.
Native `TCutTNO 0` would choose an automatic threshold. The generator
checks 39 total PNOs and rank 13 for H₂···He, 162 total PNOs and
rank 27 for both trimer geometries.

`NoTriplesFragments 1, 2` explicitly lists discarded fragment patterns
111, 211, 221 and 222 in the ORCA output. The first two fragments are
each H₂ with one occupied orbital. The possible 111 and 222 spatial
triplets were already absent. The selection therefore reduces seven
triplets to five. The native settings table for this calculation omits
`TCutIter` and `TCutFock`. Their printed values are left null in the
archive. Both input decks and both actual energy series were checked.

Holding all other input lines fixed isolates the stopping criterion.
With no exclusion the native settings table gives `TCutIter=1e-3` by
default and `0` on request. For each row the unscaled and truncated
T0 contributions agree at the displayed precision and T0 is unchanged
by this switch. Values are in Eh. The last column subtracts the
Electrolites iterative correction including its T0 base.

| Model | Native T0 | Native T1, default stop | Native T1, zero stop | Zero stop minus Electrolites |
|---|---:|---:|---:|---:|
| H₂···He | −0.000014949947 | −0.000014948394 | −0.000014948497 | +1.33e−13 |
| (H₂)₃ | −0.000055408513 | −0.000055403812 | −0.000055405306 | +1.02e−12 |
| (H₂)₃ excluding 1, 2 | −0.000009115619 | −0.000009110817 | −0.000009111497 | −2.18e−13 |
| Close (H₂)₃ | −0.000860268491 | −0.000861079063 | −0.000861079308 | +4.16e−13 |

The expanded trimer offers an independent canonical check of the
$1.494\times10^{-9}$ Eh shift. The small difference comes from the
requested stopping policy. The experiment does not identify ORCA's
internal update algorithm. Across all displaced points the iterative
total minus the native $(T)-(T0)$ increment reproduces the separately
requested T0 total within $1.1\times10^{-12}$ Eh. The following table
gives the native **total** extrapolated derivative minus the analytic
Electrolites result. The native energies are printed to 12 decimals,
so differences at the last few digits after division by a small step
should not be overinterpreted.

| Model | T0 geometry | T0 dipole | T1 geometry, zero stop | T1 dipole, zero stop |
|---|---:|---:|---:|---:|
| H₂···He | +1.1e−10 | +7.3e−10 | −4.6e−10 | −2.2e−9 |
| (H₂)₃ | −6.7e−10 | +4.0e−11 | −1.2e−9 | +1.9e−10 |
| (H₂)₃ excluding 1, 2 | −3.9e−10 | +5.0e−9 | +2.5e−10 | +9.4e−10 |
| Close (H₂)₃ | +6.4e−10 | −8.7e−10 | −3.4e−10 | +4.9e−9 |

The native total energies at zero iteration cut still differ from
Electrolites by up to $1.62\times10^{-9}$ Eh. The measured triples
terms account for at most $1.03\times10^{-12}$ Eh of those differences.
These controls cover expanded ranks only.

## CPU cost and reproduction

The four-operand overlap transformation of a triples amplitude
previously evaluated a direct six-index sum on each CPU tangent
matrix-vector product. For this fragment path, NumPy plans the
three successive contractions. The cost at common rank $r$ is
$O(r^4)$ instead of $O(r^6)$. The CC doubles contribution
$Q_{qac}T_{cd}Q_{qbd}$ uses the same planning option. The table
compares the original sums with the planned contractions on random
dual-valued tensors, NumPy 2.3.5, one host thread on an A100 node,
three repeats and median wall times. These are individual contractions.
The error column is the maximum absolute value or tangent difference
over both contractions.

| Rank | Triple overlap, original / planned ms | CC doubles, original / planned ms | Error |
|---|---:|---:|---:|
| 9 | 13.61 / 0.80 | 1.03 / 0.45 | 4.95e−15 |
| 13 | 158.26 / 0.74 | 5.61 / 0.86 | 8.00e−15 |
| 17 | 877.35 / 0.87 | 19.04 / 0.73 | 8.22e−15 |

From a checkout with the scientific dependencies installed, use
a fresh scratch directory for the native calculations. Omitting
`--orca` parses and verifies the saved inputs and outputs.

```bash
python -m pytest -q tests/test_dlpno_fragment_triples.py
python -m benchmarks.dlpno_fragment_triples mixed --level t0 --components
python -m benchmarks.dlpno_fragment_triples mixed --level t1 --components
python -m benchmarks.dlpno_fragment_triples mixed --level t1 --driver gpu
python -m benchmarks.dlpno_fragment_triples close --components
python -m benchmarks.dlpno_fragment_triples cut --components
python -m benchmarks.dlpno_fragment_triples lih --canonical
python -m benchmarks.dlpno_fragment_triples trimer --modes geometry electric --canonical
python -m benchmarks.dlpno_fragment_triples exclude --modes geometry electric
python -m benchmarks.dlpno_fragment_triples_orca "$SCRATCH/triples-series" --suite \
    --orca "$ORCA_PATH/orca" --output triples-orca.json
```

```python
from benchmarks.dlpno_fragment_triples import contraction_check

for rank in (9, 13, 17):
    print(rank, contraction_check(rank))
```
