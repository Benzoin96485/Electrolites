# F07. Class H in separated methylene and water fragments

[Local FIC-NEVPT2](M5_DLPNO_NEVPT2.md) includes two diagnostics motivated by
ORCA 7.0.0 comparisons. For this version and these inputs we find strong
evidence of two distinct problems in the reported local H ($V_{ijab}$)
energy. The canonical RI-FIC energies agree with independent calculations.
The observations below concern numerical outputs. They do not identify
an internal ORCA code path.

* A large negative excursion in the iterated term requires both a
  restricted PAO domain and a screened H pair list in the six-atom
  example. For four orientations and four separations its occurrence
  follows incomplete coverage of extended diagonal PAOs by the other H
  domains. The projected energy can fall well below a lower bound, and
  changes if the two fragments are exchanged in the input.
* With H pair screening disabled, another, much smaller energy difference
  tracks the **sum of the initial energies of pairs losing every PNO**.
  The reported PNO corrections already contain this contribution.
  Varying the PNO threshold separates this effect from domain coverage.

No empirical energy adjustment is applied. For comparisons at large
separation, inspect `diagonal_pao_additions`, `zero_rank_h`, the projected
energy, each correction and the true solver residuals. Repeat with
`t_cut_doij=0`, then with `t_cut_pno=0` if affordable. Use
`canonical_ri_limit` for a global RI control at the same orbitals.
An [ordered projection check](M5_DLPNO_NEVPT2_H_TILED.md) also solves
the projected equations with both hole orders, rotated PNO spaces and
an independently rebuilt source up to the 81-atom case.

## Minimal reproduction

All calculations below use neutral singlet CAS(2,2), one root, one frozen
1s orbital per heavy atom, def2-SVP and def2/JK for both RIJK and the
correlation fit. Here is the complete `x9.5` input for `Projection`.

```text
! def2-SVP def2/JK conv RIJK TightSCF FrozenCore Bohrs
%maxcore 2300
%casscf
 nel 2
 norb 2
 mult 1
 nroots 1
 MaxIter 100
 PTMethod DLPNO_NEVPT2
 PTSettings
  TCutMKN 0
  TCutPNO 0
  LMP2TolE 1e-11
  LMP2TolR 1e-10
  MaxIter 100
 end
end
* xyz 0 1
 C 0.000000000000 0.000000000000 0.000000000000
 H 0.000000000000 1.946417908302 -1.001554846019
 H 0.000000000000 -1.870828863319 -1.058246629756
 O 17.952398183368 0.000000000000 0.000000000000
 H 19.382920859664 1.107379508995 0.000000000000
 H 16.521875507072 1.107379508995 0.000000000000
*
```

This leaves the PAO and pair DOI thresholds at 0.01 and $10^{-5}$.
`ProjectionAll` adds `TCutDOij 0`. `CompletePAO` adds `TCutDO 0` to
`Projection`. `Full` adds both. `ProjectionDIIS` changes only `LevelShift`
from 0.2 to 0 and `MaxDIIS` from 7 to 10. The CASSCF reference is
−114.81290235737 Eh. RI-FIC gives $E_H=-0.254953543328$ Eh.

| Control | ORCA H projected (Eh) | Independent H projected (Eh) | Skipped H / 21 |
|---|---:|---:|---:|
| Projection | −0.326192303874 | −0.254953168779 | 8 |
| ProjectionDIIS | −0.326192303864 | −0.254953168779 | 8 |
| CompletePAO | −0.254953168807 | −0.254953168779 | 8 |
| ProjectionAll | −0.254953543343 | −0.254953543315 | 0 |
| Full | −0.254953543343 | −0.254953543315 | 0 |
| Projection, water first | −0.318419478176 | −0.254953168779 | 8 |
| ProjectionAll, water first | −0.254953543343 | −0.254953543315 | 0 |

The PNO corrections vanish. Where eight pairs are skipped, the dipole
correction is −0.346880 μEh. The first shifted H update in `Projection`
is −0.281084543795 Eh in ORCA and −0.252574464524 Eh independently.
For `CompletePAO` those values are −0.252574464546 and −0.252574464524
Eh. `Projection` reaches a printed RMAX of $5.9\times10^{-11}$ at step 40.
Changing DIIS and level shift leaves the excursion intact. The mismatch
is already present at the first update.

For `swap-x9.5`, move the final three atoms ahead of the first three,
without changing any coordinates. The largest deviation from unity in
the singular values of the frozen, unfrozen inactive and active overlap
blocks is below $10^{-9}$ after permuting the AOs. ORCA changes the
`Projection` energy by +7.772826 mEh while its RI-FIC and `ProjectionAll`
H energies agree to the printed 12 decimals. The two independent local
solutions agree within $10^{-11}$ Eh.

The effect is also visible with ordinary PNO and fitting cutoffs. The
default **total** H energy at 9.5 Å is −0.326066712442 Eh. Changing only
`TCutMKN` or only `TCutPNO` to zero gives −0.326191274157 or
−0.326068308676 Eh. Changing only `TCutDOij` or only `TCutDO` to zero
gives −0.254898161464 or −0.254897982410 Eh. At 8 Å increasing
`TCutDOij` from $10^{-8}$ to $10^{-7}$ removes six H pairs. The ORCA H
energy jumps from −0.254897180061 to −0.298105850184 Eh. The local
solver gives −0.254897131249 Eh at the upper cutoff.

## What the pair list predicts

The [separation suite](../benchmarks/dlpno_nevpt2_water_cases.py) puts O at
$R\hat n$ in Å for $R=6,7,8,9.5$ and $\hat n$ along $x,y,z$ or the
normalized $(1,1,1)$ direction $u$. The two OH vectors are
$(\pm0.757,0.586,0)$ Å. The generator converts the inputs to bohr.
For each water inactive orbital, count surviving H partners among the
two CH₂ inactive orbitals. The counts below use the local Boys solution.

| Geometry | H pairs skipped | Partner counts on water | ORCA minus local H (mEh) |
|---|---:|---|---:|
| u7.0 | 2 | 1, 2, 2, 1 | less than 0.000001 in magnitude |
| z7.0 | 2 | 2, 2, 0, 2 | −7.739 |
| y8.0 | 4 | 1, 1, 1, 1 | less than 0.000001 in magnitude |
| x8.0 | 6 | 2, 0, 0, 0 | −43.209 |
| x9.5 | 8 | 0, 0, 0, 0 | −71.169 |

For eight of the 16 default geometries at least one count is zero.
In each of those eight, ORCA is more negative by 7.7–71.2 mEh. In
the other eight the largest absolute difference is below
$4\times10^{-11}$ Eh. The skip counts and oriented H tails agree.

For the local solver, let $M_i$ be the raw PAO column set for orbital $i$,
$M_A$ the active union and $N_i$ the retained H partners. The diagonal
space for $ii$ requires $M_i\cup M_A$ because it is also used in class D.
A compressed table formed only from $M_i\cup\bigcup_{j\in N_i}M_j$ could
omit part of this space. `diagonal_pao_additions[i]` lists the missing
indices. At `x9.5` there are 24 such columns per water orbital. We ensure
they are available and check every sparse RI gather against its requested
indices. This is a plausible explanation for the pattern and a useful
implementation guard. It would take additional information about the
vendor's internal intermediates to confirm a specific cause.

## Independent solve and lower bound

[The six-atom check](../benchmarks/dlpno_nevpt2_projected.py) constructs full
MO Coulomb integrals from raw three-centre data and a dense linear solve,
rebuilds the Fock matrix with the spin-summed CAS density and uses all
**ordered** pairs. The trial amplitudes are lifted to the common virtual
space. Each action applies

```math
(A T)_{ij}=F_v T_{ij}+T_{ij} F_v
-\sum_k (F_{ik}T_{kj}+F_{kj}T_{ik})
```

before restriction to the individual pair spaces. With $K_{ij,ab}=(ia|jb)$
solve the projected $AT=-K$ by preconditioned conjugate gradients and sum
$K_{ij,ab}(2T_{ij,ab}-T_{ij,ba})$ over all four indices. This bypasses
the packed spin channels, sparse RI and neighbor links. It uses the local
solver's returned orbitals and pair subspaces. At `x9.5` the full H
energy is −0.2549535433153 Eh and the ordered `Projection` residual
2-norm is $2.59\times10^{-14}$.

A bound needs fewer assumptions about the local spaces. In orthonormal
spin channels write $E_H^\mathrm{full}=-b^T A^{-1}b$ and $A\succeq g I$
with $g=2[\lambda_\mathrm{min}(F_v)-\lambda_\mathrm{max}(F_c)]$.
Removing small off-diagonal entries $\Delta F_c$ perturbs the two-hole
operator by at most $d=2\|\Delta F_c\|_\infty$ in spectral norm. Let
$U$ embed any orthonormal trial subspace, with local source
$U^T b+\delta b$. For $0\le d<g$,

```math
E_H^\mathrm{projected}\ge
-\frac{\left(\sqrt{-E_H^\mathrm{full}}+
                \|\delta b\|_2/\sqrt{g}\right)^2}{1-d/g}.
```

Indeed, restricting the quadratic minimization cannot lower its minimum.
The triangle inequality in the inverse restricted $A$ norm bounds the
effect of the source error by $\|\delta b\|_2/\sqrt{g}$. The perturbed
operator dominates $(1-d/g)U^T A U$. A residual $r$ in a simple source
contraction permits an additional error bounded by
$\|r\|_2\sqrt{-E_\mathrm{floor}/(g-d)}$. This argument covers the
projected energy only. It excludes the PNO and dipole corrections.

In `Projection` the full auxiliary fit gives $\delta b=0$.
Here $g=1.3485866462$ Eh and $d=5.33\times10^{-9}$ Eh, giving a floor of
−0.254953544324 Eh independent of the retained PAO subspaces. ORCA's
iterated H term is 71.24 mEh below this bound for the stated equations.
The dipole tail is five orders of magnitude smaller.

## Pairs with no retained PNO

Let $E^0_{ij}$ be the initial semicanonical PAO energy, summed over both
hole orders for $i<j$. The PNO correction is the initial PAO energy less
the contribution from projecting both source and initial amplitudes.
When the retained rank is zero, the projected term vanishes, so the
correction for that key equals $E^0_{ij}$. Define
$Z=\sum_{\operatorname{rank}(ij)=0}E^0_{ij}$ over explicitly built H
pairs. If the tail is included, $Z$ enters the total once.

Set `TCutDOij 0` and scan `TCutPNO` in `x9.5`. The default auxiliary
domain selection stays enabled. The last column compares only the
iterated term. The two reported PNO corrections agree to
$5\times10^{-13}$ Eh throughout the scan.

| `TCutPNO` | Empty keys | $Z$ (μEh) | ORCA minus local projected H (μEh) |
|---|---:|---:|---:|
| 0 | 0 | 0 | −0.000017 |
| 1e−9 | 0 | 0 | −0.000017 |
| 4e−9 | 0 | 0 | −0.000017 |
| 6e−9 | 2 | −0.063568 | −0.063585 |
| 8e−9 | 5 | −0.173514 | −0.173531 |
| 1e−8 | 5 | −0.173514 | −0.173531 |
| 2e−8 | 8 | −0.351260 | −0.351277 |
| 5e−8 | 8 | −0.351260 | −0.351275 |
| 1e−6 | 8 | −0.351260 | −0.351278 |
| 1e−5 | 8 | −0.351260 | −0.351276 |

With the full auxiliary space (`GlobalRank`, `TCutMKN 0`, `TCutDOij 0`,
`TCutPNO 1e-8`), the independent ordered solver gives
−0.254951947534 Eh. Projecting the initial PAO amplitudes explicitly
gives a PNO tail of −0.257655 μEh and $Z=-0.173510$ μEh. ORCA reports
the same PNO tail and −0.254952121072 Eh for the iterated term. Its
difference from the ordered answer is $Z$ within $3\times10^{-11}$ Eh.
The same relation holds in larger controls.

| Waters | `TCutDOij` | Empty keys | $Z$ (μEh) | ORCA minus local projected H (μEh) |
|---:|---:|---:|---:|---:|
| 8 | 1e−6 | 6 | −0.223283 | −0.223492 |
| 8 | 0 | 149 | −3.101747 | −3.101907 |
| 26 | 0 | 3,351 | −35.462157 | −35.462582 |

This is consistent with a second inclusion of $Z$ in the ORCA iterated
term. The agreement of the printed tails, threshold crossings, explicit
spin sum and the controls with no empty keys are independent checks on
that interpretation. The attribution remains an inference.

## Observations throughout the H iterations

The [iteration replay](../benchmarks/dlpno_nevpt2_diis_h.py) uses the
[same six-atom cases](../benchmarks/data/dlpno_nevpt2_separation_orca7.npz)
and [all 2,063 H iteration lines](../benchmarks/data/dlpno_nevpt2_h_iterations_orca7.json.gz)
from their 79 DLPNO calculations. The 18 RI-FIC jobs in the separation
suite provide the occupied spans. These are additional observables from
the original runs. The replay uses the [local DIIS solver](M5_DLPNO_NEVPT2_DIIS.md)
with energy and Euclidean residual thresholds of $10^{-11}$. At each
step the ORCA `ELMP2` is compared with the updated linear contraction.
`RMAX` is compared with the maximum direct component before that update.

Classify the jobs by the locally computed active PAO coverage and PNO
ranks before inspecting any printed ORCA energy. At update $k$ write
$\Delta_k=E_k^\mathrm{ORCA}-E_k^\mathrm{local}$ for the projected
energy. The range is $\max_k\Delta_k-\min_k\Delta_k$ within a job.

| Local space | Jobs | Printed updates | Largest $\lvert\Delta_k-Z\rvert$ (Eh) | Largest range (Eh) |
|---|---:|---:|---:|---:|
| No additions, no empty keys | 31 | 403 | 3.70e−11 | 6.44e−12 |
| No additions, some empty keys | 9 | 111 | 2.82e−11 | 6.36e−12 |
| Missing PAOs in the H partner union | 39 | 1,549 | Diagnostic only | Diagnostic only |

The first two rows compare every printed update. The residual maxima
also agree to the two displayed significant digits within rounding.
For example, at `x9.5` and `TCutPNO 8e-9`, five empty keys yield
$Z=-1.73513712\times10^{-7}$ Eh. The first and final projected
differences are $-1.73525533\times10^{-7}$ and
$-1.73530976\times10^{-7}$ Eh. A near-constant offset from the first
step, alongside the already matching PNO tail, strengthens the
interpretation of an extra energy contribution. The solver does not
add this offset to its answer.

For all 39 coverage warnings the **initial residual already differs**.
ORCA reports 0.037 to 0.067, compared with 0.008996 to 0.008998 locally.
No H pair has zero retained rank in these jobs. At `x8.0`, changing
`TCutDOij` from $10^{-8}$ to $10^{-7}$ changes the printed initial
`RMAX` from 0.0090 to 0.041, while both local maxima round to
0.0089964. The projected discrepancy after one update changes from
$-1.62\times10^{-11}$ Eh to −18.91 mEh. For `x9.5` both `Projection`
and `ProjectionDIIS` have an initial `RMAX` of 0.041, and the changes
in shift and history length leave the final discrepancy at −71.24 mEh.
These data locate the onset before any extrapolation from previous
vectors. They leave the internal cause of that residual difference open.

## Size series

The [cluster generator](../benchmarks/dlpno_nevpt2_water.py) adds water
molecules at successive sites of a slightly displaced 5.1 Å cubic
lattice. These are computational controls without geometry optimization.
Each row compares ORCA's local default with its own RI-FIC control
on the same CASSCF reference. The percent column is
$100(E_H^\mathrm{local}/E_H^\mathrm{FIC}-1)$ for ORCA. The final column
is the largest absolute local minus RI-FIC difference in classes A–G.

| Waters | Atoms | RI-FIC H (Eh) | ORCA local H (Eh) | Change (%) | Electrolites local H (Eh) | Max A–G (μEh) |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 12 | −0.657265050 | −0.657097338 | −0.026 | −0.657097338 | 1.75 |
| 8 | 27 | −1.663080236 | −1.662627351 | −0.027 | −1.662627351 | 3.09 |
| 12 | 39 | −2.467526408 | −2.474418998 | +0.279 | −2.466847356 | 3.25 |
| 16 | 51 | −3.271953067 | −3.278601315 | +0.203 | −3.271046899 | 3.33 |
| 23 | 72 | −4.680432713 | −5.017357185 | +7.199 | −4.679125894 | 3.59 |
| 24 | 75 | −4.881781964 | −5.287286068 | +8.306 | −4.880416913 | 3.58 |
| 26 | 81 | −5.284352168 | −5.828716634 | +10.301 | −5.282871965 | 3.53 |

At 23 waters the ordered tensor would have 1,837,322,496 entries, below
$2^{31}$. Its size alone cannot explain the excursion. The six-atom
controls also exclude a minimum size near that threshold.

### Checks on the 81-atom reference

* There are 268 electrons and 27 frozen cores. ORCA prints last frozen
  orbital 26, zero based. The remaining space comprises 106 inactive,
  two active and 513 virtual orbitals. The 648 AO and 3,049 fitting
  functions use the same orbital and auxiliary bases in each comparison.
  The smallest AO overlap and auxiliary metric eigenvalues are 0.02872
  and $8.01\times10^{-6}$. The shortest interfragment and heavy-atom
  distances are 3.303455 and 4.985782 Å.
* The CASSCF gradient converges, with $E_0=-2013.83817484130$ Eh.
  Each fragment has about one orbital's worth of frozen-core population.
  The two active CH₂ Mulliken populations are 0.999928 and 0.999956.
  Unfrozen inactive Boys localization puts two orbitals on CH₂ and
  four on each water. The smallest dominant fragment population is
  0.999888. The [bound driver](../benchmarks/dlpno_nevpt2_bound.py)
  checks the geometry, metrics and populations during replay.
* Restoring the metric of the exported occupied span and solving CASCI
  independently changes $E_0$ by −2.72 nEh. ORCA RI-FIC gives
  $E_2=-5.324904990709$ Eh. The CPU semicanonical solver gives
  −5.324904994087 Eh. The separate GPU blocked FIC implementation
  gives −5.324904994083 Eh. All individual A–G errors are below
  $10^{-12}$ Eh.

### Local terms at 81 atoms

ORCA reports $E_2=-5.869272933841$ Eh with the default H energy
−5.828716633970 Eh. Electrolites gives −5.323426287670 Eh for
$E_2$. Both skip 4,196 of 5,671 H pairs. In the local solution, 33
diagonal PAO domains need additional columns beyond the H partner union.

| Default H contribution | ORCA (Eh) | Electrolites (Eh) |
|---|---:|---:|
| Projected | −5.828565105899 | −5.282720451550 |
| Dipole | −0.000129238227 | −0.000129238227 |
| PNO | −0.000022289845 | −0.000022275721 |
| Sum | −5.828716633970 | −5.282871965497 |

The local RI source error in the bound is evaluated by rebuilding
the raw local factors and the global whitened factors and taking the
difference $\Delta K$ in each returned H domain. The spin-adapted
squared norm is
$\sum_{i\le j}(2-\delta_{ij})\sum_{ab}\Delta K_{ab}
(2\Delta K_{ab}-\Delta K_{ba})$. The sum covers 131,152 packed
matrix entries. Here $g=1.206996$ Eh, $d=0.00015144$ Eh and
$\|\delta b\|_2=0.01955834$ Eh, yielding a floor of −5.367190 Eh.
The local residual margin is $4.1\times10^{-11}$ Eh. The ORCA
projected energy is 0.4614 Eh below the floor obtained for this model.
The measured source change is specific to our spaces. The six-atom
full-fit bound avoids that qualification.

`TightPNO` gives −5.828766917668 Eh for ORCA H. Tightening only
`TCutMKN` to $10^{-6}$ gives −5.830724961916 Eh. `TCutDOij 0`
restores −5.282917537646 Eh and $E_2=-5.323473837351$ Eh. The
remaining H difference is accounted for by the zero-rank diagnostic
above within 0.43 nEh.

### Separate checks on D and E

The local D equation retains every key in these runs. ORCA also applies
a D screen, with 78 of 106 skipped at 26 waters. The D difference
is +1.978 μEh there and below 2.65 μEh in magnitude in this series.

The [single-hole diagnostic](../benchmarks/dlpno_nevpt2_single_hole.py)
rebuilds the D sources from dense RI and takes the returned PNO
subspaces $U_i$. For each internal root $r$ the matrix block is

```math
A_{ij}^{(r)} =
\delta_{ij} U_i^T (F_v+\omega_r I)U_i
-F_{ij} U_i^T U_j.
```

The check diagonalizes the full matrix after applying the same
off-diagonal Fock threshold. It enumerates subsets with the printed
number of skipped orbitals and compares the retained energy including
its PNO correction with the reported energy minus its dipole tail. It
does not use those energies in the local solver. For the six-atom
systems the enumeration covers every subset of that size. For eight
waters the search is restricted to the 28 ways to remove all orbitals
on two waters.

| System | Holes omitted | Best retained error (Eh) | Next error (Eh) | ORCA tail (μEh) |
|---|---:|---:|---:|---:|
| x7.0 | 1 | 5.97e−13 | 1.31e−7 | −0.077958 |
| y7.0 | 4 | 2.49e−13 | 2.34e−3 | −0.011441 |
| u7.0 | 4 | 2.41e−14 | 2.34e−3 | −0.000094 |
| x8.0 | 4 | 5.42e−13 | 2.34e−3 | −0.000012 |
| x9.5 | 4 | 4.36e−13 | 2.34e−3 | 0.000000 |
| 8 waters | 8 | 8.29e−13 | 3.23e−7 | −2.145457 |

In `x7.0` the best match omits the water orbital farthest from CH₂.
The other four six-atom cases omit all four water orbitals. This
evidence isolates the D discrepancy to screening and its correction.
The [mass and domain controls](M5_DLPNO_NEVPT2_D.md) constrain the
virtual space in the D estimate and identify an origin dependence.
The exact ORCA selection rule and full D correction remain unresolved.
The same study includes an isolated He orbital with both cross pairs
screened and a reproducible ORCA 7.0.0 failure in H.

Keeping all D keys also gives smaller absolute D deviations from the
common RI-FIC reference in these tests. At `x8.0` the default local
and ORCA deviations are +0.002 and +0.437 μEh respectively. At 8, 12,
16, 23, 24 and 26 waters the local deviations range from +0.645 to
+0.673 μEh. ORCA's range from −1.994 to −0.759 μEh. These are net
effects of all approximations in D. They support retaining the explicit
D solve here without implying a general accuracy ordering.

For E, taking absolute values before the sum over internal roots
missed one screening decision in each of the 16-, 23- and 24-water
controls. At 16 waters the old test returned 1.001807 μEh and the
oriented estimate was −0.337268 μEh. The direct SC quotient evaluated
on the positive dipole estimates is 0.999684 μEh. The phase-independent
[Gram matrix bound](M5_DLPNO_NEVPT2.md#class-screening) gives
0.999793 μEh and recovers that direction at the 1 μEh threshold.
This comparison does not uniquely determine the vendor test.

## Replay

Use `python benchmarks/dlpno_nevpt2_diis_h.py` for the H trajectory
comparison. Its `--extract` accepts the raw separation directory,
rechecks the reference and writes `h_iterations.json.gz` there.
`--run-orca NEW_SCRATCH_DIRECTORY` regenerates the separation suite.

The four archives contain the occupied orbitals in lossless NumPy arrays,
JSON metadata, energies, screening counts, tails and H iteration summaries.
They use `allow_pickle=False`. The extractor checks the inputs, frozen,
inactive and active spans, the CASSCF solution, fittings, sums and the
final H residual. The replay restores the occupied metric in that order,
completes the virtual space and solves RI-CASCI anew. Its reference
tolerance is $\max(10^{-9},2\times10^{-12}|E_0|)$ Eh to allow for
accumulated roundoff from text orbital exports.

| Suite | Stored energy records | Systems |
|---|---:|---|
| [separation](../benchmarks/data/dlpno_nevpt2_separation_orca7.npz) | 97 | 16 geometries and two permutations |
| [water](../benchmarks/data/dlpno_nevpt2_water_orca7.npz) | 7 | 3 and 8 waters |
| [sizes](../benchmarks/data/dlpno_nevpt2_sizes_orca7.npz) | 8 | 12, 16, 23 and 24 waters |
| [water81](../benchmarks/data/dlpno_nevpt2_water81_orca7.npz) | 5 | 26 waters |

`diagnostic comparisons` are counted separately from matching energies.
They test the observed discrepancy, unaffected classes and controls.
Failure to see the documented behavior in these archived data raises an
error. For another ORCA version, generate a separate dataset and inspect
the diagnostics before drawing comparisons.

```sh
python benchmarks/dlpno_nevpt2_presets.py --suite separation
python benchmarks/dlpno_nevpt2_projected.py
python benchmarks/dlpno_nevpt2_single_hole.py
python benchmarks/dlpno_nevpt2_presets.py --suite water
python benchmarks/dlpno_nevpt2_presets.py --suite sizes --memory 8500
python benchmarks/dlpno_nevpt2_presets.py --suite water81 --memory 8500
python benchmarks/dlpno_nevpt2_bound.py --suite water
python benchmarks/dlpno_nevpt2_bound.py --suite water81 --memory 8500
CONTRACT_ENGINE=cupy python benchmarks/dlpno_nevpt2_bound.py --suite water81 --gpu --memory 8500
```

The final command evaluates the global control with the separate GPU
FIC solver, using eight-hole blocks for H and limiting the GPU4PySCF
three-centre auxiliary batches to 512. The latter avoids exhausting
40 GB of device memory with the CuPy contraction engine. The bound
and local equations remain on the host. Give the 81-atom replays ample
scratch and host RAM. The memory setting is an array budget in MB.
To regenerate an archive with ORCA 7.0.0 and `orca_2mkl` on PATH, append
`--run-orca /path/to/new/scratch/directory` to the corresponding
`dlpno_nevpt2_presets.py` command. `--write-only` stops after extraction.

### Independent RIJK calculation from scratch

The same geometries can be used without any exported orbitals.

```sh
python benchmarks/dlpno_nevpt2_water.py 0 1 3 8 --presets LoosePNO NormalPNO TightPNO --canonical --compare-fit
python benchmarks/dlpno_nevpt2_water.py 26 --memory 8500 --presets NormalPNO TightPNO --canonical --compare-fit
```

This uses RI-RHF orbitals and RI-CASCI. At 81 atoms the reference
energy is −2013.8246552371 Eh. These orbitals differ from the optimized
CASSCF reference above. All comparisons in the following table hold
the RHF-derived orbitals fixed. Times in seconds use four BLAS and
OpenMP threads on a shared CPU node, excluding 331 s for RHF/CASCI.

| Method | $E_2$ (Eh) | Time (s) | H matrix entries | Transformed RI entries |
|---|---:|---:|---:|---:|
| Complete RI-FIC | −5.337740248080 | 92.37 | 1,492,431,399 streamed | 169,585,380 |
| NormalPNO | −5.336353754901 | 39.72 | 130,816 | 8,131,052 |
| TightPNO | −5.336392571312 | 38.97 | 154,520 | 9,256,688 |

Both local runs kept 1,456 of 5,671 H pairs. The dense one-index RI table
would have 213,381,216 entries. With `t_cut_mkn=0` and otherwise NormalPNO
controls, reusing the global reference factors and rebuilding the RI
factors gave −5.337681757405 Eh in 44.09 and 77.56 s respectively.
The largest class difference was $8.9\times10^{-16}$ Eh. Timings depend
on shared-node load. The storage counts exclude the input fit, solver
vectors and temporary arrays.
