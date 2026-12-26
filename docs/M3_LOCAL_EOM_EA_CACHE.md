# Sharing projected EA-EOM particle factors

[Implementation](../electrolites/_local_eom_ea_cache.py) · [CPU tests](../tests/test_local_eom_ea_cache.py) · [Device tests](../tests/test_local_eom_ea_cache_gpu.py) · [Benchmark](../benchmarks/local_eom_ea_cache.py) · [Data](../benchmarks/data/local_eom_ea_cache.json)

Expanding the NH₂ attachment domains to meet a two-sided residual
target of 0.005 Eh retained **1,787 of 1,843** α-sector coordinates
and **2,052 of 2,110** β-sector coordinates. In the original layout
the β operator occupied 4.05 MB, including 2.51 MB of separately rotated
particle integrals. Sharing those integrals reduces the operator to
2.03 MB. The orbital frames, strong pairs, amplitudes, attached states
and convergence test stay fixed.

## Use

Given a completed open-shell DLPNO calculation, construct a projected
EA action and optionally release the host setup.

```python
from electrolites import local_ueom_pair as pair

ref = pair.from_dlpno(solver, missing='mp2')
space = ref.local_space('beta', sector='EA')
p = pair.Problem(ref, 'EA', mode='projected', ea_cache='auto',
                 tile=32, backend='cpu')
p.prepare(space)
print(p.ea_cache_info, p.action_bytes)
p.release_intermediates()
roots = p.solve_local(space, 2, method='davidson', max_space=60)
print(roots.energies, roots.projected_residual)
```

Use `local_eom_pair` and `ref.local_space('EA')` with RHF. The two
RI classes `local_eom_ri.Problem` and `local_ueom_ri.Problem` take the
same `ea_cache` parameter without a `mode` option. The pair classes
keep the `direct` CPU default. Only projected EA problems allow
explicit selection of the following storage policies.

* `auto` is the default for projected EA. It reuses identical frames,
  omits zero outer products and chooses shared RI factors on large
  particle legs when this saves storage.
* `compact` removes the automatic work limit. It can spend substantially
  more time on the ladder and require larger temporary matrices.
* `local` preserves the earlier layout for comparisons, including
  existing spin-specific sharing on complete dense UHF references.

Use `backend='gpu'` to run the projected action on the device. The
diagonal, Davidson trial vectors and convergence tests remain on the
host. `release_intermediates()` discards the host dressing. A full
residual evaluation or a new projection can regenerate it. Preparing
a different space replaces the old operator and updates the counts.
Treat references and spaces as read only.

## Equivalence and storage

Let \(C_s^P\) be a dressed particle RI factor in the active virtual
basis of spin \(s\), with \(A\) auxiliary labels \(P\). On a hole of
spin \(t\), let \(Q\) and \(R\) be the two real orthonormal frames.
The ladder on the reduced trial matrix \(X\) is

\[
\sum_P (Q^T C_s^P Q)\, X\, (R^T C_t^P R)^T
= Q^T \left[\sum_P C_s^P (Q X R^T) (C_t^P)^T \right] R .
\]

Either leg can be lifted separately by leaving the opposite factor
projected. The transpose replaces each \(C\) with \(C^T\). In the
restricted square the two frames coincide. In an equal-spin wedge
the shared transformation preserves antisymmetry, so expanding the
independent lower triangle and packing the output once preserves
the original determinant metric. In the mixed-spin rectangle each
leg can independently use a shared factor. The reduced diagonal
uses the projected factor diagonals and subtracts the exchange
product for equal spins. Shared factors are projected in auxiliary
tiles for this step.

For a frame of rank \(k\) in \(v\) active virtuals, a projected
factor takes \(Ak^2\) doubles. Sharing costs \(v k\) doubles for
the rotation and a one-time \(A v^2\) doubles per spin. The planner
sums positive \(Ak^2-vk\) over **distinct eligible frame objects**
of one spin. It lifts these legs only if that sum exceeds \(Av^2\),
or exceeds zero when the original factor is already resident for
a complete dense UHF block. Identical local frame objects can also
reuse a projected factor. Numerically similar frames are kept
separate. No singular-value or amplitude threshold enters the plan.

Under `auto` each lifted leg must satisfy \(v^3 \le 2 k^3\).
For a rectangular \(k\times l\) ladder the two products scale as
\(A(k^2l+kl^2)\). With this rule the corresponding leading product
count grows by at most a factor of two. Rotation cost, tile packing,
memory traffic and kernel launch overhead are outside that bound.
For CPU blocks where both input dimensions are at least 24,
`auto` and `compact` combine each auxiliary tile into two larger
matrix products. The first joins the auxiliary and output particle
indices, and the second sums over both the auxiliary and input
particle labels. The 24-orbital crossover is an implementation
heuristic. The GPU path retains batched products over auxiliaries.

On the GPU, `auto` and `compact` group hole-to-hole links by both
particle ranks and the wedge flag. Each source and target group
contains at most \(\lfloor\sqrt{\texttt{tile}}\rfloor\) holes. This
bounds a matrix-product batch by `tile` links without padding ranks.
The transpose exchanges source and target groups and transposes
each coefficient matrix. The spin algebra and triangular packing
are unchanged. `ea_cache_info.links` counts the original links and
`link_batches` the planned groups. Coalescing changes array boundaries
while preserving the total number of stored coefficients.

If the host cannot allocate a combined block, preparation keeps the
unbatched links. If temporary device allocation fails during a batch,
the action splits the larger hole dimension in two and retries before
writing any contribution from that batch. A single-link failure is
reported to the caller. Should the projected operator itself exhaust
device storage during preparation, `auto` emits a warning and tries
`compact` once on the same device. Inspect `ea_cache_info.policy` for
the actual layout. Explicit layouts and a second allocation failure
propagate the error. There is no change in numerical precision, active
space or backend. These fallbacks do not cover unrelated allocations.
Setting `tile=1` disables link grouping and minimizes auxiliary tiles.
[The tests](../tests/test_local_eom_ea_cache.py) inject temporary
allocation failures in the batch product and compare both directions
after subdivision to unbatched results.

For a row vector \(x\), the correlation part of the ladder contributes
\((x G^T)D\) in the original projected occupied-pair coordinates,
and \((x D^T)G\) on the transpose. A row vanishing identically in
either factor has zero contribution to both maps. The correlation
product omits these rows. Singles couplings use the full projected
strips. The cache retains even tiny nonzero amplitudes. Exact zero
removal is useful for `missing='zero'`, especially
on separated fragments. Repeated RHF frames reuse both factors.
A dense UHF reference with two complete legs retains the existing
full-frame reduction of the correlation part. The pair algorithms
continue to read ground amplitudes in occupied strips.

`ea_cache_info` reports uses of spin legs and how many use the
original active-space factor. It counts one leg per restricted
square or same-spin wedge and two per unlike-spin rectangle.
An identity frame reused eight times can therefore have `shared=0`
and still store just one copy of the projected factor. The factor,
rotation and correlation byte counts each count duplicate arrays
once by identity. `action_bytes` includes the remaining projected
links, single couplings, packed indices and the host diagonal.

The common \(A v^2\) factor can reduce repeated \(A \sum_j k_j^2\)
storage. Mixed links, singles couplings and occupied-pair factors
still limit capacity. Full-rank projected correlation blocks can
reach the size of a global doubles tensor. Use the direct pair
solver when its strip memory bound is essential. All policies solve
the same [projected fixed-amplitude model](M3_LOCAL_EOM_EXTERNAL.md).
This change supplies no new excitation-selection approximation or
equivalence claim about ORCA.

## Reproduction and controls

Use three CPU threads for PySCF, BLAS and OpenMP. From a checkout
containing the [pair controls](../benchmarks/data/local_eom_pair.json),
[spin controls](../benchmarks/data/local_ueom_pair.json) and
[charged trajectories](../benchmarks/data/local_eom_external.json),
run the commands below. Supplying `--out FILE` writes a fresh report.

```bash
python -m benchmarks.local_eom_ea_cache
python -m benchmarks.local_eom_ea_cache --case water4 nh2_2w
python -m benchmarks.local_eom_ea_cache --gpu
python -m benchmarks.local_eom_ea_cache --gpu --case water4 nh2_2w
```

The controls use def2-SVP and def2-SVP-RI. H₂O is the archived
\(T_\mathrm{CutPNO}=10^{-5}\) calculation with MP2 completion.
The NH₂ monomer uses the recorded stationary QRO frame and MP2
completion. The dimer uses restricted Boys orbitals and omits weak
pairs. Both trajectories reproduce the archived initial and selected
EA domains with the original storage policy before comparing the same
space across all policies. The dimer identity case restores every
excitation at the fixed ground amplitudes. Larger chains omit weak
pairs and reuse the existing restricted and checked-minimum QRO
protocols. They retain substantial omitted-space residuals and test
computational cost at fixed truncation.

The benchmark rebuilds each operator three times on an existing
pair reference and reports median construction time through
`prepare`. CuPy is initialized before timing. `first_s` measures
the first forward and transpose applications to a pair of random
rows after releasing setup. `repeat_s` is the median time for seven
additional such cycles. Device measurements synchronize the stream
and include trial and result transfers. Each case independently
resolves two roots and checks the residuals of the original CPU
eigenvectors on both sides. CPU `traced_peak` and `traced_retained`
come from a separate preparation with `tracemalloc`. They exclude
preexisting arrays and untraced native allocations. GPU `device`
counts distinct resident arrays. `pool` and `pool_after` measure the
change in live CuPy pool bytes after preparation and repeated calls.
These omit cached free blocks, CUDA context costs and native workspaces.

## Fixed-space results

The [archive](../benchmarks/data/local_eom_ea_cache.json) records PySCF
2.13.0 and CuPy 14.0.1 on an NVIDIA A100-SXM4-80GB. Among the 11 spaces,
three layouts and two backends, the largest differences from the
original CPU action are 1.07e-14 for random rows, 1.78e-15 Eh for the
diagonal and 9.77e-15 Eh for the two energies. The maximum normalized
residual on either side of a control eigenpair in the retained space is
1.67e-9 Eh. These checks measure equivalence at fixed truncation.

Storage is in decimal MB. Each triple lists `local / auto / compact`.
The action includes the host diagonal. Device data, live pool bytes and
link counts refer to `auto`.

| Case | Retained / full | Action MB | Device MB | Live pool MB | Links → batches |
|---|---:|---:|---:|---:|---:|
| H₂O | 981 / 1463 | 1.32 / 1.23 / 0.96 | 1.22 | 1.23 | 16 → 4 |
| NH₂ α initial | 1063 / 1843 | 2.11 / 1.55 / 1.29 | 1.54 | 1.56 | 49 → 25 |
| NH₂ α selected | 1787 / 1843 | 3.58 / 1.87 / 1.87 | 1.86 | 1.88 | 49 → 16 |
| NH₂ β initial | 1241 / 2110 | 2.43 / 1.66 / 1.40 | 1.65 | 1.67 | 49 → 25 |
| NH₂ β selected | 2052 / 2110 | 4.05 / 2.03 / 2.03 | 2.01 | 2.03 | 49 → 16 |
| Dimer initial | 2024 / 11590 | 6.45 / 5.43 / 4.81 | 5.41 | 5.42 | 64 → 9 |
| Dimer selected | 5721 / 11590 | 18.42 / 15.51 / 10.42 | 15.47 | 15.49 | 64 → 25 |
| Dimer complete | 11590 / 11590 | 37.44 / 14.06 / 14.06 | 13.97 | 13.97 | 64 → 4 |
| 4 H₂O | 4141 / 92492 | 34.68 / 22.19 / 22.19 | 22.16 | 22.17 | 256 → 16 |
| NH₂·2H₂O α | 3137 / 55575 | 22.78 / 15.55 / 15.55 | 15.53 | 15.59 | 529 → 64 |
| NH₂·2H₂O β | 3418 / 57913 | 24.65 / 16.64 / 16.64 | 16.61 | 16.67 | 529 → 64 |

Times are in milliseconds. Build times cover a fresh projection on the
existing reference. Repeated cycles apply both sides to two rows, with
transfers included on the GPU. The archive also records the first cycle.
Shared-node timings depend on load and are descriptive.

| Case | CPU build | CPU repeated | GPU build | GPU repeated |
|---|---:|---:|---:|---:|
| H₂O | 15.02 / 14.84 / 14.81 | 2.71 / 3.34 / 3.79 | 16.56 / 15.00 / 14.38 | 31.58 / 24.63 / 26.25 |
| NH₂ α initial | 34.63 / 34.37 / 34.57 | 4.37 / 5.42 / 6.53 | 38.89 / 34.47 / 34.57 | 56.22 / 63.67 / 66.08 |
| NH₂ α selected | 38.89 / 39.34 / 38.60 | 6.64 / 6.98 / 7.04 | 40.48 / 37.39 / 37.07 | 56.36 / 53.38 / 52.80 |
| NH₂ β initial | 32.31 / 33.11 / 32.64 | 4.54 / 5.52 / 6.52 | 35.48 / 32.50 / 32.58 | 54.46 / 64.63 / 66.94 |
| NH₂ β selected | 35.03 / 34.96 / 34.42 | 6.53 / 6.99 / 6.93 | 38.84 / 35.77 / 37.31 | 56.89 / 55.80 / 54.56 |
| Dimer initial | 96.73 / 97.15 / 96.75 | 9.60 / 9.49 / 24.03 | 106.99 / 97.37 / 97.29 | 112.42 / 59.54 / 66.01 |
| Dimer selected | 157.65 / 157.30 / 156.65 | 27.07 / 16.75 / 27.65 | 164.73 / 166.75 / 156.17 | 118.86 / 105.65 / 110.88 |
| Dimer complete | 296.81 / 256.31 / 256.74 | 62.47 / 32.69 / 32.56 | 260.66 / 218.00 / 214.70 | 116.55 / 47.96 / 47.74 |
| 4 H₂O | 1280.69 / 1248.61 / 1262.62 | 39.52 / 36.39 / 36.37 | 1248.75 / 1321.75 / 1180.85 | 444.35 / 174.46 / 176.88 |
| NH₂·2H₂O α | 756.71 / 743.77 / 744.53 | 41.43 / 40.12 / 40.89 | 781.13 / 713.28 / 721.42 | 512.63 / 271.69 / 273.07 |
| NH₂·2H₂O β | 737.50 / 739.52 / 717.35 | 40.95 / 39.50 / 39.16 | 753.57 / 706.67 / 698.86 | 514.46 / 267.35 / 266.08 |


The large NH₂ domains save 47.7% (α) and 49.8% (β) of action
storage. They pay 5.3% and 7.0% more per CPU cycle. On the dimer
the complete identity frames reuse a single projected factor and
a single pair of correlation matrices. Half their occupied rows
vanish with the chosen weak-pair policy. The resulting action saves
62.45%, and the CPU setup peak in the separate allocation trace
falls from 51.68 to 29.03 MB. For the smaller dimer seed, lifting
every leg under `compact` costs 24.03 ms per cycle on CPU, compared
with 9.49 ms under `auto`. This illustrates why lifting every possible
leg can hurt performance.

On the A100, the live pool size after all repeated calls equals
the size after preparation in all 33 measurements. Grouping reduces
the four-water link count from 256 to 16 batches, and the time per
cycle from 444.35 to 174.46 ms. The two initial NH₂ spaces get more
expensive with grouping and lifted factors. The CPU handles all
eleven of these small two-row problems faster. Kernel launches,
small matrices and transfers still matter.

The [archive test](../tests/test_local_eom_ea_cache_archive.py)
checks the earlier spectra, all layouts and the agreement of CPU
and GPU payloads. A separate one-thread numerical replay of the
[ten charged channels](M3_LOCAL_EOM_EXTERNAL.md) with the default
layout retained the root assignments and warnings, including both
α IP exchanges in 6-31G NH₂.
