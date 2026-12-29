# Batched links in the projected neutral pair Jacobian

[Implementation](../electrolites/_local_ee_pair_links.py) · [Benchmark](../benchmarks/local_ee_pair_links.py) · [Numerical records](../benchmarks/data/local_ee_pair_links.json)

The [RHF singlet and triplet](M3_LOCAL_EE_PAIR.md) and
[spin-conserving unrestricted](M3_LOCAL_UEE_PAIR.md) solvers can
combine projected pair-to-pair products on CPU, CuPy or the optional
[PyTorch backend](M3_LOCAL_EE_GRAPH.md). This trades additional memory
for fewer small matrix operations. No physical threshold or excitation
space changes. The effect on a short solve depends on batch size,
hardware and how often the domain changes.

## Using the batches

Given a restricted or unrestricted pair reference `ref`, use the
corresponding neutral module for `ee`.

```python
p = ee.Problem(ref, mode='projected', backend='gpu', batch_mb=512.)
sp = p.local_space()
roots = p.solve(sp, 2, left=True, check_full=True)
print(p.cache_bytes, p.batch_info)
p.clear_cache()
```

* Omit `batch_mb` or set it to zero for the original separate links.
  A positive value in decimal MB sets a budget for additional packed
  coefficients and estimated row work. It requires `mode='projected'`.
  `cache_mb` controls the original links separately. These remain
  available for fallback. `batch_info` reports the retained extra
  payload, estimated bytes per trial row, maximum rows per block,
  largest particle rank and allocation failures.
* The same option is available in restricted and unrestricted
  `solve_lambda` and `refine_lambda`, and for the projected neutral
  part of the [restricted bra response](M3_LOCAL_EOM_PAIR_RESPONSE.md).
  The response argument `batch` independently sets its charged root
  count. To combine batches with CUDA graphs use `backend='torch'`
  and a separate `graph_mb` limit. Each graph records the whole
  contraction, including its subdivision into row blocks.
* A budget too small for a single row leaves the separate links
  active. A larger request runs in consecutive blocks with a shorter
  last block if needed. A failed setup drops the candidate batch.
  A workspace allocation failure discards the pending batched result
  and runs that block with separate links. Subsequent blocks use at
  most half as many rows. Previously captured graphs retain their
  valid static coefficients. A failure of the separate action itself
  propagates.

## Factorized grids

Each orientation \(d\) has one or two particle frames. A link from
\(s\) contributes products of the form

\[
Y_d^{(r)}\mathrel{+}=\sum_s w_{ds} A_{ds}X_s^{(r)} B_{ds}^T ,
\]

where \(r\) indexes a trial row. The reduced matrices may be
rectangular. Some terms use \(X_s^T\), or a singlet or triplet
combination of spin blocks. The implementation partitions orientations
into independent complete grids for each term. For reversing an
individual factorized link the target and source grid indices swap and
each particle map transposes. Spin coefficients, metric and symmetry
operations follow the original separate-link transpose.

| Link family | RHF orientations grouped by | Unrestricted orientations grouped by |
|---|---|---|
| Occupied | all pairs | ordered hole spins |
| Mixed | first hole | first hole and its spin |
| Crossed | included in mixed products | first hole and both ordered spins |

Ranks are zero padded to the largest retained rank \(k\). Within one
family pad group widths to the largest width \(w\), with zero maps
for missing entries. The resulting arrays of shape
\((g,w,w,1,k,k)\) multiply the gathered source panels
\((g,1,w,b,k,k)\) for \(b\) trial rows. Summation over the source
index gives the destination panels. A fixed permutation and cropping
recover each ordered block. This does not require a dense Jacobian
or a new rank-four particle ladder. The existing projected ladders
are unchanged.

With \(D\) active orientations and \(E=\max_f g_f w_f^2\), the extra
coefficient storage is \(O(k^2\sum_f g_f w_f^2)\) and the batched work
estimate per row is \(8k^2(8E+16D)\) bytes. This estimate allows for
multiple temporaries and broadcasting. The budget excludes allocator
rounding, BLAS workspace, graph pools, trial and image arrays, other
Hamiltonian terms and host bookkeeping. Highly unequal ranks or widths
can waste memory and arithmetic. Separate links can then be preferable.

## Results

One worker per backend ran on the same A100-SXM4-80GB node, with two
BLAS threads. Frozen-core def2-SVP water and QRO NH₂ use the
[graph timing references](M3_LOCAL_EE_GRAPH.md). Each full case retains
every through-doubles neutral excitation at the **same ground amplitudes**
as the local case. Each pair applies the right and transpose operators
to new random rows and includes host transfers. The 512 MB batch budget
and 768 MB graph budget allowed all measured batches. Maximum absolute
action differences from the separate CPU path were
\(2.14\times10^{-14}\). All two-root results agreed within \(10^{-8}\)
Eh and the maximum projected residual was \(2.15\times10^{-9}\) Eh.

Each arrow below goes from separate links to batched links. The action
times in milliseconds are medians of five pairs after the first.

| System | Rows | CPU | CuPy | Torch eager | Torch graph |
|---|---:|---:|---:|---:|---:|
| NH₂ local | 2 | 21.8 → 16.7 | 506.7 → 197.9 | 237.0 → 110.5 | 24.7 → 9.4 |
| NH₂ local | 8 | 42.3 → 56.3 | 512.5 → 198.7 | 231.7 → 110.2 | 26.2 → 11.6 |
| NH₂ full | 2 | 32.1 → 27.2 | 525.3 → 200.9 | 224.3 → 102.8 | 24.2 → 10.4 |
| NH₂ full | 8 | 74.5 → 83.5 | 531.6 → 203.5 | 238.2 → 106.7 | 34.0 → 13.3 |
| H₂O singlet local | 2 | 12.9 → 9.4 | 264.0 → 92.6 | 127.8 → 48.5 | 12.9 → 4.8 |
| H₂O singlet local | 8 | 18.4 → 17.7 | 272.2 → 92.7 | 136.9 → 48.4 | 14.5 → 5.4 |
| H₂O singlet full | 2 | 17.5 → 14.5 | 275.2 → 94.7 | 120.4 → 47.6 | 13.9 → 5.0 |
| H₂O singlet full | 8 | 32.7 → 29.6 | 278.9 → 95.7 | 127.2 → 49.2 | 19.7 → 6.0 |
| H₂O triplet local | 2 | 16.2 → 10.8 | 426.0 → 92.4 | 216.5 → 48.5 | 21.3 → 5.0 |
| H₂O triplet local | 8 | 24.9 → 23.7 | 431.9 → 93.6 | 218.1 → 49.2 | 20.4 → 5.7 |
| H₂O triplet full | 2 | 24.7 → 19.3 | 435.4 → 104.7 | 192.8 → 48.3 | 21.9 → 5.4 |
| H₂O triplet full | 8 | 49.2 → 43.3 | 436.6 → 106.4 | 205.5 → 47.9 | 30.1 → 6.6 |

### Setup and break-even

The count columns give the first pair count where batching pays off
within one initialized backend, for 2 / 8 trial rows. They use
\(t(n)=t_\mathrm{setup}+t_\mathrm{first}+(n-1)t_\mathrm{median}\).
A dash denotes a slower steady rate. The last columns show batched
graph preparation and first-pair time in milliseconds for the same
2 / 8 rows. The latter includes eager evaluation, capture and validation
on both sides. The [records](../benchmarks/data/local_ee_pair_links.json)
give both times for every configuration. These single-run estimates
are sensitive to system load.

| System | CPU | CuPy | Torch eager | Torch graph | Graph setup | First graph pair |
|---|---:|---:|---:|---:|---:|---:|
| NH₂ local | 1 / — | 1 / 1 | 1 / 1 | 1 / 1 | 157 / 162 | 222 / 214 |
| NH₂ full | 1 / — | 1 / 1 | 1 / 1 | 1 / 1 | 230 / 216 | 208 / 223 |
| H₂O singlet local | 1 / 6 | 1 / 1 | 1 / 1 | 1 / 1 | 65 / 66 | 103 / 106 |
| H₂O singlet full | 2 / 3 | 1 / 1 | 1 / 1 | 1 / 1 | 75 / 73 | 112 / 117 |
| H₂O triplet local | 1 / 8 | 1 / 1 | 1 / 1 | 1 / 1 | 67 / 65 | 107 / 107 |
| H₂O triplet full | 1 / 2 | 1 / 1 | 1 / 1 | 1 / 1 | 74 / 72 | 115 / 108 |

For full NH₂ the batched graph and batched CPU models cross at 15 pairs
for two rows and 4 for eight rows. Charging the measured 4.37 s graph
runtime initialization changes this to 276 and 66. On the CPU the
separate eight-row contractions were faster for both NH₂ spaces.
The complete two-root right and left Davidson solves below include
projection setup and changing batch shapes, with the runtime already
initialized. Times are seconds. The last column counts eager actions
and subsequent hits for the batched graph solve.

| System | Dimension | CPU | CuPy | Torch eager | Torch graph | Eager / hits |
|---|---:|---:|---:|---:|---:|---:|
| NH₂ local | 2352 | 0.751 → 0.735 | 10.091 → 4.113 | 4.750 → 2.192 | 2.500 → 1.234 | 8 / 30 |
| NH₂ full | 6292 | 1.462 → 1.373 | 13.331 → 5.400 | 6.117 → 2.937 | 2.783 → 1.585 | 8 / 41 |
| H₂O singlet local | 1213 | 0.321 → 0.299 | 4.374 → 1.590 | 2.160 → 0.857 | 1.124 → 0.519 | 6 / 26 |
| H₂O singlet full | 3002 | 0.574 → 0.521 | 5.442 → 1.939 | 2.476 → 1.035 | 1.211 → 0.570 | 6 / 32 |
| H₂O triplet local | 1433 | 0.408 → 0.341 | 6.930 → 1.584 | 3.360 → 0.888 | 1.661 → 0.545 | 6 / 26 |
| H₂O triplet full | 3952 | 0.886 → 0.690 | 9.442 → 2.206 | 3.995 → 1.092 | 1.769 → 0.581 | 6 / 33 |

### Peak allocation

A separate pass measured device allocation peaks across new preparation
and one forward-plus-transpose pair with eight rows. CuPy used a fresh
memory pool and allocation/free hooks, checked against its live-byte
counter. PyTorch used reset peak statistics and subtracted preexisting
allocations. The table gives peak **live** allocator bytes in decimal
MB. Graph replay can also retain substantial private workspace. The
last column gives the additional peak **reserved** memory for the
batched graph pass. All figures exclude device context memory and
allocations outside the respective allocators. They do not represent
the full Davidson workspace.

| System | Extra packed payload | CuPy live | Torch eager live | Torch graph live | Batched graph reserved |
|---|---:|---:|---:|---:|---:|
| NH₂ local | 3.31 | 9.1 → 28.1 | 17.6 → 43.4 | 17.9 → 43.7 | 151.0 |
| NH₂ full | 6.74 | 37.0 → 75.9 | 45.5 → 98.5 | 46.3 → 99.3 | 251.7 |
| H₂O singlet local | 0.92 | 5.2 → 15.0 | 13.6 → 27.4 | 13.7 → 27.4 | 115.3 |
| H₂O singlet full | 1.30 | 6.4 → 20.6 | 15.0 → 35.2 | 15.1 → 35.2 | 104.9 |
| H₂O triplet local | 0.92 | 5.3 → 15.7 | 5.3 → 19.6 | 14.0 → 28.2 | 119.5 |
| H₂O triplet full | 1.30 | 7.0 → 21.8 | 7.0 → 27.9 | 15.8 → 36.6 | 111.1 |

## Reproduction

The tests cover right and transpose actions, unequal spin ranks, empty
frames, short tail batches, disabled and undersized budgets, injected
setup and product allocation failures, both roots, Lambda and
intensities. The full benchmark requires both GPU packages.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest -q tests/test_local_ee_pair_links.py tests/test_local_ee_pair_links_archive.py
python -m pytest -q tests/test_local_ee_pair_links_gpu.py
python -m benchmarks.local_ee_pair_links --out "$TMPDIR/neutral-links.json"
```
