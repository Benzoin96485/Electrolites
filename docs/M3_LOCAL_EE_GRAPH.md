# CUDA graph replay for the projected neutral pair Jacobian

[Implementation](../electrolites/_local_ee_graph.py) · [Benchmarks](../benchmarks/local_ee_graph.py) · [Raw timings](../benchmarks/data/local_ee_graph.json) · [Device tests](../tests/test_local_ee_graph_gpu.py)

Short Davidson solves on the small molecules below were fastest on the
CPU. For repeated batches of trial vectors in a fixed space, an optional
PyTorch backend records the existing projected contractions once and
replays them on the GPU. It supports [RHF singlets and triplets](M3_LOCAL_EE_PAIR.md)
and [spin-conserving unrestricted states](M3_LOCAL_UEE_PAIR.md). All
amplitude operations use real double precision.

[Optional link batches](M3_LOCAL_EE_PAIR_LINKS.md) reduce the number of
small matrix products on all three backends. That guide also measures
live and reserved device allocation peaks with and without batching.

## Usage

Given a completed unrestricted DLPNO solver, choose a budget in decimal MB.

```python
from electrolites import local_ueom_pair, local_uee_pair

ref = local_ueom_pair.from_dlpno(solver)
p = local_uee_pair.Problem(ref, mode='projected', backend='torch', graph_mb=512.)
space = p.local_space()
roots = p.solve(space, 2, left=True, check_full=True, properties='fixed_t')
print(roots.energies, p.graph_info)
p.clear_graphs()
p.clear_cache()
```

For an RHF reference use `local_eom_pair` and `local_ee_pair`. The
triplet problem accepts `triplet=True` and omits the singlet properties.
The restricted and unrestricted `solve_lambda` and `refine_lambda` and
the restricted [bra response](M3_LOCAL_EOM_PAIR_RESPONSE.md) also accept
these backend options. The graph covers the connected neutral Jacobian.
Davidson, GMRES, the disconnected bra term, full residuals, property
contractions and the initial dressing remain on the CPU.

* The default CPU and the CuPy (`backend='gpu'`) paths need no torch
  installation. Explicit `backend='torch'` in `mode='projected'` imports
  PyTorch on demand. An absent package raises `ImportError`. An
  unavailable CUDA build or missing visible NVIDIA device raises
  `RuntimeError`. A build missing the CUDA graph API warns and continues
  with eager PyTorch GPU contractions.
* `graph_mb=0` disables capture. The default torch graph budget is
  128 MB. `graph_info` reports the current budget and estimated
  retained bytes, captured and skipped `(batch_length, transpose)`
  keys, eager evaluations and replay hits. Before preparation and on
  other backends it returns `None`. `cache_mb` and `cache_bytes` refer
  separately to the projected Hamiltonian links.
* Treat the reference and projection arrays as immutable. Reusing the
  same `space` keeps all prepared factors. Preparing a different object
  invalidates all keys. `clear_graphs()` drops graphs, static tensors,
  counters and skipped keys while retaining the projected links.
  `clear_cache()` releases the projection too. PyTorch may keep free
  blocks reserved for reuse. The code does not flush other GPU caches.

## Correctness and storage

For a packed projector \(P\), the forward and transpose maps on column
vectors are \(P^T J P\) and \(P^T J^T P\). Each call passes one or more
vectors as host rows and returns fresh host rows. The first call for
each key computes the result eagerly on a private stream, captures the
same contraction, replays it and checks it against the eager result
with `rtol=5e-12` and `atol=5e-13`. A hit copies new row values into the
static source, then replays and copies the result back. A lock protects
the buffers of one prepared action. Capture pools are separate for
different keys, including different directions and Davidson block sizes.

A key needs room for both its input and its output before capture is
attempted. After capture its charged bytes are the static source size
plus the largest of the output size, the private allocator pool size
where available and the changes in reserved or device memory during
capture. A key exceeding the remaining budget stays eager. This bounds
the estimated retained payload. Peak memory can be larger during
capture. Concurrent device allocations and driver bookkeeping can affect
the estimate. Intermediate GPU workspace, RI and ground-state arrays
and device context costs are outside the projected-link budget.

A failed capture, inconsistent validation or recoverable replay failure
issues a warning and leaves the key eager. A failure of the eager
contraction itself propagates. Tests inject an allocation exception
during capture and replay, corrupt the candidate graph, exercise read-only
and reversed inputs, vary row counts, verify release of static tensors and
compare energies, full residuals, bra and strengths to CPU results.

## Measurements on one A100-SXM4-80GB

One worker process per backend ran on a GPU node with two BLAS threads,
NumPy 2.3.5, CuPy 14.0.1 and PyTorch 2.13.0+cu130. The benchmark uses
the def2-SVP water and NH₂ pair controls, including MP2 weak-pair
completion. The two NH₂ spaces use the **same** truncated ground
reference. The larger space restores all active neutral excitations
through doubles. For each batch size a fresh projection is built.
A timed pair consists of a forward and a transpose action, including
host transfers. Each pair uses new random inputs. The four backend
columns report the median of five pairs after the first in milliseconds.
The next two columns report the graph backend setup and first pair
separately, also in milliseconds. The first pair includes validation
of both graphs. CPU versus device actions differed by at most
\(1.07\times 10^{-14}\) per element.

| System | Dimension | Rows | CPU | CuPy | Torch eager | Replay | Setup | First | Break-even pairs vs CPU, warm / cold runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NH₂ QRO local | 2352 | 2 | 21.4 | 544.1 | 248.4 | 24.8 | 202 | 581 | — / — |
| NH₂ QRO local | 2352 | 8 | 46.0 | 555.2 | 228.5 | 23.9 | 155 | 464 | 21 / 232 |
| NH₂ QRO full | 6292 | 2 | 34.5 | 546.9 | 241.8 | 24.4 | 226 | 468 | 46 / 507 |
| NH₂ QRO full | 6292 | 8 | 75.6 | 559.9 | 238.2 | 37.5 | 219 | 515 | 14 / 136 |
| H₂O singlet | 1213 | 2 | 13.4 | 271.6 | 126.1 | 12.3 | 75 | 284 | 268 / 4651 |
| H₂O singlet | 1213 | 8 | 20.1 | 303.1 | 128.0 | 14.5 | 71 | 289 | 53 / 894 |
| H₂O triplet | 1433 | 2 | 17.7 | 451.7 | 201.6 | 19.4 | 64 | 413 | — / — |
| H₂O triplet | 1433 | 8 | 27.3 | 462.6 | 202.6 | 20.5 | 64 | 416 | 60 / 747 |

For \(n\ge 1\) pairs the timing model is
\(t(n)=t_\mathrm{runtime}+t_\mathrm{setup}+t_\mathrm{first}+(n-1)t_\mathrm{median}\).
The final column gives the first integer \(n\) at which the replay model
is and stays competitive. A dash means no such crossover. The warm
estimate omits runtime initialization on both sides. The cold estimate
adds each process's measured backend import and device initialization.
Common imports and the ground calculation are excluded. Runtime startup
was 0.86 s for CuPy and 4.66 s for the graph worker. The separate eager
torch worker took 8.68 s to initialize the same package. This process
variation makes cold-start comparisons noisy. With an initialized
runtime, all eight cases broke even against torch eager in two or three
pairs and against CuPy on the first pair. Small differences in steady
time, especially the two-row singlet, make the crossover counts sensitive
to machine load.

A complete two-root right and left Davidson solve at tolerance
\(10^{-8}\) used a new projection. Seconds below include setup and
all changing row counts, with the runtime already initialized.
The graph budget was 768 MB. All roots agreed within \(10^{-8}\) Eh.
The largest projected residual was \(2.15\times10^{-9}\) Eh.

| System | CPU | CuPy | Torch eager | With capture | Eager calls / hits | Estimated graph MB |
|---|---:|---:|---:|---:|---:|---:|
| NH₂ QRO local | 0.785 | 11.18 | 4.62 | 2.51 | 8 / 30 | 220.84 |
| NH₂ QRO full | 1.514 | 14.06 | 5.99 | 2.94 | 8 / 41 | 18.49 |
| H₂O singlet | 0.344 | 4.77 | 2.14 | 1.06 | 6 / 26 | 12.85 |
| H₂O triplet | 0.425 | 7.29 | 3.31 | 1.60 | 6 / 26 | 12.90 |

The first several captures can charge driver or allocator growth, so
estimated retained bytes need not increase with problem size. Each new
domain in adaptive refinement also needs fresh captures. For short
solves, rapidly changing spaces or little spare device memory use a CPU
projection or the direct CPU path.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest -q tests/test_local_ee_graph.py
python -m pytest -q tests/test_local_ee_graph_gpu.py
python -m benchmarks.local_ee_graph --out "$TMPDIR/local-ee-graph.json"
```
