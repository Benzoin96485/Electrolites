# CPU and GPU metric projection in internally contracted PT2

A list of internally contracted functions can be redundant. For each
external pattern a single-state solve builds a raw overlap $S$ and
zeroth-order block $B$ and keeps a basis of the range of $S$. The
largest A and C blocks have cubic dimension in the number of active
orbitals. In the [sixteen-orbital MPS test](M4_DMRG_CSF.md), a C block
is $4096\times4096$, although only three external orbitals exist.

## Selection and diagnostics

```python
from electrolites.fic_nevpt2_gpu import FICNEVPT2

pt = FICNEVPT2(mc, backend="gpu")
pt.metric_backend = "auto"
pt.kernel()
for item in pt.metric_blocks:
    print(item["name"], item["size"], item["rank"],
          item["backend"], item["rechecked"])
```

* `metric_backend="auto"` uses the GPU for a GPU calculation when
  a raw block has at least 512 rows and space for 16 double-precision
  square matrices is available in free memory and the CuPy pool.
  This heuristic leaves room for eigensolver workspace. The CPU
  backend never requests a CUDA context.
* `"cpu"` selects host eigensolvers even in a GPU calculation.
  `"gpu"` requests the device for all blocks and requires a GPU
  calculation. Device eigensolver errors are checked.
* The class matrices are cached on the host for the two contractions.
  The chosen backend performs the basis transformation, IPEA diagonal
  contribution when requested, overlap eigensolve, projected
  Hamiltonian and second eigensolve. The GPU uses CuPy in float64.
  The spectrum is returned to the host and the projected vectors
  follow the tensor backend. Empty external classes are omitted.
  Exact identity transforms are skipped on either backend.
* For FIC/SC-NEVPT2 the records appear in two groups, FIC first and
  SC second. The two thresholds generally give different ranks.
  An entry with `rechecked=True` was recomputed and accepted on the host
  because a device eigenvalue was within $64\epsilon\max(1,\max_i|s_i|)$
  of the absolute threshold, or a rotated diagonal element was this
  close to its positive cutoff. This is a roundoff check. It gives
  no error bound for unresolved clusters.
* This option covers the single-state projection shared by CASPT2,
  CASPT2-K and the FIC/SC family, including [selected CI](M4_SCI_NEVPT2.md).
  The joint MS-MR basis construction has its own solver.
  No approximation to an eigenvalue or Coulomb integral is introduced.

## Equations and checks

Apply the raw transformation $T$ to $S,B$ by congruence, then add
the IPEA shift to the diagonal of the transformed Hamiltonian. Form
a diagonal $D$ that zeros raw norms squared below the diagonal cutoff
and optionally scales the remaining functions to unit norm. With
$D S D=U s U^\mathrm{T}$, retain strictly $s_i>t$ and form
$X=D U_\mathrm{keep} s_\mathrm{keep}^{-1/2}$. The eigenvectors $V$
of the symmetric part of $X^\mathrm{T} B X$ give the final map
$W=T^\mathrm{T} X V$ into the original space. The overlap and IPEA
conventions are unchanged.

[Tests](../tests/test_mrpt_metric.py) separately solve the positive
definite generalized eigenproblem in SciPy for identity, rotated and
rectangular raw bases and both normalization choices. They also cover
zero rank, a threshold tie, absent core excitations, CASPT2 with IPEA,
CASPT2-K, SC and FIC with stored or blocked class H. Eigenvector signs
and rotations within a degenerate block are immaterial.

## Timings

With the same converged M=32 MPS and a CSF amplitude cutoff of $10^{-4}$,
changing only `metric_backend` from `"cpu"` to `"auto"` changed the
time spent inside the two metric solves from 24.18 s to 1.39 s on
a node with six host threads and an A100-SXM4-80GB. Both retained
3742 C functions for FIC and 4080 for SC. The maximum discrepancies
in individual FIC and SC classes were $1.58\times10^{-16}$ and
$1.14\times10^{-16}$ Eh. These are single-run times for the metric
portion, excluding sweep, projection, integral and string generation.
They depend on machine load, BLAS and CUDA versions.

| CSF amplitude cutoff | C rank, FIC | C rank, SC | Metric time on auto (s) |
|---:|---:|---:|---:|
| 0.003 | 3444 | 3466 | 1.79 |
| 0.0001 | 3742 | 4080 | 1.39 |
| 0.00003 | 3562 | 4080 | 1.42 |
| 0.00001 | 3550 | 4080 | 1.52 |

Repeating the entire calculation on the host, starting with orbital
optimization and setting `metric_backend="cpu"`, gives the same eight
C ranks. The C rank need not increase as the CSF filter tightens. Adding
coefficients changes the state that defines every contracted function.
The absolute metric threshold is applied to each new overlap.

```bash
python -m pytest -q tests/test_mrpt_metric.py
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
export PYSCF_MAX_MEMORY=14500
python -m benchmarks.dmrg_csf --gpu --metric-backend auto --cutoffs .003 .0001 .00003 .00001
python -m benchmarks.dmrg_csf --gpu --metric-backend cpu --cutoffs .0001
python -m benchmarks.dmrg_csf --metric-backend cpu --cutoffs .003 .0001 .00003 .00001
```
