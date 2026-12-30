# Host memory during the open-shell CCSD transpose

The full-space H₂CO⁺ case from the [F05 comparison](DLPNO_HFC_ORCA7.md)
has 46 AOs, 336 auxiliary functions and 77 spin virtuals per complete
pair. An A100 energy can fit easily while its density replay exhausts a
57,472 MiB host allocation. Here the largest avoidable allocations came
from packing and uploading the transpose used in the CCSD Lambda solve.
The [property API](M5_DLPNO_HFC.md) returns only completed responses.

## What failed

The ordinary A100 run reached the host memory limit. In isolated
repeats an external monitor sampled the Python worker's resident
memory every 100 ms and stopped the worker above 49 GiB. This sampled
limit allows some headroom for the other processes. In the last two trials
a second sampler recorded the active Python stack when the worker's RSS increased by
about 0.65 GiB. All trials used a single A100 and separate Python
processes. The process peak excludes independent jobs and storage
outside the host process. Device table sizes below are calculated
from address and array counts. They exclude CUDA pools, workspaces
and the parent energy.

| Setting | Numerical replay (GiB) | End of CC residual graph (GiB) | End of transpose trace (GiB) | Failure |
|---|---:|---:|---:|---|
| Four fused controls | 12.1 | — | — | 49.30 GiB after the host CC iterations |
| Add early ring reduction and 64 MiB fitting cache | 5.7 | 9.84 | 29.96 | 49.16 GiB packing scatter tables |
| Also allow rank 77 three-virtual products | 6.7 | 12.22 | 23.90 | 49.02 GiB uploading the fixed table |

In the second trial the trace had 17,840,205,240 bytes of fixed
operands. The original host concatenation allocated a further full
copy. Process RSS reached 45.86 GiB before the first large scatter
concatenations triggered the guard. Early ring reduction had avoided
855,459,836 intermediate elements in 434 mixed domains. Reducing the
integral memory alone did not resolve the packing peak.

The third trial changed just one rank restriction in the pre-fix
code. All 36 spatial blocks could then reuse the three-virtual products.
The fixed table shrank to 8,883,503,640 bytes and the packed host plan
fit at 36.86 GiB. The original single CuPy conversion of the packed
fixed table then crossed the guard. No local density or HFC was obtained
in any of these three protected trials.

## How the allocation changes

[BatchPlan](../electrolites/dlpno/open_ccsd_batch.py) now retains
the original operand views through the trace. For the CPU and prebuilt
shards, it copies each operand into a reshaped slice of the final flat
array. This honors C-order addressing for a transpose, an irregular
slice or a negative stride without first flattening all of them into
separate contiguous copies.

[The single-device transpose](../electrolites/dlpno/open_ccsd_gpu.py)
checks the total estimated device table size before host packing.
If either the fixed or scatter table exceeds 32 MiB, it skips making
a contiguous fixed table on the host. A reusable 32 MiB pinned buffer
stages the fixed operands and large scatter arrays in their original
address order. The stream finishes reading the buffer before it is
refilled. The indices remain unsigned 32-bit values within their
existing address windows. Neither the equations nor the device offsets
change. The threshold is a staging size. Total host and device memory
can still greatly exceed it.

The optional environment setting
`DLPNO_OPEN_CCSD_EXTERNAL_MAX_RANK` selects the largest combined spin
virtual rank for reuse of
$C^K_{acd}=\sum_Q B_{Qac} B_{QKd}$. The default is 64. A pair still
requires $v n_K \le n_Q$ and $8n_K v^3 \le 16\,\mathrm{MiB}$,
where $n_K$ counts the occupied endpoints. The limit applies only when
external reuse is enabled. It changes the contraction order and storage
of identical integrals. No PNO is removed by this setting.

At rank 77, all 120 endpoint blocks together occupy 438,271,680 bytes
in the H₂CO⁺ example. The extra intermediate reduces the number of
large repeated operands in the transpose. The device budget decreases
from 33,500,401,176 to 24,247,149,336 bytes. On a different domain or
basis, storage can favor the original selection.

## Measured complete-space response

Both protected A100 runs now finish. They use the same all-electron
H₂CO⁺ geometry, cc-pCVDZ on C and O, cc-pVDZ on H, PySCF AutoAux,
spin-block QROs and full PNO space. The labels refer to the maximum
rank for external reuse. The default external rank limit is 64.
Both runs explicitly use the six environment settings shown below,
including early ring reduction and a 64 MiB fitting cache.

| External rank limit | CC residual graph | Transpose trace | Scatter packing | End of upload | Peak host RSS |
|---|---:|---:|---:|---:|---:|
| 64 | 9.688 | 27.296 | 33.168 | 33.246 | 33.246 |
| 77 | 12.064 | 19.785 | 25.607 | 25.617 | 25.617 |

Columns are in GiB and report host RSS at the end of each step.
The worker high-water mark and the external monitor agreed on both
peaks. The rank-64 run retained exactly the same fixed and total
device-table byte counts as the earlier run stopped at 49.16 GiB.
The rank-77 run also preserved its earlier table sizes. These are
process measurements for one example. Neither the guard nor a smaller
table guarantees completion on every machine.

Reoptimizing an already converged Boys frame in the original density
replay changed a localized orbital coefficient by up to 1.55e−9.
This exceeded the 1e−9 reuse threshold. A stack sample caught iteration
34 of the additional host CCSD solve. The unrelaxed replay now uses
the original orbitals.
All 15 singles and 105 doubles blocks were recovered without fallback.
The largest change in energy at the replay check was 5.0e−16 Eh and the
maximum amplitude residual was 3.87e−11. No extra CCSD iterations
were needed. The Lambda system still had 118,814 variables, took 29
Krylov iterations and had a final residual below 1.81e−11. Both spin
electron counts agreed with their targets within 7.2e−15.

The [archived tensor components and profiles](../benchmarks/data/dlpno_hfc_h2co.json)
give each atom in input order. A separate CPU reference uses
[PySCF UCCSD and Lambda](../benchmarks/dlpno_hfc_fields.py) on the same
occupied determinant with direct reference J/K and the same RI basis.
This calculation has its own coupled-cluster solver and density. Both
methods use the same AO property integrals. The table gives maximum
absolute differences across all four atoms and every Cartesian entry.

| Comparison | Energy (Eh) | Isotropic HFC (MHz) | HFC tensor (MHz) | EFG tensor (a.u.) |
|---|---:|---:|---:|---:|
| Rank 64 vs CPU UCCSD | 3.58e−12 | 3.58e−8 | 3.78e−8 | 7.09e−11 |
| Rank 77 vs CPU UCCSD | 3.67e−12 | 3.56e−8 | 3.76e−8 | 6.68e−11 |
| Rank 77 vs rank 64 | 8.53e−14 | 8.37e−10 | 8.78e−10 | 6.82e−12 |

The local energies were −113.90515630323135 and −113.90515630323144 Eh.
The largest HFC error against UCCSD occurred on C and the largest EFG
error on O. In both calculations each HFC tensor has one third of
its trace equal to the Fermi contact and the EFG is traceless to
within 2.3e−13 a.u. The [native zero-cut comparison](DLPNO_HFC_ORCA7.md)
is a separate check.

A fresh run of the public rank-77 command below reached 25.608 GiB
and reproduced the exact device table sizes. Relative to the archived
rank-77 run the largest differences were 1.14e−13 Eh, 8.31e−10 MHz
in the HFC tensor and 8.19e−12 a.u. in the EFG tensor. Its differences
from CPU UCCSD were 3.55e−12 Eh, 3.79e−8 MHz and 7.25e−11 a.u.,
respectively. The archived values are examples of numerical agreement.
Do not expect bitwise reproducibility of parallel sums.

## Reproduction and checks

[The benchmark](../benchmarks/dlpno_hfc.py) reports the process peak
RSS, estimated GPU table bytes, CCSD source counts and convergence
statistics with `--profile`. Use a fresh process for each case. The
following commands record one set of results per file in scratch. The
optional Python monitor requires psutil and exits with code 76 if the
worker crosses the limit. Set a lower limit if the job has a smaller
host allocation.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
export DLPNO_OPEN_CCSD_FUSED_VJP=1 DLPNO_OPEN_CCSD_FUSED_RING=1
export DLPNO_OPEN_SPIN_RI_PULLBACK=1 DLPNO_OPEN_OVERLAP_GROUPS=1
export DLPNO_OPEN_RING_REDUCE=1 DLPNO_OPEN_FITTED_CACHE_MIB=64
python -m benchmarks.dlpno_hfc h2co --driver canonical
python - <<'PY'
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import psutil

folder = Path(tempfile.mkdtemp(dir=os.environ['SCRATCH'], prefix='f05-'))
print('Writing to', folder, flush=True)
for rank in ('64', '77'):
    args = [sys.executable, '-u', '-m', 'benchmarks.dlpno_hfc', 'h2co',
            '--driver', 'gpu', '--strict', '--profile',
            '--output', str(folder / f'h2co-{rank}.json')]
    env = dict(os.environ, DLPNO_OPEN_CCSD_EXTERNAL_MAX_RANK=rank)
    with subprocess.Popen(args, env=env) as job:
        worker = psutil.Process(job.pid)
        while job.poll() is None:
            try:
                rss = worker.memory_info().rss
            except psutil.NoSuchProcess:
                break
            if rss > 49 * 2**30:
                job.kill()
                raise SystemExit(76)
            try:
                job.wait(timeout=.1)
            except subprocess.TimeoutExpired:
                pass
        if job.wait():
            raise SystemExit(job.returncode)
PY
~~~

For GPU verification use one visible CUDA device. The regression
compares every uploaded coefficient with an independently packed CPU
table, including negative strides, repeated seeds, strided blocks longer
than the staging buffer and unsigned indices near the 32-bit limit.
It also checks that an oversized plan fails before host packing and
that both CPU table execution and actual CUDA results match the direct
NumPy transpose. The three-virtual checks compare the two-electron
blocks and their pullbacks to direct contractions and cover the
auxiliary dimension and 16 MiB guards.

~~~bash
python -m pytest -q tests/test_dlpno_open_ccsd_upload.py tests/test_dlpno_open_ccsd_pipeline.py
python -m pytest -q tests/test_dlpno_open_reverse.py -k three_virtual
python -m pytest -q tests/test_dlpno_open_local.py -k batched_pullback
python -m pytest -q tests/test_dlpno_hfc_gpu.py
python -m pytest -q tests/test_dlpno_hfc_projection.py -k canonical_archive
~~~

With two visible devices also check independent and pipelined row
shards, changes in seed vectors, partial installation and stream
failure. The single-device staging path is separate from the prepacked
sharded path. Both must synchronize before releasing their host
buffers and restore the caller's CUDA context.

On two 40 GiB A100s all 22 upload, transpose, ring and joint
CCSD/triples checks passed. All five property checks also passed.
The sharded NH₂ test requires both density definitions to use
both GPUs with the second device listed first. It checks the
AO densities, HFC and EFG tensors against CPU calculations, and
the context after return. The H₂CO⁺ memory figures above come
from one GPU.

~~~bash
python -m pytest -q tests/test_dlpno_open_ccsd_upload.py
python -m pytest -q tests/test_dlpno_open_local.py -k gpu_sharded
python -m pytest -q tests/test_dlpno_open_ccsd_fused.py -k gpu_link_residence
python -m pytest -q tests/test_dlpno_open_triples_parallel.py -k gpu_joint_ccsd
python -m pytest -q tests/test_dlpno_hfc_gpu.py -k qro_sharded
~~~
