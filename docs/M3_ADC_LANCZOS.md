# Block Lanczos for neutral ADC(2)

[`adc_ee.solve`](M3_ADC_EE.md) accepts `solver="lanczos"` on the CPU
and CUDA backends. The default `solver="auto"` continues to choose the
dense or symmetric Davidson solver. Lanczos uses the same physical spin
space, ADC(2) sigma, independent rank check and full intermediate-state
representation (ISR) transition moments. It supports restricted valence
and [core](M3_ADC_CVS_SOC.md) singlets and triplets, and spin-conserving
unrestricted valence and [core](M3_UADC_CVS_EE_WINDOW.md) excitations.
Use a new solve to change the window.
This option is for neutral roots. It does not select an IP or EA solver.

```python
from pyscf import gto, scf
from electrolites import adc_ee

mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
ctl = adc_ee.Lanczos(max_space=34, max_cycle=300)
a = adc_ee.solve(mf, nroots=2, solver=ctl)
print(a.window_sizes, a.E)        # (2, 3) includes both Pi components
print(a.rank_check["observed"])    # [[0, 1], [1, 3]]
print(a.P[1:3].sum())
for attempt in a.lanczos_history:
    print(attempt["peak_space"], attempt["restarts"], attempt["max_residual"])
```

## Krylov space and restarts

The recurrence uses the orthonormal physical coordinates of each spin
block. For RHF singlets these remove the antisymmetric pair redundancy
and apply the square root of the spatial doubles metric. A low diagonal
start receives a small reproducible random component over the entire
block. This allows disconnected sectors to enter the Krylov space.
The CPU and GPU have separate local random number generators.

We apply the unpreconditioned operator $A$ to the newest block. Two
projection passes remove the full history. A reduced QR followed by
an SVD of its small triangular factor identifies lost directions.
Probes in the orthogonal complement replenish the block, followed by
a final projection and QR. With orthonormal columns $V$ we store both
$V$ and $AV$ in transposed form and diagonalize $V^T AV$. Retaining
the full small projection permits a symmetry check in finite precision.
At a restart the next block is already orthogonal to the old space.
We rotate $V$ and $AV$ by the same low Ritz coefficients and append
that block. For the algorithm see
[Shimizu et al., Algorithm 4](https://arxiv.org/pdf/1902.02064#page=5)
and the [thick restart of Wu et al.](https://sdm.lbl.gov/~kewu/ps/LBNL-42917.pdf).

A freshly recomputed $Ax-\omega x$ must pass `tol_residual` for
every returned and guard vector. The physical Gram matrix must agree
with identity to $10^{-8}$. Failure to converge raises an exception.
[Schur inertia](M3_ADC_EE.md#why-ask-for-additional-roots) independently
checks the two ranks around each group and can trigger a larger window.
Keep `verify_count=True` when completeness matters. A single-vector
Krylov space can see just one combination of a degenerate eigenspace.
Allow a block at least as wide as the expected multiplicity.

### Limits and diagnostics

Let $N$ be the physical dimension and $k$ the number of roots including
guards. The usual RHF singlet and CPU UHF valence calculations include
up to two guards. UHF core windows retain up to two on either backend.
Triplets and CUDA CVS singlets use up to one. CUDA
UHF valence uses the requested roots. Each enlarged window recomputes
these dimensions.

- `block_size` sets the number $b$ of new vectors per step. It defaults
  to $\max(k,2)$ and is bounded by $N$.
- `max_space` sets the total number $m$ of basis rows. The default is
  $\max(80,20k,k+2b)$ before dimension and memory limits. Allow at
  least $\min(N,k+b)$ rows. At a restart retain $\min(k+b,m-b)$
  low Ritz vectors. Storage is reused across restarts.
- `max_cycle` limits block steps across all restarts within one
  attempted window. Its default is 300.
- `max_memory` in decimal MB bounds the estimated eigensolver workspace.
  We also limit it to half the available reference memory on CPU or
  free and reusable device memory on CUDA. A binary search reduces
  $m$ to fit, with failure before the first action if the minimum
  cannot fit. The estimate is $8[(2m+10b+5k+8)N+12m^2]$ bytes.
  This is a planning estimate. Integrals, sigma, the separate inertia
  audit, allocator caches and library scratch can raise process usage.

`lanczos_history` gives one record per attempted window. `storage_mb`
counts the allocated bytes of the two persistent arrays divided by
$10^6$. `workspace_mb` is the estimate above. `max_space` gives the
effective capacity and `peak_space` the largest number of occupied
rows. `matvecs` includes the fresh residual checks in Lanczos. The
triplet full-space check and the independent audit are separate.

## Numerical checks

With conventional RHF and the cc-pVDZ/C correlation fit we requested
three singlets. adcc 0.17.0 used a direct Coulomb-metric solve and
all its MO integral blocks were transformed from that fitted AO tensor.
We requested five external roots to check the upper edge. The
two LiH perpendicular components are compared by their summed
strength. The [native input generator](../benchmarks/adc_lanczos_orca.py)
fixes the geometries and the Li cc-pVDZ d exponent at 0.1239.

| CPU case | Dimension | Steps | Restarts | Max. energy error vs adcc, Eh | Max. strength error |
|---|---:|---:|---:|---:|---:|
| H₂O/cc-pVDZ | 4,655 | 109 | 5 | 2.3e−14 | 1.0e−12 |
| CH₂O/6-31G* | 18,720 | 229 | 12 | 1.5e−14 | 1.8e−12 |
| LiH/cc-pVDZ | 629 | 54 | 2 | 2.0e−15 | 4.2e−11 |

The last two columns are upper bounds. On a Perlmutter A100 the same
three cases took 109, 229 and 55 steps, respectively. Maximum errors
against adcc were 2.2e−13 Eh in energy and 4.5e−12 in group strength.
Independent determinant tests also compare signed transition densities
for all three spin sectors, with and without a correlation fit.

| H₂O CPU | Rows allocated / peak | Arrays, MB | Estimate, MB | Restarts | Actions | Max. direct residual |
|---|---:|---:|---:|---:|---:|---:|
| 100 rows | 100 / 100 | 7.448 | 11.499 | 5 | 550 | 7.18e−10 |
| 5.75 MB | 34 / 30 | 2.532 | 5.734 | 50 | 1,025 | 9.45e−10 |

Ten Ritz vectors survive each restart. Reducing the memory changed the
three energies by at most 4.6e−14 Eh and strengths by 7.2e−13.
On the A100 the two memory limits gave the same storage sizes as
on CPU. The smaller space used 51 restarts and 1,045 actions. The
changes were below 1.8e−14 Eh and 9.0e−13 in strength.

For [H₂O⁺/cc-pVDZ](M1_UADC_COUNT.md#the-water-cation) with O 1s frozen,
the four-root refined PySCF 2.13.0 control has maximum residual
5.8e−11 and fourth energy 0.5628018542 Eh. Counts 4 and 5 around
it expose a missing state. Requesting five roots recovers the fourth
energy 0.5487747211 Eh. A four-root Lanczos request in dimension
6,292 finds this energy on the first window with counts 3 and 4.
With 72 rows the CPU solve took seven restarts with two guards.
The A100 solve took five restarts without guards and agreed on the
fourth root to 6.1e−14 Eh. A separate 600-row test hides the lowest
level in a disconnected high-diagonal block.
A deliberate omission of a converged interior level tests the retry.

## ORCA 7.0.0 solver dispatch

[ORCA §5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
documents `DoLanczos` and an EOM-like prescription for transition
moments. The [15 native runs](../benchmarks/data/adc_lanczos_orca7.json)
use all electrons, conventional RHF and RI-ADC2. We checked the echoed
input and the effective `Solver` line. Default and `DoLanczos false`
gave Davidson. `DoLanczos true` gave Lanczos. The manual lists
`NDav 20`. With this keyword omitted the executable reported a factor
of **40** in every case here. Explicit `NDav 3` gave 3. The two codes
use different representations and convergence criteria. Native counts
below refer to printed iteration rows starting at zero.

| Three singlets | Default | False | True | False, NDav 3 | True, NDav 3 | Initial CIS roots, omitted / 3 |
|---|---:|---:|---:|---:|---:|---:|
| H₂O | 14 | 14 | 91 | 16 | 150 failed | 95 / 60 |
| CH₂O | 21 | 21 | 150 | 32 | 150 failed | 120 / 60 |
| LiH | 8 | 8 | 25 | 10 | 77 | 34 / 34 |

Changing `NDav` can change the initial CIS window too. Both failures
returned process status zero with MDCI error termination and final
residuals 2.70815e−6 and 1.79157e−4. Their properties are excluded.
The 150-step CH₂O run with default space converged at 8.86e−9,
below the printed 1e−8 threshold. For the three default-space
pairs the largest native solver difference is 4.48e−8 Eh.

The native right, left and mixed length strengths were checked against
$\tfrac23\omega$ times the respective $R\cdot R$, $L\cdot L$ and
$L\cdot R$ products from separately printed dipoles, propagating
rounding at five component and nine strength decimals. All 117 values
from 13 normally terminated runs pass. The following examples use
the native Lanczos run with default space and the same energy ranks.

| Root or group | Native right | Native left | Native left–right | Hermitian ISR |
|---|---:|---:|---:|---:|
| H₂O 3 | 0.081148297 | 0.083339596 | 0.082236641 | 0.083216852 |
| CH₂O 2 | 0.138685489 | 0.143225346 | 0.140937125 | 0.152715617 |
| LiH 2 + 3 | 0.429845298 | 0.440820726 | 0.435298422 | 0.438930028 |

The largest native Lanczos energy differences from Hermitian ADC(2)
are 9.556, 3.906 and 0.647 µEh on H₂O, CH₂O and LiH, respectively.
The water shift persists with either solver. See the
[independent RI operator study](M1_ADC_RI_CONTROL.md). These controls
establish dispatch and numerical differences. ORCA's internal restart
and transition contractions cannot be inferred from them.

## Reproduction

```sh
python -m benchmarks.adc_lanczos_orca --audit
python -m benchmarks.adc_lanczos_orca --run NEW_DIRECTORY --orca /absolute/path/to/orca
python -m benchmarks.adc_lanczos_orca --read NEW_DIRECTORY --save new.json
python -m benchmarks.adc_lanczos --memory --adcc
python -m benchmarks.adc_lanczos --cation
python -m benchmarks.adc_lanczos --memory --adcc --gpu
python -m benchmarks.adc_lanczos --cation --gpu
python -m pytest -q tests/test_adc_lanczos.py tests/test_adc_lanczos_gpu.py
```
