# Neutral ADC(2) with a checked energy window

`adc_ee.solve` returns a completed EE-ADC(2) parent. Its energies,
column eigenvectors, length oscillator strengths and MO transition
blocks are `E`, `U`, `P` and `X`. Pass the parent to [optical
analysis](M3_ADC_OPS.md), [spin configuration tables](M3_ADC_CONFIGURATIONS.md),
[core-state construction](M3_ADC_CORE_VALENCE.md) with
[checked CPU guard states](M3_ADC_CORE_WINDOW.md),
or [RHF](M3_RADC_GRAD.md) and [UHF derivatives](M3_UADC_GRAD.md).
The [CVS vibrational scanner](M3_ADC_CVS_VIBRATION.md) recomputes and
tracks a checked core window at each nuclear displacement.
For [ground-state polarizabilities and dispersion](M3_ADC_POLARIZABILITY.md)
the shifted equations work directly from an RHF reference.
Its [quadratic model](M3_ADC_CVS_QUADRATIC.md) resolves directional
curvatures of individual branches within that window.
Choose [CIS-guided Davidson](M3_ADC_CIS_UPDATE.md) with `solver="davidson"`
to control the initial singles, update diagonal and convergence test.
Choose [block Lanczos](M3_ADC_LANCZOS.md) with `solver="lanczos"`
or `solver=adc_ee.Lanczos(max_space=100)` for a bounded Krylov basis.
Choose [sequential locking](M3_ADC_ROOTWISE.md) with `solver="rootwise"`
or `solver=adc_ee.Rootwise(method="lanczos")` to optimize one root at a time.
To track a set of singlet, triplet or UHF singles, use
[CIS target matching](M3_ADC_CIS_HOMING.md) with an independently
checked bound on uncomputed states.

```python
from pyscf import gto, scf
from electrolites import adc_ee, adc_ops

mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
a = adc_ee.solve(mf, nroots=6)
print(a.window_sizes, len(a.E))             # (6, 9), 7
print(a.rank_check["observed"][-1])         # [5 7]
lines = adc_ops.analyze(a, group_degenerate=True)
triplet = adc_ee.solve(mf, nroots=2, triplet=True)
```

Use a converged real molecular reference in the gas phase. RHF selects
singlets by default, or one spin component of each [triplet](M3_RADC_TRIPLET.md)
with `triplet=True`. UHF uses the spin-conserving sector, without
assuming good total spin. For RHF, `frozen` is a core count or spatial
orbital indices. For UHF, supply a common core count or two index lists.
The numbers refer to the original zero-based MOs. Both occupied and
virtual orbitals may be frozen. A positive active gap and at least one
occupied and one virtual orbital in each spin are required.

The orbitals must be orthonormal to $10^{-7}$ and the largest entry of
$C^T F C-\mathrm{diag}(\epsilon)$ smaller than $10^{-5}$ Eh. The Fock
check is evaluated on the host, including when a device reference is
converted back to PySCF. Choose post-SCF density fitting explicitly,
for example `auxbasis="cc-pvdz-ri"`. The SCF fit is independent. With
`gpu=True` integral transformations, amplitudes, diagonalization, moments
and the Schur calculation use the Electrolites CUDA backends. Public
result arrays are on the host. The state for subsequent operations
is retained by the parent. Use a new `solve` for a new spectrum.

## Why ask for additional roots?

A residual checks the eigenvalue equation on a trial vector. Even a
set of exact eigenvectors can skip a lower state or contain only part
of a degenerate group. We use two tests.

1. Solve the projected equations. The RHF singlet has $s=ov$ singles
   and $s(s+1)/2$ simultaneous-pair-symmetric doubles. The triplet
   uses the spin-odd sector. UHF uses distinct pairs for like spins.
   CPU singlet and UHF solves also iterate up to two guard roots,
   as do the spin-conserving UHF core windows on CUDA. The
   convergence and residual checks cover the guards. The default
   residual tolerance is $10^{-9}$.
2. For each group touching the first `nroots`, count states at both
   edges using [restricted](M1_RADC_LOWEST.md) or
   [spin-orbital](M1_UADC_COUNT.md) Schur inertia. The default interval
   around a root is ±$10^{-6}$ Eh. Touching or overlapping intervals
   form a common group. The upper and lower counts must equal the
   cumulative ranks including and excluding that group. The default
   margin is a resolution for the check. It is independent of the
   grouping tolerance in a subsequent optical analysis.

On a rank mismatch grow the trial count by half (at least one) and
include at least as many roots as the upper count indicates, up to
`max_roots`. The default limit is the smaller of the physical dimension
and `max(2*nroots, nroots+8)`. The solver returns only the accepted
prefix through the end of the final group. This keeps aligned transition
moments, eigenvectors, residuals and spin labels, even if several
higher states were computed. `requested_nroots` records the request,
`window_sizes` the trial counts, and `rank_check` the final audit.

For LiH the seventh root completes a pair at about 0.821142 Eh. The
nine-root retry contracts to seven. In NH₃/STO-3G with the first
orbital frozen, a two-triplet request similarly returns three.
A controlled omission of the second of five converged states verifies
that an interior hole also triggers a retry, for both RHF and UHF.
A limit that prevents recovery raises an error. Thresholds within the
clearance of a doubles pole or a singular Schur complement require
a different margin. Increasing the margin can merge nearby states and
reduces the resolving power of the test. It does not improve a vector.

Counts regenerate integrals and use a shifted singles matrix per cut.
For timing or a large unverified calculation use `verify_count=False`
to disable the rank test, retries and group extension together. In that
case `rank_check` is `None`. The default window covers valence
excitation energies and full second-order transition moments. For RHF
singlets or triplets, select a [neutral core window](M3_ADC_CVS_SOC.md)
with `ncvs` or `core_orbitals`. The [UHF core window](M3_UADC_CVS_EE_WINDOW.md)
accepts the same prefix count or separate alpha and beta lists of original
occupied MO indices. Use [`adc_soc`](M3_ADC_SOC.md) for a
separate spin-orbit calculation on two matched spin windows.

## Controls and reproducible limits

For each backend, 30 determinant calculations cover 122 valence
roots. The controls include fitted and conventional J/K and
correlation independently, active-space collisions, unequal frozen
lists and both spin projections. Spin blocks share one orthogonal
alignment within each multiplet.

| Maximum absolute error | Host | A100 |
| --- | ---: | ---: |
| MP2 correlation energy, Eh | 9.8e−17 | 9.9e−15 |
| Excitation energy, Eh | 2.0e−14 | 1.6e−13 |
| Group oscillator strength | 1.9e−14 | 5.3e−14 |
| Transition AO matrix element | 5.0e−13 | 5.8e−13 |

For H₂O⁺/cc-pVDZ with a frozen 1s pair, requesting 1, 3, 4, 5 or
6 roots passed the first rank test on both backends. In particular
the fourth root is 0.5487747211 Eh, with counts 3 and 4. The largest
host–device differences over the five windows were 8.1e−14 Eh and
3.9e−11 in strength. See the [unrestricted count study](M1_UADC_COUNT.md#the-water-cation)
for a native four-root window with a missing state. Separately,
16 [core triplet](M3_RADC_TRIPLET_CVS.md) calculations per backend
cover 232 levels. All 232 independent cuts agree with explicit
spin projection in each backend.

### PySCF 2.13.0 integral layouts

The native control uses the same orbitals, frozen lists and conventional
post-SCF Hamiltonians. In H₂O/STO-3G with orbitals (0, 3) frozen and
NH₂/STO-3G with ((0, 1), ()) frozen, the occupied and packed virtual
pair lengths both equal three. For the block of shape (3, 2, 3) the
first-axis branch of `unpack_eri_1` produces (2, 2, 2, 3). The equations
require (3, 2, 2, 2). Both native solves raise a broadcasting error.

A separate NH₂ test uses fitted SCF, conventional out-of-core ADC
and frozen lists ((0, 6), (0, 1)). Only one alpha virtual remains.
The antisymmetric like-spin virtual pair space has dimension zero.
The native HDF5 ladder tries to reshape a zero-size slab to (−1, 0).
The local equations return the exact zero contribution. The corrected
first roots in the three cases are 0.4628181414, 0.0630442658 and
0.0612737621 Eh. All are included in the determinant controls.
These workarounds are bound to the local equations. The global
PySCF functions are unchanged.

```sh
python -m benchmarks.adc_ee --pyscf
python -m benchmarks.adc_ee
python -m benchmarks.adc_ee --gpu
python -m benchmarks.adc_ee --cation
python -m benchmarks.adc_ee --cation --gpu
python -m pytest -q tests/test_adc_ee{,_gpu}.py
```
