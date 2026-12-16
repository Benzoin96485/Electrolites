# Frozen occupied cores for CIS(D) and double-hybrid response

[RI-CIS(D)](M3_CIS_D.md), [global double hybrids](M3_DH_TD.md)
and [long-range corrected double hybrids](M3_DH_TD_LC.md) accept an
integer count of leading occupied molecular orbitals to freeze in the
excitation calculation. The ground state uses all electrons. The same
active occupied space enters the response solver, T and U terms, and
the orbital energy denominators. All virtual orbitals remain active.

## Usage

```python
from pyscf import gto, tdscf
from electrolites import dh_td

mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56', basis='def2-svp')
mf = dh_td.reference(mol, 'B2PLYP')
mf.grids.level = 5
mf.small_rho_cutoff = 0
mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = tdscf.rks.TDDFT(mf).set(singlet=True, nstates=3, conv_tol=1e-9)
roots = dh_td.solve_frozen(td, ncore=1)
a = dh_td.analyze(roots, 'B2PLYP', auxbasis='def2-svp-ri')
print(roots.solver_used, a['ncore'], a['uncorrected'], a['excitation'])
```

For RHF use `cis_d.solve_frozen(mf.TDA().set(...), ncore)` followed
by `cis_d.analyze`. Both modules expose the same solver. On CPU, the
analysis also accepts a native PySCF response converged with the same
integer `td.frozen` set before the solve. Use the ordinary response
workflow when no core is frozen. For GPU, build the parent on the GPU,
use GPU4PySCF's TDA or full TDDFT class and pass the fresh response
to `solve_frozen`. The GPU benchmark uses `lindep=1e-22`, `conv_tol=1e-9`
and `max_cycle=150`.

The [solver](../electrolites/_frozen_td.py) leaves its inputs unchanged.
It takes the active response from PySCF on CPU. On GPU4PySCF 1.8 it
embeds each trial vector into the full space with zeros in the frozen
rows, applies the original response operator, and selects the active
rows. Both X and Y are projected. The ground-state density used to form
the XC kernel is unchanged. The GPU return value holds response data
for doubles analysis and does not implement the other PySCF TD methods.

`solver='auto'` uses dense diagonalization on CPU through 512 active
occupied–virtual pairs, and native iterative eigensolvers otherwise.
`solver='dense'` and `solver='iterative'` select either method explicitly.
Dense storage is quadratic in the number of active pairs. On the small
water RHF control, CPU iteration with `lindep=1e-20` did not converge all
three roots. PySCF's unseeded full TDDFT iteration on frozen-core
water B2PLYP also lost rank in the trial subspace. The native input
format test starts that iteration from the checked dense roots. ORCA and
the GPU iteration supply independent comparisons. The solver rejects
unconverged solutions. The dense path checks
the stability of the full response and residuals. Analysis checks the
root shapes, convergence, metric and projected residual. Dropping rows
from an already solved all-orbital response does not in general solve
the active equations.

Only contiguous leading occupied orbitals are supported. Arbitrary masks,
virtual truncation, unrestricted parents, frozen-space SOC and excited-state
gradients remain outside this interface.

## Verification

The [42 ORCA 7.0.0 decks](../benchmarks/data/frozen_td_orca7.json)
set `OrbWin[0] = 1,-1,-1,-1` for H₂O and `2,-1,-1,-1` for H₂CO.
These explicit windows start at zero-based occupied index 1 or 2 and
retain all virtual orbitals. The decks keep `NoFrozenCore` for the
separate ground-state settings. Each covers three singlet and three
triplet roots. The 14 DCorr 0 inputs provide 84 uncorrected energies.
The 28 corrected inputs include ordinary and spin-scaled results at
DCorr 4 for RHF and B2PLYP and DCorr 1 for WB2PLYP. The WB2PLYP inputs
cover both NoRI and RIJONX. All cases use def2-SVP and def2-SVP/C.
The double hybrids use PySCF grid level 5 and the same ORCA grids as
the all-orbital controls.

| Maximum absolute error vs ORCA (Eh), both backends | Corrected values | Bare | Shift | Corrected |
|---|---:|---:|---:|---:|
| RHF CIS(D) | 24 | 3.75e-9 | 6.19e-7 | 6.16e-7 |
| B2PLYP | 48 | 2.46e-7 | 6.74e-7 | 4.28e-7 |
| WB2PLYP NoRI | 48 | 4.23e-6 | 2.68e-7 | 4.25e-6 |
| WB2PLYP RIJONX | 48 | 4.21e-6 | 1.72e-6 | 4.43e-6 |

The CPU dense and GPU iterative solutions agree within 2.55e-9 Eh
on the 168 corrected energies. The 840 spin components differ by at
most 3.70e-10 Eh between backends and 5.90e-6 Eh from ORCA's five-decimal
output. The largest response residual was 3.90e-10 and the minimum
absolute shifted denominator was 0.38839 Eh. The largest change from
the corresponding all-orbital ORCA double-hybrid excitation was
8.98e-5 Eh in H₂CO SCS/SOS-WB2PLYP full TDDFT with RIJONX.

[The LiH determinant test](../tests/test_cis_d.py) removes one occupied
orbital and evaluates the projected fluctuation potential explicitly
in the remaining determinant space. All four channels agree within
1e-10 Eh. Both same-spin terms vanish with one active occupied orbital.
[The full response test](../tests/test_frozen_td.py) directly embeds the
amplitudes and checks the active rows of the full response equation.

A single Perlmutter A100 40 GiB process with four host threads took
71.97 s for the 28 GPU response solves including SCF, startup and doubles.
Of this, 38.26 s went to response and 5.60 s to doubles. The sampled
device peak was 2836 MiB at 0.2 s intervals, including allocator
reservations, and the host high-water mark was 1410 MiB.

```bash
python -m benchmarks.frozen_td
python -m benchmarks.frozen_td --gpu
python -m benchmarks.frozen_td --solver dense --control hf water
python -m pytest -q tests/test_frozen_td.py tests/test_cis_d.py tests/test_cis_d_gpu.py
```
