# Ordinary SCF handover and recovery

Use [SmartSCF](M1_SMARTSCF.md) to prepare a determinant with ordinary
PySCF or GPU4PySCF, then switch to the orbital optimizer. Both drivers
work on the same mean-field object. Their extrapolation and curvature
histories are separate.

```python
from pyscf import gto, scf
from electrolites import smartscf

mol = gto.M(atom='O 0 0 0; H 0 .8 .6; H .1 -.75 .62', basis='def2-svp', verbose=0)
for start, method in [('lean', 'bfgs'), ('lean2ah', 'ah')]:
    mf = scf.RHF(mol)
    r = smartscf.kernel(mf, start=start, method=method, conv_tol_grad=1.e-8)
    print(start, r['status'], r['stable'], r['macro'], r['e_tot'])
    print(r['events'])
```

| Options | Default `handover_threshold` | First optimizer after transfer |
|---|---:|---|
| `start='lean', method='bfgs'` | 0.0333 | [Mixed AO/MO-DIIS](M1_SMARTSCF_KDIIS.md) with BFGS/BDIIS enabled |
| `start='lean2ah', method='ah'` | 0.0001 | Pure augmented Hessian (AH) |

For `'lean'`, other `method` choices also work, including the ordinary
SmartSCF default `'auto'`. For `'lean2ah'`, specify `method='ah'`.
The ordinary SCF stages choose the occupations anew and accept an
optional initial density `dm0`. They support unconstrained molecular
RHF/RKS and UHF/UKS with real orbitals and integer occupations.
To preserve particular occupied states, frozen orbitals or orbital
windows, pass `mo_coeff` and `mo_occ` to a fixed-occupation route.

## Handover policy

The [ORCA 7.0 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html),
sections 2.8.2–2.8.4, Tables 2.21 and 2.30–31, describes `LeanSCFStart`,
`Lean2AH` and returning control to the caller. The [ordinary stages](../electrolites/_smartscf_lean.py)
here use the backend's existing SCF kernel. Its DIIS implementation,
guess, damping, and convergence diagnostics differ from ORCA's LeanSCF
and SOSCF. In particular the code does not implement a separate SOSCF
driver.

1. At each physical SCF cycle, use the current unextrapolated Fock to
   test the largest absolute entry of $FPS-SPF$ and the peak absolute
   orbital gradient. Both are available from the same callback. Pass
   the current occupied orbitals and occupations when either is at or
   below `handover_threshold`. A stationary initial SCF can finish
   directly after a fresh physical gradient and stability check.
2. The optimizer rebuilds the physical Fock from the transferred state.
   `'lean'` starts a fresh mixed history. `'lean2ah'` launches AH
   immediately with no intervening first-order step. Local rejections
   restore the accepted orbitals before the caller selects any recovery.
3. After a rejected pure AH trial, use the maximum free gradient of the
   restored point and `so_start` (default 0.0005) to choose a restart.
   At or below this threshold resume ordinary SCF from the accepted
   density with fresh DIIS. Farther out, use TRAH. This cutoff is an
   implementation choice. A mixed solver that exhausts its descent or
   plateau repairs also returns to ordinary SCF. The resumed stage
   cannot switch back to SmartSCF.
4. A confirmed saddle or a stalled ordinary segment permits [TRAH](M1_TRAH_SCF.md).
   In the latter case use the lowest-energy physical iterate in the
   segment. The existing AutoTRAH test starts after 20 cycles and fits
   the last ten gradient norms, testing for a per-cycle reduction
   factor below 1.125. `fallback=False` disables these continuations
   and the return to ordinary SCF. A failed pure AH then reports
   `local_rejected` with the saved determinant on `mf`. Use
   `check=False` only if a stationary saddle is acceptable.
5. `max_macro` is shared by ordinary cycles and accepted optimizer
   steps, including resumed SCF and TRAH. If the budget expires before
   handover, the result is checked at the last physical point. A custom
   driver stopping early without a stationary solution or a transfer
   reports `lean_stopped`. Each ordinary segment contributes one energy
   evaluation for its starting density plus one per cycle. The final
   gradient and stability audit uses a fresh build.

`history` and `callback(record)` share a continuous zero-based macro
index. Ordinary cycles use `kind='lean'` or `'lean_resume'`. The original
`mf.callback` still receives each backend cycle. The code restores the
driver settings after each ordinary stage and leaves persistent DIIS
objects untouched. `events` records the transfer and any recovery.
`fallback` describes the last continuation. For example, a local
rejection followed by ordinary SCF and then a detected saddle gives
`fallback='trah'` with both transitions in `events`.

## ORCA 7.0.0 fails on returning from AH to SOSCF

The [31 native controls](../benchmarks/data/smartscf_lean_orca7.json)
include this reproducer.

```text
! HF def2-SVP VeryTightSCF NoRI NoCOSX DefGrid3 NoAutoStart Lean2AH
%scf
 MaxIter 100
 TolE 1e-12
 TolG 1e-8
end
* xyz 0 1
O 0 0 0
H 0 .8 .6
H .1 -.75 .62
*
```

After ten ordinary iterations, the program logs four unsuccessful AH
micro solves. Each AH line has energy −75.9572295163 Eh and peak
gradient 8.83177×10⁻⁶. The status is `SECOND_ORDER_REJECTED_CLOSE`.
The resumed SOSCF prints one line at −75.95722951630373 Eh, with
zero printed density change and gradient 8.83×10⁻⁶. A fatal LAPACK
error follows, naming `dgetrf` and info code −4. The executable returned
exit status zero here. The [archive generator](../benchmarks/smartscf_lean.py)
checks the text for the actual termination and stores no final energy
for this failure.

The same sequence, including four failed AH attempts and the LAPACK
diagnostic, occurs on all seven tight inputs. With only `NoSOSCF`
added, all seven still reject AH, resume with DIIS and converge.
The table gives the iteration number immediately before transfer and
the energy of the successful control.

| System | LeanSCFStart | Lean2AH | Restart gradient before failure | NoSOSCF Lean2AH | DIIS cycles after return | Final E (Eh) |
|---|---:|---:|---:|---:|---:|---:|
| RHF H₂O | 6 | 10 | 8.83×10⁻⁶ | 10 | 6 | −75.957229516670 |
| UHF H₂O⁺ | 4 | 10 | 1.72×10⁻⁵ | 10 | 11 | −75.563382939156 |
| PBE0 RKS H₂O | 4 | 9 | 2.89×10⁻⁶ | 8 | 7 | −76.274855834097 |
| PBE0 UKS H₂O⁺ | 3 | 8 | 1.21×10⁻⁵ | 8 | 9 | −75.827674780712 |
| UHF H₂, 2.5 Å | 1 | 7 | 7.41×10⁻⁸ | 6 | 5 | −0.865261876456 |
| UHF N₂, 2.2 Å | 2 | 8 | 6.26×10⁻⁶ | 8 | 7 | −108.116700481856 |
| UHF FeO, 1.62 Å, quintet | 5 | 29 | 1.15×10⁻⁵ | 29 | 7 | −1336.994745778852 |

An RHF repeat with library paths restricted to the local ORCA and MPI
installations gives the same trace summary. A fresh rerun of all 31
controls in a common environment reproduced the archive byte for byte.
With `SmartHandoverThresh 1`
the first cycle transfers to AH, the status is
`SECOND_ORDER_REJECTED_FAR`, and TRAH converges. With threshold
$10^{-12}$, ordinary SCF finishes before the handover. The shorter
`! HF def2-SVP Lean2AH` input also finishes before handover. These
controls isolate a problem in this version's return to SOSCF after a
close rejection. They do not identify the exact failing internal
argument or establish that every Lean2AH job is affected.

`LeanSCFStart` agrees with the six light-system energies above within
$10^{-11}$ Eh. On FeO it exhausts 100 SmartSCF steps after five
ordinary cycles, with last printed gradient 0.0178311. The independent
driver here counts both stages against a single budget.

## Independent UHF stability audit

The archive preserves the occupied orbitals of the three unrestricted
`NoSOSCF Lean2AH` controls. The [dense UHF audit](M1_SMARTSCF_START.md)
reconstructs the virtual spaces, builds the physical orbital Hessian
independently from four-index integrals and checks its lowest mode with
finite rotations. Direct energies agree within $1.45\times10^{-9}$ Eh
and the largest $\|F_{vo}\|$ is $1.07\times10^{-7}$. All three solutions
have negative curvature.

| Molecule | Pairs | Lowest curvature | Finite difference | ΔE for either ±0.01 (Eh) | After following instability (Eh) |
|---|---:|---:|---:|---:|---:|
| H₂ | 18 | −0.61235646 | −0.61235646 | −3.06×10⁻⁵ | −0.999362218334 |
| N₂ | 294 | −0.91033113 | −0.91033114 | −4.55×10⁻⁵ | −108.664374301728 |
| FeO | 944 | −0.00254931 | ≈−0.00255 | −1.27×10⁻⁷ | −1336.994889042176 |

FeO has two equal negative curvatures within $10^{-11}$ Eh and a
third curvature near zero. The final column starts from the saved
orbitals, uses `start='ao'` with `conv_tol_grad=1.e-7` and follows one
instability in each case. The 143.26 µEh gain in FeO is consistent
with orbital relaxation away from a saddle. This explains the energy
difference separately from the LAPACK failure. It cannot establish
the global minimum.

## Solver checks

At `conv_tol_grad=1.e-8` the four water systems were run with the five
`'lean'` methods and with `'lean2ah'`, def2-SVP and exact J/K. A separate
tight PySCF calculation provides each reference. Both backends use
PySCF level 4 for PBE0. ORCA DefGrid3 uses different quadrature.

| Backend | Runs | Max absolute ΔE (Eh) | Max density element difference | Max gradient norm |
|---|---:|---:|---:|---:|
| CPU | 24 | 1.71×10⁻¹³ | 1.10×10⁻⁸ | 7.29×10⁻⁹ |
| A100, direct J/K | 24 | 7.40×10⁻¹³ | 1.53×10⁻⁸ | 9.10×10⁻⁹ |

All 48 were internally stable without fallback. The same six routes
on H₂, N₂ and FeO on CPU reached the energies in the last column of
the stability table. In the pure AH route, H₂ and N₂ required ordinary
SCF after local rejection and then TRAH to escape a saddle. FeO
stalled before the AH transfer. Ordinary SCF alone had failed to reach
the threshold in 100 cycles. With the plateau check active, transfer to
TRAH at cycle 20 gave the stable root in 31 total steps. These 18 tests
cover small open-shell and stretched-bond examples. Larger transition
metal complexes and geometry-specific examples from the ORCA manual
remain unverified.

```sh
python -m pytest -q tests/test_smartscf_lean.py tests/test_smartscf_kdiis.py tests/test_smartscf_start.py tests/test_smartscf.py tests/test_trah.py
python -m benchmarks.smartscf_lean
python -m pytest -q tests/test_smartscf_gpu.py
for route in lean lean2ah; do
    python -m benchmarks.smartscf --start "$route"
    python -m benchmarks.smartscf --start "$route" --rough
    python -m benchmarks.smartscf --start "$route" --gpu --fastjk
done
```

To rerun the native comparison use a fresh scratch directory and a
local ORCA 7.0.0 installation with `orca_2json`.

```sh
python -m benchmarks.smartscf_lean --run "$SCRATCH/lean-control" \
    --orca /path/to/orca --data "$SCRATCH/lean-reference.json"
```
