# CuH₂ doublet and the native GFN2 mixing option in ORCA 7.0.0

A gas-phase control for the [small-system ALPB tests](M6_GFN_ALPB.md)
returned two very different energies. The following tests check
internal consistency without assuming that either program supplies
a reference ground state. They concern the native GFN2-xTB driver in
ORCA 7.0.0 Linux AVX2. The external xTB executable was not involved.

## Reproduce the switch

```text
! Native-GFN2-xTB PrintMOs VeryTightSCF EnGrad
%scf ConvCheckMode 0 TolE 1e-12 TolMaxP 1e-8 TolRMSP 1e-9 MaxIter 500 end
* xyz 0 2
Cu 0 0 0
H .04 .01 1.45
H .02 .15 -1.45
*
```

For the second calculation insert `UseXTBMixer false` in the same
`%scf` block. Both terminated normally and reported SCF convergence.

| Quantity | Default mixing | `UseXTBMixer false` |
|---|---:|---:|
| Cycles | 44 | 271 |
| Energy (Eh) | −2.784561029409 | −4.925269150411 |
| First H z gradient (Eh/bohr) | −0.091910929900 | −0.027151645305 |
| Cu Mulliken charge | −2.632695 | +0.106462 |
| Lowest empty minus highest occupied orbital (Eh) | −0.460803 | +0.299835 |

Here the orbital diagnostic counts occupations above 0.5 as occupied.
The default printed table gives orbital 6 an occupation of 1 at
+0.020586 Eh and orbital 8 zero at −0.440217 Eh. Interchanging the H
lines, putting H before Cu, or cyclically permuting Cartesian axes
changes neither conclusion. For each column the maximum energy spread
over these four geometries is below $5\times10^{-11}$ Eh.
The minimal first line `! Native-GFN2-xTB` gives −2.784561071675 Eh
and adding only `PrintMOs` gives the same number.

## Check against ORCA's own displaced energies

Vary only the z coordinate of the first H. For step $h$ in Å the
derivative in Eh/bohr is $0.5291772083[E(z+h)-E(z-h)]/(2h)$.
All 24 tight displaced calculations in this table report convergence.

| $h$ (Å) | Default mixing | `UseXTBMixer false` |
|---:|---:|---:|
| 2e−6 | −3.01600316 | −0.02715169 |
| 1e−6 | −3.01478103 | −0.02715155 |
| 5e−7 | −3.01444633 | −0.02715155 |
| 2e−7 | −3.01425423 | −0.02715208 |
| 1e−7 | −3.01437330 | −0.02715208 |
| 5e−8 | −3.01429921 | −0.02715209 |

Only the second column of calculated derivatives agrees with the
corresponding analytic gradient to $5\times10^{-7}$ Eh/bohr. The first
differs by more than 2.92 Eh/bohr at all six steps. The small steps
keep the occupied/empty inversion in the default branch. For a much
larger +0.01 Å displacement both tight jobs exhausted the SCF iteration
budget. The −0.01 Å minimal and tight jobs differ in their branch.
Those controls are excluded from the derivatives.

## Reconstruct the state from the printed orbitals

The [replay](../benchmarks/gfn_cuh2.py) reorders the printed Cu
$d,s,p$ and two H $s$ rows to the native spherical basis, computes
$C^TSC$ and applies symmetric orthonormalization to remove print
rounding. Each table has seven occupied α orbitals. The remaining
six electrons use the displayed β occupations. From this density,
the independent GFN2 evaluation computes the free energy, charge
and $C^T F C$ in the reconstructed orbitals.

| Quantity | Default mixing | `UseXTBMixer false` |
|---|---:|---:|
| Maximum initial metric error | 1.01e−6 | 1.23e−6 |
| Reconstructed energy (Eh) | −3.648525237054 | −4.925269152070 |
| Reconstructed Cu charge | −2.211520 | +0.106461 |
| Max absolute difference of $C^T F C$ and printed diagonal (Eh) | 0.37445 | 5.55e−7 |

[Electrolites GFN2](M6_GFN.md) from its own initial guess gives
−4.925269152103 Eh and −0.027151645275 Eh/bohr for the same component.
Disabling the mixer alone under loose settings still gives
−4.925320060138 Eh. Keep the convergence checks when comparing
energies and gradients.

The energy derivative inconsistency in the default branch is visible
entirely within the ORCA output. The orbital reconstruction supplies
a second check and a positive control for ordering and print precision.
A different stationary state alone would not explain the failed
derivative test. These data cannot identify the internal update,
storage or reporting step responsible, or prove a global minimum.

The [fixed-spin stability follow-up](M6_GFN_STABILITY.md#cuh₂-at-300-k)
identifies **two negative curvatures** at −4.925269152103 Eh.
Both ORCA with KDIIS and a separate 45° start with the mixer off
converge to a differentiable state 467.303 μEh lower. Use that state
for comparisons of the lower solution at 300 K.

## Commands and data

```bash
python -m benchmarks.gfn_cuh2
python -m benchmarks.gfn_cuh2 --full
python -m benchmarks.gfn_cuh2 --run "$SCRATCH/cuh2-new" --orca "$ORCA_PATH" --workers 4 --archive /tmp/cuh2.json
python -m benchmarks.gfn_cuh2 --extract "$SCRATCH/cuh2-new" --archive /tmp/cuh2-check.json
python -m pytest -q tests/test_gfn.py -k cuh2
```

The [archive](../benchmarks/data/gfn_cuh2.json) contains 60 records,
58 normal completions and two SCF failures. The default replay needs
the archive only. `--full` adds the native SCF and reconstruction.
