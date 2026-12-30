# ORCA 7.0.0 RIJCOSX energy and gradient checks

## What changes when final integration is toggled?

In the tested ORCA 7.0.0 RI-MP2 calculations, turning `UseFinalGridX`
on or off changes the total energy by a geometry-dependent amount. All
270 corresponding Cartesian gradient components printed in the `.engrad`
files are identical. This is an internal comparison of ORCA energies and
gradients. Its interpretation does not require matching Electrolites'
quadrature to ORCA's.

The [input and output archive](../benchmarks/data/cosx_orca7_derivatives.json)
contains total energies, every gradient component, printed grid sizes and
whether the final integration was reported. The
[geometry and original ORCA archive](../benchmarks/data/cosx_orca7.json)
supplies the coordinates in angstrom. The 20 settings cover 124 distinct
setting/geometry pairs. Six central repeats in the smaller-step run agreed
exactly before merging. Calculations ran serially per input with ORCA
7.0.0 for Linux x86-64 AVX2. The SCF outputs identify the legacy COSX
implementation. No inference about other implementations or versions
follows from these data.

The default water and formaldehyde input begins with

```text
! RHF RI-MP2 def2-SVP def2/J def2-SVP/C RIJCOSX DEFGRID2 VeryTightSCF EnGrad NoFrozenCore
```

NH₂ uses UHF and multiplicity 2. The paired input adds

```text
%method
 UseFinalGridX false
end
```

For every molecule, move the first atom along z by $0,\pm h$, for
$h=0.001,0.0005,0.00025,0.000125$ bohr. Let $A$ be the default run
and $B$ the one with final integration disabled. Define
$\Delta E=E_A-E_B$. The central correction is in µEh and the four
columns after it give $[\Delta E(+h)-\Delta E(-h)]/(2h)$ in µEh/bohr.

| molecule | ΔE at center | 0.001 | 0.0005 | 0.00025 | 0.000125 | max gradient change |
|---|---:|---:|---:|---:|---:|---:|
| H₂O | +185.720016 | +897.246 | +896.727 | +896.786 | +896.708 | 0 |
| NH₂ | −1.267041 | −339.742 | −336.406 | −334.480 | −337.792 | 0 |
| H₂CO | +112.104553 | +94.589 | +45.639 | +45.732 | +45.556 | 0 |

The maximum gradient change is taken across **all nine geometries** for
each molecule. Corresponding runs also have the same printed point counts.
The water output prints an exchange energy change of +0.000185720 Eh on
final integration, and the same RI-MP2 correlation energy −0.203471733 Eh
in the pair. The near-zero final correction in NH₂ still has a sizeable
derivative. The largest displacement in H₂CO gives a different slope,
so the three smaller displacements provide a check on that sensitivity.
Their spread is below 2% of the mean magnitude for all three molecules.
Rounding of the 12-decimal energies contributes at most about
0.008 µEh/bohr to the smallest-step correction slope.

If both settings returned the exact derivative of their own reported
energy, subtracting their gradients would give the slope of $\Delta E$.
The stable nonzero slopes and unchanged gradients are inconsistent with
that identity at the measured precision. The data establish a reproducible
limitation of using these outputs as strict energy derivatives. They do
not identify a source-code defect, assign all the residual to one setting
or establish that the default calculation is less accurate than another
quadrature.

## Controls within a single executable

For H₂O the table gives
$10^6\{[E(+h)-E(-h)]/(2h)-g_{\mathrm{O}z}\}$ in µEh/bohr, including
the RI-J / four-center K control at the same J and correlation bases.

| setting | HF, 0.001 | HF, 0.0005 | RI-MP2, 0.001 | RI-MP2, 0.0005 |
|---|---:|---:|---:|---:|
| RIJONX | −0.127 | −0.076 | −0.525 | −0.475 |
| DEFGRID1 | −591.290 | −590.399 | — | — |
| DEFGRID2 | +74.332 | +74.614 | +21.023 | +21.214 |
| DEFGRID3 | +0.031 | +0.089 | +20.050 | +20.102 |
| DEFGRID2, no-final | −52.288 | −51.486 | −876.223 | −875.513 |
| DEFGRID2, three | −0.329 | −0.098 | +28.565 | +28.791 |
| DEFGRID2, three-response | — | — | −62.944 | −62.718 |
| DEFGRID2, same | −0.502 | −0.209 | −67.894 | −67.606 |
| DEFGRID2, same-no-fit | −0.148 | −0.095 | −173.135 | −173.083 |

The [ORCA 7 RI chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/ri.html)
describes the three SCF grid stages and the final-integration switch.
The [MP2 chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html)
and [grid settings](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/numericalintegration.html)
give separate controls for the Z-vector, its right-hand side and the
MP2 derivative quadrature. The archive records each exact request.

- `three` requests `GridX 3,3,3` and `IntAccX 4.338,4.338,4.338`.
  The printed SCF counts for water are 7780, 7780 and 8990, with final
  accuracy 4.678. Requesting three identical parameters did not produce
  three identical grids. The default DEFGRID2 counts are 1652, 3498 and
  7780. The leading 12756 in the archive is the separately printed
  DFT grid.
- `three-response` also sets `Z_GridX 3`, `Z_IntAccX 4.338`,
  `Z_GridX_RHS 2` and `%mp2 GridX 3 IntAccX 4.338 end`. The MP2
  derivative grid changes from 15746 to 7780 points. Relative to `three`,
  all five total energies are unchanged at printed precision but the
  gradients change by up to 92.476 µEh/bohr. The response and derivative
  controls were changed together.
- `same` additionally disables the final integration. For HF the response
  controls are omitted. The smaller HF residual supports an effect of
  grid staging. The MP2 residual persists.
- `same-no-fit` adds `UseSFitting false` and `UseQGradFit false`. The
  latter is necessary in this executable when overlap fitting is disabled.
  Disabling the fits does not remove the MP2 discrepancy.

The two independent interventions, changing energies through the final
integration and changing gradients through response quadrature, distinguish
two sources of sensitivity. The runs do not show which internal terms
are used in each module. [Electrolites' checks](M6_COSX_MP2.md) keep the
SCF, response and gradient on a single final grid and use their own
finite-displacement tests.

## Reproduction

Use a licensed local ORCA installation and a scratch directory for
`TMPDIR`. Each geometry runs in a fresh directory. `--workers` sets the
maximum simultaneous serial runs. With no executable, the last command
alone checks the archived numbers against both the original central
calculations and the displaced energies.

```bash
python -m benchmarks.cosx_audit replay --orca /path/to/orca
python -m benchmarks.cosx_orca_derivatives --orca /path/to/orca --workers 5 \
  --molecules h2o nh2 h2co --out main.json
python -m benchmarks.cosx_orca_derivatives --orca /path/to/orca --workers 5 \
  --molecules h2o nh2 h2co --fine --out fine.json
python -m benchmarks.cosx_orca_derivatives --merge main.json fine.json --out combined.json
python -m pytest -q tests/test_cosx_orca_diagnostics.py
```
