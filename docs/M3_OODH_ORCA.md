# PBE-QIDH orbital and derivative checks against ORCA 7.0.0

See [the variational definition](M3_OODH.md) for the energy, nuclear
derivative and paper comparison. The
[native benchmark](../benchmarks/oodh_orca.py) separates four questions.

1. Does an analytic nuclear derivative follow the **same executable's**
   single-point energies?
2. Is the energy of a given set of orbitals consistent between codes?
3. Is that determinant stationary for the independently evaluated energy?
4. Does switching the spin restriction for a closed shell give the same
   answer when the determinant remains spin paired?

## Matched inputs

All H₂O and NH₂ runs used def2-SVP, def2-SVP/C, all electrons,
ExtremeSCF, NoSym, NoAutoStart and independent initial guesses. The
tilted geometries and charge and spin states are in
[the driver](../benchmarks/oodh.py). Native RIJK denotes `def2/JK`.
The exact J/K rows use `NoCOSX NORI` plus an explicit RI-MP2 or
OO-RI-MP2 keyword to keep the perturbation integrals fitted.

| Tag | Extra simple keywords | PT2 treatment |
|---|---|---|
| a | `NoCOSX NORI RI-MP2` | fixed GKS |
| m | `NoCOSX NORI OO-RI-MP2` | optimized |
| j | `RIJK def2/JK` | fixed GKS |
| d | `RIJK OO-RI-MP2 def2/JK` | optimized, orbital iteration |
| o | `RIJK-OO-MP2 def2/JK` | optimized, dedicated RIJK |

Rows with a leading `u` request UKS for closed-shell water. Tags
v, t, l, k, i repeat a, m, j, d, o with exact QIDH coefficients. The
native PBE-QIDH preset prints 0.69 and 0.33. To use the unrounded
parameters also change **both** correlation coefficients, as specified
in [the ORCA 7 DFT manual, Table 3.9](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/DensityFunctionalTheory.html).

```text
%method
 ScalHFX 0.6933612743506347
 ScalDFX 0.3066387256493653
 ScalGGAC 0.6666666666666666
 ScalLDAC 0.6666666666666666
 ScalMP2C 0.3333333333333333
end
```

An earlier **input error** changed only `ScalDFC` to 2/3 for the
DFT correlation, leaving the LDA coefficient unspecified. For row v
this gave an analytic-minus-numerical slope of +5.86e−5 Eh/bohr on
water. Specifying both coefficients gives +8.27e−7 Eh/bohr even
though the printed center energy agrees to twelve decimal places.
Controls varying the exchange and PT2 weights separately localized
this effect to the incomplete correlation specification. The archive
contains the corrected inputs only.

## Nuclear derivatives of native energies

The [small archive](../benchmarks/data/oodh_orca7.json) contains
six energy values per row, including the independent SP and EnGrad at
the center, and the full Cartesian gradient. The displaced coordinate
is the z component of the **first hydrogen**. Take centered differences
at 0.002 and 0.004 bohr and extrapolate with weights 4/3 and −1/3.
Across 25 series (150 calculations) the two estimates before
extrapolation agree within 1e−6 Eh/bohr. The table uses DefGrid3.
All entries are Eh/bohr.

| System and tag | EnGrad | Energy slope | EnGrad − slope |
|---|---:|---:|---:|
| H₂O a | 0.0091022843 | 0.0091014507 | +8.34e−7 |
| H₂O m | 0.0089759882 | 0.0089754619 | +5.26e−7 |
| H₂O j | 0.0090986278 | 0.0091069939 | −8.37e−6 |
| H₂O d | 0.0089723102 | 0.0089809836 | −8.67e−6 |
| H₂O o | 0.0090070121 | 0.0089810153 | +2.60e−5 |
| H₂O uo | 0.0090027131 | 0.0089809920 | +2.17e−5 |
| NH₂ m | −0.0015357147 | −0.0015357077 | −7.08e−9 |
| NH₂ j | −0.0014488992 | −0.0014434859 | −5.41e−6 |
| NH₂ d | −0.0015400405 | −0.0015345418 | −5.50e−6 |
| NH₂ o | −0.0015255175 | −0.0015345360 | +9.02e−6 |

On both molecules and with both coefficient sets, the **two optimized
RIJK energy slopes** agree to 4e−8 Eh/bohr. Their analytic gradients
differ by more than 1.3e−5 Eh/bohr on this component. A smaller baseline
difference already exists for the ordinary RIJK route. Changing RKS
to UKS on water reproduces the same energy and analytic gradient in
the orbital-iteration route to the printed precision. The dedicated
RIJK route changes by 2.42e−8 Eh and 4.30e−6 Eh/bohr. Neither the
absolute energy offset of a second program nor its XC grid can
explain a comparison made entirely within ORCA.

## Independent variations at the exported orbitals

For each of the 25 centers, read the orbitals and overlap from
`orca_2json`, permute real spherical harmonics and restore metric
orthogonality with a symmetric inverse square root. The overlap
tolerance is 1e−7. Repeat the GKS and PT2 energy evaluation **without
optimizing those orbitals**. The program separately reoptimizes from
its own GKS solution. At each optimized export, change the largest
independent orbital-gradient component by ±0.001 and ±0.0005 rad.
The derivative from the four energies agrees with the full per-spin
gradient within 4.7e−11 Eh/rad. The exports remain slightly above the
independent stationary energy, by at most 3.20e−8 Eh.

The absolute offset at DefGrid3 versus the independent unpruned level 4
grid is at most 4.07e−6 Eh. Subtracting the offset of the matching
ordinary GKS + PT2 energy leaves at most 9.37e−10 Eh. We repeated all
15 preset centers using `IntAcc 8`, `AngularGrid 7`, `GridPruning 0`
and [matching PBE constants](M2_DH_MGGA_RSH_GRAD.md). With an
independent level 5 grid the absolute difference drops to 1.26e−8 Eh
and the difference in energy lowering to 1.26e−10 Eh. The maximum
angular derivative error is 6.37e−11 Eh/rad.

To test the cause of nonstationarity, let $g$ be the full per-spin
orbital gradient in the semicanonical frame, $P$ the corresponding
PT2 correction to the per-spin density, and $F$ the GKS matrix. Define

$$
 A = 2(F_{vo}P_{oo}-P_{vv}F_{vo}), \qquad
 B = 2 C_v^T (f_{\rm xc}:P_{\rm total}) C_o .
$$

Here the kernel in $B$ includes the grid XC terms only, with the
two density channels for UKS. The following are maximum absolute
components in Eh/rad after the grid and constant controls. The
alternative gradients are diagnostics computed at the same orbitals.

| System and tag | $g$ | $g-A/2$ | $g-A$ | $g-A-B/2$ |
|---|---:|---:|---:|---:|
| H₂O m | 5.14e−5 | 1.04e−7 | 5.14e−5 | 1.70e−4 |
| H₂O d | 5.14e−5 | 1.04e−7 | 5.14e−5 | 1.70e−4 |
| H₂O o | 2.20e−4 | 1.70e−4 | 1.19e−4 | 1.04e−7 |
| H₂O uo | 1.02e−4 | 5.12e−5 | 1.04e−7 | 1.19e−4 |
| NH₂ d | 3.80e−5 | 8.45e−8 | 3.80e−5 | 1.36e−4 |
| NH₂ o | 7.57e−5 | 3.79e−5 | 8.46e−8 | 9.91e−5 |

The two weights on $A$ follow the pattern previously observed in
[HF-based OO-MP2](M3_OOMP2.md). The extra half-weight on $B$ is
specific to the **restricted** dedicated RIJK calculation here.
These results identify terms of the right sign and magnitude. They
cannot establish how the closed-source implementation evaluates
them, or explain every part of its nuclear derivatives. The library
uses the full derivative throughout.

## Reproduction

```bash
python -m benchmarks.oodh_orca
python -m benchmarks.oodh_orca --write "$work"
```

In each generated directory run `orca case.inp >case.out 2>&1`.
For the undisplaced EnGrad cases run `orca_2json case.gbw -json`
with the supplied configuration. Then collect and re-evaluate.

```bash
python -m benchmarks.oodh_orca --read "$work" --save "$work/check.json"
python -m benchmarks.oodh_orca --read "$work" --replay --grid 4
python -m benchmarks.oodh_orca --read "$work" --replay --aligned --grid 5
```

This covers the 150 native energy and gradient runs, 15 matched PBE
centers and 20 ordinary and optimized O₂⁺ single points. The archive
stores numerical observables and input digests for the water and NH₂
series. The tests replay the energy differences and fit the oxygen
curves without an ORCA installation. Orbital replay requires the local
exports.
