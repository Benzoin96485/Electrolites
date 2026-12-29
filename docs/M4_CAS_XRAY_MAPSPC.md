# CASSCF SOC scattering planes from orca_mapspc 7.0.0

The [amplitude check](M4_CAS_XRAY_RIXS.md) compares two files
from one calculation. This additional test sends the original inelastic
files and controlled copies to the matching ORCA plotter. It isolates
three effects in different parts of the output.

* A signed scalar in each record accounts for the negative direct
  intensities. Replacing this field alone leaves **every total
  intensity unchanged** on the tested grids.
* The total planes reproduce a sum with the **absolute value** of each
  resonant denominator. This changes interference even for real dipoles.
* Selecting Lorentzian profiles on both axes leaves a Gaussian factor
  on the energy loss axis. The flag `-q` changes this factor.

The evidence applies to the tested ORCA 7.0.0 CASSCF SOC files and
options. It does not establish the program's internal implementation.
The [benchmark](../benchmarks/cas_xray_mapspc.py) implements the
observed plotting rule for this test only. Electrolites uses the
[complex resonant amplitude](M3_ROCIS_RIXS.md#intensity-convention)
and nonnegative direct strengths. All measurements below can be made
without an Electrolites electronic structure calculation.

## The twentieth field

Each product record contains an intermediate index, nine real parts,
nine imaginary parts and a scalar $s$. Let $T$ denote the printed
three-by-three complex product. For the scalar diagnostic only, restore
its xx entry from rank one as in the [phase check](M4_CAS_XRAY_RIXS.md).
Call the resulting matrix $A$. Comparing with each printed $s$ gives

$$
 s \simeq \operatorname{Re}\sum_{ab} A_{ab}^2
       = \sum_{ab}(\operatorname{Re} A_{ab})^2
          -\sum_{ab}(\operatorname{Im} A_{ab})^2.
$$

The largest residual divided by the largest absolute scalar in the
same run is below 1.82e−12. A direct strength per state, as defined by
[ORCA 7 section 5.8.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html),
requires the **sum** of those two squared norms. The candidate
$s_+=\sum_{ab}|A_{ab}|^2$ is invariant to conjugation of either factor
in the rank-one product. This property permits a check independent of
the incoming phase diagnosis.

Of 204,480 printed scalars, 94,388 are negative. For each of ten files,
replace only field 20 by $s_+$ in a separate copy. Keep the original
eighteen components, including the repeated xx, and the pole energies.
The ten direct planes have 3,261 negative grid points originally and
zero after replacement. Reproduction of the direct planes before and
after this edit also requires the line shape below. Negative individual
scalars can be masked by sums over many paths, as in tetrahedral MnO₄⁻.

## The total plane

For incident energy $x$ and energy loss $y$ in eV write
$z_v=E_v-E_i-x-i\Gamma/2$ and $\delta=E_f-E_i-y$. The following
description of the output uses the **printed** $T_v$ as it stands.

$$
 \begin{aligned}
 B(\delta) &= \frac{W}{\delta^2+(W/2)^2}
              \frac{\exp[-(\delta/q)^2]}{q},\\
 I_{\rm total} &= C\,x(x-y)^3\sum_{if}B(\delta)
               \left\|\sum_v\frac{T_v}{|z_v|}\right\|_F^2,\\
 I_{\rm direct} &= C\,x(x-y)^3\sum_{if}B(\delta)
               \sum_v\frac{s_v}{|z_v|^2}.
 \end{aligned}
$$

The files already include initial-state weighting. The conversion
27.2113834 eV/Eh follows independently from the center of the single
pole. Divide out $x(x-y)^3$ at fixed loss and locate the minimum of the
quadratic reciprocal intensity. The single-pole maximum sets
$C=2.03211629882\times10^{-6}$ in these plotting units once for all
cases. There is no independent calibration of absolute cross sections.

### Control files

The [script](../benchmarks/cas_xray_mapspc.py) writes complete 20-field
records. There is one initial-final pair with 2 eV loss. Only xy is
nonzero, so an error in xx has no effect. The first product is 0.001
at 472 eV. A second at 472.7 eV has the same magnitude with relative
phase $1,-1,i$ or $-i$. Both direct weights are positive $10^{-6}$.
All four files have identical direct planes.

At the first resonance put $r=0.2/|0.7-0.2i|$. With equal products
the predicted total divided by the single-path intensity is
$(1+r)^2$ for an absolute denominator and $1+3r^2$ for a complex
denominator. Their difference is observable without any normalization
choice. For relative phase $\pm i$ the absolute denominators predict
zero interference, while complex denominators predict opposite signs.

| Products | Maximum error with absolute denominator | Maximum error with complex denominator |
|---|---:|---:|
| One path | 5.68e−13 | 5.68e−13 |
| Equal | 4.76e−13 | 0.4580 |
| Opposite | 5.46e−13 | 1.4147 |
| Relative phase +i or −i | 5.92e−13 | 0.5234 |

Errors use the maximum absolute deviation over the grid divided by the
largest absolute value in the plotted plane. A common phase of $i$ on
both equal products and switching `RIXS` to `RIXSSOC` independently give
the same result for this control.

With `-l0 -l1` the log reports two Lorentzian widths. Keeping
$\Gamma=0.4$ and $W=0.35$ eV, removal of the exponential alone changes
the single-pole direct map by 2.42% for default $q=1$, 24.8% with
`-q0.2` and 0.117% with `-q5`. The formula including the extra factor
agrees within 6e−11 for all controls, including two widths of 0.7 eV.

### Molecular files

The first two columns count negative last fields and negative pixels
in the direct plane. The errors compare the **total** using the two
denominators. Both tests keep the same energies, loss profile and
printed products. These errors measure the treatment of the poles in
the plotting step, separately from the export differences.

| System | Fields | Pixels | Absolute | Complex |
|---|---:|---:|---:|---:|
| [Ti(H₂O)]³⁺ K | 713 | 945 | 1.02e−11 | 0.10155 |
| [Ti(H₂O)]³⁺ L | 1,955 | 954 | 7.13e−12 | 0.22533 |
| NH₂ K | 89,965 | 1,362 | 1.38e−11 | 0.000953 |
| Distorted MnO₄⁻ L | 0 | 0 | 4.20e−11 | 0.20597 |
| Distorted MnO₄⁻ K | 0 | 0 | 9.47e−11 | 0.03219 |
| Tetrahedral MnO₄⁻ K | 328 | 0 | 8.44e−11 | 0.001362 |
| R1 | 496 | 0 | 8.17e−11 | 0.005932 |
| R2 | 419 | 0 | 8.68e−11 | 0.001064 |
| R3 | 247 | 0 | 8.16e−11 | 0.002105 |
| R4 | 265 | 0 | 8.75e−11 | 0.000233 |

The [numerical report](../benchmarks/data/cas_xray_mapspc_orca7.json)
includes both direct comparisons, each within 9.48e−11 of the
respective peak. The lowest direct intensities in Ti L and NH₂ are
−58.58 and −137.16 in the program's plotting units.

## Reproduction

Use scratch directories that do not yet exist. Reuse the first step
from the [phase check](M4_CAS_XRAY_RIXS.md#reproduction) if available.

```bash
python -m benchmarks.cas_xray_rixs --run "$SCRATCH/legs" --orca "$ORCA_PATH/orca"
python -m benchmarks.cas_xray_mapspc --paths "$SCRATCH/legs" --run "$SCRATCH/planes" \
    --mapspc "$ORCA_PATH/orca_mapspc" --output "$SCRATCH/planes.json"
python -m pytest -q tests/test_cas_xray_mapspc.py
```

Each invocation uses its own directory. A Ti L-edge example is

```bash
orca_mapspc case.inel.casscf.rixssoc RIXS -x0471 -x1481 -x20 -x34 -w0.4 -g0.35 -l0 -l1 -n41 -m41
```

The 41×41 incident/loss windows in eV are 469–475 and −1–5 for the
controls, 4975–4984 and 0–4 for Ti K, 471–481 and 0–4 for Ti L,
402–406 and 0–30 for NH₂, 656–676 and 3–8 for Mn L, and 6529–6539
and 654–677 for Mn K. Raw negative counts and interference can change
with phases and rotations in regenerated files. Use the comparisons
to the same input file for every run.
