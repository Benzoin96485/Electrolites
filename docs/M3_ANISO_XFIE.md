# Finite-field susceptibility and the SINGLE_ANISO XFIE comparison

Use `SpinOrbitModel.field_susceptibility` when a measurement specifies a
field magnitude and an orientation or a random powder. It returns both the
isothermal slope and the magnetization divided by the field, with a
zero-field reference. These observables can differ substantially near
saturation. See [Boča, Coord. Chem. Rev. 173, 167–283 (1998)](https://doi.org/10.1016/S0010-8545%2898%2900139-8).

## Example

Run from the repository root using the [archived CoH₂ calculation](../benchmarks/data/aniso_xfie_orca7.json).

```python
import json
from benchmarks.aniso import model
from benchmarks.aniso_xfie import DATA

m = model(json.loads(DATA.read_text())['co'])
a = m.field_susceptibility([5., 12.5, 20.], 3., orientation='xyz')
p = m.field_susceptibility(5., 3., order=53)
z = m.field_susceptibility(5., [0., .35, 3.], orientation=[0., 0., 1.])
print(a.chi_t[0], p.chi_t, z.chi_t[-1])
print(z.moment_mu_b, z.differential_cm3_mol, z.ratio_cm3_mol)
```

Temperatures in K and signed field magnitudes in T broadcast to a common
shape. A (T, 1) temperature array and a (B,) field array give a rectangular
scan. `moment_mu_b` is longitudinal in μB per complex. The arrays
`zero_cm3_mol`, `differential_cm3_mol` and `ratio_cm3_mol` are molar cgs
susceptibilities. `chi_t` stacks the three in this order along a new last
axis and multiplies by temperature, giving cm³ K/mol.

In this example the first z measurement is at zero bias. The archived
moment matrices, packed to ten significant digits, leave a residual
of about 5e−10 μB along z. Consequently the first ratio is `NaN`.
The slope remains well defined. Treat this offset as a numerical
limitation of the rounded electronic data.

## Which orientation?

For a unit vector $n$, write $M_n(B)=n^T\mathbf M(Bn)$ and let $C$
convert μB/T to molar cgs units as in [static magnetism](M3_ANISO.md).
The typical experimental field variable called $H$ in XFIE is supplied
in tesla here as $B$. This is the imposed Zeeman field. The model includes
no sample-shape or demagnetization correction.

```math
\chi_0(n)=C M_n'(0),\qquad
\chi_d(B,n)=C n^T\left.\frac{\partial\mathbf M}{\partial\mathbf B}
                   \right|_{\mathbf B=Bn}n,\qquad
\chi_r(B,n)=C\frac{M_n(B)}{B}.
```

| Choice | Operation |
| --- | --- |
| `orientation=[x,y,z]` | Normalize the direction and use a single longitudinal experiment. |
| `orientation='xyz'` | Average three longitudinal experiments with fields along the positive Cartesian coordinate axes. |
| `orientation='powder'` (default) | Integrate over random orientations of fixed crystallites on the unit sphere, using Lebedev weights. Increase `order` from the default 29 to check convergence. |
| `m.response(T, B*n)` | Evaluate the full vector and differential tensor at **one** bias. |
| `m.chi_t(T, field=B*n)` | Compute $T$ times one third of the trace of that fixed-bias tensor. |

At zero field, averaging $n_i n_j$ gives $\delta_{ij}/3$ for both the
three-axis and uniform spherical rules. They then return the same slope
as the trace divided by three. At finite field the derivative tensor
itself depends on $n$. Even for an isotropic spin half, the fixed-bias
trace divided by three is $(\chi_d+2\chi_r)/3$, while the powder slope
equals $\chi_d$. For the sphere integral see
[Alessio and Krylov, J. Chem. Theory Comput. 17 (2021)](https://doi.org/10.1021/acs.jctc.1c00430)
and the [preprint, Eqs. 24–27](https://www.cambridge.org/engage/api-gateway/coe/assets/orp/resource/item/60c758434c89198600ad4b5e/original/equation-of-motion-coupled-cluster-protocol-for-calculating-magnetic-properties-theory-and-applications-to-single-molecule-magnets.pdf#page=16).
The quadrature averages normalized thermodynamic responses of fixed
orientations, with no field-induced reorientation or texture.

The differential uses the existing analytic thermal divided differences
and, for `zj`, the full mean-field Jacobian. The zero-field reference
requires a stable solution at zero bias. At $B=0$ the ratio equals the
slope only if the projected zero-field moment vanishes. Otherwise it is
`NaN`. The powder has zero projected moment at the origin by symmetry.
For the other cases the numerical zero threshold is $64\epsilon S$, where
$S$ sums the Frobenius norms of the contributing moment arrays with
absolute ensemble coefficients. Tiny symmetry-breaking offsets in input
data can dominate $M/B$ near zero. Check the zero-bias moment when
working with rounded matrices.

For a vanishing offset, $|B|\mu_B S < 10^{-5} k_BT$ and
$|M_n| < 10^{-5}S$, the ratio uses Simpson integration of the analytic
slope between 0 and $B$. This avoids amplifying cancellation in an
extremely small magnetization. The [tests](../tests/test_aniso_xfie.py)
check the spin-half hyperbolic tangent to fields as small as $10^{-19}$ T,
a uniaxial powder against a one-dimensional integral, zero-field offsets
and a mixed spin-one model with mean-field feedback.

## What ORCA 7.0.0 prints

The [SINGLE_ANISO manual, section 5.33](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html)
specifies `XFIE` in tesla with columns for zero field, $dM/dH$ and $M/H$.
It leaves the orientation rule unspecified. To identify the rule in this
build, two fresh native calculations used CoH₂, def2-SVP, CASSCF(7,5)
with ten quartets, SOC, `MLTP 8`, `XFIE 3.` and `TINT 5., 20., 3`.
Only the coordinates changed by a 45° rotation about y. Each analysis
uses all 40 spin–orbit states from its own `.CASSCF.anisofile`.

The entries below are $\chi T$ in cm³ K/mol at 5 K and 3 T.

| Orientation | Source | Zero field | Differential | Ratio |
| --- | --- | ---: | ---: | ---: |
| Original | Native XFIE | 3.87850398 | 0.39502094 | 1.8582077 |
| Original | Three axes | 3.87852872 | 0.39502102 | 1.85820793 |
| Original | Powder, order 53 | 3.87852872 | 0.71385932 | 2.22895761 |
| Rotated | Native XFIE | 3.87850647 | 0.73019938 | 2.2947887 |
| Rotated | Three axes | 3.87853121 | 0.73019949 | 2.29478893 |
| Rotated | Powder, order 53 | 3.87853121 | 0.71385907 | 2.22895841 |

The two finite-field tables labeled as tensors contain diagonal entries
only. These reproduce three separate longitudinal bias experiments.
For example, the original differential diagonal at 5 K is
(0.262884, 0.352574, 0.569605). A single bias along z gives the full
differential tensor times T with an xz component of 0.078804 and a trace
divided by three of 0.2370595. The native scalar is the mean of the
three reported diagonal entries to print precision. Treat the entries
as three measurements in that chosen frame. Rotating this diagonal array
as a Cartesian tensor would preserve its trace and miss the observed change.

Across the two native runs and standalone controls at 0.35, 3 and −3 T,
21 temperature rows with `zJ=0` give maximum relative errors of 1.98e−7
for the three-axis differential and 1.33e−7 for the ratio. Each reported
finite-field diagonal component agrees within 1.52e−6 cm³ K/mol.
The zero-field column differs by up to 6.41e−6 relative, consistent
with the [earlier zero-field comparison](M3_ANISO.md#validation).
For `TINT` requests of 3, 5 and 7 temperatures the program announces
4, 6 and 8 points respectively. The tables actually contain 3, 5 and 7
rows at the requested temperatures. The parser checks those rows.

To separate angular quadrature from changes in the underlying electronic
calculation, a 45° rotation of exactly the same moment matrices changes
both order-53 powder quantities by less than 1e−13. A second integration
uses 34 Gauss–Legendre nodes in $\cos\theta$ and 68 azimuths. It computes
Zeeman moments explicitly and uses a five-point field derivative with
0.001 T spacing. On both native datasets the largest difference from
the analytic Lebedev calculation at 5 K and 3 T is 1.0e−11 cm³ K/mol.

### Intermolecular feedback diagnostic

On the same original data, adding `ZJPR -0.12` cm⁻¹ gives the following
at 5 K and 3 T.

| Source | Zero field | Differential | Ratio |
| --- | ---: | ---: | ---: |
| Native | 3.62128454 | 0.41902496 | 1.8515607 |
| Three axes, full spin feedback | 3.62130536 | 0.41310669 | 1.84108843 |
| Diagnostic, axial feedback only | 3.64471524 | 0.41902502 | 1.85156088 |

The diagnostic keeps the Zeeman operator fixed and substitutes
$n(n^T\mathbf S)$ for the spin entering mean-field feedback along each
Cartesian axis. Across three temperatures the finite-field relative
errors fall below 1.56e−7. The zero-field relative error instead rises
to 0.00647. The pattern also appears in [magnetization](M3_ANISO.md#validation).
It identifies a numerical model consistent with these outputs. Only the
benchmark applies the diagnostic projection.

## Replay

```bash
python -m benchmarks.aniso_xfie --quadrature 34
python -m pytest -q tests/test_aniso_xfie.py
```

For fresh output use the `input` strings in the JSON archive. In an empty
directory create `co/co.inp` and `rot/co.inp` from the corresponding keys.
In each subdirectory run `"$ORCA_PATH/orca" co.inp >co.out 2>co.err` with
the Linux x86-64 shared OpenMPI 4.1.8 AVX2 build of ORCA 7.0.0. Retain
both `.CASSCF.anisofile` files. Both drivers exited 0 and printed both
the utility and driver completion markers here.

For the extra controls, copy `co/co.CASSCF.anisofile` into `control/`.
Save the `weak`, `seven`, `reversed` and `mean` inputs there as `NAME.in`.
From that directory run `"$ORCA_PATH/otool_single_aniso" < NAME.in > NAME.out`
for each input, using ordinary input files. All four utility runs exited
0 with the completion marker. Use
`python -m benchmarks.aniso_xfie --collect DIR` from the repository root to
compare the fresh runs. The [benchmark](../benchmarks/aniso_xfie.py) checks
completion markers and matches fields and temperature rows to the inputs.
