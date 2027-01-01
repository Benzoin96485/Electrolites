# DROP angular weight pruning

Use `wleb_prune` with `scheme='ORCA7'` for fixed-radius SvdW-DROP,
[CFC-DROP](M3_CFC_DROP.md) or
density-dependent Isodensity-DROP. Both [MOIST](M3_MOIST.md) and
[pressure](M3_PRESSURE.md) expose the option. In a combined calculation
attach the solvent first. The pressure terms inherit its surface settings.

```python
from pyscf import gto, scf
from electrolites import moist, pressure

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46',
            basis='sto-3g', verbose=0)
wet = moist.attach(scf.RHF(mol), 'CPCM', eps=78.355, cavity='DROP',
                   scheme='ORCA7', wleb_prune=4, lebedev_order=15,
                   point_potential=True)
mf = pressure.attach(wet, pv=2.)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
print(mf.nuc_grad_method().kernel())
print(mf.with_pressure.surface.pruning_info)
```

`drop.build`, `drop.project` and `drop.for_molecule` accept the same
controls. The CFC-DROP molecule interface defaults to the ORCA 7
scheme with level 2. On other surfaces the original area mask remains
the default when `wleb_prune` is omitted. Explicit level 0 disables smooth weight pruning, retaining
a numerical cutoff tied to the main DROP tolerance. To reproduce a
specific ORCA 7 level-0 job, set `drop_tolerance` to its printed
`Main tolerance`. This argument controls the cutoff only. It is separate
from `tol`, the accuracy of the local projection solver.

| `wleb_prune` | Smooth switch interval | Hard angular cutoff |
|---|---|---|
| 0 | disabled | $0.05$ times `drop_tolerance` (default $10^{-10}$) |
| 1 | $10^{-12}$ to $10^{-10}$ | $10^{-12}$ |
| 2 | $10^{-10}$ to $10^{-8}$ | $10^{-10}$ |
| 3 | $10^{-8}$ to $10^{-6}$ | $10^{-8}$ |
| 4 | $10^{-6}$ to $10^{-4}$ | $10^{-6}$ |
| 5 | $10^{-4}$ to $10^{-2}$ | $10^{-4}$ |

ORCA 7 defaults to level 2. Its `FASTMOIST` and `VERYFASTMOIST`
select 86 points and level 4, or 50 points and level 5. In PySCF
these correspond to `lebedev_order=15` and `11`. These settings
describe the grid portion of those presets. Both external controls
below explicitly use `ESP exact` to isolate the grid changes from the
[RI potential approximation](M3_MOIST_RI_ESP.md), which has separate seeded controls.

## Source and algorithm

The [ORCA 7.0 manual, `2.14 and Table 2.98](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
gives the level names and switching windows. The projection framework
follows [Wittmann and Pausch, Eqs. 13–38](https://doi.org/10.26434/chemrxiv.15003893/v2).
The pruning details were checked against the authors' public
MOIST v1.2.1-alpha code at `ba52c8c`, including its
[thresholds](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/drop/parameters.f90#L338-L418),
[ordering of operations](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/drop.f90#L896-L970)
and [switch parameters](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/drop/switching.f90#L154-L183).
The ChemRxiv supplement was unavailable. No part of this pruning
implementation relies on that supplement. The [MOIST 2.0 change log](https://github.com/lukaswittmann/moist/blob/3475f9c2655b6616807e9e2e630899db7f94216d/docs/changelog.rst#L27)
describes a different switch on the anchor factor and on the gate.
The API rejects this combination with `scheme='MOIST2'`.

Let $u_i$ be the Lebedev angular weight normalized so that
$\sum_i u_i=4\pi$, $F_i$ its iSwiG factor, $R_i$ the radius of the
parent atom, $J_{ib}$ the projection area Jacobian and $g_{ib}$ the
combined geometric gate on branch $b$. The manual labels its table
in area units. In the public implementation the
[initial weights](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/drop/setup.f90#L155-L180)
are angular. The [area conversion](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/drop/properties.f90#L207-L214)
multiplies by $R_i^2$ separately. With cutoff $c$ the implementation
uses these operations.

1. Require $u_i F_i>c$ before searching for projections.
2. Set $x_{ib}=u_i J_{ib}g_{ib}$. At levels 1–5 apply $x\mapsto xP(x)$.
   With $t=(x-c)/(99c)$, $P=0$ below the window and $P=1$ above it.
   Inside, $P=[1+\exp(t^{-2}-(1-t)^{-2})]^{-1}$.
   The [constructor](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/drop.f90#L596-L609)
   uses a separate parameter pair for the geometric gates.
3. Compute softmax probabilities from the projection distances.
   [Filter the siblings](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/drop/filter.f90#L210-L267)
   whose initial probability is at most $c$, keeping at least the
   strongest branch. Normalize again over survivors to obtain $s_{ib}$.
4. The geometric area for the Gaussian width is
   $A^0_{ib}=R_i^2 x_{ib}P(x_{ib})s_{ib}$. The final area is
   $A_{ib}=F_i A^0_{ib}$. The [second hard mask](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/drop/filter.f90#L68-L75)
   retains $A_{ib}/R_i^2>c$.

### Derivatives

On a fixed set of branches the first and second derivatives of $xP$
are $P+xP'$ and $2P'+xP''$. The reverse projection propagates the
first derivative to the gate and the Jacobian. The explicit $R_i^2$
factor lies outside the switch, which matters when differentiating
radii. The second-order projection uses both derivatives for the area,
Gaussian exponent, response to changes in AO density and nuclear
Hessians. The [local tests](../tests/test_drop_pruning.py) check a
normalized spherical Gaussian against its explicit density-dependent
radius, perturb coordinates and radii together, and differentiate
the pressure volume gradient.

The smooth weight switch coexists with discrete selection.
`Surface.pruning_info` includes the relative margins to the anchor,
sibling and final cutoffs, including rejected candidates. A sibling
margin of infinity means no competing branches were present. For
explicit levels, derivatives at relative margins up to $10^{-6}$ are
rejected. These are distances in weighting variables. Even when a
single geometry is regular, a finite displacement can cross a cutoff.


## External checks

The [ORCA archive](../benchmarks/data/drop_pruning_orca7.json) contains
41 EnGrad calculations with HF/def2-SVP, water as solvent and tightened
SCF thresholds. There are 25 center records and 16 displacements.
The largest final orbital gradient was $1.66\times10^{-10}$ or less.
Of the 25 centers, 12 span all six levels on the two DROP surfaces,
using 110 Lebedev points per atom for water.

| Level | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| SvdW-DROP retained | 255 | 253 | 248 | 241 | 222 | 211 |
| Isodensity-DROP retained | 255 | 253 | 248 | 240 | 222 | 211 |

The implicit ORCA default reproduced the explicit level-2 result.
`FASTMOIST` and `VERYFASTMOIST` with `ESP exact` reproduced the
corresponding explicit settings, retaining 181 and 108 points.
All three native pairs agree in every printed gradient component,
total energy and archived surface field. Additional calculations
cover finer grids, open-shell amidogen, SLIC, Gaussian potentials
and combined C-PCM, GOSTSHYP and pV.

For the 590- and 974-point SvdW-DROP grids at level 5, one and 32
retained points had a logarithmic projection-weight slope differing
from unity by more than $10^{-6}$. Both grids exercise the smooth
transition. The [driver](../benchmarks/drop_pruning_orca.py) matched
all 9,787 center points by position and parent atom. The following are
maximum absolute differences for fresh CPU calculations.

| Quantity | Maximum absolute difference |
|---|---:|
| Position (bohr) | 1.80e-9 |
| Area (bohr²) | 8.99e-10 |
| iSwiG factor | 4.05e-10 |
| Gaussian width (bohr⁻¹) | 6.97e-9 |
| Total energy (Eh) | 5.14e-10 |
| Medium contribution (Eh) | 6.12e-10 |
| Nuclear gradient component (Eh/bohr) | 6.09e-10 |

Both energy maxima occur in the combined 2 GPa pV and 10 GPa GOSTSHYP
case. The conversion inferred from the native pV energy and volume
is $3.39893092\times10^{-5}$ atomic units per GPa. PySCF constants
give $3.39893098\times10^{-5}$. This accounts for
$6.06\times10^{-10}$ Eh of the medium difference. The table reports
the raw errors. For the 24 pressure-free centers the maximum energy
difference is $9.08\times10^{-11}$ Eh.

### Displacement controls

The 974-point SvdW-DROP calculation retains 1,523 points at the
reference geometry. Displacements of $\pm0.002$ and $\pm0.004$
bohr retain 1,524 or 1,525. This record tests the rejection of a grid
change. A second stencil at $\pm0.00025$ and $\pm0.00050$ bohr
retains the same points throughout. The projected analytic gradient
differs from the five-point derivative of the external energies by
$2.15\times10^{-9}$ Eh/bohr or less. The corresponding errors for
Isodensity-DROP with 590 points and the combined pressure case with
110 points were $1.98\times10^{-10}$ and $8.73\times10^{-10}$
Eh/bohr or less, using the original 0.002 bohr step.

### Reproduction

```sh
python -m pytest -q tests/test_drop_pruning*.py
python -m benchmarks.drop_pruning_orca
python -m benchmarks.drop_pruning_orca --gpu --select dense-974 fast veryfast mix isodensity-5 nh2 slic iso-590
```

For fresh native runs use a new directory and separate output file.
Omit `--orca` for an exact-input replay of completed runs.

```sh
python -m benchmarks.drop_pruning_orca --folder "$WORK" --orca "$ORCA_PATH/orca" \
    --workers 2 --data "$WORK/reference.json"
```
