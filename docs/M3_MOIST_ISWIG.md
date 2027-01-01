# Native MOIST screening on iSwiG spheres

With `cavity='ISWIG'`, explicitly setting `cut_f` or `cut_a` selects
the MOIST rule for the exposed surface. Omitting both keeps the PySCF
rule. These controls apply to fixed-radius [MOIST](M3_MOIST.md) and
[pressure](M3_PRESSURE.md), including the analytic derivatives available
for each model. A pressure load attached to a continuum inherits its
cavity and screening. The existing DRACO `switch_cutoff` and width tables
continue to use the per-atom radius interface.

```python
from pyscf import gto, scf
from electrolites import moist, pressure

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46', basis='def2-svp')
wet = moist.attach(scf.RHF(mol), 'CPCM', eps=78.355, cavity='ISWIG',
                   point_potential=True, lebedev_order=17, cut_f=1.e-10)
wet.run(conv_tol=1.e-12)
gradient = wet.nuc_grad_method().kernel()
surface = wet.with_solvent.surface
print(len(surface['area']), surface['cutoff_margin'])
# The same selection can also be used without a dielectric.
load = pressure.Pressure(mol, pv=10., lebedev_order=17, cut_a=.01)
print(load.volume(), load.volume_hessian())
```

Choose `cut_f=1.e-10` or `cut_a=0.` to request the native default.
A positive `cut_a` replaces the switch threshold. Large thresholds
can introduce jumps in an energy scan. The example below shows how
to check the stability of a derivative.

## Rule and derivatives

For point $g$ belonging to atom $i$, let $w_g$ be its angular weight
with the sphere weights summing to $4\pi$. Its geometric area is
$A_g^0=R_i^2 w_g$ and the Gaussian width parameter is
$\xi_g=\zeta_n/\sqrt{A_g^0}$. For a distance $d_{gj}$ to another
sphere center, form

$$
f_{gj}=\tfrac12\left[
\operatorname{erfc}(\xi_g(R_j-d_{gj}))
+\operatorname{erfc}(\xi_g(R_j+d_{gj}))\right],\qquad
F_g=\prod_{j\ne i} f_{gj},\quad A_g=A_g^0 F_g.
$$

* For `cut_a > 0` keep $A_g>\mathtt{cut\_a}$, with the threshold in
  bohr². Otherwise keep $F_g>\mathtt{cut\_f}$. Equality removes the
  point. The test follows the product over all other spheres.
* The valid parameter ranges are $0<\mathtt{cut\_f}<1$ and
  $\mathtt{cut\_a}\geq0$. Both supplied parameters are validated.
  The [native archive](../benchmarks/data/moist_iswig_orca7.json)
  includes ORCA's responses to 0 and 1 for the switch and a negative area.
* The complementary error function retains tiny positive factors that
  would round to zero on subtraction from one. The gradient and Hessian
  use the same factors in the logarithmic derivatives of the product.
  The grid point moves with its parent atom. A pair distance therefore
  responds to the difference between displacements of the parent and
  its neighbor.
* `raw_index` is the zero-based original index in atom-major Lebedev
  order. `cutoff_margin` is the smallest absolute distance to the active
  threshold divided by that threshold, including rejected points.
  Surface derivatives reject a relative distance at or below $10^{-6}$.
  A positive margin certifies only the local branch. For finite
  differences compare `raw_index` across all displacements.

The pair formula is [Lange and Herbert, JCP **133**, 244111 (2010),
Eq. 3.20](https://www.asc.ohio-state.edu/herbert.44/reprints/JCP_133_244111.pdf#page=7).
The [ISWIG convention](https://www.asc.ohio-state.edu/herbert.44/reprints/CPL_509_77.pdf#page=3)
and [ORCA 7 manual, section 2.14, pp. 190 and 203](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
identify the model and settings. MOIST v1.2.1-alpha gives the
[screening order](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/iswig.f90#L641-L650)
and [width and pair formulas](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/iswig.f90#L761-L831).

## Native reference calculations

[The comparison driver](../benchmarks/moist_iswig_orca.py) uses
HF/def2-SVP with fresh ORCA 7.0.0 initial guesses, a direct reset on
each iteration and 50 to 590 angular points per atom. Its 20 central
geometries cover H₂O in five dielectric models, UHF NH₂, isolated
pressure loads and the joint C-PCM, pV and GOSTSHYP calculation.
The 60 energy/gradient records include 40 displacements. Four of
the central cases also have two `NumFreq` runs each, with all 18
displaced gradients and translational reconstruction disabled.

For each geometry, the driver recovers the owner and angular index
of every native point using the atom centers and the input grid.
For the central cases it also compares the individual table columns
by one-to-one coordinate matching. All 5,246 retained points agree
in identity. Here are the largest absolute differences on the CPU.

| Quantity | Maximum |
|---|---:|
| Point distance, area | 8.41e−10 bohr, 6.34e−10 bohr² |
| Switch, Gaussian width | 3.01e−10, 8.53e−10 bohr⁻¹ |
| Solute potential, energy weight, separate apparent charge | 8.16e−10, 5.40e−10, 4.99e−10 a.u. |
| Total energy, gradient component | 1.07e−9 Eh, 7.43e−10 Eh/bohr |
| pV volume contribution per point | 1.67e−10 bohr³ |
| GOSTSHYP amplitude, energy per point | 2.54e−9 a.u., 3.47e−12 Eh |

The raw energy difference is largest for pure pV. To isolate unit
conversion the driver also evaluates $p\sum_i dV_i-\sum_i dE_i$
using the local GPa conversion and the native volume and energy
columns. This term is 1.16e−9 Eh in that case. It is reported
separately and never applied to the total.

The analytic Cartesian Hessians for C-PCM, IEF-PCM, pure pV and the
joint model differ from the numerical references by at most 5.20e−6
and 1.30e−6 Eh/bohr² at steps 0.0025 and 0.00125 bohr. Against
$(4H_{h/2}-H_h)/3$ the maximum is 7.76e−10 Eh/bohr². On the three
dielectric cases the analogous dipole derivative difference is
1.51e−9 e. The fine-step frequencies and IR intensities differ by
at most 0.00478 cm⁻¹ and 0.000144 km/mol.

### Diagnosing a change of active points

For the water C-PCM geometry in the example, the 110-point grid yields
245 points with PySCF screening and 248 with the native default.
`cut_f=.5` alone retains 160. `cut_a=.01` retains 199 with either the
native default switch threshold or `cut_f=.5`. The latter pair gives
identical native surface tables, energies and gradients.

At `cut_f=.0263` the center has 192 points. The native masks at
$(-2,-1,+1,+2)h$ along the driver's unit direction have 193, 193,
192 and 193 points for $h=0.002$ bohr. A fourth-order central
difference of the energies misses the analytic projected gradient by 6.71e−5 Eh/bohr. At $h=0.00025$ bohr every angular
identity agrees and the slope error falls to 2.61e−9 Eh/bohr.
At `cut_f=1.e-24` one point disappears at $-2h$ on the coarser
stencil. The error is only 1.60e−10 Eh/bohr, illustrating why point
identities are checked independently of the numerical error.

The A100 suite checks CPU/GPU conversion, nine native controls
including all four numerical Hessian pairs and the six iSwiG
[RI potential comparisons](M3_MOIST_RI_ESP.md). Each comparison
requires the full native surface table. As on the other DROP and
sphere models, surface construction and its geometric derivatives
run on the host.

## Reproduction

The first two commands are optional. Use a fresh directory for the
first, then reread the same native files with the second. The remaining
commands use the bundled archive.

```bash
python -m benchmarks.moist_iswig_orca --folder /scratch/new-iswig --orca /path/to/orca --workers 2 --data /scratch/iswig.json
python -m benchmarks.moist_iswig_orca --folder /scratch/new-iswig --data /scratch/reread-iswig.json
python -m benchmarks.moist_iswig_orca
python -m benchmarks.moist_iswig_orca --gpu --select default iefpcm mix
python -m pytest -q tests/test_moist_iswig.py tests/test_moist_iswig_orca.py
python -m pytest -q tests/test_moist_iswig_gpu.py
```
