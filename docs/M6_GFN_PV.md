# Static pressure-volume work for native GFN1/2

Set `pv` in GPa to add cavity work to the [native GFN](M6_GFN.md)
Helmholtz free energy. The default cavity is SvdW-DROP with GAUSS
radii, 170 Lebedev points and level-2 angular pruning. Both GFN
levels support common orbitals or the `spin_polarized=True` variants.

```python
from pyscf import gto
from electrolites import xtb
from electrolites.gfn import GFN

water = gto.M(atom='O 0 .1 .03; H .91 -.02 .14; H -.21 .93 -.09',
              basis='sto-3g', verbose=0)
mf = GFN(water, 2, pv=.1).run()       # 1000 bar
print(mf.e_tot, mf.components['pv'], mf.with_pressure.volume())
print(mf.gradient())

r = xtb.run(water, 1, backend='native', pv=25., grad=True,
            pressure_options={'cavity': 'CFC-DROP'})
print(r.energy, r.pv_energy, r.volume, r.gradient)
scan = xtb.as_pyscf_method(water, 2, backend='native', pv=.1)
```

The oxygen and hydrogen positions above give about 193.3564 bohr³
and 0.000657205 hartree of work at 0.1 GPa. `xtb.as_pyscf_method`
can be passed to a PySCF geometry optimizer. The scanner rebuilds
the surface on each geometry. `xtb.run(..., grad='central')` provides
a numerical check on the analytic Cartesian gradient in hartree/bohr.

## Scope and settings

* `pv=None` disables the cavity. `pv=0.` still computes a volume.
  Negative, non-finite and non-numeric values are rejected. ORCA
  accepts `PV(1000bar)` or `PV(0.1GPa)` as input. Python takes a
  numeric value in GPa. The native tests also include overriding a
  pressure keyword with `%moist PV_Pressure 5.0 end`.
* `pressure_options` takes a mapping. Select `cavity='DROP'`,
  `'CFC-DROP'` or `'ISWIG'`. The common options are `radii_table`
  (default `RadiiSet('gauss')`) and `lebedev_order` (default 21).
  Both DROP models accept `wleb_prune`, and `drop_tolerance` when
  pruning is disabled. Use `blend` on SvdW-DROP, `cfc` on
  [CFC-DROP](M3_CFC_DROP.md), and `cut_f` or `cut_a` on
  [iSwiG](M3_MOIST_ISWIG.md). For a finite displacement, check that
  the active set and projection branch are unchanged.
* Use a vacuum reference or [MOIST](M6_GFN_MOIST.md). The pressure
  interface excludes ALPB, xTB COSMO,
  the GFN0 driver, external executables and tblite. The static pressure
  contribution has no density derivative. A moving isodensity contour
  or [GOSTSHYP](M6_GFN_GOSTSHYP.md) requires an additional Fock term.
* Set `device='cuda'` for the native PyTorch electronic model. Cavity
  construction and geometric derivatives run on the CPU. No AO basis
  from the input molecule enters this static pressure term.

## Energy and derivatives

The [ORCA 7 manual, Sections 2.15.1–2.15.2](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/pressuremodels.html)
gives the pressure model and the Native-GFN2-xTB geometry optimization
example. In Eq. 2.123 the pressure multiplies the cavity volume.
With the nuclear centroid $c$, areas $A_i$, points $r_i$ and
outward normals $n_i$,

$$
 V=\tfrac13\sum_i A_i(r_i-c)\cdot n_i,\qquad
 G=F_{\rm GFN}+pV,\qquad
 \nabla G=\nabla F_{\rm GFN}+p\nabla V .
$$

The explicit response at fixed nuclei is $\partial G/\partial p=V$
and $\partial\nabla G/\partial p=\nabla V$ in atomic units. For a
derivative per GPa include `electrolites.pressure.GPA`. The
[pressure model](M3_PRESSURE.md) differentiates the areas, points,
normals and centroid. `mf.with_pressure.volume_hessian()` supplies the
volume Hessian on regular branches. A total GFN Hessian requires the
electronic terms as well.

The [MOIST component at ba52c8c](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/model/continuum/component/pv.f90#L121-L249)
applies the same energy and surface derivatives. MOIST converts
[pressure with CODATA 2018 constants](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/model/continuum/component/type.f90#L6-L25).
Its output gives $3.398930921743\times10^{-5}$ hartree/bohr³ per
GPa. The shared pressure code uses PySCF's constants, giving
$3.398930982331\times10^{-5}$ in the tested environment. The
comparison reports the full error and the conversion contribution
separately. No empirical energy shift enters GFN.

## Electronic-state control for OH

Static work is included in every GFN state, including the initial
occupation solution, frontier trials, stability mode trials and
variational searches. It cancels in differences at a common geometry.
For the same electronic branch, turning on `pv` leaves the Fock
matrix, occupations, charges and spin unchanged.

The native driver can switch branches. The [stored tests](../benchmarks/data/gfn_pv_orca7.json)
include spGFN2-xTB doublet OH at O (0, 0, 0), H (0.21, −0.03, 0.96)
in Å. ORCA's default gas calculation uses the special xTB SCF mixer.
Whenever a MOIST pV term is requested, even `PV(0GPa)`, the output
announces regular ORCA SCF. Setting `UseXTBMixer true` does not prevent
the switch in these runs.

| ORCA 7.0.0 setting | Two frontier beta occupations | Energy minus pV (hartree) |
| --- | --- | ---: |
| Gas, default or `UseXTBMixer true` | 0.9436 and 0.0564 | −4.443233755306 |
| Gas, `UseXTBMixer false` | 0.5000 and 0.5000 | −4.442951052305 |
| PV at 0, 0.1 or 25 GPa | 0.5000 and 0.5000 | −4.442951052305 to −4.442951052306 |

This accounts for a **282.703 microhartree** difference between the
gas and pV solutions before adding cavity work. The independent native
GFN implementation gives 282.704 microhartree. It keeps the lower
solution by default at all pressures. To reproduce the symmetric ORCA
branch use `GFN(oh, 2, spin_polarized=True, resolve_degeneracy=False,
pv=25.)`. The benchmark reports the default energy deviation and the
relaxation in addition to the comparison at matching occupations.
The [GFN stability checks](M6_GFN_STABILITY.md) explain how to test
stationarity and follow a lower state.

## Native comparisons and optimizations

Two independent sets of 132 ORCA 7.0.0 jobs generated byte-identical
archives. The 114 energy and gradient jobs include pressure controls,
water displacements, ion and open-shell calculations, and an independent
gradient call at each of the 18 optimized endpoints. The fresh gradient
uses the final XYZ file. Eight fourth-order energy stencils along the
first H atom's x coordinate at 0.001 bohr spacing agree with the native
Cartesian gradients to $8.01\times10^{-10}$ hartree/bohr.

The CPU and CUDA comparisons gave the following maximum absolute
deviations. The geometry inputs use ORCA's 0.5291772083 Å/bohr.

| Quantity | Maximum error |
| --- | ---: |
| Total energy at matched occupations (hartree) | 7.27e-9 |
| Total Cartesian gradient (hartree/bohr) | 6.92e-9 |
| pV work (hartree) | 5.89e-9 |
| Work after accounting for pressure conversion (hartree) | 1.20e-14 |
| MOIST gradient (hartree/bohr) | 8.26e-10 |
| Volume (bohr³) | 4.88e-10 |
| Point distance (bohr), 29,104 points with matched owners | 8.64e-10 |
| Volume element (bohr³) | 5.38e-13 |
| Point work (hartree) | 2.86e-11 |
| Atomic charge (elementary charge) | 5.33e-7 |
| Orbital energy (hartree) | 1.76e-6 |

The [Zeller, Pracht and Neudecker paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11874042/)
uses pressure-volume work, a surface integral and a nuclear derivative
(Eqs. 1, 3, 7–8) and studies 1,2-dichloroethane at 0–6 GPa. Their
libpvol calculation uses solvent-accessible spheres. We used this
molecule for a separate ORCA GFN2 SvdW-DROP comparison with two fixed
starting torsions. This tests local optimization and excludes ensemble
sampling. The original pressure-work study is
[Spooner et al.](https://pubmed.ncbi.nlm.nih.gov/24372515/) (abstract only).
The present implementation follows the manual and pinned MOIST source.

| ORCA TightOpt | Gauche volume (bohr³) | Trans volume (bohr³) | Gauche minus trans (kcal/mol) |
| --- | ---: | ---: | ---: |
| Gas | — | — | 1.379 |
| 3 GPa | 738.169 | 742.054 | 1.152 |
| 6 GPa | 728.202 | 737.305 | 0.742 |

At finite angular resolution a rigid rotation changes the quadrature.
The resulting torque can remain even at an internally converged
structure. At 25 GPa for GFN2 water, recomputing the ORCA endpoint
gives a maximum Cartesian component of $6.32\times10^{-4}$ hartree/bohr.
Removing translations and rotations reduces this to
$3.44\times10^{-6}$. The raw gradient is used in every electronic
comparison above.

`--optimize` independently optimizes twelve starting structures by
BFGS in the frame orthogonal to translations and rotations of the
input coordinates. It uses only the input structure and model until
the final comparison. The maximum energy difference from ORCA TightOpt
was $1.49\times10^{-6}$ hartree. The largest pair-distance difference
was 0.01421 bohr (trans at 3 GPa). Six extra VeryTightOpt optimizations
test sensitivity to termination. For this trans conformer, moving from
TightOpt to VeryTightOpt changed a distance by 0.01452 bohr and reduced
the largest discrepancy against BFGS to 0.000313 bohr. For gauche at
6 GPa the corresponding discrepancy grew from 0.00241 to 0.00304 bohr.
The two optimizers can realize different frames.

## Reproduction

Use the `gfn` optional dependencies, CUDA-enabled PyTorch for the device
tests, and the [verified tblite archive](M6_GFN.md) for spGFN
(`ELECTROLITES_TBLITE_DATA` or `python -m electrolites.gfn_data --download`).
The executable is needed only to regenerate the native data.

```sh
python -m pytest -q tests/test_gfn_pv.py tests/test_gfn_pv_orca.py
python -m pytest -q tests/test_gfn_pv_gpu.py
python -m benchmarks.gfn_pv_orca
python -m benchmarks.gfn_pv_orca --device cuda
python -m benchmarks.gfn_pv_orca --optimize
python -m benchmarks.gfn_pv_orca --case 2/oh/gas 2/mixer/off/gas 2/mixer/on/zero 2/oh/svdw
python -m benchmarks.gfn_pv_orca --folder "$TMPDIR/gfn-pv" \
  --orca "$ORCA_PATH/orca" --workers 2 --data "$TMPDIR/gfn-pv.json" --save
```

Use a fresh directory for a new set of ORCA runs. Omitting `--orca`
reparses an existing directory, including the `case.pv` point contributions.
