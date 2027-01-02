# LPB screening, salt and material response

Use ionic strength $I$ in mol/L and solvent temperature $T$ in kelvin
for the linearized Poisson–Boltzmann model. The existing direct
`kappa` argument uses inverse bohr. ORCA's `%lpb Kappa` takes inverse
angstrom, including in decks with `! Bohrs`.

```python
from pyscf import gto, scf
from electrolites import moist, moist_lpb
from electrolites.moist_radii import RadiiSet

mol = gto.M(atom='H 0 0 0; He .1 .02 2.45', unit='bohr',
            charge=1, basis='def2-svp', verbose=0)
mf = moist.attach(scf.RHF(mol), 'LPB', eps=78.355, ionic_strength=.15,
                  temperature=298.15, point_potential=True, scheme='ORCA7',
                  wleb_prune=0, drop_tolerance=1.e-13, lebedev_order=17,
                  radii_table=RadiiSet())
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=250)
print(mf.with_solvent.kappa)                # 0.067434297 bohr^-1
print(moist_lpb.parameter_derivatives(mf))
```

In this example $G_I=-0.00100129$ hartree per mol/L and
$G_T=5.03753\times10^{-7}$ hartree/K. These derivatives refer to the
electronic solution energy or its difference from an unchanged vacuum.
The nuclei and other parameters, including the dielectric constant, are
held fixed for those two derivatives. Varying `temperature` here only
changes screening. The [thermochemistry grid](M3_MOIST_GSOLV.md) in
`moist.gsolv(..., thermal={'temperature': [...]})` is independent.

## Inputs

The [ORCA 7 manual, Eq. 2.115](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
uses $I=\frac12\sum_i c_i z_i^2$. When $c_i$ is in mol/L,

$$
 \kappa_\mathrm{SI}^2 =
 \frac{2\times10^3 N_A e^2 I}{\varepsilon\varepsilon_0 k_\mathrm{B}T}.
$$

`moist.debye_kappa(eps, ionic_strength, temperature)` converts this
to inverse bohr. At least one of `ionic_strength` and `kappa` must
be supplied. A direct `kappa` takes precedence even at zero. All
supplied strengths and inverse lengths must be finite and nonnegative.
The default temperature is 298.15 K and every supplied temperature
must be finite and positive. These options belong only to LPB.

`settings()` returns the active controls. For a computed inverse length
the stored `kappa` option is `None`, so that rebuilding the model with
a changed dielectric constant or temperature recomputes the screening.
Read `mf.with_solvent.kappa` for the actual value. A direct inverse
length leaves the two inactive inputs unset. Both choices survive
CPU/GPU conversion, scanners and rebuilds.

The cavity defines the ion-accessible surface. There is no additional
exclusion radius. The linear-screening assumption concerns dilute
electrolytes and small surface potentials. The ionic probes below test
the equations numerically. They do not establish experimental accuracy
for highly charged solutes or concentrated solutions.

## Analytic derivatives

Use the [MOIST surface conventions](M3_MOIST.md). With the solute
potential $v$, unscreened layers $S,W$ and screened layers $Y,W_\kappa$,
define

$$
 S z=(W-2\pi I_n)v,\qquad
 t=z+(2\pi I_n+W^T)q,\qquad
 \chi=v+Sq ,
$$

$$
 R(q)=(2\pi I_n-W_\kappa)\chi+\varepsilon^{-1}Yt=0,\qquad
 E=\tfrac12 v^Tq .
$$

Here $I_n$ denotes the identity. Solve $R_q^T y=v/2$. At a stationary
SCF density, explicit material derivatives use the fixed-density
potential and surface. This also applies to a smooth isodensity surface
with the variational cavity contribution to the Fock matrix.

$$
 G_\kappa = y^T W_\kappa' \chi - \varepsilon^{-1}y^T Y' t,\qquad
 G_{\varepsilon|\kappa} = \varepsilon^{-2} y^T Y t.
$$

The implementation contracts both layer derivatives in blocks, including
for [matrix-free GMRES](M3_MOIST_KRYLOV.md). Write $x$ for the combined
Gaussian exponent parameter, $a=\kappa/(2x)$ and

$$
 T_\pm=\tfrac12 \exp(a^2\pm\kappa r)\operatorname{erfc}(a\pm xr),
 \qquad K=(T_- - T_+)/r .
$$

Differentiating the Gaussian Yukawa pair potential gives

$$
 K_\kappa=\kappa K/(2x^2)-T_--T_+,\qquad
 K_{r\kappa}=\kappa K_r/(2x^2)+\kappa r K.
$$

The scaled complementary error function and the small-$r$ series
used by the energy also apply here. The diagonal uses the coincident
pair limit. Its switch and curvature terms are independent of screening.
At $\kappa=0$ the single-layer derivative is an all-minus-one matrix
and the double-layer derivative vanishes, so
$G_\kappa=(\sum y_i)(\sum t_i)/\varepsilon$.

The direct model reports `kappa` and `eps` derivatives in atomic
units. For salt input it also reports `eps_fixed_kappa` and the
following chain-rule derivatives, where $b=\kappa(I=1)$.

$$
 G_{\varepsilon|I,T}=G_{\varepsilon|\kappa}
 -\kappa G_\kappa/(2\varepsilon),\quad
 G_T=-\kappa G_\kappa/(2T),\quad
 G_I=\kappa G_\kappa/(2I),\quad
 G_{\sqrt I}=b G_\kappa.
$$

At zero salt the derivative in $I$ can diverge. The `ionic_strength`
entry is then `None`. Use `sqrt_ionic_strength` and `kappa` for
finite right derivatives. No charge-neutrality shortcut is used.
A neutral molecule can have a small nonzero linear coefficient in
$\kappa$ on the discrete surface. The tests exercise both a full
variational Coulomb fit and direct integrals, pressure, open shells,
and the moving density contour. The separate incremental RI reporting
protocol has no stationary material response here.

## Native controls

The [ORCA 7.0.0 archive](../benchmarks/data/moist_lpb_orca7.json)
has 142 jobs. Independent generation gave byte-identical data. The
HeH⁺, F⁻ and H₂O tests use HF/def2-SVP on SvdW-DROP. They use
$(\varepsilon,I,T)$ values of $(78.355,0.15,298.15)$,
$(40,0.5,309)$ and $(8,0.05,325)$, respectively.

| Native control | Jobs | Check |
|---|---:|---|
| Strength, direct inverse length and IEF-PCM | 15 | Five centers per species including both zero-input paths, with 2,785 surface points |
| Finite salt perturbations | 60 | Four self-consistent perturbed energies per derivative for $I,T,\varepsilon$ and direct $\kappa,\varepsilon$ |
| Zero salt perturbations | 24 | Four positive steps in $\kappa$ or $\sqrt I$ |
| Grid controls | 24 | Four extra Lebedev sizes for zero salt and IEF-PCM |
| Explicit and global settings | 12 | Direct precedence in both keyword orders, default temperature, rounding and `%solvent` overrides |
| Rejected controls | 7 | Missing, negative or zero-valued inputs where disallowed |

The two native screening inputs agree within $4.1\times10^{-12}$
hartree when using unrounded inverse lengths. In the first case
$0.12743235278$ Å⁻¹ and its manual abbreviation $0.127$ Å⁻¹
give energies differing by $1.02\times10^{-6}$ hartree. An explicit
`%lpb` value also overrides the corresponding `%solvent` value.

The CPU replay of 39 centers including the extra grids agrees within
$1.54\times10^{-10}$ hartree and $5.04\times10^{-10}$ hartree/bohr.
For the 15 centers with point tables on an A100 the maxima are
$1.53\times10^{-10}$ hartree and $5.74\times10^{-10}$ hartree/bohr.
Position, potential, switch, area, exponent, apparent charge and
variational weight are matched per point, including the owning atom.

The largest absolute deviations against fourth-order differences of
native energies on CPU and GPU, in hartree per input unit, are

| Variable | Maximum deviation | Native step |
|---|---:|---|
| $\varepsilon$ | 1.04e−11 | 1% of value |
| $I$ in mol/L | 1.16e−9 | 1% of value |
| $T$ in kelvin | 7.86e−14 | 2 K |
| $\kappa$ in inverse bohr | 1.04e−9 | 0.001 Å⁻¹ converted to inverse bohr |
| $\kappa$ from zero | 6.15e−9 | Same step, one-sided |
| $\sqrt I$ from zero | 7.33e−10 | 0.003 (mol/L)$^{1/2}$, one-sided |

LPB at zero salt recovers IEF-PCM in the continuum. At finite resolution
the two discrete operators differ. For HeH⁺ the native LPB minus IEF-PCM
differences for 50, 110, 170, 302 and 590 points per sphere are −4.61,
+0.140, +0.180, −0.561 and −0.236 microhartree. These differences are
not monotone. Replacing LPB by IEF-PCM at exactly zero would introduce an
energy jump into a one-sided derivative.

```bash
python -m benchmarks.moist_lpb_orca
python -m benchmarks.moist_lpb_orca --gpu --case cation/salt anion/kappa0 neutral/sqrt0
python -m benchmarks.moist_lpb_orca --folder /scratch/new-run --orca /path/to/orca \
    --workers 2 --save --data /scratch/lpb.json
python -m benchmarks.moist_lpb_orca --folder /scratch/new-run
python -m pytest -q tests/test_moist_lpb.py tests/test_moist_lpb_orca.py
python -m pytest -q tests/test_moist_lpb_gpu.py
```

Use an empty directory for new native jobs.
[MOIST 1.2.1-alpha, pinned source](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/model/continuum/component/pcm/lpb.f90#L251-L292)
gives the Debye conversion and independent parameter response variables.
The Gaussian formulas above follow by differentiating the implemented
layers. The [independent tests](../tests/test_moist_lpb.py) evaluate
the convolution of $-\exp(-\kappa r)$ against a Gaussian by quadrature,
including near-coincident points and screening up to 400 inverse bohr.
A unit charge at the center of a sphere of radius $R$ gives the
continuum derivative $-1/[2\varepsilon(1+\kappa R)^2]$.
