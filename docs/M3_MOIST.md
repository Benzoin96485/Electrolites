# Continuum solvation on the SvdW-DROP cavity (MOIST models)

ORCA 7 computes continuum solvation with a module called MOIST. This page
describes an independent implementation of its default cavity (SvdW-DROP), its
electrostatic models and its solvation free energy workflow (GSOLV).
`electrolites/drop.py` builds the cavity and its nuclear derivatives.
`electrolites/moist.py` holds the models. Energies, Fock matrices and nuclear
gradients are analytic.

```python
from pyscf import gto, scf
from electrolites import moist, pressure

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46', basis='def2-svp')
mf = moist.attach(scf.RHF(mol), 'IEF-PCM', eps=78.36)
mf.kernel()
mf.nuc_grad_method().kernel()
print(mf.scf_summary['e_solvent'], mf.with_solvent.surface.volume())

# 0.15 mol/L of a 1:1 salt
kappa = moist.debye_kappa(78.36, .15)
salt = moist.attach(scf.RHF(mol), 'LPB', 78.36, kappa=kappa)

# cation/anion asymmetry
slic = moist.attach(scf.RHF(mol), 'SLIC', 78.36, slic=moist.SLIC_WATER)

out = moist.gsolv(scf.RHF(mol), 'IEF-PCM', 78.36, optimize=True)
print(out['dgsolv_kcal'])

# solvent first, then pressure; both use one cavity
both = pressure.attach(moist.attach(scf.RHF(mol), 'C-PCM', 78.36), gostshyp=20., pv=5.)
# pressure alone on the smooth cavity
p = pressure.attach(scf.RHF(mol), gostshyp=20., surface_discretization_method='DROP')
```

## Cavity

With the signed distances $d_I=|\mathbf r-\mathbf R_I|-R_I$ and
$u_I=e^{-kd_I/3}$, the surface is the zero level of

$$S(\mathbf r)=-\frac1k\ln\Big[s_1\sum_Iu_I^3+s_2\sum_{I<J}(u_Iu_J)^{3/2}
+s_3\sum_{I<J<K}u_Iu_Ju_K\Big],$$

with $k=5.5$ bohr⁻¹, $s_1=1$, $s_2=0$, $s_3=3$ (`blend`).

This is the definition of the DROP article (first source below), where
$s_1=1$. It also holds at all surface points that ORCA prints for water and
methanol, also with $k=3.7$ and weights 1.2, 0.7, 1.9, within 1.4e-9.

DROP (Discretization via Reference-Onto-Surface Projection) works as follows.

1. The anchors $\mathbf a$ are the Lebedev points of the atomic spheres, with
   the iSwiG switching factor $f_a$ and the area $w_0$.
2. Each anchor is projected to a stationary point of the distance,
   $\mathbf r-\mathbf a+\lambda\nabla S=0$, $S=0$.
3. The Jacobian of the projection gives the area
   $w=w_0\,(\mathbf n\cdot\mathbf n_a)/(1+pT+p^2K)$, with
   $p=(\mathbf a-\mathbf r)\cdot\mathbf n$ and the sum $T$ and product $K$ of
   the principal curvatures.
4. An anchor may have several solutions. Smooth gates remove solutions close
   to critical points of $S$ and focal points. The rest share the anchor with
   weights that depend on their distance. See the
   [branching schemes](M3_CAVITY_TERMS.md#branches-of-the-projection).

The switched area is $f\,w$. The Gaussian width is $\xi=\zeta/\sqrt w$, and
the diagonal elements are $S_{ii}=\sqrt{2/\pi}\,\xi/f$ and
$D_{ii}=-\xi H/\sqrt{2\pi}$ with the mean curvature $H$.
`Surface.pullback` converts derivatives with respect to positions, normals,
areas, switching factors, widths and curvatures into nuclear derivatives by one
adjoint solution of the projection equations per point.

`scheme='DROP'` (default) uses the article's branch weights, `'ORCA7'` uses
settings inferred from ORCA 7.0 surfaces, and `'MOIST2'` follows the
documentation of MOIST 2.0. They differ only where an
anchor has several solutions or lies close to a gate. The first two can jump
where a second solution appears.

The cavity can also be a [contour of the electron density](M3_CAVITY_TERMS.md#isodensity-cavity)
with `cavity='ISODENSITY'` or the [COSMO Fine Cavity level set](M3_CFC_DROP.md)
with `cavity='CFC-DROP'`. The three DROP cavities support explicit
[angular pruning levels 0–5](M3_DROP_PRUNING.md) with `scheme='ORCA7'`.
CFC-DROP defaults to the ORCA 7 scheme and level 2. On SvdW-DROP and
Isodensity-DROP, omitting `wleb_prune` preserves the original area cutoff.

## Models

$v$ and $v_n$ are the solute potential and its normal derivative, $A$ the
areas, $W=DA$, $f_\varepsilon=(\varepsilon-1)/(\varepsilon+1)$. The energy is
$\frac12\mathbf q\cdot\mathbf v$ with an optional additive
$Q_{\rm solute}\,\phi_{\rm static}$ in SLIC.

| Model | Equation for the charges |
|---|---|
| C-PCM, COSMO | $Sq=-\frac{\varepsilon-1}{\varepsilon}v$, or $-\frac{\varepsilon-1}{\varepsilon+1/2}v$ |
| IEF-PCM | $(S-\frac{f_\varepsilon}{2\pi}WS)q=-f_\varepsilon(1-\frac{W}{2\pi})v$ |
| SS(V)PE | the same with $WS$ replaced by its symmetric part |
| DPCM | $(2\pi-f_\varepsilon W^T)q=f_\varepsilon Av_n$ |
| [DPCM-ORIGINAL](M3_MOIST_KRYLOV.md#original-dielectric-pcm) | $(2\pi A^{-1}/f_\varepsilon-D^T)q=v_n$ |
| LPB | $(2\pi-W_\kappa)(v+Sq)+\frac1\varepsilon S_\kappa t=0$ |
| NLE, default source | $(2\pi-W_\kappa)(v+Sq-\frac1\varepsilon\psi)+(\frac1{\varepsilon_\infty}-\frac1\varepsilon)S_\kappa t=0$ |
| SLIC | $4\pi q(1-Fh(E))+FAE=0$ |

Here $t=z+(2\pi+W^T)q$ with $Sz=(W-2\pi)v$ is the area times the inner normal
derivative of the total potential, and $S_\kappa$, $W_\kappa$ contain the
Yukawa kernel $e^{-\kappa r}/r$ of Gaussian charges. In NLE,
$\kappa=\sqrt{\varepsilon/\varepsilon_\infty}/\lambda$ for the correlation
length $\lambda$, and $(W-2\pi)\psi=St$. In SLIC, $F=(\varepsilon-1)/\varepsilon$,
$E=-(v_n+D^Tq+2\pi q/A)$ and $h=\alpha\tanh(\beta E-\gamma)+\mu$ with
$\mu=\alpha\tanh\gamma$ by default. The equation is solved by a damped Newton
method. `SLIC_WATER` uses $\alpha=0.5$, $\beta=-17.1$ and $\gamma=-0.5$,
the atomic-unit parameters in [ORCA 7 §2.14, Table 2.101](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html).

The Fock matrix is the derivative of the energy, so it uses the symmetric part
of the solvent matrix for the models that depend on $v$ alone.
DPCM, SLIC and mixed-source NLE need integrals of the field as well.

For NLE, `nle_source='potential'` preserves the equations above.
The alternative [`nle_source='mixed'`](M3_NLE_SOURCE.md) uses the
direct solute normal derivative on the difference of screened
and Laplace layers, and solves the discrete three-field equations
for the reaction traces. The equations here use total flux and
auxiliary potential. The linked derivation separates the solute
and reaction contributions. Select it explicitly for the matched ORCA
comparisons. [Fixed-radius Hessians](M3_MOIST_HESSIAN.md) support both sources.

## Supported range

- RHF, UHF, ROHF, RKS, UKS and ROKS, density fitting (call `density_fit()`
  first), geometry optimization, and pV and GOSTSHYP on the same
  cavity.
- Second-order SCF (`.newton()`) for density-independent cavities.
  [Isodensity](M3_CAVITY_TERMS.md#isodensity-cavity) includes the first
  derivative of the cavity in the Fock matrix and the nuclear gradient.
- Equilibrium [fixed-radius Hessians and solute IR](M3_MOIST_HESSIAN.md)
  for all eight electrostatic models on SvdW-DROP, CFC-DROP, iSwiG or SwiG.
  Also [isodensity Hessians](M3_ISODENSITY_HESSIAN.md) for
  regular projections, [mixed-source NLE Hessians](M3_NLE_SOURCE.md)
  for fixed radii and regular isodensity contours, and
  [DRACO Hessians](M6_DRACO_HESSIAN.md) in the ranges described there.
- [Static polarizability, first hyperpolarizability and analytic Raman
  tensors](M3_MOIST_ELECTRIC.md) on regular fixed-radius cavities.
  See [isodensity electric response](M3_ISODENSITY_ELECTRIC.md) for the
  corresponding contour derivatives and semi-numerical terms.
- [Restarted GMRES](M3_MOIST_KRYLOV.md) with block Jacobi preconditioning
  for energy and gradient calculations, using stored or matrix-free
  boundary layers. The default remains dense LU.
- GPU4PySCF objects. C-PCM, COSMO, IEF-PCM, SS(V)PE, LPB and NLE run their
  matrices and, for the default NLE source, their integrals on the GPU.
  DPCM, SLIC and mixed-source NLE take the integrals from the CPU.
  The cavity is always built on the CPU.
- `cavity='ISWIG'` or `'SWIG'` uses the spheres of PySCF with any model.
  Set `cut_f=1.e-10` for the [ORCA 7 iSwiG rule](M3_MOIST_ISWIG.md),
  or set a positive `cut_a` for a minimum exposed area in bohr².
- Radii, `vdw_scale`, `r_probe` and `lebedev_order` as in PySCF's PCM. The
  default is 302 points per sphere; ORCA uses 170.
- `point_potential=True` couples point charges to the solute, as ORCA does by
  default. The default here is Gaussian charges, as in PySCF.
- [RI-J point potentials](M3_MOIST_RI_ESP.md) use `esp='ri'` after a
  Coulomb-only fit. Use the variational full-density model for forces.
  `moist_ri.orca_report` replays the seeded incremental ORCA calculation.
- Other Hessians, TDDFT, correlated methods, GHF, periodic systems, ghost
  atoms and frozen solvent are excluded from this interface.

`gsolv` returns the electronic $\Delta G=E(\text{solution})-E(\text{gas})$ and
its parts. `nonelectrostatic='water'` adds [cavitation and dispersion](M3_CAVITY_TERMS.md#cavitation-and-dispersion).
With `optimize=True, thermal=True`, [two-phase thermochemistry](M3_MOIST_GSOLV.md)
adds `dgsolv_T` under the same ideal-gas standard state in both phases.

### Limits to keep in mind

- The implicit surface can change quickly when a neck between two
  atoms opens. For two spheres (3.5 and 3.0 bohr, 50 points) the area rises by
  3.3 bohr² within 0.05 bohr. The slopes still integrate to the change.
  The discrete quadrature can also jump at a change of the number of
  [local minima](M3_CAVITY_TERMS.md#branches-of-the-projection).
- Areas and energies depend slightly on the orientation, because the Lebedev
  points do not rotate with the molecule. The spread is the same as for
  iSwiG spheres (table below).
- All matrices are dense, so memory grows with the square of the number of
  points. The search for several solutions dominates the construction of large
  cavities: 0.3 s for glycine (685 points) and 19 s for taxol (5919 points) with
  110 points per sphere on 8 threads. Eight water molecules (192 functions,
  4652 points): C-PCM 6 s to build and 8 s for one gradient, SLIC 6 s and 39 s.

## Validation

| Check | Result |
|---|---|
| Sphere: area, volume, curvature | exact to 1e-12 |
| Two spheres against one-dimensional quadrature, 1202 points | below 1e-3 relative |
| Water, 2030 points, mean of 12 orientations against quadrature of the level set | area 9e-5, volume 9e-5 relative |
| Derivatives of all surface quantities, also with two solutions per anchor | quadratic convergence over six steps, 1.1e-5 at 2.5e-5 bohr |
| 90° rotation and translation | below 1e-9 |
| Charge and dipole in a sphere, seven linear models, against the exact solution | below 3e-3 relative with 1202 points |
| Ion in a sphere: Born energy and Gauss law; SLIC against its scalar equation | below 2e-3; 3e-3 |
| LPB with $\kappa=0$ and NLE with $\varepsilon_\infty=\varepsilon$ against IEF-PCM | below 2e-7 Eh |
| Yukawa kernel and derivatives against 60-digit arithmetic, $\kappa$ from 0.1 to 400 | below 2e-9 |
| C-PCM, IEF-PCM, SS(V)PE on iSwiG spheres against PySCF | energy 1e-10 Eh, gradient 1e-7 Eh/bohr |
| Fock matrix and response against finite differences | round-off for the linear models; quadratic convergence for SLIC |
| Gradient at a fixed density, all models, steps of 4 and 2 mbohr | quadratic convergence, below 1e-7 Eh/bohr |
| Full SCF gradient, UHF, ROHF and UKS/PBE0 with grid response, with solvent and pressure | below 1e-6 Eh/bohr at 2 mbohr |
| GPU against CPU, all models: energy, gradient, response | below 1e-8 Eh, 1e-6 Eh/bohr, 1e-7 |

Relative standard deviation of the area over 12 orientations of water:

| Points per sphere | 110 | 302 | 590 | 1202 | 2030 |
|---|---:|---:|---:|---:|---:|
| iSwiG | 2.5e-3 | 9.3e-4 | 8.0e-4 | 2.6e-4 | 1.7e-4 |
| SvdW-DROP | 2.5e-3 | 9.3e-4 | 8.0e-4 | 2.6e-4 | 1.7e-4 |

### ORCA 7.0.0

`python benchmarks/moist.py` recomputes 36 stored calculations (HF/def2-SVP;
H₂O, Na⁺, NH₂, glycol, water dimer, formamide dimer, LiF rings). Unless noted ORCA used
Gaussian charges and no pruning of its grid.

| Cases | Total energy (Eh) | Gradient (Eh/bohr) |
|---|---:|---:|
| C-PCM, COSMO, IEF-PCM, SS(V)PE, DPCM, LPB, SLIC; DROP and iSwiG | 1.2e-9 | 1.1e-7 |
| GOSTSHYP and pV on DROP, alone and with IEF-PCM | 8e-10 | 3.1e-7 |
| NH₂ UHF, IEF-PCM | 3e-10 | 5.3e-6 |
| C-PCM with ORCA's default pruned grid and point charges | 4e-10 | 4e-8 |
| Li₃F₃ rings, C-PCM, anchors with several solutions | 4.2e-9 | 1.5e-8 |
| **NLE** | **3.4e-6** | **1.5e-5** |

- Areas and volumes agree to 4e-6 bohr² and bohr³. ORCA keeps up to eight more
  points. In the [50 surfaces compared point by point](M3_CAVITY_TERMS.md#orca-700)
  such points have no area within the print precision.
- The script uses `scheme='ORCA7'`. The rings differed by 3.1e-7 Eh with the
  scheme of MOIST 2.0.
- NH₂: ORCA stopped with an orbital gradient of 4.8e-6, above its own threshold
  of 2e-6. With `ExtremeSCF` its gradient agrees to 5e-9.
- The original NLE difference persists with the default source and
  explicit dielectric constants. The [mixed-source controls](M3_NLE_SOURCE.md)
  distinguish two contributing terms and reproduce the tested ORCA
  energies to within $10^{-9}$ hartree at matched permittivities.
- GSOLV for water: $\Delta G$ agrees to 1e-9 Eh at a fixed geometry and to
  4e-8 Eh with separately optimized geometries.

### Nonlocal sphere controls

The numbers in this subsection use the original `nle_source='potential'`.
For the new source see [the matched calculations](M3_NLE_SOURCE.md).

`python -m benchmarks.moist_nle` replays eleven ORCA 7.0.0 controls
with RHF/def2-SVP, SvdW-DROP, Gaussian coupling, no pruning, water
with $\varepsilon=78.355$ and $\lambda=20$ Å. Use `--decks DIR` and
`--extract DIR --data FILE` as described below. For a unit point charge
at the centre of a sphere, the boundary solution from
[ORCA 7 §2.14.3.3.5](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
is

$$E=\frac{1}{2R}\left[\frac{1}{\varepsilon}-1+
\frac{1/\varepsilon_\infty-1/\varepsilon}{1+R\sqrt{\varepsilon/\varepsilon_\infty}/\lambda}\right].$$

The Na⁺ radius is 2.724 Å. With $\varepsilon_\infty=1.776356$ explicitly
set in both programs, $E=-0.0678334583$ Eh. The table compares **model
energies** in Eh for the relaxed ion. The last column compares the
solvers' total SCF energies.

| Points | Electrolites | ORCA | Total energy difference |
|---:|---:|---:|---:|
| 110 | −0.0678111939 | −0.0678146808 | +3.43e−6 |
| 194 | −0.0678212599 | −0.0678247167 | +3.40e−6 |
| 590 | −0.0678310774 | −0.0678345051 | +3.37e−6 |
| 1202 | −0.0678337396 | −0.0678371594 | +3.37e−6 |

Using the default refractive index in ORCA instead moves its model
energy by only 2.0e−9 Eh at 110 and 590 points. In the local limit
$\varepsilon_\infty=78.355$, both codes agree within 5.8e−11 Eh at
both grids. H₂O at 110 points also shows a total energy difference of
2.97e−6 Eh that drops to 7.3e−9 Eh in that limit.

The 1202-point Na⁺ model energies lie 2.81e−7 and 3.70e−6 Eh below the
point-charge result for Electrolites and ORCA, respectively. These offsets
cannot rank the two molecular calculations. The script evaluates a point
source $v=1/R$ on the same Electrolites surface. Its grid error falls
from +2.53e−5 to +2.72e−6 Eh between 110 and 1202 points. Replacing that
source by the distributed SCF density changes the energy by −3.07e−6
and −3.00e−6 Eh, respectively. At 1202 points the two errors almost cancel.

One possible source of a discrepancy is how the normal field is
represented when the electronic density extends outside the cavity.
This implementation reconstructs $z$ from $v$ using $S z=(W-2\pi)v$
in all terms. The [MOIST NLE description](https://moist.readthedocs.io/en/latest/models/components/pcm/nonlocal.html)
distinguishes the Laplace right-hand sides from the supplied normal
derivative and identifies the exterior Green identity's interior-source
assumption. We have no direct comparison of the intermediate traces.
ORCA reports MOIST v1.2.1-alpha.
The [MOIST changelog](https://moist.readthedocs.io/en/latest/changelog.html)
records a later correction to the NLE right-hand sides affecting the
local limit. That limit already agrees closely in our test.
A [controlled comparison](M3_NLE_SOURCE.md#separating-the-two-changes)
now identifies both the source term and the discrete reaction flux
as material to reproducing the ORCA numbers.

### Paired DFT and ROHF controls

`python -m benchmarks.moist_dft` compares H₂O and NH₂ in def2-SVP with
the stored ORCA 7.0.0 energy, nine Cartesian gradients, individual model
components and convergence records. Use `--gpu` to run the RKS and UKS
calculations on a GPU. To regenerate the references, use `--decks DIR`,
run ORCA 7.0.0 on each `calc.inp` in its own directory with output in
`calc.out`, then use `--extract DIR --data FILE`. The extractor checks
the echoed input, version, normal termination, SCF status, model terms,
geometry and energy against `calc.engrad`.

ORCA uses PBE0 with DEFGRID3 and no RI or COSX. The PySCF calculations
use an unpruned 140 × 590 grid with grid response. Each set includes
vacuum, C-PCM on SvdW-DROP, C-PCM on an isodensity contour and that
contour with 10 GPa GOSTSHYP plus 2 GPa $pV$. The solvent uses
$\varepsilon=78.355$, 170 points per atom, no angular pruning, point
solute coupling and `scheme='ORCA7'`. For NH₂ ROHF the set is limited to
vacuum and isodensity C-PCM. For each quantity $X$ the increment is
$X(\mathrm{environment})-X(\mathrm{vacuum})$ using separately relaxed
densities and identical coordinates. This exposes differences in the
added terms even when the absolute energy offsets are larger.

| Set | Vacuum energy difference (Eh) | Max increment error (Eh, CPU) | Max increment gradient error (Eh/bohr, CPU / A100) |
|---|---:|---:|---:|
| H₂O RKS, ExtremeSCF | +1.03e−5 | 1.16e−8 | 4.19e−8 / 4.48e−8 |
| NH₂ UKS, VeryTightSCF | +8.83e−6 | 5.95e−9 | 1.53e−6 / 1.50e−6 |
| NH₂ UKS, tighter check | +8.83e−6 | 5.87e−9 | 7.11e−8 / 9.55e−8 |
| NH₂ ROHF, ExtremeSCF | −1.17e−10 | 3.78e−12 | 7.14e−8 / untested |

The UKS controls reuse the same PySCF result. With VeryTightSCF the
final ORCA orbital gradients range from 2.16e−6 to 3.21e−6. With
`ConvCheckMode 0`, `TolE 1e-12` and `TolErr 1e-10` they fall to
2.79e−8–4.40e−8. The nominal tolerances alone can be misleading.
For example, in the tighter NH₂ isodensity case ORCA reports convergence
after 22 cycles at an energy change of 2.84e−14 Eh and a DIIS error of
3.32e−8. [The manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html)
describes early acceptance even in this mode. The archive records the
achieved and requested values in that order under `scf_value_tolerance`.
The improvement implicates SCF accuracy in the earlier discrepancy.
Different integration grids and residual SCF errors still limit
comparisons. An attempted ExtremeSCF UKS run in solution stalled at the
much tighter DIIS threshold and is excluded.

The archive preserves the ORCA convergence summary verbatim as numeric
pairs wherever printed. For vacuum H₂O, Auto-TRAH accepts macroiteration
zero at an orbital error norm of 1.92e−11 after 50 earlier iterations.
The summary's energy-change field then displays the total energy
(−76.276 Eh). It cannot be interpreted as an iteration difference.

## Not done

- Nonequilibrium or excited-state Hessians.
- ORCA comparisons for ROKS and other functionals on isodensity contours.

## Sources

Read:

- L. Wittmann, A. Pausch, ChemRxiv (2026), doi:10.26434/chemrxiv.15003893/v2
  (SvdW-DROP), without its supporting information.
- [ORCA 7.0 manual on implicit solvation](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
  and the public [MOIST documentation](https://moist.readthedocs.io/en/latest/).
- PySCF (Apache 2.0) for the switched spheres and Gaussian exponents.

Cited for the models, not all read in full:

- A. W. Lange, J. M. Herbert, J. Chem. Phys. 133, 244111 (2010),
  doi:10.1063/1.3511297 (switched surfaces).
- E. Cancès, B. Mennucci, J. Tomasi, J. Chem. Phys. 107, 3032 (1997),
  doi:10.1063/1.474659 (IEF-PCM).
- D. M. Chipman, J. Chem. Phys. 112, 5558 (2000), doi:10.1063/1.481133
  (SS(V)PE).
- J. P. Bardhan, M. G. Knepley, J. Chem. Phys. 141, 131103 (2014),
  doi:10.1063/1.4897324 (SLIC and its water parameters).
- A. Hildebrandt et al., Phys. Rev. Lett. 93, 108104 (2004),
  doi:10.1103/PhysRevLett.93.108104 (nonlocal model).

Not accessible: the supporting information of the DROP article, which defines the
switching function and the remaining thresholds.
