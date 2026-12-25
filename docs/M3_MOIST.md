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

**Origin of this formula.** The public documentation describes the exponential
kernel, the one-, two- and three-body weights and the normalization for one
atom. It does not print the combined expression, and the preprint that defines
it could not be opened. The form above was inferred from that description and
then tested on surface points printed by ORCA for water and methanol, also
with $k=3.7$ and weights 1.2, 0.7, 1.9. $|S|$ is below 1.4e-9 at all points,
which is the print precision. Without the three-body term it reaches 0.1 to
0.3. This is strong numerical evidence, but not a citation.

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
   to critical points of $S$, focal points, the horizon and beyond 5.67 bohr.
   The rest share the anchor with weights that depend on their distance
   (window 0.35 bohr).

The switched area is $f\,w$. The Gaussian width is $\xi=\zeta/\sqrt w$, and
the diagonal elements are $S_{ii}=\sqrt{2/\pi}\,\xi/f$ and
$D_{ii}=-\xi H/\sqrt{2\pi}$ with the mean curvature $H$.
`Surface.pullback` converts derivatives with respect to positions, normals,
areas, switching factors, widths and curvatures into nuclear derivatives by one
adjoint solution of the projection equations per point.

The gates and branch weights follow the MOIST 2.0 documentation. ORCA 7.0
contains an earlier version with other gates. The two can differ where an
anchor has several solutions or lies close to a gate.

## Models

$v$ and $v_n$ are the solute potential and its normal derivative, $A$ the
areas, $W=DA$, $f_\varepsilon=(\varepsilon-1)/(\varepsilon+1)$. The energy is
$\frac12\mathbf q\cdot\mathbf v$.

| Model | Equation for the charges |
|---|---|
| C-PCM, COSMO | $Sq=-\frac{\varepsilon-1}{\varepsilon}v$, or $-\frac{\varepsilon-1}{\varepsilon+1/2}v$ |
| IEF-PCM | $(S-\frac{f_\varepsilon}{2\pi}WS)q=-f_\varepsilon(1-\frac{W}{2\pi})v$ |
| SS(V)PE | the same with $WS$ replaced by its symmetric part |
| DPCM | $(2\pi-f_\varepsilon W^T)q=f_\varepsilon Av_n$ |
| LPB | $(2\pi-W_\kappa)(v+Sq)+\frac1\varepsilon S_\kappa t=0$ |
| NLE | $(2\pi-W_\kappa)(v+Sq-\frac1\varepsilon\psi)+(\frac1{\varepsilon_\infty}-\frac1\varepsilon)S_\kappa t=0$ |
| SLIC | $4\pi q(1-Fh(E))+FAE=0$ |

Here $t=z+(2\pi+W^T)q$ with $Sz=(W-2\pi)v$ is the area times the inner normal
derivative of the total potential, and $S_\kappa$, $W_\kappa$ contain the
Yukawa kernel $e^{-\kappa r}/r$ of Gaussian charges. In NLE,
$\kappa=\sqrt{\varepsilon/\varepsilon_\infty}/\lambda$ for the correlation
length $\lambda$, and $(W-2\pi)\psi=St$. In SLIC, $F=(\varepsilon-1)/\varepsilon$,
$E=-(v_n+D^Tq+2\pi q/A)$ and $h=\alpha\tanh(\beta E-\gamma)+\mu$ with
$\mu=\alpha\tanh\gamma$ by default. The equation is solved by a damped Newton
method.

The Fock matrix is the derivative of the energy, so it uses the symmetric part
of the solvent matrix for the models that depend on $v$ alone. DPCM and SLIC
need integrals of the field as well.

## Supported range

- RHF, UHF, ROHF, RKS, UKS and ROKS, density fitting (call `density_fit()`
  first), `.newton()`, geometry optimization, and pV and GOSTSHYP on the same
  cavity.
- GPU4PySCF objects. C-PCM, COSMO, IEF-PCM, SS(V)PE, LPB and NLE run their
  matrices and integrals on the GPU. DPCM and SLIC take the integrals from the
  CPU. The cavity is always built on the CPU.
- `cavity='ISWIG'` or `'SWIG'` uses the spheres of PySCF with any model.
- Radii, `vdw_scale`, `r_probe` and `lebedev_order` as in PySCF's PCM. The
  default is 302 points per sphere; ORCA uses 170.
- `point_potential=True` couples point charges to the solute, as ORCA does by
  default. The default here is Gaussian charges, as in PySCF.
- Refused with an error: Hessians, TDDFT, correlated methods, GHF, periodic
  systems, ghost atoms, frozen solvent.

`gsolv` returns the electronic $\Delta G=E(\text{solution})-E(\text{gas})$ and
its parts. It has no thermal or nonelectrostatic terms.

### Limits to keep in mind

- The surface is smooth, but it can change quickly when a neck between two
  atoms opens. For two spheres (3.5 and 3.0 bohr, 50 points) the area rises by
  3.3 bohr² within 0.05 bohr. The slopes still integrate to the change.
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
| Li₃F₃ rings, C-PCM, anchors with several solutions | 3.1e-7 | 2.4e-6 |
| **NLE** | **3.4e-6** | **1.5e-5** |

- Except for the rings, areas and volumes agree to 3.3e-6 bohr² and bohr³. ORCA keeps up to eight
  more points; which ones was not examined.
- Li₃F₃ rings: some anchors have two solutions here (12 of 516 and 38 of 549
  points). The areas are 5e-4 and 7e-4 (relative) larger than in ORCA 7.0. The
  gates and branch weights of the two versions differ, as described above. This
  is the likely cause, but it was not isolated by running the older scheme.
- NH₂: ORCA stopped with an orbital gradient of 4.8e-6, above its own threshold
  of 2e-6. With `ExtremeSCF` its gradient agrees to 5e-9.
- **NLE differs and is not explained completely.** For Na⁺ with 110 points
  ORCA gives −0.0678147 Eh and this code −0.0678112 Eh. The exact energy of the
  sphere is −0.0678335 Eh. This code approaches it with the grid: −0.0678213
  (194 points) and −0.0678311 (590 points). ORCA gives −0.0678345 with 590
  points, already 1e-6 Eh below it. For $\varepsilon_\infty=\varepsilon$ both
  codes are independent of $\lambda$, but ORCA then agrees with its IEF-PCM to
  2e-8 Eh, as here. The release notes of MOIST mention a later correction of
  the NLE right-hand side; whether it accounts for the difference was not
  tested.
- GSOLV for water: $\Delta G$ agrees to 1e-9 Eh at a fixed geometry and to
  4e-8 Eh with separately optimized geometries.

## Not done

- **Isodensity-DROP and CFC-DROP cavities,** the original form of DPCM, grid
  pruning, iterative solvers and the resolution of the identity for the
  potential.
- **Nonelectrostatic terms.** MOIST itself has none besides the static
  potential of SLIC (`phi_static`) and the pressure terms. The manual gives an
  empirical formula without units for the surface area, and a cavitation term
  whose radii and parameters are in an article that was not available.
- Free energies with frequencies, and Hessians in solution.
- ORCA comparisons for ROHF and DFT.

## Sources

Read:

- ORCA 7.0 manual, chapter on implicit solvation, and the public MOIST
  documentation (moist.readthedocs.io). No source code of MOIST was read.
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

Not accessible, and needed for what is missing:

| Source | Needed for |
|---|---|
| L. Wittmann, A. Pausch, ChemRxiv, doi:10.26434/chemrxiv.15003893/v2 | definition of the level set, branch weights, thresholds (SI C.2.c) |
| L. Wittmann et al., J. Chem. Theory Comput. (2026), doi:10.1021/acs.jctc.6c01905 | isodensity cavity and its response |
| M. Garcia-Ratés, F. Neese, J. Comput. Chem. 41, 922 (2020), doi:10.1002/jcc.26139 (reference to be verified) | radii and parameters of the cavitation and dispersion terms |
