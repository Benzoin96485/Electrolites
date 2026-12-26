# Isodensity cavity, cavitation and dispersion

This page covers three additions to the [continuum models](M3_MOIST.md):

- the published treatment of ambiguous projections in SvdW-DROP,
- a cavity that is a contour of the electron density (isodensity-DROP), with
  its response in the Fock matrix and analytic nuclear gradients,
- cavitation and dispersion energies from the accessible surface.

```python
from pyscf import gto, scf
from electrolites import moist, nonelectrostatic, pressure

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46', basis='def2-svp')
mf = moist.attach(scf.RHF(mol), 'C-PCM', 78.36, cavity='ISODENSITY', isovalue=1e-3,
                  nonelectrostatic='water')
mf.kernel()
mf.nuc_grad_method().kernel()

# pressure on the same contour, and pressure alone
both = pressure.attach(moist.attach(scf.RHF(mol), cavity='ISODENSITY'), gostshyp=10.)
work = pressure.attach(scf.RHF(mol), pv=10., surface_discretization_method='ISODENSITY')

# other solvents need their number density (molecules per cubic Angstrom)
print(nonelectrostatic.solvation(mol, 'toluene', density=5.63e-3, gradient=True))
```

## Branches of the projection

DROP projects a Lebedev point (anchor) onto the closest point of $S=0$. In
concave regions an anchor can have several local solutions $i$. The article
scales the quadrature weight,

$$w_i=w_0J_i\,f_{\rm crit}(|\nabla S_i|)\,f_{\rm foc}(\mu_i)
\frac{e^{-\Phi_i/\tau}}{\sum_je^{-\Phi_j/\tau}},\qquad
\Phi_i=\tfrac12|\mathbf r_i-\mathbf a|^2,$$

with the smallest tangential eigenvalue $\mu$ of the Hessian of the Lagrangian.
The sum contains all local minima. The Gaussian width follows the scaled
weight, $\xi=\zeta/\sqrt w$, and the switching factor stays that of the anchor.
The earlier version of this code followed the documentation of MOIST 2.0,
where gates and branch weights scale the switching factor. That was a
deviation from the article.

| `scheme` | Gate edges | Branch weights | Scaled quantity |
|---|---|---|---|
| `'DROP'` (default) | $\lvert\nabla S\rvert$ 0.25–0.6, margin 0.2–0.6 | softmax, $\tau=0.05$ bohr² | weight |
| `'ORCA7'` | the same | softmax, $\tau=0.005$ bohr² | weight |
| `'MOIST2'` | 0.1–0.6, 0.2–0.6, horizon, distance | compositing within 0.35 bohr | switching factor |

Three points are not in the article and were determined from surfaces printed
by ORCA 7.0:

- **Step function.** The article refers to its supporting information, which
  was not available. The printed weights follow
  $f(t)=[1+\exp(1.6(t^{-0.8}-(1-t)^{-0.8}))]^{-1}$ to $2\times10^{-7}$, with
  $t$ from 0 at the off edge to 1 at the on edge. A free fit gave 1.600005 and
  0.799999.
- **Edges.** The on edges, and the focal edges, which are 0.2 and 0.6 for the
  margin $1+\frac12pT-|p|\sqrt{\frac14T^2-K}$ (see the
  [projection](M3_MOIST.md#cavity)). The article prints 0.1 for its $\mu$.
- **Softmax width.** The article gives $\tau=0.05$. ORCA uses 0.005: fifteen
  pairs of branches with different distances give 0.004999 to 0.005000.

**The published scheme is not continuous.** A new local minimum appears with
$\mu=0$ at a finite distance. Its own gate is closed, but it enters the sum of
the softmax and takes weight from the other branches. When two spheres (3.5 and
3.0 bohr, 50 points each) separate, the area jumps by 0.021 bohr² with
$\tau=0.05$ and by 0.0019 bohr² with 0.005; the jump does not shrink with the
step of the scan. ORCA also includes closed branches in the sum (nine
constructed cases). `'MOIST2'` has no jump. Gradients are the exact derivatives
between the jumps. Molecules with one solution per anchor are not affected.

## Isodensity cavity

The level set is $S(\mathbf r)=1-\rho(\mathbf r)/\rho_0$, with the total
density $\rho$ and $\rho_0=10^{-3}$ a.u. by default. The anchors are the points
of the usual atomic spheres. The code works with $-\ln(\rho/\rho_0)$. On the
surface it has the same zero, gradient and Lagrange multiplier, and Newton
steps from far away converge.

The energy $E[P,\Gamma(P)]$ depends on the density matrix also through the
surface $\Gamma$. The Fock matrix is therefore

$$F_{\mu\nu}=\frac{\partial E}{\partial P_{\mu\nu}}\Big|_\Gamma+
\sum_g\Big[s_g\frac{\partial S(\mathbf r_g)}{\partial P_{\mu\nu}}
+\mathbf g_g\cdot\frac{\partial\nabla S}{\partial P_{\mu\nu}}
+\mathbf h_g:\frac{\partial\nabla\nabla S}{\partial P_{\mu\nu}}\Big].$$

The weights $s_g$, $\mathbf g_g$, $\mathbf h_g$ come from one adjoint solution of
the projection equations. They contain the derivatives of the model energy with
respect to positions, normals, areas, switching factors, widths and curvatures.
The nuclear gradient needs the same weights with the derivatives of $S$ for
moving orbitals at a fixed density matrix. No coupled-perturbed equations are
needed, because the energy is stationary.

Atoms with an effective core potential lack core density. As in the article,
$100\rho_0(1-d/X)^5$ is added within $X=\min(R/2,\,2\,\text{bohr})$ of such a
nucleus.

Range:

- RHF, UHF, ROHF, RKS, UKS and ROKS on CPU and GPU, density fitting, all models
  of [this list](M3_MOIST.md#models), pV and GOSTSHYP, alone or together.
- On the GPU the orbitals, the response matrix and the electrostatics of the
  models without $v_n$ run on the device. The projection runs on the CPU.
- The surface is built in every SCF cycle. Water with 510 anchors takes about
  0.1 s per surface, and formamide needs 12 s for 14 cycles on 8 threads.
- Refused: `.newton()` and stability analysis, which need the second-order
  response of the surface, Hessians and TDDFT, a blend, and radii per atom.
- The convergence can be slower than on a fixed cavity. The branch scheme can
  add noise when a local minimum appears during the SCF.

## Cavitation and dispersion

With the van der Waals radius $R_I$, the solvent radius $R_S$, its number
density $\rho_S$, $y=\frac43\pi\rho_SR_S^3$ and $x=R_I/R_S$, scaled particle
theory gives

$$\frac{\Delta G_I}{kT}=-\ln(1-y)+\frac{3y}{1-y}x+
\Big[\frac{3y}{1-y}+\frac92\Big(\frac y{1-y}\Big)^2\Big]x^2+\frac{yp}{\rho_SkT}x^3,$$

$$\Delta G=\sum_IA_I\Big[\frac{\Delta G_I}{4\pi(R_I+R_S)^2}+\sigma_I\Big].$$

$A_I$ is the area of atom $I$ on the switched spheres of radius $R_I+R_S$ with
434 points. $T=298.15$ K and $p=1$ atm. The surface tensions $\sigma$ (van der
Waals set) and $R_S$ are those of the article for benzene, chloroform,
cyclohexane, octanol, toluene and water. They exist for solutes of H, C, N and
O only; other elements raise an error unless `sigma` is given.

The article prints $4\pi R_I^2$ in the first denominator. With the plain van
der Waals radius an isolated hydrogen atom would then have 0.016 Eh instead of
the 0.00045 Eh of ORCA. With $R_I+R_S$, so that an isolated atom has the full
$\Delta G_I$, all four elements agree with ORCA. The notation of the article is
read that way.

The article does not list the solvent densities. Water uses the handbook value
0.997048 g/cm³ at 25 °C. The other solvents need `density`.

The energy depends on the geometry only. It enters `scf_summary['e_solvent']`,
the total energy, the gradient and `moist.gsolv`, and it combines with every
cavity.

## Validation

| Check | Result |
|---|---|
| Surface derivatives for atoms and radii, up to four solutions per anchor, all schemes | quadratic convergence over three steps |
| Isodensity of one Gaussian: area, volume, $dV/dn$ | 1e-12, 1e-12, 1e-10 relative |
| Isodensity volume of water against rays from the centre, 1202 points | below 2e-3 relative |
| Fock matrix and gradient at an unrelaxed density, C-PCM, IEF-PCM, SS(V)PE, DPCM, LPB, SLIC | quadratic convergence, below 2e-6 at the smaller step |
| Relaxed RHF, UHF, RKS and UKS (PBE0) gradients with solvent, GOSTSHYP, pV and nonelectrostatic terms | below 1e-7 Eh/bohr after extrapolation of two steps |
| $\varepsilon=1$; 90° rotation and translation | 1e-10 Eh; 1e-9 Eh |
| Two distant atoms, point solute and large solute in the cavitation formula | 1e-14 Eh, 1e-8, 1e-8 relative |
| GPU against CPU on the isodensity cavity: C-PCM, IEF-PCM, DPCM, with pressure; RHF, UHF, RKS | 1e-8 Eh, 1e-6 Eh/bohr, Fock matrix 1e-7 |

### ORCA 7.0.0

`python benchmarks/cavity_terms.py` recomputes the stored data.

- **Surfaces with ambiguous projections**, `scheme='ORCA7'`. 50 cavities (LiF
  rings, NaCl, clusters of up to 13 He atoms, $k$ from 1.35 to 5.5). In 45 all
  areas agree point by point within the print precision (total area below
  1e-6 bohr²). In the other five the total areas differ by 0.009 to 0.58 bohr². There
  ORCA lacks solutions that this code finds, in four of them the closest one of
  some anchors.
- **Isodensity cavity**, HF/def2-SVP, 170 points, 11 cases: water with C-PCM,
  IEF-PCM, GOSTSHYP, both, and pV; methanol, NH₂ (UHF), OH⁻, HI with a core
  potential, formamide, and $\rho_0=4\times10^{-4}$. Total energies agree within
  8e-10 Eh and gradients within 4e-7 Eh/bohr, except NH₂ (1e-5), where ORCA
  stopped at an orbital gradient of 6e-6, above its own threshold.
- **Nonelectrostatic terms.** Water, H, C, N and O in water: energies within
  1.2e-9 Eh, gradient of water within 1e-9 Eh/bohr. For the other solvents the
  density was fitted to the H atom. The C atom then agrees within 4.4e-6 Eh,
  which is the size of the rounding of $\sigma$.

## Not done

- The CFC cavity, the solvent-excluded surface and its parameters, and the
  second-order response of the isodensity surface.
- Solute classes for the surface tensions in water (use `sigma`), solutes with
  other elements, and thermal contributions of the solute.
- Comparisons with ORCA for DFT on the isodensity cavity.

## Sources

Read:

- L. Wittmann, A. Pausch, ChemRxiv (2026), doi:10.26434/chemrxiv.15003893/v2
  (SvdW-DROP), without the supporting information.
- L. Wittmann et al., J. Chem. Theory Comput. 22, 12688 (2026),
  doi:10.1021/acs.jctc.6c01905 (isodensity-DROP), without the supporting
  information.
- M. Garcia-Ratés, F. Neese, J. Comput. Chem. 41, 922 (2020),
  doi:10.1002/jcc.26139, without the supporting information.
- ORCA 7.0 manual and the public MOIST documentation. No source code was read.
