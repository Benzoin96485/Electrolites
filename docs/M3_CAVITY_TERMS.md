# Isodensity cavity, cavitation and dispersion

This page covers three additions to the [continuum models](M3_MOIST.md):

- the published treatment of ambiguous projections in SvdW-DROP,
- a cavity that is a contour of the electron density (isodensity-DROP), with
  its response in the Fock matrix and analytic nuclear derivatives,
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

# Other solvents need an explicit number density in molecules per cubic Angstrom.
def toluene_terms(mol, number_density):
    return nonelectrostatic.solvation(mol, 'toluene', density=number_density, gradient=True)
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

The distinction between the published weights and the settings inferred
from surfaces printed by ORCA 7.0 matters in three places.

- **Step function.** The article refers to its supporting information, which
  was not available. The printed weights follow
  $f(t)=[1+\exp(1.6(t^{-0.8}-(1-t)^{-0.8}))]^{-1}$ to $2\times10^{-7}$, with
  $t$ from 0 at the off edge to 1 at the on edge. A free fit gave 1.600005 and
  0.799999.
- **Edges.** The on edges, and the focal edges, which are 0.2 and 0.6 for the
  margin $1+\frac12pT-|p|\sqrt{\frac14T^2-K}$ (see the
  [projection](M3_MOIST.md#cavity)). The article prints 0.1 for its $\mu$.
- **Softmax width.** The article gives $\tau=0.05$. For ORCA, fifteen
  pairs of branches with different distances give 0.004999 to 0.005000.

**The discrete softmax can jump.** A new local minimum appears with
$\mu=0$ at a finite distance. Its own gate is closed, but it enters the sum of
the softmax and takes weight from the other branches. When two spheres (3.5 and
3.0 bohr, 50 points each) separate, the area jumps by 0.021 bohr² with
$\tau=0.05$ and by 0.0019 bohr² with 0.005; the jump does not shrink with the
step of the scan. ORCA also includes closed branches in the sum (nine
constructed cases). `'MOIST2'` had no jump in this scan. Gradients are the derivatives
between the jumps. Molecules with one solution per anchor are not affected.

## Isodensity cavity

The level set is $S(\mathbf r)=1-\rho(\mathbf r)/\rho_0$, with the total
density $\rho$ and $\rho_0=10^{-3}$ a.u. by default. The anchors are the points
of the usual atomic spheres. The code works with $-\ln(\rho/\rho_0)$. On the
surface the logarithm has the same zero, gradient and Lagrange multiplier.
Its Hessian there differs by $\nabla S\nabla S^T$, which vanishes between
tangent projectors. This preserves the surface curvatures and the response
of the converged projection. The logarithm changes the Newton iteration
off the surface. Search and screening can therefore differ.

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

The [isodensity supporting information](https://doi.org/10.1021/acs.jctc.6c01905.s002),
pp. S-3–S-12, defines the level set and its density derivatives in
Eqs. 5–9, followed by the projection adjoint and redistribution over spin
blocks in Eqs. 10–22. Eqs. 23–29 cover C-PCM and Eqs. 30–48 cover
GOSTSHYP. The normalization contribution cancels in the unregularized
ratio of Gaussian moments in Eq. 44. The code differentiates normalized
moments separately so the trace switch also gets its derivative.
Eqs. 49–54 combine basis, density-field and moving-anchor contributions
with the fixed-surface gradient. The same chain rule applies to the
discretized volume for $pV$ and to the other electrostatic models.

Atoms with an effective core potential lack core density. As in the article,
$100\rho_0(1-d/X)^5$ is added within $X=\min(R/2,\,2\,\text{bohr})$ of such a
nucleus.

Range:

- RHF, UHF, ROHF, RKS, UKS and ROKS, density fitting, all models
  of [this list](M3_MOIST.md#models), pV and GOSTSHYP, alone or together.
  GPU validation covered RHF, UHF, RKS and UKS.
- On the GPU the orbitals, the response matrix and the electrostatics of the
  models without $v_n$ run on the device. The projection runs on the CPU.
- The surface is built in every SCF cycle. Water with 510 anchors takes about
  0.1 s per surface, and formamide needs 12 s for 14 cycles on 8 threads.
- [Analytic Hessians](M3_ISODENSITY_HESSIAN.md) for converged RHF, UHF,
  RKS and UKS with regular stationary projections. The same page gives
  the joint nuclear and AO density derivatives of a surface or model.
- General SCF response, Newton optimization, stability analysis, TDDFT,
  a blend and radii per atom are excluded for isodensity cavities.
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

Eq. 29 prints $4\pi R_I^2$ in the first denominator. Using the plain van
der Waals radius there gives an isolated hydrogen atom 0.01551566 Eh
including dispersion, compared with ORCA's 0.00044970 Eh. We interpret
the radius in that denominator as the radius of the **accessible** sphere,
$R_I+R_S$. An isolated atom then has the full $\Delta G_I$ and all four
elements agree with ORCA. At fixed radii and solvent parameters only the
exposed areas change. Writing $A_I=\sum_{i\in I}a_i$, the derivative
implemented here follows directly from the two energy expressions,

$$\nabla_A\Delta G=\sum_I\left[\frac{\Delta G_I}{4\pi(R_I+R_S)^2}
+\sigma_I\right]\sum_{i\in I}\nabla_A a_i.$$

We use the derivatives of the switched-sphere quadrature for
$\nabla_A a_i$. This derivation does not require the unavailable
supplementary gradient formulas.

The main article gives sphere radii in Table 1 and the H/C/N/O
parameters in Tables 6 and 8 (pp. 934–935). It does not tabulate the
solvent densities used here. Supplementary Data S1 was unavailable.
The paper describes Table S1 as a list of solutes. Whether any other
part of that supplement specifies solvent densities is unknown.
Only water has a default density, fixed at the
[25 °C, 1 atm CRC value](https://chem.pg.edu.pl/documents/175289/4237217/11Gestosc%20wody%20w%20roznych%20temperaturach_dane%20pomocnicze%20do%20kalibracji%20pipet.pdf#page=1)
of 0.997048 g/cm³. Dividing by 18.01528 g/mol and multiplying by
$N_A\times10^{-24}$ converts this to molecules per Å³. Specify
`density` in these units for other solvents and for other thermodynamic
conditions. Changing the pressure or temperature alone leaves the
specified or default density unchanged. The lower-level
`cavitation` function expects bohr and bohr⁻³.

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
| A100 against CPU on the isodensity cavity, C-PCM, IEF-PCM, DPCM, with pressure, RHF, UHF, RKS and UKS | 1e-8 Eh, 1e-6 Eh/bohr, Fock matrix 1e-7 |

### ORCA 7.0.0

`python benchmarks/cavity_terms.py` recomputes the stored data.

- **Surfaces with ambiguous projections**, `scheme='ORCA7'`. 50 cavities (LiF
  rings, NaCl, clusters of up to 13 He atoms, $k$ from 1.35 to 5.5). In 45 all
  areas agree point by point within the print precision (total area below
  1e-6 bohr²). The archive retains total areas and point counts. Five He
  clusters differ by 0.009 to 0.58 bohr² in total area. For example,
  `he_p03_3.0` has up to seven minima per anchor. This code finds 1282
  points and an area 0.58 bohr² larger than ORCA's 949.444128 bohr²
  with 1292 points. Differences in enumerating local solutions or
  screening are plausible. Total areas alone cannot assign the cause.
- **Isodensity cavity**, HF/def2-SVP, 170 points, 11 cases: water with C-PCM,
  IEF-PCM, GOSTSHYP, both, and pV; methanol, NH₂ (UHF), OH⁻, HI with a core
  potential, formamide, and $\rho_0=4\times10^{-4}$. Total energies agree within
  8e-10 Eh and gradients within 4e-7 Eh/bohr, except NH₂ (1e-5), where ORCA
  stopped at an orbital gradient of 6e-6, above its own threshold.
- **Nonelectrostatic terms.** For H, C, N, O and H₂O in water, the
  energy and water gradient errors are at most 1.2e-9 Eh and 1e-9 Eh/bohr.
  Tests with a synthetic density check the nonwater interface and
  derivatives. There are no solvent densities fitted to ORCA energies.
- **ROHF and hybrid DFT.** The [paired controls](M3_MOIST.md#paired-dft-and-rohf-controls)
  report separate vacuum, solution and pressure results including the
  achieved SCF residuals for UKS NH₂.

## Not done

- The CFC cavity and the solvent-excluded surface and its parameters.
- Solute classes for the surface tensions in water (use `sigma`), solutes with
  other elements, and thermal contributions of the solute.
- Verification of additional solvent densities from the original parameters.

## Sources

Read:

- L. Wittmann, A. Pausch, ChemRxiv (2026), doi:10.26434/chemrxiv.15003893/v2
  (SvdW-DROP), without the supporting information.
- L. Wittmann, J. Chem. Theory Comput. 22, 12688 (2026),
  [10.1021/acs.jctc.6c01905](https://doi.org/10.1021/acs.jctc.6c01905)
  (isodensity-DROP), including the
  [ACS supporting information](https://ndownloader.figshare.com/files/71816877).
- M. Garcia-Ratés, F. Neese, J. Comput. Chem. 41, 922 (2020),
  [10.1002/jcc.26139](https://doi.org/10.1002/jcc.26139),
  pp. 927–928, Eqs. 28–30 and Tables 1, 6, 8, without the supporting information.
- ORCA 7.0 manual and the public MOIST documentation. No source code was read.
