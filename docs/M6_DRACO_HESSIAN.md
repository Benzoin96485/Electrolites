# Equilibrium Hessians of charge-dependent DRACO cavities (C03)

[draco_hessian](../electrolites/draco_hessian.py) differentiates the
[DRACO mean field](M6_DRACO.md) in a static solvent. The solute density,
surface charges, atomic charges and radii all relax. The default electrostatic
path is analytic for native EEQ or [CEH](M6_DRACO_NATIVE_CEH.md)
with iSwiG spheres and C-PCM or COSMO. The
independent gradient path reconverges the full SCF at every displacement.
Both return NumPy arrays on CPU and GPU. Reuse a computed Hessian
with the [DRACO Raman driver](M6_DRACO_ELECTRIC.md).

## Public example

This example uses invented coefficients to test the equations. They have
no intended chemical interpretation. It requires only the base CPU
installation. It never looks for fitted data, ORCA, xTB, or standalone DRACO.

```python
from pyscf import gto, scf
from electrolites import draco, draco_hessian, moist

mol = gto.M(atom='O .1 .05 .02; H .14 .77 -.59; H -.12 -.75 -.6',
            basis='sto-3g', verbose=0)
model = draco.Draco({'H': (.27, .06, -.05), 'O': (.32, -.04, .07, .16)},
                    acidity=.10)
mf = moist.attach(scf.RHF(mol), 'C-PCM', radii=model, cavity='ISWIG',
                  point_potential=True, lebedev_order=23)
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=350)
assert mf.converged
out = draco_hessian.vibrational(mf)
h = out['hessian']                      # (atom, atom, xyz, xyz), Eh/bohr^2
apt = out['dipole_derivative']          # (atom, displacement, component), e
print(out['modes']['all_frequencies'])  # cm^-1, signed
print(out['modes']['ir_intensity'])     # positive modes, km/mol
print(out['response_residual'], out['translation'], out['rotation'])
```

For just the derivative use `draco_hessian.kernel(mf)`. For components
use `draco_hessian.analyze(mf)`. The same analytic Hessian is available
as `driver = mf.Hessian()`, `h = driver.kernel()`, with
`driver.dipole_derivative` and `driver.response_residual` after the solve.
`driver.kernel(atmlst=[2, 0])` takes selected rows and columns **after**
the full response. A new call replaces the previous result. Nothing in
this interface enables Hessians on arbitrary MOIST surfaces.

Use `scf.RHF(mol).to_gpu()` as the argument to `moist.attach` for
GPU4PySCF. For fitted calculations supply your own data as described
[here](M6_DRACO.md#getting-the-data). A matched example is
`draco.attach(scf.RHF(mol), 'water', 'cpcm', eps=80.151,
width_table='jpcb2005', switch_cutoff=1.e-7)`. Ordinary defaults are
unchanged. The CPU tests and benchmark below use the public example.

```bash
python -m pytest -q tests/test_draco_hessian.py
python -m benchmarks.draco_hessian --stencil
python -m benchmarks.draco_hessian --stretch
```

## Scope and diagnostics

| Request | Nuclear treatment |
|---|---|
| `method='response'`, native EEQ or CEH, iSwiG C-PCM or COSMO | Analytic through second order, with point or Gaussian solute potential |
| Same with `draco.attach(..., model='smd')` | Analytic electrostatics plus centered differences of the PySCF SMD CDS gradient at displaced geometries, without extra SCFs |
| `method='gradient'` | Centered differences of complete relaxed SCF gradients and solute dipoles, also for DROP, xTB or tblite CEH and `ExternalDraco` |
| `mf.Hessian()` | Only the first row, to keep all numerical differentiation explicit |

The SCF must be converged with real canonical molecular RHF, UHF, RKS
or UKS orbitals, integer occupations and a positive occupied-virtual gap
of at least $10^{-7}$ Eh. The code checks the overlap, canonical Fock
residual, reference solvent energy and surface. The Hessian uses its
own equilibrium solvent even when the reference has been switched to
vertical response for a different calculation. The original surface
and SCF checkpoint are preserved. Density fitting must precede the
solvent attachment. Include grid motion and set `small_rho_cutoff=0`
before the DFT SCF. The CPU grid correction uses standard atom-centered
Becke grids. The GPU backend must support moving grids. Open-shell
ROHF/ROKS, dispersion corrections, X2C, MM, pressure, perturbed core
Hamiltonians, nonlocal correlation, frozen solvents, general dielectric
operators and arbitrary nonelectrostatic terms are outside this scope.
See [DRACO](M6_DRACO.md) for charge-provider restrictions and
[open-shell CEH](M6_DRACO_OPEN_CEH.md) for the spin, charge precision
and state-continuity controls on the numerical gradient stencil.

`step` is in bohr, default 0.001, and `order` is 2 or 4. These controls
affect only an actual numerical differentiation. A full gradient stencil
needs $6N$ or $12N$ displaced SCFs and uses the reference density as
the initial guess each time. Its energy and orbital-gradient targets
are at least as tight as $10^{-12}$ and $10^{-9}$ respectively. A
nonconverged calculation or minimum occupied-space overlap singular
value below 0.9 raises. `minimum_overlap` records the smallest value
over both spins and all displacements. For external CEH the `step` on
`draco.attach` controls the inner charge Jacobian separately. For
`ExternalDraco` that inner displacement acts on the radii.

`minimum_margin` is the smallest relative distance of any candidate
anchor, retained or removed, to the screen on area or switching factor.
A relative margin below $10^{-8}$ raises. Analytic derivatives are local
to one active set. On a gradient stencil `strict_surface=True` rejects
changes of the ordered active labels. For DROP these are projection
anchor labels, potentially repeated. They cannot prove continuity of
individual branches. For diagnosis, `strict_surface=False` warns and
lists changed coordinates and step multiples in `surface_changes`.
`stencil_evaluations` counts displaced geometries, including CDS-only
evaluations. Check more than one step and grid. Tiny exposed areas can
change labels without visible changes of the energy.

`asymmetry`, `translation` and `rotation` are maxima **before**
symmetrization. They measure $H-H^T$, sums over atom columns, and
$H(\omega\times X)-\omega\times g$ for each Cartesian rotation axis
about the geometric center. Forces and torques of a discrete angular
grid can depend on orientation. The reported rotational residual thus
need not vanish, even at tight SCF convergence. No acoustic sum rule
or rotational projection is imposed on the returned Cartesian matrix.
`dipole_translation` measures $\sum_A\mu'_A-Q\,1$ where $Q$ is the
molecular charge.

The [vibration projector](M3_VIBRATIONS.md) removes rigid motions for
the mode analysis. Use a stationary geometry for physical frequencies.
The IR tensor is the fixed-origin derivative of the solute nuclear plus
electronic dipole, including orbital relaxation in the equilibrium
continuum. It excludes an explicit surface-charge dipole or an optical
local-field factor. `mass` in amu and `cutoff` in cm⁻¹ are passed to
`vibrations.ir_modes`. The positive modes above the cutoff carry IR
intensities. `all_frequencies` also retains negative wavenumbers.

## Derivation and boundaries of the literature

[Plett et al. (2024), Eqs. 1–4](https://doi.org/10.1021/acs.jpclett.3c03551)
give the radius model and oxygen correction.
[Wittmann et al. (2025)](https://doi.org/10.1002/jcc.70099)
describe the coordination function and first derivatives. Their
[Sections 2.1–2.6](https://onlinelibrary.wiley.com/doi/pdfdirect/10.1002/jcc.70099)
cover the conductor and the first-order surface response, including the
width, switching and point terms in Eqs. 26–49. The second derivatives
below are obtained here by differentiating the discrete model implemented
in [MOIST](M3_MOIST.md). The Gaussian solute coupling is a separate
implementation option. The ORCA controls use point coupling.

### Charge and radius curvature

For CEH the [spectral response](M6_DRACO_NATIVE_CEH.md#analytic-response)
supplies both derivatives of the charges. For EEQ, write the [EEQ system](../electrolites/_eeq.py) as $A z=b$,
$z=(q,\lambda)$. The border of ones fixes the total charge and its
derivatives are zero. For Cartesian labels $u,v$ the same factorization
gives the [two responses](../electrolites/_draco_radii.py)

$$
A z_u=b_u-A_u z,\qquad
A z_{uv}=b_{uv}-A_{uv}z-A_u z_v-A_v z_u.
$$

Off-diagonal hardness terms use $\mathrm{erf}(\gamma_{ij}d_{ij})/d_{ij}$.
The coordination count in $b$ has an error-function profile, a smooth cap
and a square root. The radius uses a **different** count $N_i$, the product
of two logistic factors summed over neighbors. For one radial term
$f(d)$ the curvature in a relative vector with unit direction $e$ is
$f'(d)1/d+[f''(d)-f'(d)/d]ee^T$. This supplies both counts and the
hardness response. With $w_i=a_i[q_i(1+k_iN_i)-b_i]$,

$$
\begin{aligned}
w_{i,uv}&=a_i\left[(1+k_iN_i)q_{i,uv}+
 k_i(q_{i,u}N_{i,v}+q_{i,v}N_{i,u}+q_i N_{i,uv})\right],\\
R_{i,uv}&=\frac{2R_i^0}{\sqrt{\pi}}\exp(-w_i^2)
\left[w_{i,uv}-2w_i w_{i,u}w_{i,v}\right].
\end{aligned}
$$

The oxygen acidity term is constant for a given solvent. It changes the
reference radius and thus the surface geometry. An ECP center uses its
elemental atomic number for EEQ, CEH, radii and CDS and its effective charge
for the electrostatic potential.

### Stationary surface energy and electronic response

First treat the $4N$ coordinates $y=(X_1,R_1,\ldots,X_N,R_N)$ as
independent. An anchor of atom $A$ has position $c_i=X_A+n_iR_A$ and
inverse Gaussian width $\xi_i\propto 1/R_A$. The
[surface operator](../electrolites/_draco_surface.py) has off-diagonal
elements $\mathrm{erf}(x_{ij}d_{ij})/d_{ij}$ where
$x_{ij}^{-2}=\xi_i^{-2}+\xi_j^{-2}$. Its diagonal is
$S_{ii}=\sqrt{2/\pi}\,\xi_i/F_i$. Differentiate
$\log S_{ii}=\mathrm{const}-\log R_A-\sum_{B\ne A}\log F_{iB}$
twice, restoring the outer product of the first derivatives on
exponentiation. In the off-diagonal blocks keep both mixed
distance-width terms. Contract second derivatives in blocks so there
is no dense four-index array over two surface points and two nuclear
coordinates.

Let $v_i=v_i^\mathrm{nuc}-D:I_i$ be the potential at point $i$ in
the total AO density $D$. The conductor factor is
$f=(\epsilon-1)/(\epsilon+\chi)$ with $\chi=0$ for C-PCM or
$1/2$ for COSMO, and $f=1$ at infinite dielectric. Define
$u=S^{-1}v$ and apparent charges $p=-fu$, so $E=v^Tp/2$. For
labels $a,b$ in $y$, set $B_a=v_a-S_a u$. Then

$$
\begin{aligned}
p_a&=-f S^{-1}B_a,\\
g_a&=-f\left[u^T v_a-\tfrac12 u^T S_a u\right],\\
K_{ab}&=-f\left[u^T v_{ab}-\tfrac12 u^T S_{ab}u+
 B_a^T S^{-1}B_b\right],\\
V_a&=-\sum_i\left[p_{i,a} I_i+p_i I_{i,a}\right].
\end{aligned}
$$

The [AO kernels](../electrolites/_draco_integrals.py) differentiate the
three-center integrals in coordinates relative to $c_i$. For Gaussian
coupling, if $L_i$ is the overlap with a unit-integral Gaussian,
$\partial_{\xi_i}I_i=2\pi L_i/\xi_i^3$ and
$\partial_{\xi_i}L_i=-\nabla_{c_i}^2 L_i/(2\xi_i^3)$. The point model
has a moving center and a fixed solute coupling width. Both models
retain the width response in $S$.

Finally, with $T=\partial y/\partial X$, the fixed-density Hessian is

$$H_\mathrm{fixed}=T^T K T+\sum_A g_{R_A} R_A'' .$$

The explicit solvent Fock derivative in the CPHF/CPKS right-hand side
is $T^T V_y$. The response operator adds the induced surface potential
from the change of total density. [The coupled solver](../electrolites/_draco_response.py)
retains overlap derivatives and the solvent-dressed reference energies,
checks the unshifted orbital equations and supplies both the relaxed
Hessian and the dipole tensor. The level shift affects just the
preconditioner. The GPU path keeps SCF, solvent solves, induced
potentials and electronic Hessian/CP response on the device. The atomic charge
and geometric response, streamed explicit AO integral derivatives
(libcint), CDS and final contractions use host arrays. The existing
dense MOIST surface operator is still quadratic in the number of points.

Two backend details matter for DFT.

* GPU4PySCF 1.8.1's RKS Hessian can overwrite a density input during
  XC contraction in the MO response. In synthetic DF-TPSS water on
  A100, repeated products for the same density batch differed by up to
  6.08e−5. The [existing analysis](README_mgga_repro.md) covers the
  in-place contraction. On the unpatched path [the shared
  driver](M3_RKS_HESSIAN_RESPONSE.md) uses the RKS meta-GGA SCF AO
  response on plain density arrays and projects the potential to MOs.
  This response already includes the equilibrium solvent once. The
  repeated product discrepancy was then below 3e−15 and the Hessian
  differed from CPU by less than 5e−10 Eh/bohr². No global patch or
  change of the response tolerance is required.
* In PySCF 2.13.0's pure DF-UKS partial Hessian, second-order auxiliary
  response can try to read the unbuilt exchange intermediate
  `rhok0a_Pl_`. Only on that exception, a private integration object
  requests its construction for this partial Hessian. The exchange
  coefficient stays zero. This costs extra work and preserves the
  full auxiliary response.

The `electrostatic` block contains the fixed-density $H_\mathrm{fixed}$
as `hessian`, the center-only $K_{XX}$ as `fixed_radii` and the last
term as `radius_curvature`. Subtracting those two terms from
$H_\mathrm{fixed}$ leaves the mixed center-radius and first-radius
quadratic terms. It also contains `charges`, `charge1`, `charge2`,
`radii`, `radius1`, `radius2`, `radius_gradient` and `gradient`.
For charges and radii each array starts with the atom index followed by
zero, one or two flattened nuclear axes. `electrostatic_check` is the
maximum absolute difference from the original solvent force expression
without CDS. The CDS curvature, when present, enters the total once
and is available as `cds_hessian`.

## Independent numerical checks

[benchmarks/draco_hessian.py](../benchmarks/draco_hessian.py) uses
fresh SCFs at each point, two fourth-order stencils (0.004 and 0.002
bohr, seed 314), and an independent rotational path in radians. SCF
energy and orbital-gradient tolerances are $10^{-13}$ and $10^{-9}$
with up to 350 iterations. The final potential is rebuilt at the
converged density with `energy_tot()`. This matters for GPU energy
differences. With `direct_scf_tol=1.e-13`, the synthetic RHF water
energies changed by up to $1.53\times10^{-11}$ Eh in a five-point
control. At 0.002 bohr the curvature error fell from $2.88\times10^{-6}$
to $6.09\times10^{-8}$ Eh/bohr². Tightening `direct_scf_tol` to
$10^{-15}$ reduced that energy change below $2\times10^{-14}$ Eh.

The table gives maximum absolute discrepancies over the two linear steps.
The first two columns are the directional curvature from total energies
and the largest element of the Hessian-vector product from SCF gradients,
both in Eh/bohr². The last is the directional dipole derivative in e.
The default is point C-PCM with 194 directions per atom. Calculations
used PySCF 2.13.0 and, on A100, GPU4PySCF 1.8.1. The synthetic basis
is STO-3G and DFT uses unpruned (30,110) atom grids.

| Model | Energy | Gradient | Dipole |
|---|---:|---:|---:|
| Synthetic RHF water | 6.81e−8 | 6.89e−10 | 1.34e−9 |
| Same on A100 | 6.30e−8 | 3.51e−8 | 4.93e−8 |
| Synthetic UHF NH₂ | 2.41e−8 | 3.98e−9 | 1.89e−8 |
| Synthetic Gaussian COSMO, DF-RHF water | 1.05e−8 | 9.92e−9 | 2.04e−8 |
| Synthetic PBE0 water | 1.21e−8 | 5.16e−10 | 2.36e−10 |
| Synthetic Gaussian UPBE0 NH₂ | 1.29e−8 | 7.16e−9 | 2.76e−8 |
| Synthetic DF-TPSS water | 5.11e−8 | 1.64e−9 | 5.89e−9 |
| Same on A100 | 1.28e−8 | 1.91e−9 | 7.36e−9 |
| Synthetic DF-UTPSS NH₂ | 1.85e−8 | 9.44e−9 | 6.60e−8 |
| Same on A100 | 3.23e−8 | 2.06e−9 | 6.05e−9 |
| Fitted EEQ RHF/def2-SVP water | 1.09e−7 | 4.51e−9 | 1.94e−8 |
| Fitted EEQ UHF/def2-SVP NH₂ | 8.18e−8 | 8.41e−9 | 4.39e−8 |
| Fitted EEQ SMD RHF/def2-SVP water | 1.16e−8 | 4.86e−9 | 4.56e−8 |
| Fitted EEQ SMD DF-RHF/def2-SVP water on A100 | 1.76e−8 | 1.18e−8 | 5.45e−8 |
| Fitted xTB CEH, RHF/STO-3G water, gradient stencil | 2.24e−5 | 3.05e−6 | 6.02e−7 |
| Fitted xTB CEH, DF-RHF/STO-3G water on A100, gradient stencil | 2.25e−5 | 3.04e−6 | 6.45e−7 |

The [public tests](../tests/test_draco_hessian.py) also compare each
EEQ charge and radius Hessian against differences of the original
first-order pullbacks, including a charged formate and a static carbon
center. They independently differentiate the fixed-density Fock matrix
and the full electrostatic gradient for point and Gaussian coupling.
An all-coordinate fourth-order difference of synthetic RHF gradients
at 0.001 bohr gave a maximum Hessian discrepancy of $1.61\times10^{-7}$
Eh/bohr² and a dipole tensor discrepancy of $7.01\times10^{-7}$ e
with no changed surface labels. The largest fixed-density radius term
was 0.00400 Eh/bohr², of which the independent $g_R R''$ contribution
itself reached 0.00180 Eh/bohr². In fitted RHF/def2-SVP water those
maxima are 0.02949 and 0.00599 Eh/bohr². Each maximum is independent.

For synthetic RHF water, the raw translation residual was below
$5\times10^{-12}$ Eh/bohr² on both CPU and A100. A 90° turn about
the z axis plus a translation preserved the transformed Hessian within
$6\times10^{-12}$ Eh/bohr². The infinitesimal rotational residual
was 0.00166 Eh/bohr. On a general rotation path the predicted energy
curvature $v^T H v+g^T a$, with velocity $v$ and acceleration $a$,
agreed with the independently rotated energies within $2.1\times10^{-8}$
Eh/rad². The nonzero rotational response belongs to the angular
quadrature. The algebraic EEQ radius Hessians transform correctly
under arbitrary rotations.

A separate linear HF molecule was stationary along the z axis by solving
for its bond length. In the synthetic RHF/STO-3G test the H–F distance
was 1.801873915 bohr, with 4489.70727 cm⁻¹ and 24.9126 km/mol. In the
fitted EEQ RHF/def2-SVP test it was 1.705801838 bohr, with 4457.35866
cm⁻¹ and 228.009 km/mol. Both maximum gradients were below
$6\times10^{-11}$ Eh/bohr. The reduced-mass frequency from an independent
five-point energy curvature (0.003 bohr) differed by less than
0.000025 cm⁻¹ in each case. A separate fitted DF-RHF/def2-SVP
calculation on A100 gave 1.705787551 bohr, 4457.57464 cm⁻¹ and
227.959 km/mol with a frequency difference below 0.000031 cm⁻¹.
These checks quantify numerical consistency of the derivatives.

### Step size and screening

* On the public water geometry a 50-point DROP cavity changed active
  labels at 10 of 18 displacements of 0.001 bohr and 11 of 18 at
  0.002 bohr. The 26-point and 194-point surfaces kept the labels in
  both stencils. The public tests check strict rejection and a stable
  gradient stencil. A stable label list alone cannot select a converged
  angular quadrature.
* For the CEH table rows the inner xTB charge Jacobian and outer
  gradient steps were both 0.002 bohr. The CPU direct energy check
  gave $2.09\times10^{-7}$ Eh/bohr² at 0.004 bohr and
  $2.24\times10^{-5}$ at 0.002 bohr. Printed charge precision limits
  second differences. A residual translation error around
  $5\times10^{-6}$ Eh/bohr² remains in the Hessian. Smaller
  displacements can increase the noise. Prefer native EEQ when an
  analytic Hessian is needed.
* The [fitted tests](../tests/test_draco_hessian_reference.py) cover
  CH₃I with a def2 ECP and SMD CDS, ammonium in acetonitrile,
  formate in water, solvent acidity and xTB CEH. The charged cases
  check the nonzero translation response of the solute dipole.
  NH₂ required more than 175 iterations for one displaced structure
  at these tight settings. Unconverged states were rejected.

## ORCA 7.0.0 controls

The [DRACO manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html#dynamic-radii-adjustment-for-continuum-solvation-draco)
describes EEQ gradients and CEH single points. In the local water
HF/def2-SVP EEQ C-PCM run `Freq` stopped in
`main_input_check.cpp` line 9964 with an unavailable analytic DRACO
Hessian. `NumFreq` completed. The
[frequency manual](https://www.faccts.de/docs/orca/7.0/manual/contents/structurereactivity/frequencies.html)
describes the default central increment and the translational controls.
These experiments compare an analytic implementation with numerical
references. They do not demonstrate identical analytic algorithms.

[Reproduction script](../benchmarks/draco_hessian_orca.py) uses the
[tight water input](../benchmarks/draco_orca.py), its original orientation,
point coupling, $\epsilon=80.151$, 194 points per sphere,
`width_table='jpcb2005'` and `switch_cutoff=1.e-7` for 406 active
points. The geometry differs from the synthetic tests and is not
stationary. Masses and coordinates are taken directly from the original
Hessian file. Entries below are maxima over Cartesian Hessian elements
(Eh/bohr²), projected frequencies (cm⁻¹) and dipole derivatives (e).
“Changes” counts how many
of 18 local displacements changed active angular labels. “Gradient”
uses all local SCF gradients with that same central step.

| Step (bohr) | Changes | Analytic vs local gradient | Analytic vs NumFreq | Frequency error | Dipole derivative error |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 12 | 1.683e−4 | 1.684e−4 | 0.2859 | 1.977e−5 |
| 0.0025 | 8 | 4.439e−5 | 4.383e−5 | 0.0749 | 5.307e−6 |
| 0.00125 | 4 | 1.384e−5 | 1.039e−5 | 0.0202 | 4.614e−6 |
| 0.000625 | 0 | 2.618e−6 | 5.199e−6 | 0.0213 | 1.201e−5 |
| 0.0003125 | 0 | 6.840e−7 | 1.369e−5 | 0.0589 | 2.613e−5 |

The smaller local errors with decreasing step are consistent with
second-order convergence at fixed labels. The ORCA errors increase
again at the last step. At 0.000625 bohr all 18 additional ORCA
`EnGrad` calculations independently reported 406 points. Direct
symmetrized differences of their gradients agreed with the analytic
matrix within $5.76\times10^{-6}$ Eh/bohr². This check cannot isolate
orbital convergence from other sources of gradient noise.

At 0.005 bohr `NumFreq` reported 12 displacements. A matrix built
from **18** independent ORCA gradients differed from `NumFreq` by
$4.25\times10^{-5}$ Eh/bohr². Replacing the last atom's three rows by
minus the sum of the corresponding first two atoms' rows **before**
symmetrization reduced that difference to $1.50\times10^{-7}$.
This supports a translation reconstruction for the observed ordering.
At both 0.005 and 0.00125 bohr, specifying `TransInvar false` in
`%freq` still led to a report of 12 displacements, and changed the
stored Hessian by at most $3.1\times10^{-11}$ Eh/bohr² relative to
the default or explicit true control. This observation concerns these
particular numerical displacements. It says nothing about the source
code or the effect of `ProjectTR` in subsequent mode analysis.

## External data and reproduction

The [DRACO 1.0.0 release](https://github.com/grimme-lab/DRACO/releases/tag/v1.0.0)
carries its [GPL v3 license](https://github.com/grimme-lab/DRACO/blob/v1.0.0/LICENSE).
The fitted tables, sources, source archive and executable stay external.
The [existing reader](../electrolites/draco_data.py) verifies a
user-supplied archive or data file. Native EEQ and covalent-radius
data already in this repository have separate attribution in
[NOTICE](../NOTICE). For external CEH, supply a compatible xTB
executable under the terms of its distribution. See the
[xTB 6.8.0 release](https://github.com/grimme-lab/xtb/releases/tag/v6.8.0)
and [upstream license](https://github.com/grimme-lab/xtb/blob/v6.8.0/COPYING.LESSER).
The local CEH checks used `otool_xtb`. The standalone DRACO CEH model
and this xTB CEH model have [different numerical charges](M6_DRACO.md#charge-model-and-derivatives).
Run ORCA comparisons only with a [separately licensed installation](https://www.faccts.de/docs/orca/7.0/tutorials/first_steps/install.html).
The repository ships no ORCA, standalone DRACO, xTB binaries, private
parameter files or upstream input/output trees for these checks.

```bash
# Additional synthetic examples
python -m benchmarks.draco_hessian --radical
python -m benchmarks.draco_hessian --model cosmo --gaussian --fit
python -m benchmarks.draco_hessian --xc pbe0
python -m benchmarks.draco_hessian --xc pbe0 --gaussian --radical
python -m benchmarks.draco_hessian --xc tpss --fit
python -m benchmarks.draco_hessian --xc tpss --fit --radical
python -m benchmarks.draco_hessian --xc tpss --fit --gpu
python -m benchmarks.draco_hessian --xc tpss --fit --gpu --radical
python -m benchmarks.draco_hessian --drop --order 7
python -m benchmarks.draco_hessian --drop --order 11 --allow-switch
python -m benchmarks.draco_hessian --gpu
python -m pytest -q tests/test_draco_hessian_gpu.py

# Optional user-provided parameters and CEH charge provider
export ELECTROLITES_DRACO_DATA=/path/to/DRACO-1.0.0.tar.gz
export ELECTROLITES_XTB=/path/to/xtb
python -m electrolites.draco_data
python -m pytest -q -rs tests/test_draco_hessian_reference.py
python -m benchmarks.draco_hessian --archive --basis def2-svp --stencil --allow-switch
python -m benchmarks.draco_hessian --archive --basis def2-svp --model smd
python -m benchmarks.draco_hessian --archive --basis def2-svp --radical
python -m benchmarks.draco_hessian --archive --basis def2-svp --stretch
python -m benchmarks.draco_hessian --archive --basis def2-svp --stretch --gpu --fit
python -m benchmarks.draco_hessian --archive --basis def2-svp --model smd --gpu --fit
python -m benchmarks.draco_hessian --archive --ceh --allow-switch
python -m benchmarks.draco_hessian --archive --ceh --gpu --fit --allow-switch

# Optional exact-input controls in a fresh scratch directory
work=$(mktemp -d "$SCRATCH/draco-hessian.XXXXXXXX")
python -m benchmarks.draco_hessian_orca "$work" --orca "$ORCA_PATH/orca"
python -m benchmarks.draco_hessian_orca "$work"
```
